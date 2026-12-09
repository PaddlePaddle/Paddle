// Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifdef PADDLE_WITH_CUDA

#include "paddle/phi/core/memory/allocation/dual_end_virtual_memory_auto_growth_best_fit_allocator.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <mutex>  // NOLINT
#include <set>
#include <utility>
#include <vector>

#include "glog/logging.h"
#include "paddle/common/flags.h"
#include "paddle/phi/core/enforce.h"
#include "paddle/phi/core/memory/allocation/vmm_placement_tag.h"
#include "paddle/phi/core/memory/mem_visitor.h"
#include "paddle/phi/core/platform/cuda_device_guard.h"

PHI_DEFINE_EXPORTED_uint64(
    vmm_dual_end_budget_in_mb,
    0,
    "Physical budget (MiB) of the dual-end VMM large pool; its VA reservation "
    "is exactly this size. 0 means free GPU memory at pool initialization "
    "minus FLAGS_vmm_dual_end_reserve_in_mb.");
PHI_DEFINE_EXPORTED_uint64(
    vmm_dual_end_reserve_in_mb,
    4096,
    "Memory (MiB) left outside the dual-end pool when its budget is derived "
    "from free memory, for the small pool, NCCL, cuBLAS workspaces, etc.");

namespace paddle {
namespace memory {
namespace allocation {

namespace {
std::mutex& EvictHookMutex() {
  static std::mutex mu;
  return mu;
}
DualEndEvictHook& EvictHook() {
  static DualEndEvictHook hook;
  return hook;
}
uintptr_t AlignDown(uintptr_t v, size_t a) { return v / a * a; }
uintptr_t AlignUp(uintptr_t v, size_t a) { return (v + a - 1) / a * a; }

std::mutex& RegistryMutex() {
  static std::mutex mu;
  return mu;
}
std::set<DualEndVirtualMemoryAutoGrowthBestFitAllocator*>& Registry() {
  static std::set<DualEndVirtualMemoryAutoGrowthBestFitAllocator*> pools;
  return pools;
}
}  // namespace

std::vector<bool> DualEndLive(const std::vector<uintptr_t>& ptrs) {
  std::vector<bool> out(ptrs.size(), false);
  std::lock_guard<std::mutex> guard(RegistryMutex());
  for (auto* pool : Registry()) pool->MarkLive(ptrs, &out);
  return out;
}

void SetDualEndEvictHook(DualEndEvictHook hook) {
  std::lock_guard<std::mutex> guard(EvictHookMutex());
  EvictHook() = std::move(hook);
}

DualEndVirtualMemoryAutoGrowthBestFitAllocator::
    DualEndVirtualMemoryAutoGrowthBestFitAllocator(
        const std::shared_ptr<CUDAVirtualMemAllocator>& cuda_vmm,
        size_t alignment,
        const GPUPlace& place)
    : cuda_vmm_(cuda_vmm), alignment_(alignment), place_(place) {
  std::lock_guard<std::mutex> guard(RegistryMutex());
  Registry().insert(this);
}

DualEndVirtualMemoryAutoGrowthBestFitAllocator::
    ~DualEndVirtualMemoryAutoGrowthBestFitAllocator() {
  {
    std::lock_guard<std::mutex> guard(RegistryMutex());
    Registry().erase(this);
  }
  // Free never unmaps on the normal path; release mapped backings explicitly
  // on pool teardown via UnmapAt().
  for (auto& backing : backings_) {
    cuda_vmm_->UnmapAt(backing.second);
  }
  backings_.clear();
}

void DualEndVirtualMemoryAutoGrowthBestFitAllocator::InitOnce() {
  std::call_once(init_flag_, [this] {
    size_t budget = FLAGS_vmm_dual_end_budget_in_mb << 20;
    if (budget == 0) {
      platform::CUDADeviceGuard guard(place_.device);
      size_t avail = 0, total = 0;
      PADDLE_ENFORCE_GPU_SUCCESS(cudaMemGetInfo(&avail, &total));
      const size_t reserve = FLAGS_vmm_dual_end_reserve_in_mb << 20;
      PADDLE_ENFORCE_GT(
          avail,
          reserve,
          common::errors::ResourceExhausted(
              "Dual-end VMM pool: free memory %s is not above the reserve %s.",
              string::HumanReadableSize(avail),
              string::HumanReadableSize(reserve)));
      budget = avail - reserve;
    }
    cuda_vmm_->EnsureInitialized(budget);
    base_ = static_cast<uintptr_t>(cuda_vmm_->virtual_mem_base());
    limit_ = base_ + cuda_vmm_->virtual_mem_size();
    granularity_ = cuda_vmm_->granularity();
    budget_ = limit_ - base_;
    VLOG(1) << "Dual-end VMM pool on GPU " << place_.device << ": budget "
            << string::HumanReadableSize(budget_);
  });
}

uintptr_t DualEndVirtualMemoryAutoGrowthBestFitAllocator::StableEnd() const {
  if (live_stable_.empty()) return base_;
  const auto& top = *live_stable_.rbegin();
  return top.first + top.second;
}

uintptr_t DualEndVirtualMemoryAutoGrowthBestFitAllocator::EvictableStart()
    const {
  uintptr_t c = limit_;
  if (!live_evictable_.empty()) c = live_evictable_.begin()->first;
  if (!live_borrowed_.empty()) {
    c = std::min(c, live_borrowed_.begin()->first);
  }
  return c;
}

phi::Allocation* DualEndVirtualMemoryAutoGrowthBestFitAllocator::AllocateImpl(
    size_t size) {
  InitOnce();
  size = AlignedSize(size, alignment_);
  return AllocatePlaced(size);
}

phi::Allocation* DualEndVirtualMemoryAutoGrowthBestFitAllocator::AllocatePlaced(
    size_t size) {
  if (tls_prefer_evictable) {
    std::lock_guard<SpinLock> guard(spinlock_);
    phi::Allocation* a = AllocateEvictable(size);
    if (a != nullptr) return a;
    // The evictable end is full: fall back to the stable end instead of
    // evicting another evictable block to make room.
  }

  // Stable: reuse a hole below s, else grow at s, evicting bottom-up.
  while (true) {
    void* victim = nullptr;
    uintptr_t borrow_from = 0;
    {
      std::lock_guard<SpinLock> guard(spinlock_);
      const uintptr_t s = StableEnd();
      auto it = FindFreeBlock(size, base_, s);
      if (it != all_blocks_.end()) {
        return Carve(
            it, reinterpret_cast<uintptr_t>(it->ptr_), size, Kind::kStable);
      }
      if (limit_ - s < size) {
        PADDLE_THROW_BAD_ALLOC(common::errors::ResourceExhausted(
            "Dual-end VMM pool on GPU %d: stable request of %s exceeds the "
            "budget (stable %s, budget %s).",
            place_.device,
            string::HumanReadableSize(size),
            string::HumanReadableSize(s - base_),
            string::HumanReadableSize(budget_)));
      }
      const uintptr_t end = s + size;
      const uintptr_t c = EvictableStart();
      if (c >= end) {
        MapGaps(AlignDown(s, granularity_), AlignUp(end, granularity_));
        return Carve(FreeBlockContaining(s, end), s, size, Kind::kStable);
      }
      if (!live_borrowed_.empty() && live_borrowed_.begin()->first == c) {
        // A borrowed block bounds growth; it is never evicted.
        borrow_from = c + live_borrowed_.begin()->second;
      }
      if (borrow_from == 0) {
        victim = reinterpret_cast<void*>(c);
      }
    }

    if (borrow_from != 0) {
      return AllocateBorrowed(size, borrow_from);
    }
    if (Evict(victim)) {
      continue;
    }
    // The bottom evictable block is in use: growing at s is impossible.
    uintptr_t pinned_end = reinterpret_cast<uintptr_t>(victim);
    {
      std::lock_guard<SpinLock> guard(spinlock_);
      auto i = live_evictable_.find(pinned_end);
      if (i == live_evictable_.end()) continue;  // freed meanwhile: retry
      pinned_end += i->second;
    }
    VLOG(4) << "Dual-end: bottom evictable block " << victim
            << " is in use; borrowing above it for " << size << " bytes";
    return AllocateBorrowed(size, pinned_end);
  }
}

phi::Allocation*
DualEndVirtualMemoryAutoGrowthBestFitAllocator::AllocateEvictable(size_t size) {
  const uintptr_t s = StableEnd();
  const uintptr_t c = EvictableStart();
  // A free hole above c (a freed evictable block): take its top, so the
  // evictable blocks stay packed against the top of the pool.
  auto it = FindFreeBlock(size, c, limit_);
  if (it != all_blocks_.end()) {
    auto addr = reinterpret_cast<uintptr_t>(it->ptr_) + it->size_ - size;
    return Carve(it, addr, size, Kind::kEvictable);
  }
  if (c < s || c - s < size) return nullptr;
  const uintptr_t lo = c - size;
  MapGaps(AlignDown(lo, granularity_), AlignUp(c, granularity_));
  return Carve(FreeBlockContaining(lo, c), lo, size, Kind::kEvictable);
}

bool DualEndVirtualMemoryAutoGrowthBestFitAllocator::Evict(void* victim) {
  const auto addr = reinterpret_cast<uintptr_t>(victim);
  // Evict without holding spinlock_: the hook frees through the full
  // allocator chain and re-enters FreeImpl.
  DualEndEvictHook hook;
  {
    std::lock_guard<std::mutex> guard(EvictHookMutex());
    hook = EvictHook();
  }
  bool evicted = false;
  if (hook) {
    evicted = hook(victim);
  }
  std::lock_guard<SpinLock> guard(spinlock_);
  const bool gone = live_evictable_.count(addr) == 0;
  VLOG(4) << "Dual-end evict " << victim << ": hook=" << evicted
          << " gone=" << gone;
  return gone;
}

phi::Allocation*
DualEndVirtualMemoryAutoGrowthBestFitAllocator::AllocateBorrowed(
    size_t size, uintptr_t from) {
  uintptr_t w = from;
  while (true) {
    void* victim = nullptr;
    uintptr_t victim_end = 0;
    {
      std::lock_guard<SpinLock> guard(spinlock_);
      auto it = FindFreeBlock(size, w, limit_);
      if (it != all_blocks_.end()) {
        return Carve(
            it, reinterpret_cast<uintptr_t>(it->ptr_), size, Kind::kBorrowed);
      }
      if (limit_ - w < size) {
        PADDLE_THROW_BAD_ALLOC(common::errors::ResourceExhausted(
            "Dual-end VMM pool on GPU %d: stable request of %s cannot grow at "
            "the stable end (the evictable block there is in use) and no "
            "window above it can be freed (budget %s).",
            place_.device,
            string::HumanReadableSize(size),
            string::HumanReadableSize(budget_)));
      }
      const uintptr_t end = w + size;
      // Lowest live block (evictable or borrowed) overlapping [w, end).
      uintptr_t ob = 0, ob_end = 0;
      bool ob_borrowed = false;
      for (const auto* m : {&live_evictable_, &live_borrowed_}) {
        auto i = m->upper_bound(w);
        if (i != m->begin()) {
          auto p = std::prev(i);
          if (p->first + p->second > w) i = p;
        }
        if (i != m->end() && i->first < end && (ob == 0 || i->first < ob)) {
          ob = i->first;
          ob_end = i->first + i->second;
          ob_borrowed = m == &live_borrowed_;
        }
      }
      if (ob == 0) {
        MapGaps(AlignDown(w, granularity_), AlignUp(end, granularity_));
        return Carve(FreeBlockContaining(w, end), w, size, Kind::kBorrowed);
      }
      if (ob_borrowed) {
        w = ob_end;  // never evicted: slide the window past it
        continue;
      }
      victim = reinterpret_cast<void*>(ob);
      victim_end = ob_end;
    }
    if (!Evict(victim)) {
      w = victim_end;  // in use too: slide the window past it
    }
  }
}

void DualEndVirtualMemoryAutoGrowthBestFitAllocator::FreeImpl(
    phi::Allocation* allocation) {
  std::lock_guard<SpinLock> guard(spinlock_);
  auto block_it = static_cast<BlockAllocation*>(allocation)->block_it_;
  const auto addr = reinterpret_cast<uintptr_t>(block_it->ptr_);
  if (live_stable_.erase(addr) == 0 && live_evictable_.erase(addr) == 0) {
    live_borrowed_.erase(addr);
  }
  TryMergeNeighbors(block_it);
  delete allocation;
}

void DualEndVirtualMemoryAutoGrowthBestFitAllocator::Accept(
    AllocatorVisitor* visitor) {
  visitor->Visit(this);
}

std::vector<std::tuple<size_t, uintptr_t, bool>>
DualEndVirtualMemoryAutoGrowthBestFitAllocator::SnapshotBlockInfo() const {
  std::vector<std::tuple<size_t, uintptr_t, bool>> info;
  std::lock_guard<SpinLock> guard(spinlock_);
  info.reserve(all_blocks_.size());
  for (const auto& block : all_blocks_) {
    info.emplace_back(
        block.size_, reinterpret_cast<uintptr_t>(block.ptr_), block.is_free_);
  }
  return info;
}

void DualEndVirtualMemoryAutoGrowthBestFitAllocator::MarkLive(
    const std::vector<uintptr_t>& ptrs, std::vector<bool>* out) const {
  std::lock_guard<SpinLock> guard(spinlock_);
  if (base_ == 0) return;  // not initialized yet
  for (size_t i = 0; i < ptrs.size(); ++i) {
    if ((*out)[i]) continue;
    const uintptr_t addr = ptrs[i];
    if (addr < base_ || addr >= limit_) continue;  // outside this pool's VA
    if (live_stable_.count(addr) != 0 || live_evictable_.count(addr) != 0 ||
        live_borrowed_.count(addr) != 0) {
      (*out)[i] = true;
    }
  }
}

void DualEndVirtualMemoryAutoGrowthBestFitAllocator::GetFreeBlockStats(
    size_t* total_free, size_t* max_free) const {
  std::lock_guard<SpinLock> guard(spinlock_);
  size_t total = 0;
  size_t mx = 0;
  for (const auto& e : free_blocks_) {
    total += e.size;
    if (e.size > mx) mx = e.size;
  }
  if (total_free != nullptr) *total_free = total;
  if (max_free != nullptr) *max_free = mx;
}

void DualEndVirtualMemoryAutoGrowthBestFitAllocator::FreeListErase(size_t size,
                                                                   void* ptr) {
  FreeEntry key{size, ptr, {}};
  auto pos = std::lower_bound(
      free_blocks_.begin(), free_blocks_.end(), key, FreeLess{});
  PADDLE_ENFORCE(
      pos != free_blocks_.end() && pos->size == size && pos->ptr == ptr,
      common::errors::PreconditionNotMet(
          "Dual-end VMM pool: free block (%p, %zu) is not in the "
          "free list.",
          ptr,
          size));
  free_blocks_.erase(pos);
}

void DualEndVirtualMemoryAutoGrowthBestFitAllocator::FreeListInsert(
    size_t size, void* ptr, std::list<Block>::iterator it) {
  FreeEntry e{size, ptr, it};
  free_blocks_.insert(
      std::lower_bound(free_blocks_.begin(), free_blocks_.end(), e, FreeLess{}),
      e);
}

std::list<Block>::iterator
DualEndVirtualMemoryAutoGrowthBestFitAllocator::FindFreeBlock(size_t size,
                                                              uintptr_t lo,
                                                              uintptr_t hi) {
  FreeEntry key{size, nullptr, {}};
  for (auto it = std::lower_bound(
           free_blocks_.begin(), free_blocks_.end(), key, FreeLess{});
       it != free_blocks_.end();
       ++it) {
    auto p = reinterpret_cast<uintptr_t>(it->ptr);
    if (p >= lo && p + it->size <= hi) return it->it;
  }
  return all_blocks_.end();
}

std::list<Block>::iterator
DualEndVirtualMemoryAutoGrowthBestFitAllocator::FreeBlockContaining(
    uintptr_t lo, uintptr_t hi) {
  // Free blocks are far fewer than blocks; search those first.
  for (const auto& e : free_blocks_) {
    const auto p = reinterpret_cast<uintptr_t>(e.ptr);
    if (p <= lo && p + e.size >= hi) return e.it;
  }
  for (auto it = all_blocks_.begin(); it != all_blocks_.end(); ++it) {
    auto p = reinterpret_cast<uintptr_t>(it->ptr_);
    if (p <= lo && p + it->size_ >= hi) {
      PADDLE_THROW(common::errors::PreconditionNotMet(
          "Dual-end VMM pool: target range is not free."));
    }
  }
  PADDLE_THROW(common::errors::PreconditionNotMet(
      "Dual-end VMM pool: target range is not covered by one mapped block."));
}

void DualEndVirtualMemoryAutoGrowthBestFitAllocator::MapGaps(uintptr_t lo,
                                                             uintptr_t hi) {
  // Unmapped gaps in [lo, hi): backings_ covers exactly the mapped VA.
  std::vector<std::pair<uintptr_t, uintptr_t>> gaps;
  uintptr_t cur = lo;
  auto bi = backings_.upper_bound(lo);
  if (bi != backings_.begin()) --bi;
  for (; bi != backings_.end() && bi->first < hi; ++bi) {
    const uintptr_t b0 = bi->first;
    const uintptr_t b1 = b0 + bi->second->size();
    if (b1 <= cur) continue;
    if (b0 > cur) gaps.emplace_back(cur, b0);
    cur = std::max(cur, b1);
  }
  if (cur < hi) gaps.emplace_back(cur, hi);
  for (const auto& gap : gaps) {
    const uintptr_t g0 = std::max(gap.first, lo);
    const uintptr_t g1 = std::min(gap.second, hi);
    if (g0 >= g1) continue;
    phi::Allocation* backing =
        cuda_vmm_->MapAt(static_cast<CUdeviceptr>(g0), g1 - g0);
    backings_.emplace(g0, backing);
    VLOG(9) << "Dual-end map offset " << (g0 - base_) << " size " << (g1 - g0);
    InsertMappingSorted(reinterpret_cast<void*>(g0), g1 - g0);
  }
}

phi::Allocation* DualEndVirtualMemoryAutoGrowthBestFitAllocator::Carve(
    std::list<Block>::iterator it, uintptr_t addr, size_t size, Kind kind) {
  FreeListErase(it->size_, it->ptr_);
  const auto p = reinterpret_cast<uintptr_t>(it->ptr_);
  const size_t head = addr - p;
  const size_t tail = it->size_ - head - size;
  std::vector<BlockPart> parts = std::move(it->parts_);

  it->ptr_ = reinterpret_cast<void*>(addr);
  it->size_ = size;
  it->is_free_ = false;
  it->parts_ = SliceBlockPartsForRange(parts, head, size);
  if (head > 0) {
    auto h =
        all_blocks_.insert(it, Block(reinterpret_cast<void*>(p), head, true));
    h->parts_ = SliceBlockPartsForRange(parts, 0, head);
    FreeListInsert(head, h->ptr_, h);
  }
  if (tail > 0) {
    auto t = all_blocks_.insert(
        std::next(it), Block(reinterpret_cast<void*>(addr + size), tail, true));
    t->parts_ = SliceBlockPartsForRange(parts, head + size, tail);
    FreeListInsert(tail, t->ptr_, t);
  }
  if (kind == Kind::kEvictable) {
    live_evictable_[addr] = size;
  } else {
    (kind == Kind::kStable ? live_stable_ : live_borrowed_)[addr] = size;
  }
  return new BlockAllocation(it, place_);
}

void DualEndVirtualMemoryAutoGrowthBestFitAllocator::InsertMappingSorted(
    void* ptr, size_t size) {
  auto pos = all_blocks_.begin();
  while (pos != all_blocks_.end() && pos->ptr_ < ptr) ++pos;
  auto inserted = all_blocks_.insert(pos, Block(ptr, size, true));
  inserted->parts_.emplace_back(MakeBlockPart(ptr, size, place_.device));
  TryMergeNeighbors(inserted);
}

void DualEndVirtualMemoryAutoGrowthBestFitAllocator::TryMergeNeighbors(
    std::list<Block>::iterator block) {
  block->is_free_ = true;

  if (block != all_blocks_.begin()) {
    auto prev = std::prev(block);
    if (prev->is_free_ &&
        reinterpret_cast<uint8_t*>(prev->ptr_) + prev->size_ == block->ptr_) {
      FreeListErase(prev->size_, prev->ptr_);
      AppendBlockPartsTail(&prev->parts_, &block->parts_);
      prev->size_ += block->size_;
      all_blocks_.erase(block);
      block = prev;
    }
  }

  auto next = std::next(block);
  if (next != all_blocks_.end() && next->is_free_ &&
      reinterpret_cast<uint8_t*>(block->ptr_) + block->size_ == next->ptr_) {
    FreeListErase(next->size_, next->ptr_);
    AppendBlockPartsTail(&block->parts_, &next->parts_);
    block->size_ += next->size_;
    all_blocks_.erase(next);
  }

  FreeListInsert(block->size_, block->ptr_, block);
}

}  // namespace allocation
}  // namespace memory
}  // namespace paddle

#endif
