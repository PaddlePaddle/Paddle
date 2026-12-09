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
#include <chrono>  // NOLINT
#include <cstdint>
#include <mutex>  // NOLINT
#include <set>
#include <string>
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

// Adds the scope's wall time (ns) to `acc` and bumps `calls`.
class ScopedNs {
 public:
  ScopedNs(std::atomic<uint64_t>* acc, std::atomic<uint64_t>* calls)
      : acc_(acc), t0_(std::chrono::steady_clock::now()) {
    calls->fetch_add(1, std::memory_order_relaxed);
  }
  ~ScopedNs() {
    acc_->fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - t0_)
                        .count(),
                    std::memory_order_relaxed);
  }

 private:
  std::atomic<uint64_t>* acc_;
  std::chrono::steady_clock::time_point t0_;
};

using TimerSlot = DualEndVirtualMemoryAutoGrowthBestFitAllocator::TimerSlot;
using Pool = DualEndVirtualMemoryAutoGrowthBestFitAllocator;
// Names of Pool::TimerId, in order.
const char* const kTimerNames[Pool::kNumTimers] = {"hook", "slow_alloc"};

uint64_t NowNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
void AddTime(TimerSlot* s, uint64_t ns) {
  s->ns.fetch_add(ns, std::memory_order_relaxed);
  s->calls.fetch_add(1, std::memory_order_relaxed);
  uint64_t m = s->max_ns.load(std::memory_order_relaxed);
  while (ns > m &&
         !s->max_ns.compare_exchange_weak(m, ns, std::memory_order_relaxed)) {
  }
}
// Adds the scope's wall time to a timer slot.
class ScopedPhase {
 public:
  explicit ScopedPhase(TimerSlot* s) : s_(s), t0_(NowNs()) {}
  ~ScopedPhase() { AddTime(s_, NowNs() - t0_); }

 private:
  TimerSlot* s_;
  uint64_t t0_;
};
void ReadTimer(TimerSlot* s,
               const std::string& name,
               bool reset,
               std::map<std::string, double>* g) {
  const uint64_t ns = reset ? s->ns.exchange(0) : s->ns.load();
  const uint64_t calls = reset ? s->calls.exchange(0) : s->calls.load();
  const uint64_t mx = reset ? s->max_ns.exchange(0) : s->max_ns.load();
  if (calls == 0) return;
  (*g)["t_" + name + "_ms"] += static_cast<double>(ns) / 1e6;
  (*g)["t_" + name + "_calls"] += static_cast<double>(calls);
  double& m = (*g)["t_" + name + "_max_ms"];
  m = std::max(m, static_cast<double>(mx) / 1e6);
}
// Python evict hook: GIL acquisition and the call itself (all pools).
TimerSlot g_hook_gil, g_hook_py;
// Set when the current AllocateImpl evicted (slow path).
thread_local bool tls_alloc_slow = false;
class SlowAllocTimer {
 public:
  explicit SlowAllocTimer(TimerSlot* s) : s_(s), t0_(NowNs()) {
    tls_alloc_slow = false;
  }
  ~SlowAllocTimer() {
    if (tls_alloc_slow) AddTime(s_, NowNs() - t0_);
    tls_alloc_slow = false;
  }

 private:
  TimerSlot* s_;
  uint64_t t0_;
};

std::mutex& RegistryMutex() {
  static std::mutex mu;
  return mu;
}
std::set<DualEndVirtualMemoryAutoGrowthBestFitAllocator*>& Registry() {
  static std::set<DualEndVirtualMemoryAutoGrowthBestFitAllocator*> pools;
  return pools;
}
}  // namespace

std::map<std::string, double> DualEndStats(bool reset) {
  std::map<std::string, double> out;
  std::lock_guard<std::mutex> guard(RegistryMutex());
  for (auto* pool : Registry()) pool->CollectStats(&out, reset);
  out["pools"] = static_cast<double>(Registry().size());
  ReadTimer(&g_hook_gil, "hook_gil", reset, &out);
  ReadTimer(&g_hook_py, "hook_py", reset, &out);
  return out;
}

std::vector<bool> DualEndLive(const std::vector<uintptr_t>& ptrs) {
  std::vector<bool> out(ptrs.size(), false);
  std::lock_guard<std::mutex> guard(RegistryMutex());
  for (auto* pool : Registry()) pool->MarkLive(ptrs, &out);
  return out;
}

void DualEndRecordHookNs(uint64_t gil_ns, uint64_t call_ns) {
  AddTime(&g_hook_gil, gil_ns);
  AddTime(&g_hook_py, call_ns);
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
  ScopedNs timer(&alloc_ns_, &alloc_calls_);
  SlowAllocTimer slow_timer(&timers_[kTSlowAlloc]);
  size = AlignedSize(size, alignment_);
  // How the requests that reach this pool are sized. 360k allocations a step
  // at ~3 us each is the whole training walking the VMM path, and whether that
  // is a handful of large blocks or a flood of small ones decides what the
  // fix is (a sub-block layer, or this path). Atomics, not the counters_ map:
  // this is on every allocation and the map needs spinlock_.
  {
    const size_t mib = size >> 20;
    const int bucket = mib < 1     ? 0
                       : mib < 8   ? 1
                       : mib < 32  ? 2
                       : mib < 128 ? 3
                       : mib < 512 ? 4
                                   : 5;
    req_hist_[bucket].fetch_add(1, std::memory_order_relaxed);
    req_bytes_.fetch_add(size, std::memory_order_relaxed);
  }
  return AllocatePlaced(size);
}

phi::Allocation* DualEndVirtualMemoryAutoGrowthBestFitAllocator::AllocatePlaced(
    size_t size) {
  if (tls_prefer_evictable) {
    std::lock_guard<SpinLock> guard(spinlock_);
    phi::Allocation* a = AllocateEvictable(size);
    if (a != nullptr) return a;
    // The end is full: serve the request stable instead of evicting another
    // evictable block to make room, and record the fallback in DualEndStats so
    // the caller/planner can tighten its evictable budget.
    counters_["evictable_fail_count"] += 1;
    counters_["evictable_fail_bytes"] += static_cast<double>(size);
    counters_["evictable_fallback_count"] += 1;
    counters_["evictable_fallback_bytes"] += static_cast<double>(size);
  }

  // Stable: reuse a hole below s, else grow at s, evicting bottom-up.
  bool evicted_in_window = false;
  while (true) {
    void* victim = nullptr;
    uintptr_t borrow_from = 0;
    {
      std::lock_guard<SpinLock> guard(spinlock_);
      const uintptr_t s = StableEnd();
      auto it = FindFreeBlock(size, base_, s);
      if (it != all_blocks_.end()) {
        counters_["stable_hole"] += 1;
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
        // contig: the evicted blocks (if any) were all reused in place.
        counters_[evicted_in_window ? "stable_grow_contig"
                                    : "stable_grow_free"] += 1;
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
      evicted_in_window = true;
      continue;
    }
    // The bottom evictable block is in use: growing at s is impossible.
    uintptr_t pinned_end = reinterpret_cast<uintptr_t>(victim);
    {
      std::lock_guard<SpinLock> guard(spinlock_);
      auto i = live_evictable_.find(pinned_end);
      if (i == live_evictable_.end()) continue;  // freed meanwhile: retry
      pinned_end += i->second;
      counters_["borrow_pinned_count"] += 1;  // a block in use in the way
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
    counters_["evictable_hole_count"] += 1;
    auto addr = reinterpret_cast<uintptr_t>(it->ptr_) + it->size_ - size;
    return Carve(it, addr, size, Kind::kEvictable);
  }
  if (c < s || c - s < size) return nullptr;
  const uintptr_t lo = c - size;
  MapGaps(AlignDown(lo, granularity_), AlignUp(c, granularity_));
  counters_["evictable_grow_count"] += 1;
  return Carve(FreeBlockContaining(lo, c), lo, size, Kind::kEvictable);
}

bool DualEndVirtualMemoryAutoGrowthBestFitAllocator::Evict(void* victim) {
  const auto addr = reinterpret_cast<uintptr_t>(victim);
  size_t vsize = 0;
  {
    std::lock_guard<SpinLock> guard(spinlock_);
    auto i = live_evictable_.find(addr);
    if (i != live_evictable_.end()) vsize = i->second;
  }
  // Evict without holding spinlock_: the hook frees through the full
  // allocator chain and re-enters FreeImpl.
  DualEndEvictHook hook;
  {
    std::lock_guard<std::mutex> guard(EvictHookMutex());
    hook = EvictHook();
  }
  tls_alloc_slow = true;
  bool evicted = false;
  if (hook) {
    ScopedPhase t(&timers_[kTHook]);
    evicted = hook(victim);
  }
  std::lock_guard<SpinLock> guard(spinlock_);
  const bool gone = live_evictable_.count(addr) == 0;
  if (evicted && gone && vsize > 0) {
    counters_["evict_count"] += 1;
    counters_["evict_bytes"] += static_cast<double>(vsize);
  }
  if (!gone) {
    // In use (the hook declined it, or it is still referenced elsewhere).
    counters_["evict_declined_count"] += 1;
  }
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
        counters_["stable_borrowed"] += 1;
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
        counters_["stable_borrowed"] += 1;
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
      std::lock_guard<SpinLock> guard(spinlock_);
      counters_["borrow_slide_count"] += 1;
    }
  }
}

void DualEndVirtualMemoryAutoGrowthBestFitAllocator::FreeImpl(
    phi::Allocation* allocation) {
  ScopedNs timer(&free_ns_, &free_calls_);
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

void DualEndVirtualMemoryAutoGrowthBestFitAllocator::CollectStats(
    std::map<std::string, double>* out, bool reset) {
  std::lock_guard<SpinLock> guard(spinlock_);
  if (base_ == 0) return;  // not initialized yet
  auto& g = *out;
  g["budget_bytes"] += static_cast<double>(budget_);
  g["mapped_bytes"] += static_cast<double>(mapped_);
  g["mapped_peak_bytes"] += static_cast<double>(mapped_peak_);
  double stable = 0, evictable = 0, borrowed = 0;
  for (const auto& b : live_stable_) stable += static_cast<double>(b.second);
  for (const auto& b : live_evictable_) {
    evictable += static_cast<double>(b.second);
  }
  for (const auto& b : live_borrowed_) {
    borrowed += static_cast<double>(b.second);
  }
  g["stable_bytes"] += stable;
  g["evictable_bytes"] += evictable;
  g["evictable_blocks"] += static_cast<double>(live_evictable_.size());
  g["borrowed_bytes"] += borrowed;
  g["blocks"] += static_cast<double>(all_blocks_.size());
  g["free_blocks"] += static_cast<double>(free_blocks_.size());
  g["alloc_ms"] +=
      static_cast<double>(reset ? alloc_ns_.exchange(0) : alloc_ns_.load()) /
      1e6;
  g["free_ms"] +=
      static_cast<double>(reset ? free_ns_.exchange(0) : free_ns_.load()) / 1e6;
  {
    static const char* const kReqNames[6] = {"req_lt1mib",
                                             "req_1to8mib",
                                             "req_8to32mib",
                                             "req_32to128mib",
                                             "req_128to512mib",
                                             "req_gt512mib"};
    for (int i = 0; i < 6; ++i) {
      g[kReqNames[i]] += static_cast<double>(reset ? req_hist_[i].exchange(0)
                                                   : req_hist_[i].load());
    }
    g["req_bytes"] +=
        static_cast<double>(reset ? req_bytes_.exchange(0) : req_bytes_.load());
  }
  g["alloc_calls"] += static_cast<double>(reset ? alloc_calls_.exchange(0)
                                                : alloc_calls_.load());
  g["free_calls"] +=
      static_cast<double>(reset ? free_calls_.exchange(0) : free_calls_.load());
  for (int i = 0; i < kNumTimers; ++i) {
    ReadTimer(&timers_[i], kTimerNames[i], reset, &g);
  }
  // Sum across pools: every other field above is summed, and each pool has
  // its own base_, so a max here reports one pool's high-water mark as if it
  // were the whole process's -- measured 17-23 GiB low with 14 pools.
  g["stable_end_offset"] += static_cast<double>(StableEnd() - base_);
  g["stable_end_peak"] += static_cast<double>(stable_end_peak_);
  for (const auto& kv : counters_) g[kv.first] += kv.second;
  if (reset) {
    counters_.clear();
    mapped_peak_ = mapped_;
    stable_end_peak_ = StableEnd() - base_;
  }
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
    mapped_ += g1 - g0;
    mapped_peak_ = std::max(mapped_peak_, mapped_);
    counters_["map_new_count"] += 1;
    counters_["map_new_bytes"] += static_cast<double>(g1 - g0);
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
    // Highest end of a stable / borrowed block since the last stats reset.
    stable_end_peak_ = std::max(stable_end_peak_, addr + size - base_);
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
