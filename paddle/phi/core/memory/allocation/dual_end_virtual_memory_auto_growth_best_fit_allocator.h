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

#pragma once

#ifdef PADDLE_WITH_CUDA

#include <atomic>
#include <cstdint>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>  // NOLINT
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "paddle/common/macros.h"
#include "paddle/phi/common/place.h"
#include "paddle/phi/core/memory/allocation/allocator.h"
#include "paddle/phi/core/memory/allocation/cuda_virtual_mem_allocator.h"
#include "paddle/phi/core/memory/allocation/spin_lock.h"
#include "paddle/phi/core/memory/mem_utils.h"

namespace paddle {
namespace memory {
namespace allocation {

// Eviction hook used by the dual-end allocator. Called with the base address
// of a live evictable block; it should drop the tensor that owns that block
// (e.g. Tensor._clear_data()) and return true if it did. The allocator calls
// it without holding its own lock, so the resulting free may re-enter.
using DualEndEvictHook = std::function<bool(void*)>;
PADDLE_API void SetDualEndEvictHook(DualEndEvictHook hook);

// Counters and gauges of all dual-end pools, summed. `reset` zeroes the
// counters (not the gauges) after reading.
PADDLE_API std::map<std::string, double> DualEndStats(bool reset);
// Liveness of each address: true if it is the base address of a live block of
// any dual-end pool (stable, evictable or borrowed). Addresses that were never
// allocated, or whose block was freed, are false. Host-side lookup only.
//
// This answers "is there a live block at this address now", not "is the block
// that was allocated there still alive": Free returns a block to the free list
// and the next request may carve the same address again.
PADDLE_API std::vector<bool> DualEndLive(const std::vector<uintptr_t>& ptrs);
// Host time of one call of the Python evict hook, split into acquiring the
// GIL and running the callable (reported by DualEndStats as hook_gil_* /
// hook_py_*). Called by the pybind wrapper of the hook.
PADDLE_API void DualEndRecordHookNs(uint64_t gil_ns, uint64_t call_ns);

// Dual-end best-fit allocator for the VMM (V1 / V2) large pool.
//
// One VA reservation of exactly the physical budget B, laid out as
//
//   [base, s)        stable blocks     (s = end of the highest live stable)
//   [s, c)           free / unmapped   (shared by both ends)
//   [c, base + B)    evictable blocks  (c = start of the lowest live evictable
//                    or borrowed block)
//
// Both ends grow and shrink with their live blocks: freeing the top stable
// block lowers s, freeing the bottom evictable block raises c. Because the
// reservation equals the budget, the unmapped part of [s, c) is exactly the
// physical memory still available to the pool.
//
// * stable request X: best fit among free blocks below s; otherwise take
//   [s, s + X), mapping its unmapped parts and evicting (via the hook, bottom
//   evictable first) any evictable block inside it. The new block therefore
//   always starts at s, contiguous with the stable end. Eviction is in place:
//   the physical pages of the evicted blocks already sit at the addresses the
//   request needs, so nothing is copied, unmapped or remapped.
//   If the evictable block at c is in use (the hook declines it), growing at s
//   is impossible; the request is then served as a *borrowed* block above it:
//   the lowest window above the pinned block whose evictable blocks can all be
//   evicted. A borrowed block has stable lifetime semantics (never evicted) but
//   lives on the evictable side, so it bounds c instead of s.
// * evictable request Y: best fit among free blocks above c; otherwise take
//   [c - Y, c). It never evicts anything; if that would cross s it falls back
//   to serving the request from the stable end (and records the fallback in
//   DualEndStats so the caller/planner can tighten its evictable budget).
//
// Evictable blocks are therefore laid out in allocation order from the top of
// the pool down (the oldest highest, the newest next to the stable end), so a
// stable request growing at s evicts the newest first.
//
// Free never unmaps on the normal path; mapped backings are released explicitly
// via UnmapAt() when the pool is torn down. Cross-stream safety is handled by
// StreamSafeCUDAAllocator above; if an evicted block's free is deferred there,
// Allocate throws BadAlloc and StreamSafeCUDAAllocator's release-and-retry path
// finishes it.
class DualEndVirtualMemoryAutoGrowthBestFitAllocator : public Allocator {
 public:
  DualEndVirtualMemoryAutoGrowthBestFitAllocator(
      const std::shared_ptr<CUDAVirtualMemAllocator>& cuda_vmm,
      size_t alignment,
      const GPUPlace& place);

  ~DualEndVirtualMemoryAutoGrowthBestFitAllocator();

  bool IsAllocThreadSafe() const override { return true; }

  void Accept(AllocatorVisitor* visitor) override;

  // Thread-safe snapshot of the mapped blocks, ordered by ascending VA. Each
  // tuple is (size, address, is_free). Gaps are unmapped VA.
  std::vector<std::tuple<size_t, uintptr_t, bool>> SnapshotBlockInfo() const;

  // Query aggregate free-block stats across the shared free list.
  void GetFreeBlockStats(size_t* total_free, size_t* max_free) const;

  // Add this pool's counters and gauges to `out`.
  void CollectStats(std::map<std::string, double>* out, bool reset);
  // Set out[i] for every ptrs[i] that is the base address of a live block of
  // this pool, leaving the others alone (so callers can fold several pools
  // into one result). Takes spinlock_ once for the whole batch.
  void MarkLive(const std::vector<uintptr_t>& ptrs,
                std::vector<bool>* out) const;

 protected:
  phi::Allocation* AllocateImpl(size_t size) override;
  void FreeImpl(phi::Allocation* allocation) override;

 private:
  // AllocateImpl body (size already aligned): reads the thread-local
  // placement hint and serves the request from the stable, evictable or
  // borrowed end.
  phi::Allocation* AllocatePlaced(size_t size);
  // Reserve VA on first use: the budget B (FLAGS_vmm_dual_end_budget_in_mb,
  // or free memory minus FLAGS_vmm_dual_end_reserve_in_mb when 0).
  void InitOnce();
  uintptr_t StableEnd() const;       // s, caller holds spinlock_
  uintptr_t EvictableStart() const;  // c, caller holds spinlock_
  // Best fit among free blocks fully inside [lo, hi). Returns end() if none.
  std::list<Block>::iterator FindFreeBlock(size_t size,
                                           uintptr_t lo,
                                           uintptr_t hi);
  // The single free block covering [lo, hi); enforces that one exists.
  std::list<Block>::iterator FreeBlockContaining(uintptr_t lo, uintptr_t hi);
  // Map every unmapped gap intersecting [lo, hi) (lo/hi granularity-aligned)
  // and fold the new mappings into the free list.
  void MapGaps(uintptr_t lo, uintptr_t hi);
  // Free-list maintenance: remove / add one entry, keeping the (size, ptr)
  // order. Both are O(n) memmove over a few dozen entries; see free_blocks_.
  void FreeListErase(size_t size, void* ptr);
  void FreeListInsert(size_t size, void* ptr, std::list<Block>::iterator it);
  // Serve an evictable request: a free hole above c (its top), else
  // [c - size, c) if it stays above s; nullptr otherwise (never evicts).
  // Caller holds spinlock_.
  phi::Allocation* AllocateEvictable(size_t size);
  // Carve the used block [addr, addr + size) out of the free block `it`,
  // which must contain it, and record it as stable, evictable or borrowed.
  enum class Kind { kStable, kEvictable, kBorrowed };
  phi::Allocation* Carve(std::list<Block>::iterator it,
                         uintptr_t addr,
                         size_t size,
                         Kind kind);
  // Serve a stable request above `from` (the end of a pinned evictable block)
  // as a borrowed block, evicting evictable blocks inside the chosen window.
  phi::Allocation* AllocateBorrowed(size_t size, uintptr_t from);
  // Run the eviction hook on `victim` without holding spinlock_. Returns true
  // if the block is no longer live afterwards.
  bool Evict(void* victim);
  void InsertMappingSorted(void* ptr, size_t size);
  void TryMergeNeighbors(std::list<Block>::iterator block);

  std::shared_ptr<CUDAVirtualMemAllocator> cuda_vmm_;
  size_t alignment_;
  GPUPlace place_;
  std::once_flag init_flag_;
  uintptr_t base_{0};
  uintptr_t limit_{0};  // end of the reservation, base_ + budget_
  size_t budget_{0};    // physical budget B (bytes, granularity-aligned)
  size_t granularity_{0};

  // Free blocks ordered by (size, address), as a flat array rather than a
  // map. The list holds tens of entries under load, and every allocation
  // erases one and inserts up to two, so a flat vector avoids tree node
  // allocation overhead.
  struct FreeEntry {
    size_t size;
    void* ptr;
    std::list<Block>::iterator it;
  };
  struct FreeLess {
    bool operator()(const FreeEntry& a, const FreeEntry& b) const {
      return a.size != b.size ? a.size < b.size : a.ptr < b.ptr;
    }
  };
  std::vector<FreeEntry> free_blocks_;
  std::list<Block> all_blocks_;
  // Live blocks by start address -> size.
  std::map<uintptr_t, size_t> live_stable_;
  std::map<uintptr_t, size_t> live_evictable_;
  std::map<uintptr_t, size_t> live_borrowed_;
  // Raw backings returned by MapAt(), by start address. Released via UnmapAt()
  // on pool teardown.
  std::map<uintptr_t, phi::Allocation*> backings_;
  size_t mapped_{0};  // physical bytes held by backings_
  size_t mapped_peak_{0};
  size_t stable_end_peak_{0};  // offset; see Carve()
  // Counters (guarded by spinlock_).
  std::map<std::string, double> counters_;
  mutable SpinLock spinlock_;
  // Host time spent in AllocateImpl / FreeImpl (ns) and call counts.
  std::atomic<uint64_t> alloc_ns_{0}, free_ns_{0}, alloc_calls_{0},
      free_calls_{0};
  // Request size histogram, by size class in MiB: <1, 1-8, 8-32, 32-128,
  // 128-512, >512. See AllocateImpl.
  std::atomic<uint64_t> req_hist_[6] = {};
  std::atomic<uint64_t> req_bytes_{0};

 public:
  // Per-phase host timers (reported by CollectStats as t_<name>_ms /
  // t_<name>_calls / t_<name>_max_ms). See kTimerNames in the .cc file.
  enum TimerId : int {
    kTHook = 0,   // evict hook call (GIL + Python + re-entrant frees)
    kTSlowAlloc,  // whole AllocateImpl of requests that had to evict
    kNumTimers
  };
  struct TimerSlot {
    std::atomic<uint64_t> ns{0}, calls{0}, max_ns{0};
  };

 private:
  mutable TimerSlot timers_[kNumTimers];
};

}  // namespace allocation
}  // namespace memory
}  // namespace paddle

#endif
