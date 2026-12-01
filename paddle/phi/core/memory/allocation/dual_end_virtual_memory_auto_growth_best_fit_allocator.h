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
// and the next request may carve the same address again. A caller pairing this
// with a routing window (DualEndRouteBegin) therefore has to keep only the last
// entry of each repeated address in the window's log -- the earlier ones are
// provably freed, or the address could not have been handed out again.
PADDLE_API std::vector<bool> DualEndLive(const std::vector<uintptr_t>& ptrs);
// Host time of one call of the Python evict hook, split into acquiring the
// GIL and running the callable (reported by DualEndStats as hook_gil_* /
// hook_py_*). Called by the pybind wrapper of the hook.
PADDLE_API void DualEndRecordHookNs(uint64_t gil_ns, uint64_t call_ns);
// Allocation routing on the calling thread: between DualEndRouteBegin and
// DualEndRouteEnd every request that reaches a dual-end pool without the
// evictable tag gets an ordinal 0, 1, 2, ... in request order; those whose
// ordinal is in `ordinals` are served as evictable requests, the rest as
// stable requests. Lets the caller place exactly the buffers a code region
// will retain in the evictable end without copying them, from the ordinals it
// saw the last time it ran the same code.
// DualEndRouteEnd returns every request of the window as (ordinal, address,
// size, placed): placed is 1 for a block in the evictable end, 2 for a routed
// request that did not fit there and fell back to the stable end, 0 otherwise.
// `size_occ`: also route the k-th request of each listed size (sizes after
// alignment, as logged), robust to requests of other sizes being added or
// dropped between runs.
PADDLE_API void DualEndRouteBegin(
    const std::vector<int64_t>& ordinals,
    const std::vector<std::pair<uint64_t, int64_t>>& size_occ = {});
PADDLE_API std::vector<std::tuple<int64_t, uint64_t, uint64_t, int>>
DualEndRouteEnd();

// Dual-end best-fit allocator for the VMM V1 large pool.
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
//   [c - Y, c). It never evicts anything; if that would cross s it throws
//   BadAlloc and the caller must fall back (e.g. recompute).
//
// Evictable blocks are therefore laid out in allocation order from the top of
// the pool down (the oldest highest, the newest next to the stable end), so a
// stable request growing at s evicts the newest first.
//
// Free never unmaps. Cross-stream safety is handled by StreamSafeCUDAAllocator
// above; if an evicted block's free is deferred there, Allocate throws
// BadAlloc and StreamSafeCUDAAllocator's release-and-retry path finishes it.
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
  // AllocateImpl without routing (size already aligned).
  phi::Allocation* AllocateUnrouted(size_t size);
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

  std::map<std::pair<size_t, void*>, std::list<Block>::iterator> free_blocks_;
  std::list<Block> all_blocks_;
  // Live blocks by start address -> size.
  std::map<uintptr_t, size_t> live_stable_;
  std::map<uintptr_t, size_t> live_evictable_;
  std::map<uintptr_t, size_t> live_borrowed_;
  // Raw backings returned by MapAt(), by start address. Never unmapped; the
  // host objects are deleted on teardown.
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
