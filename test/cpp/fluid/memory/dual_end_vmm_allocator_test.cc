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
#include <cuda.h>
#include <cuda_runtime.h>
#endif

#include <map>
#include <memory>
#include <set>
#include <utility>
#include <vector>

#include "glog/logging.h"
#include "gtest/gtest.h"
#include "paddle/common/flags.h"
#include "paddle/phi/core/memory/allocation/allocator.h"
#include "paddle/phi/core/memory/allocation/cuda_virtual_mem_allocator.h"
#include "paddle/phi/core/memory/allocation/cuda_virtual_mem_allocator_v2.h"
#include "paddle/phi/core/memory/allocation/dual_end_virtual_memory_auto_growth_best_fit_allocator.h"
#include "paddle/phi/core/memory/allocation/virtual_memory_auto_growth_best_fit_allocator.h"
#include "paddle/phi/core/memory/allocation/vmm_auto_growth_best_fit_allocator_v2.h"
#include "paddle/phi/core/memory/allocation/vmm_auto_growth_best_fit_multi_pool_allocator_v2.h"
#include "paddle/phi/core/memory/allocation/vmm_placement_tag.h"
#include "paddle/phi/core/memory/mem_visitor.h"
#include "paddle/phi/core/memory/memory.h"
#include "paddle/phi/core/platform/device/gpu/gpu_info.h"

COMMON_DECLARE_uint64(vmm_dual_end_budget_in_mb);

namespace paddle {
namespace memory {
namespace allocation {

namespace {
constexpr size_t kMB = 1UL << 20;

std::shared_ptr<DualEndVirtualMemoryAutoGrowthBestFitAllocator> MakeDualEnd(
    const phi::GPUPlace& place) {
  return std::make_shared<DualEndVirtualMemoryAutoGrowthBestFitAllocator>(
      std::make_shared<CUDAVirtualMemAllocator>(place),
      platform::GpuMinChunkSize(),
      place);
}
uintptr_t Ptr(const AllocationPtr& a) {
  return reinterpret_cast<uintptr_t>(a->ptr());
}

// Holds evictable blocks so the eviction hook can drop them, and records the
// order in which they were evicted. Blocks in `pinned` are declined (in use).
struct EvictRegistry {
  std::map<uintptr_t, AllocationPtr> live;
  std::set<uintptr_t> pinned;
  std::vector<uintptr_t> evicted;
  void Install() {
    SetDualEndEvictHook([this](void* p) {
      auto addr = reinterpret_cast<uintptr_t>(p);
      if (pinned.count(addr)) return false;
      auto it = live.find(addr);
      if (it == live.end()) return false;
      evicted.push_back(addr);
      live.erase(it);  // frees the block, re-entering the allocator
      return true;
    });
  }
  ~EvictRegistry() { SetDualEndEvictHook(nullptr); }
};

// Sets FLAGS_vmm_dual_end_budget_in_mb for one scope.
struct BudgetFlag {
  explicit BudgetFlag(uint64_t budget_mb) {
    FLAGS_vmm_dual_end_budget_in_mb = budget_mb;
  }
  ~BudgetFlag() { FLAGS_vmm_dual_end_budget_in_mb = 0; }
};
}  // namespace

// Stable blocks grow up from the low end, evictable blocks grow down from the
// high end.
TEST(DualEndVMMAllocator, DualEndPlacement) {
  auto place = phi::GPUPlace();
  auto dual = MakeDualEnd(place);
  auto s1 = dual->Allocate(4 * kMB);
  auto s2 = dual->Allocate(4 * kMB);
  EXPECT_EQ(Ptr(s2), Ptr(s1) + 4 * kMB);
  EvictableScopeGuard g;
  auto e1 = dual->Allocate(4 * kMB);
  auto e2 = dual->Allocate(8 * kMB);
  EXPECT_GT(Ptr(e1), Ptr(s2));
  EXPECT_EQ(Ptr(e2) + 8 * kMB, Ptr(e1));
}

// Freeing never unmaps: reserved bytes stay flat.
TEST(DualEndVMMAllocator, FreeDoesNotUnmap) {
  auto place = phi::GPUPlace();
  auto dual = MakeDualEnd(place);
  EvictableScopeGuard g;
  auto e = dual->Allocate(8 * kMB);
  const int64_t reserved = DeviceMemoryStatCurrentValue("Reserved", 0);
  e.reset();
  EXPECT_EQ(DeviceMemoryStatCurrentValue("Reserved", 0), reserved);
}

// Freeing the top stable block shrinks the stable end: the next stable
// request lands at the same address and reuses the mapping.
TEST(DualEndVMMAllocator, StableEndShrinksOnFree) {
  auto place = phi::GPUPlace();
  auto dual = MakeDualEnd(place);
  auto s1 = dual->Allocate(4 * kMB);
  auto s2 = dual->Allocate(8 * kMB);
  const uintptr_t p2 = Ptr(s2);
  s2.reset();
  const int64_t reserved = DeviceMemoryStatCurrentValue("Reserved", 0);
  auto s3 = dual->Allocate(8 * kMB);
  EXPECT_EQ(Ptr(s3), p2);
  EXPECT_EQ(DeviceMemoryStatCurrentValue("Reserved", 0), reserved);
}

// An evictable request never lands in a hole below the stable end.
TEST(DualEndVMMAllocator, EvictableSkipsStableHoles) {
  auto place = phi::GPUPlace();
  auto dual = MakeDualEnd(place);
  auto hole = dual->Allocate(8 * kMB);
  const uintptr_t hole_ptr = Ptr(hole);
  auto keep = dual->Allocate(4 * kMB);
  hole.reset();
  EvictableScopeGuard g;
  auto e = dual->Allocate(8 * kMB);
  EXPECT_GT(Ptr(e), Ptr(keep));
  EXPECT_NE(Ptr(e), hole_ptr);
}

// Without an eviction hook, a stable request that reaches a live evictable
// block fails instead of overlapping it.
TEST(DualEndVMMAllocator, StableDoesNotOverlapEvictable) {
  BudgetFlag budget(64);
  auto place = phi::GPUPlace();
  auto dual = MakeDualEnd(place);
  AllocationPtr e;
  {
    EvictableScopeGuard g;
    e = dual->Allocate(32 * kMB);
  }
  EXPECT_THROW(dual->Allocate(48 * kMB), BadAlloc);
}

// A stable request that reaches the evictable end evicts its blocks in place,
// bottom-up (the newest first), and lands contiguous with the stable end.
TEST(DualEndVMMAllocator, StableEvictsBottomUpInPlace) {
  BudgetFlag budget(64);
  auto place = phi::GPUPlace();
  auto dual = MakeDualEnd(place);
  EvictRegistry reg;
  reg.Install();
  auto s = dual->Allocate(8 * kMB);
  std::vector<uintptr_t> order;  // allocation order: highest address first
  for (int i = 0; i < 3; ++i) {
    EvictableScopeGuard g;
    auto a = dual->Allocate(16 * kMB);
    order.push_back(Ptr(a));
    reg.live.emplace(Ptr(a), std::move(a));
  }
  // [s, s + 48 MiB) covers all three: they are evicted from the bottom of the
  // evictable end, i.e. in reverse allocation order, and their pages are
  // reused where they are.
  auto big = dual->Allocate(48 * kMB);
  EXPECT_EQ(Ptr(big), Ptr(s) + 8 * kMB);
  std::vector<uintptr_t> expect(order.rbegin(), order.rend());
  EXPECT_EQ(reg.evicted, expect);
  EXPECT_TRUE(reg.live.empty());
}

// An evictable block the hook declines (in use) is not evicted: the stable
// request is served as a borrowed block in the window above it, and the
// evictable end (c) still starts at that pinned block afterwards.
TEST(DualEndVMMAllocator, StableBorrowsAbovePinnedEvictable) {
  BudgetFlag budget(64);
  auto place = phi::GPUPlace();
  auto dual = MakeDualEnd(place);
  EvictRegistry reg;
  reg.Install();
  auto s = dual->Allocate(8 * kMB);
  std::vector<uintptr_t> order;
  for (int i = 0; i < 3; ++i) {
    EvictableScopeGuard g;
    auto a = dual->Allocate(16 * kMB);
    order.push_back(Ptr(a));
    reg.live.emplace(Ptr(a), std::move(a));
  }
  // The block allocated last sits lowest, right above the stable end: it is
  // the one a growing stable request would evict first. Declare it in use.
  const uintptr_t pinned = order.back();
  ASSERT_LT(pinned, order.front());
  reg.pinned.insert(pinned);

  auto borrowed = dual->Allocate(16 * kMB);
  // Served above the pinned block, not at the stable end.
  EXPECT_EQ(Ptr(borrowed), pinned + 16 * kMB);
  EXPECT_GT(Ptr(borrowed), Ptr(s) + 8 * kMB);
  // Only the block the borrowed window covers was evicted; the pinned one
  // survived and nothing below it was dropped.
  EXPECT_EQ(reg.live.count(pinned), 1UL);
  ASSERT_EQ(reg.evicted.size(), 1UL);
  EXPECT_EQ(reg.evicted[0], pinned + 16 * kMB);
  // c is still the pinned block (the borrowed block is above it), so the next
  // evictable request lands just below it.
  {
    EvictableScopeGuard g;
    auto e = dual->Allocate(4 * kMB);
    EXPECT_EQ(Ptr(e) + 4 * kMB, pinned);
  }
}

// DualEndLive reports the base address of every live block, of either end, and
// nothing else: a freed block and an address that was never allocated are both
// false.
TEST(DualEndVMMAllocator, LiveReportsLiveBlocksOnly) {
  auto place = phi::GPUPlace();
  auto dual = MakeDualEnd(place);
  auto tmp = dual->Allocate(4 * kMB);
  const uintptr_t never = Ptr(tmp);  // freed below, never reallocated
  auto s = dual->Allocate(8 * kMB);
  AllocationPtr e;
  {
    EvictableScopeGuard g;
    e = dual->Allocate(16 * kMB);
  }
  const uintptr_t ps = Ptr(s);
  const uintptr_t pe = Ptr(e);
  tmp.reset();
  std::vector<bool> live = DualEndLive({never, ps, pe, 0});
  ASSERT_EQ(live.size(), 4UL);
  EXPECT_FALSE(live[0]);  // freed
  EXPECT_TRUE(live[1]);   // live stable
  EXPECT_TRUE(live[2]);   // live evictable
  EXPECT_FALSE(live[3]);  // never allocated
  // Freeing the stable block makes its address non-live; the evictable one
  // stays live.
  s.reset();
  live = DualEndLive({ps, pe});
  EXPECT_FALSE(live[0]);
  EXPECT_TRUE(live[1]);
}

// Flag-off regression: the plain VMM V1 best-fit allocator is unaffected and
// keeps serving allocations from its own low-end reservation.
TEST(DualEndVMMAllocator, PlainBestFitStillWorks) {
  auto place = phi::GPUPlace();
  auto cuda = std::make_shared<CUDAVirtualMemAllocator>(place);
  auto plain = std::make_shared<VirtualMemoryAutoGrowthBestFitAllocator>(
      cuda, platform::GpuMinChunkSize(), place);
  auto a = plain->Allocate(4 * kMB);
  const auto pa = reinterpret_cast<uintptr_t>(a->ptr());
  a.reset();
  auto b = plain->Allocate(4 * kMB);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(b->ptr()), pa);  // reused same VA.
}

// When the evictable end has no room left above the stable end, an evictable
// request falls back to the stable end instead of evicting other blocks or
// aborting. Also verifies visitor and free-block stats queries.
TEST(DualEndVMMAllocator, EvictableFullFallsBackToStableAndVisitor) {
  BudgetFlag budget(64);
  auto place = phi::GPUPlace();
  auto dual = MakeDualEnd(place);

  auto s_hole = dual->Allocate(16 * kMB);
  auto s_top = dual->Allocate(16 * kMB);
  AllocationPtr e1;
  {
    EvictableScopeGuard g;
    e1 = dual->Allocate(24 * kMB);
  }
  // Free the lower stable block so there is a 16 MiB stable hole, while the
  // gap between s and c is only 8 MiB (< 16 MiB).
  const uintptr_t hole_ptr = Ptr(s_hole);
  s_hole.reset();

  AllocationPtr fallback;
  {
    EvictableScopeGuard g;
    fallback = dual->Allocate(16 * kMB);
  }
  ASSERT_NE(fallback, nullptr);
  EXPECT_EQ(Ptr(fallback), hole_ptr);

  // Verify visitor and free-block stats.
  s_top.reset();
  size_t total_free = 0;
  size_t max_free = 0;
  dual->GetFreeBlockStats(&total_free, &max_free);
  EXPECT_GE(total_free, 16 * kMB);
  EXPECT_GE(max_free, 16 * kMB);

  AllBlocksInfoVisitor visitor;
  dual->Accept(&visitor);
  ASSERT_FALSE(visitor.GetAllBlocksInfo().empty());

  // Verify DualEndStats fallback counters and DualEndRecordHookNs reporting.
  DualEndRecordHookNs(1000, 2000);
  auto stats = DualEndStats(/*reset=*/true);
  EXPECT_GE(stats["evictable_fallback_count"], 1.0);
  EXPECT_GE(stats["evictable_fallback_bytes"], static_cast<double>(16 * kMB));
  EXPECT_GE(stats["t_hook_gil_calls"], 1.0);
  EXPECT_GE(stats["t_hook_py_calls"], 1.0);
  auto stats_after_reset = DualEndStats(/*reset=*/false);
  EXPECT_EQ(stats_after_reset["evictable_fallback_count"], 0.0);
}

// Reusing a freed hole above c packs new evictable blocks against the top of
// the hole; a borrowed block that becomes c is never evicted by subsequent
// stable growth and forces the next stable request to borrow above it (or fail
// with BadAlloc when no window remains).
TEST(DualEndVMMAllocator, EvictableHoleReuseAndBorrowedBoundary) {
  BudgetFlag budget(64);
  auto place = phi::GPUPlace();
  auto dual = MakeDualEnd(place);
  EvictRegistry reg;
  reg.Install();

  // Create two evictable blocks: e1 sits at top [48, 64), e2 below [32, 48).
  AllocationPtr e1, e2;
  {
    EvictableScopeGuard g;
    e1 = dual->Allocate(16 * kMB);
    e2 = dual->Allocate(16 * kMB);
  }
  const uintptr_t e1_end = Ptr(e1) + 16 * kMB;
  // Free e1, leaving a 16 MiB hole above c = Ptr(e2).
  e1.reset();
  // A 4 MiB evictable request takes the top of that hole.
  AllocationPtr e3;
  {
    EvictableScopeGuard g;
    e3 = dual->Allocate(4 * kMB);
  }
  EXPECT_EQ(Ptr(e3) + 4 * kMB, e1_end);
  e2.reset();
  e3.reset();

  // Pin the bottom evictable block so a stable request borrows above it, then
  // free the pinned block so the borrowed block itself becomes c.
  auto s = dual->Allocate(16 * kMB);
  std::vector<uintptr_t> ev;
  for (int i = 0; i < 3; ++i) {
    EvictableScopeGuard g;
    auto a = dual->Allocate(16 * kMB);
    ev.push_back(Ptr(a));
    reg.live.emplace(Ptr(a), std::move(a));
  }
  const uintptr_t pinned = ev.back();
  reg.pinned.insert(pinned);

  auto b1 =
      dual->Allocate(16 * kMB);  // borrowed at [pinned + 16M, pinned + 32M)
  EXPECT_EQ(Ptr(b1), pinned + 16 * kMB);
  // Release the pinned evictable block so b1 is now the lowest block at c.
  reg.live.erase(pinned);
  // A 32 MiB stable request crosses b1 (c), must slide past b1 into the top
  // 16 MiB, where only 16 MiB remains -> BadAlloc.
  EXPECT_THROW(dual->Allocate(32 * kMB), BadAlloc);
  // A 16 MiB stable request fits below b1 (reusing the freed pinned space).
  auto s2 = dual->Allocate(16 * kMB);
  EXPECT_EQ(Ptr(s2), Ptr(s) + 16 * kMB);
  // Another 16 MiB stable request crosses b1 and borrows the top 16 MiB.
  auto b2 = dual->Allocate(16 * kMB);
  EXPECT_EQ(Ptr(b2), Ptr(b1) + 16 * kMB);
}

// VMM V2 multi-pool integration: keep the V2 2 MiB small pool while plugging
// the dual-end allocator into the large pool slot.
TEST(DualEndVMMAllocator, VMMV2MultiPoolWithDualEndLargePool) {
  BudgetFlag budget(64);
  auto place = phi::GPUPlace();
  const size_t small_threshold = 2 * kMB;
  auto cuda_small = std::make_shared<CUDAVirtualMemAllocatorV2>(
      place, small_threshold, PoolType::kSmall);
  auto small_pool = std::make_shared<VMMAutoGrowthBestFitAllocatorV2>(
      cuda_small, platform::GpuMinChunkSize(), place, PoolType::kSmall);
  std::shared_ptr<Allocator> dual_large = MakeDualEnd(place);

  auto multi = std::make_shared<VMMAutoGrowthBestFitMultiPoolAllocatorV2>(
      small_pool, dual_large, small_threshold, place);
  EXPECT_EQ(multi->large_allocator(), nullptr);
  EXPECT_EQ(multi->large_pool_allocator(), dual_large);

  // Small allocations route to the V2 small pool.
  auto small_alloc = multi->Allocate(4096);
  ASSERT_NE(small_alloc, nullptr);
  EXPECT_FALSE(DualEndLive({Ptr(small_alloc)})[0]);

  // Large allocations route to the dual-end large pool with eviction support.
  EvictRegistry reg;
  reg.Install();
  auto s = multi->Allocate(8 * kMB);
  EXPECT_TRUE(DualEndLive({Ptr(s)})[0]);

  std::vector<uintptr_t> ev_order;
  for (int i = 0; i < 3; ++i) {
    EvictableScopeGuard g;
    auto e = multi->Allocate(16 * kMB);
    EXPECT_TRUE(DualEndLive({Ptr(e)})[0]);
    ev_order.push_back(Ptr(e));
    reg.live.emplace(Ptr(e), std::move(e));
  }
  // Growing stable across evictable blocks evicts bottom-up in place.
  auto big = multi->Allocate(48 * kMB);
  EXPECT_EQ(Ptr(big), Ptr(s) + 8 * kMB);
  std::vector<uintptr_t> expect_evicted(ev_order.rbegin(), ev_order.rend());
  EXPECT_EQ(reg.evicted, expect_evicted);

  // V2-specific remap/release/event/stats methods safely skip the dual-end
  // large pool without crashing.
  VMMRemapAttemptResult attempt_res;
  EXPECT_EQ(multi->RemapForAllocation(place, 8 * kMB, nullptr, &attempt_res),
            0u);
  EXPECT_EQ(multi->RemapForAllocation(place, 0, nullptr, &attempt_res), 0u);
  EXPECT_FALSE(multi->SetBlockRemapEvent(big->ptr(), nullptr, nullptr));

  big.reset();
  size_t total_free = 0;
  size_t max_free = 0;
  multi->GetFreeBlockStats(&total_free, &max_free, 8 * kMB);
  EXPECT_GE(total_free, 48 * kMB);
  EXPECT_GE(max_free, 48 * kMB);

  size_t agg_total = 0;
  size_t agg_max = 0;
  multi->GetFreeBlockStats(&agg_total, &agg_max, 0);
  EXPECT_GE(agg_total, total_free);

  AllBlocksInfoVisitor visitor;
  multi->Accept(&visitor);
  EXPECT_GE(visitor.GetAllBlocksInfo().size(), 2u);

  small_alloc.reset();
  (void)multi->PrepareBackingRelease();
  (void)multi->ReleaseAfterDeviceSynchronize(place);
}

}  // namespace allocation
}  // namespace memory
}  // namespace paddle
