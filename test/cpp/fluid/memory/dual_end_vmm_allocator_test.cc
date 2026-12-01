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

#include <algorithm>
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
#include "paddle/phi/core/memory/allocation/dual_end_virtual_memory_auto_growth_best_fit_allocator.h"
#include "paddle/phi/core/memory/allocation/virtual_memory_auto_growth_best_fit_allocator.h"
#include "paddle/phi/core/memory/allocation/vmm_routing_allocator.h"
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
  EXPECT_EQ(DualEndStats(false)["borrow_pinned_count"], 1.0);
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

}  // namespace allocation
}  // namespace memory
}  // namespace paddle
