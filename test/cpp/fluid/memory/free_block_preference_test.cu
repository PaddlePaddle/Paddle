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

#include "paddle/phi/core/memory/allocation/free_block_preference.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <map>
#include <memory>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "paddle/phi/common/place.h"
#include "paddle/phi/core/memory/allocation/auto_growth_best_fit_allocator.h"
#include "paddle/phi/core/memory/allocation/cuda_allocator.h"
#include "paddle/phi/core/memory/allocation/cuda_virtual_mem_allocator.h"
#include "paddle/phi/core/memory/allocation/cuda_virtual_mem_allocator_v2.h"
#include "paddle/phi/core/memory/allocation/virtual_memory_auto_growth_best_fit_allocator.h"
#include "paddle/phi/core/memory/allocation/vmm_auto_growth_best_fit_allocator_v2.h"
#include "paddle/phi/core/memory/allocation/vmm_auto_growth_best_fit_multi_pool_allocator_v2.h"

namespace paddle {
namespace memory {
namespace allocation {
namespace {

struct RangeBlockCtx {
  uintptr_t busy_start{0};
  uintptr_t busy_end{0};
  bool contend{false};
  int calls{0};
};

std::size_t MockCleanOffset(void* ctx_ptr,
                            void* ptr,
                            std::size_t block_size,
                            std::size_t alloc_size,
                            std::size_t alignment) {
  auto* ctx = static_cast<RangeBlockCtx*>(ctx_ptr);
  ++ctx->calls;
  if (ctx->contend) {
    return kFreeBlockOffsetUnavailable;
  }
  const uintptr_t base = reinterpret_cast<uintptr_t>(ptr);
  const uintptr_t limit = base + block_size;
  if (ctx->busy_end <= base || ctx->busy_start >= limit) {
    return 0;
  }
  if (ctx->busy_start >= base && ctx->busy_start - base >= alloc_size) {
    return 0;
  }
  uintptr_t cand = ctx->busy_end;
  if (alignment > 1 && (cand % alignment) != 0) {
    cand += alignment - (cand % alignment);
  }
  if (cand > limit || limit - cand < alloc_size) {
    return kFreeBlockNoCleanOffset;
  }
  return static_cast<std::size_t>(cand - base);
}

std::shared_ptr<Allocator> MakePool(int kind, const phi::GPUPlace& place) {
  if (kind == 0) {
    auto raw = std::make_shared<CUDAVirtualMemAllocator>(place);
    return std::make_shared<VirtualMemoryAutoGrowthBestFitAllocator>(
        raw, 256, place);
  }
  if (kind == 1) {
    const size_t small_h = 2ULL << 20;
    const size_t large_h = 64ULL << 20;
    auto sr = std::make_shared<CUDAVirtualMemAllocatorV2>(
        place, small_h, PoolType::kSmall);
    auto lr = std::make_shared<CUDAVirtualMemAllocatorV2>(
        place, large_h, PoolType::kLarge);
    auto sp = std::make_shared<VMMAutoGrowthBestFitAllocatorV2>(
        sr, 256, place, PoolType::kSmall);
    auto lp = std::make_shared<VMMAutoGrowthBestFitAllocatorV2>(
        lr, 256, place, PoolType::kLarge);
    return std::make_shared<VMMAutoGrowthBestFitMultiPoolAllocatorV2>(
        sp, lp, small_h, place);
  }
  auto raw = std::make_shared<CUDAAllocator>(place);
  return std::make_shared<AutoGrowthBestFitAllocator>(
      raw, 256, 64ULL << 20, /*allow_free_idle_chunk=*/true);
}

TEST(FreeBlockPreferenceTest, SelectFreeBlockUnitSemantics) {
  struct FakeBlock {
    uintptr_t ptr;
    size_t size;
    bool eligible;
  };
  std::map<std::pair<size_t, void*>, FakeBlock> fb;
  for (size_t i = 0; i < 6; ++i) {
    uintptr_t p = 0x100000 + i * 0x10000;
    size_t sz = (i + 1) * 4096;
    fb.emplace(std::make_pair(sz, reinterpret_cast<void*>(p)),
               FakeBlock{p, sz, i != 1 && i != 4});
  }

  auto is_elig = [](const auto& it) { return it->second.eligible; };
  auto can_sp = [](const auto& it) { return it->second.size > 4096; };
  auto get_p = [](const auto& it) {
    return reinterpret_cast<void*>(it->second.ptr);
  };
  auto get_s = [](const auto& it) { return it->second.size; };

  // Empty / no-fit returns found=false.
  FreeBlockPreference pref;
  auto miss = SelectFreeBlock(
      &fb, fb.end(), 4096, 256, pref, is_elig, can_sp, get_p, get_s);
  EXPECT_FALSE(miss.found);

  // Default (no callback) returns first_fit at offset 0.
  auto first = fb.lower_bound({4096, nullptr});
  auto def_c = SelectFreeBlock(
      &fb, first, 4096, 256, pref, is_elig, can_sp, get_p, get_s);
  EXPECT_TRUE(def_c.found);
  EXPECT_EQ(def_c.it, first);
  EXPECT_EQ(def_c.offset, 0U);

  // Busy small blocks exhaust max_probes=2 -> falls back to first_fit offset 0.
  RangeBlockCtx ctx{0x100000, 0x130000, false, 0};
  pref.find_clean_offset_fn = &MockCleanOffset;
  pref.ctx = &ctx;
  pref.max_probes = 2;
  auto miss_w = SelectFreeBlock(
      &fb, first, 4096, 256, pref, is_elig, can_sp, get_p, get_s);
  EXPECT_TRUE(miss_w.found);
  EXPECT_EQ(miss_w.it, first);
  EXPECT_EQ(miss_w.offset, 0U);

  // Larger ascending window (max_probes=4) skips ineligible i=1 and hits
  // clean i=3 (ptr=0x130000, offset 0).
  pref.max_probes = 4;
  auto hit_c = SelectFreeBlock(
      &fb, first, 4096, 256, pref, is_elig, can_sp, get_p, get_s);
  EXPECT_TRUE(hit_c.found);
  EXPECT_EQ(hit_c.it->second.ptr, 0x130000U);
  EXPECT_EQ(hit_c.offset, 0U);

  // Contention falls back cleanly to first_fit at offset 0.
  ctx.contend = true;
  auto cont_c = SelectFreeBlock(
      &fb, first, 4096, 256, pref, is_elig, can_sp, get_p, get_s);
  EXPECT_TRUE(cont_c.found);
  EXPECT_EQ(cont_c.it, first);
  EXPECT_EQ(cont_c.offset, 0U);

  // All busy falls back to first_fit at offset 0 (never drops free block).
  ctx.contend = false;
  ctx.busy_start = 0x100000;
  ctx.busy_end = 0x200000;
  auto all_busy = SelectFreeBlock(
      &fb, first, 4096, 256, pref, is_elig, can_sp, get_p, get_s);
  EXPECT_TRUE(all_busy.found);
  EXPECT_EQ(all_busy.it, first);
  EXPECT_EQ(all_busy.offset, 0U);
}

class FreeBlockAllocatorHookTest : public ::testing::TestWithParam<int> {};

TEST_P(FreeBlockAllocatorHookTest, LowToHighCleanOffsetAndNoGrowAcrossPools) {
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  phi::GPUPlace place(0);
  auto pool = MakePool(GetParam(), place);

  // Seed one contiguous 64 MiB free block (exact 1 handle/chunk across pools).
  constexpr size_t kBlockSz = 64ULL << 20;
  constexpr size_t kSliceSz = 16ULL << 20;
  uintptr_t base_addr = 0;
  {
    auto seed = pool->Allocate(kBlockSz);
    ASSERT_NE(seed, nullptr);
    base_addr = reinterpret_cast<uintptr_t>(seed->ptr());
  }

  // Mark head [base, base + 4 MiB) busy: selector must return interior offset
  // 4 MiB (packing low-to-high and leaving [base + 8 MiB, base + 12 MiB) free).
  RangeBlockCtx ctx{base_addr, base_addr + kSliceSz, false, 0};
  {
    FreeBlockPreference pref;
    pref.find_clean_offset_fn = &MockCleanOffset;
    pref.ctx = &ctx;
    ScopedFreeBlockPreference guard(pref);

    auto mid = pool->Allocate(kSliceSz);
    ASSERT_NE(mid, nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(mid->ptr()), base_addr + kSliceSz);

    // Next clean request with same busy prefix gets [base + 8 MiB, base + 12
    // MiB) without growing the pool.
    auto tail = pool->Allocate(kSliceSz);
    ASSERT_NE(tail, nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(tail->ptr()),
              base_addr + 2 * kSliceSz);

    // Clearing busy prefix lets [base, base + 16 MiB) be reused cleanly.
    ctx.busy_start = ctx.busy_end = 0;
    auto head = pool->Allocate(kSliceSz);
    ASSERT_NE(head, nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(head->ptr()), base_addr);
  }

  // Exercise offset > 0 with suffix_size == 0 (busy [base, base + 48 MiB)).
  ctx.busy_start = base_addr;
  ctx.busy_end = base_addr + 3 * kSliceSz;
  {
    FreeBlockPreference pref;
    pref.find_clean_offset_fn = &MockCleanOffset;
    pref.ctx = &ctx;
    ScopedFreeBlockPreference guard(pref);
    auto end_slice = pool->Allocate(kSliceSz);
    ASSERT_NE(end_slice, nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(end_slice->ptr()),
              base_addr + 3 * kSliceSz);
  }

  // After all slices are freed, they coalesce back into one 64 MiB block,
  // verified by allocating 64 MiB under no_grow=true.
  {
    FreeBlockPreference pref;
    pref.no_grow = true;
    ScopedFreeBlockPreference guard(pref);
    auto merged = pool->Allocate(kBlockSz);
    ASSERT_NE(merged, nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(merged->ptr()), base_addr);

    // Pool is now full: no_grow=true must return nullptr instead of growing.
    auto miss = pool->Allocate(kSliceSz);
    EXPECT_EQ(miss, nullptr);
  }
}

INSTANTIATE_TEST_CASE_P(AllBackends,
                        FreeBlockAllocatorHookTest,
                        ::testing::Values(0, 1, 2));

}  // namespace
}  // namespace allocation
}  // namespace memory
}  // namespace paddle
