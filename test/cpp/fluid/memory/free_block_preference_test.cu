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

#include "gtest/gtest.h"
#include "paddle/phi/common/place.h"
#include "paddle/phi/core/memory/allocation/cuda_virtual_mem_allocator.h"
#include "paddle/phi/core/memory/allocation/cuda_virtual_mem_allocator_v2.h"
#include "paddle/phi/core/memory/allocation/virtual_memory_auto_growth_best_fit_allocator.h"
#include "paddle/phi/core/memory/allocation/vmm_auto_growth_best_fit_allocator_v2.h"
#include "paddle/phi/core/memory/allocation/vmm_auto_growth_best_fit_multi_pool_allocator_v2.h"

namespace paddle::memory::allocation {
namespace {

struct RangeBlockCtx {
  uintptr_t busy_start{0};
  uintptr_t busy_end{0};
  int calls{0};
};

bool MockCleanOffset(void* ctx_ptr,
                     void* ptr,
                     std::size_t block_size,
                     std::size_t alloc_size,
                     std::size_t alignment,
                     std::size_t* offset_out) {
  auto* ctx = static_cast<RangeBlockCtx*>(ctx_ptr);
  ++ctx->calls;
  const uintptr_t base = reinterpret_cast<uintptr_t>(ptr);
  const uintptr_t limit = base + block_size;
  if (ctx->busy_end <= base || ctx->busy_start >= limit ||
      (ctx->busy_start >= base && ctx->busy_start - base >= alloc_size)) {
    *offset_out = 0;
    return true;
  }
  uintptr_t cand = ctx->busy_end;
  if (alignment > 1 && (cand % alignment) != 0) {
    cand += alignment - (cand % alignment);
  }
  if (cand > limit || limit - cand < alloc_size) {
    return false;
  }
  *offset_out = static_cast<std::size_t>(cand - base);
  return true;
}

std::shared_ptr<Allocator> MakeVmmPool(int kind, const phi::GPUPlace& place) {
  if (kind == 0) {
    auto raw = std::make_shared<CUDAVirtualMemAllocator>(place);
    return std::make_shared<VirtualMemoryAutoGrowthBestFitAllocator>(
        raw, 256, place);
  }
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

TEST(FreeBlockPreferenceTest, SelectCleanFreeBlockUnitSemantics) {
  std::map<std::pair<size_t, void*>, bool> fb;
  for (size_t i = 0; i < 6; ++i) {
    void* p = reinterpret_cast<void*>(0x100000 + i * 0x10000);
    size_t sz = (i + 1) * 4096;
    fb.emplace(std::make_pair(sz, p), i != 1);
  }
  auto is_elig = [](const auto& it) { return it->second; };
  auto can_sp = [](size_t cand_size) { return cand_size > 4096; };
  const auto first = fb.begin();

  // Inactive hook fast-path returns offset 0 and keeps first_fit.
  {
    auto it = first;
    EXPECT_EQ(SelectCleanFreeBlock(fb, &it, 4096, 256, is_elig, can_sp), 0U);
    EXPECT_EQ(it, first);
  }

  // Busy first_fit (i=0) + ineligible i=1 -> picks clean i=2 at offset 0.
  RangeBlockCtx ctx{0x100000, 0x101000, 0};
  {
    ScopedFreeBlockPreference guard({&MockCleanOffset, &ctx});
    auto it = first;
    EXPECT_EQ(SelectCleanFreeBlock(fb, &it, 4096, 256, is_elig, can_sp), 0U);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(it->first.second), 0x120000U);
    EXPECT_EQ(ctx.calls, 2);
  }

  // All candidates busy -> falls back to first_fit at offset 0.
  ctx = {0x100000, 0x200000, 0};
  {
    ScopedFreeBlockPreference guard({&MockCleanOffset, &ctx});
    auto it = first;
    EXPECT_EQ(SelectCleanFreeBlock(fb, &it, 4096, 256, is_elig, can_sp), 0U);
    EXPECT_EQ(it, first);
  }

  // Out-of-bounds and unaligned offsets are rejected -> scans to i=3.
  auto invalid_first_two = [](void*,
                              void* ptr,
                              std::size_t block_size,
                              std::size_t alloc_size,
                              std::size_t alignment,
                              std::size_t* out) -> bool {
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    if (p == 0x100000U) {
      *out = block_size - alloc_size + alignment;  // OOB
      return true;
    }
    if (p == 0x120000U) {
      *out = alignment / 2;  // unaligned
      return true;
    }
    *out = 0;
    return true;
  };
  {
    ScopedFreeBlockPreference guard({invalid_first_two, nullptr});
    auto it = first;
    EXPECT_EQ(SelectCleanFreeBlock(fb, &it, 4096, 256, is_elig, can_sp), 0U);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(it->first.second), 0x130000U);
  }
}

class FreeBlockAllocatorHookTest : public ::testing::TestWithParam<int> {};

TEST_P(FreeBlockAllocatorHookTest, LowToHighCleanOffsetAcrossVmmPools) {
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  phi::GPUPlace place(0);
  auto pool = MakeVmmPool(GetParam(), place);

  constexpr size_t kBlockSz = 64ULL << 20;
  constexpr size_t kSliceSz = 16ULL << 20;
  uintptr_t base_addr = 0;
  {
    auto seed = pool->Allocate(kBlockSz);
    ASSERT_NE(seed, nullptr);
    base_addr = reinterpret_cast<uintptr_t>(seed->ptr());
  }

  // Mark head [base, base + 16 MiB) busy -> interior slice at offset 16 MiB.
  RangeBlockCtx ctx{base_addr, base_addr + kSliceSz, 0};
  {
    ScopedFreeBlockPreference guard({&MockCleanOffset, &ctx});

    auto mid = pool->Allocate(kSliceSz);
    ASSERT_NE(mid, nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(mid->ptr()), base_addr + kSliceSz);

    // Next clean request gets [base + 32 MiB, base + 48 MiB).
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
  ctx = {base_addr, base_addr + 3 * kSliceSz, 0};
  {
    ScopedFreeBlockPreference guard({&MockCleanOffset, &ctx});
    auto end_slice = pool->Allocate(kSliceSz);
    ASSERT_NE(end_slice, nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(end_slice->ptr()),
              base_addr + 3 * kSliceSz);
  }

  // Exercise offset > 0 with a 256 B (1x alignment) suffix remaining: verifies
  // VMM V1 still splits the suffix instead of handing out unvalidated bytes
  // when NeedSplit(tail_size, 256, size) would be false.
  ctx = {base_addr, base_addr + kBlockSz - kSliceSz - 256, 0};
  {
    ScopedFreeBlockPreference guard({&MockCleanOffset, &ctx});
    auto exact_slice = pool->Allocate(kSliceSz);
    ASSERT_NE(exact_slice, nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(exact_slice->ptr()),
              base_addr + kBlockSz - kSliceSz - 256);
    EXPECT_EQ(exact_slice->size(), kSliceSz);
  }

  // All slices coalesce back into one contiguous 64 MiB block at base_addr.
  auto merged = pool->Allocate(kBlockSz);
  ASSERT_NE(merged, nullptr);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(merged->ptr()), base_addr);
}

INSTANTIATE_TEST_CASE_P(VmmBackends,
                        FreeBlockAllocatorHookTest,
                        ::testing::Values(0, 1));

}  // namespace
}  // namespace paddle::memory::allocation
