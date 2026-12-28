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

#include <stdexcept>

#include "glog/logging.h"
#include "gtest/gtest.h"

#define private public
#include "paddle/phi/core/memory/allocation/vmm_auto_growth_best_fit_allocator_v2.h"
#undef private

#include "paddle/phi/core/memory/allocation/cuda_virtual_mem_allocator_v2.h"
#include "paddle/phi/core/memory/allocation/free_block_remap_compactor.h"
#include "paddle/phi/core/memory/allocation/remap_transaction.h"
#include "paddle/phi/core/platform/device/gpu/gpu_info.h"
#include "paddle/phi/core/scope_guard.h"

#include "paddle/common/flags.h"

namespace paddle {
namespace memory {
namespace allocation {

namespace {

std::shared_ptr<CUDAVirtualMemAllocatorV2> CreateUnderlyingAllocator() {
  return std::make_shared<CUDAVirtualMemAllocatorV2>(
      phi::GPUPlace(), 2UL << 20, PoolType::kLarge);
}

class FaultInjectingReleaseAllocator : public CUDAVirtualMemAllocatorV2 {
 public:
  FaultInjectingReleaseAllocator()
      : CUDAVirtualMemAllocatorV2(
            phi::GPUPlace(), 2UL << 20, PoolType::kLarge) {}

  void FailUnmapCall(size_t call) { fail_unmap_call_ = call; }
  void FailReleaseCalls(size_t count) { fail_release_calls_ = count; }
  void FailGetCurrentDevice(cudaError_t status) {
    get_current_device_status_ = status;
  }

 protected:
  cudaError_t GetCurrentDeviceForRelease(int* device) override {
    if (get_current_device_status_ != cudaSuccess) {
      return get_current_device_status_;
    }
    return CUDAVirtualMemAllocatorV2::GetCurrentDeviceForRelease(device);
  }

  CUresult UnmapRangeForRelease(VMMDevicePtr ptr, size_t size) override {
    ++unmap_calls_;
    if (unmap_calls_ == fail_unmap_call_) {
      return CUDA_ERROR_INVALID_VALUE;
    }
    return CUDAVirtualMemAllocatorV2::UnmapRangeForRelease(ptr, size);
  }

  CUresult ReleaseHandleForRelease(VMMAllocHandle handle,
                                   size_t size) override {
    if (fail_release_calls_ > 0) {
      --fail_release_calls_;
      return CUDA_ERROR_INVALID_VALUE;
    }
    return CUDAVirtualMemAllocatorV2::ReleaseHandleForRelease(handle, size);
  }

 private:
  size_t fail_unmap_call_{0};
  size_t unmap_calls_{0};
  size_t fail_release_calls_{0};
  cudaError_t get_current_device_status_{cudaSuccess};
};

__global__ void BusyWaitKernel(uint64_t cycles) {
  uint64_t start = clock64();
  while (clock64() - start < cycles) {
  }
}

__global__ void DelayedStoreKernel(uint8_t* ptr, uint64_t cycles) {
  uint64_t start = clock64();
  while (clock64() - start < cycles) {
  }
  ptr[0] = 1;
}

size_t CountBlocksOfType(const VMMAutoGrowthBestFitAllocatorV2& allocator,
                         BlockType type) {
  size_t count = 0;
  for (const auto& block : allocator.all_blocks()) {
    if (block.type_ == type) {
      ++count;
    }
  }
  return count;
}

const BlockV2* FindBlockByPtr(const VMMAutoGrowthBestFitAllocatorV2& allocator,
                              void* ptr) {
  for (const auto& block : allocator.all_blocks()) {
    if (block.ptr_ == ptr) {
      return &block;
    }
  }
  return nullptr;
}

bool RangesOverlap(const void* lhs,
                   size_t lhs_size,
                   const void* rhs,
                   size_t rhs_size) {
  const auto lhs_begin = reinterpret_cast<uintptr_t>(lhs);
  const auto rhs_begin = reinterpret_cast<uintptr_t>(rhs);
  return lhs_begin < rhs_begin + rhs_size && rhs_begin < lhs_begin + lhs_size;
}

void ExpectIndexedFreeStats(VMMAutoGrowthBestFitAllocatorV2* allocator,
                            size_t total_free,
                            size_t max_free) {
  size_t actual_total_free = 0;
  size_t actual_max_free = 0;
  allocator->GetFreeBlockStats(&actual_total_free, &actual_max_free);
  EXPECT_EQ(actual_total_free, total_free);
  EXPECT_EQ(actual_max_free, max_free);
}

void ExpectBlockView(const BlockV2& block) { EXPECT_GT(block.size_, 0UL); }

class ScopedVLogLevel {
 public:
  explicit ScopedVLogLevel(int level) : old_level_(FLAGS_v) { FLAGS_v = level; }
  ~ScopedVLogLevel() { FLAGS_v = old_level_; }

 private:
  int old_level_;
};

void MarkRemapSafeForTest(phi::Allocation* allocation) {
  auto* remap_allocation = dynamic_cast<VMMRemapEventAllocation*>(allocation);
  ASSERT_NE(remap_allocation, nullptr);
  ASSERT_TRUE(remap_allocation->SetVMMRemapEvent(cudaStreamPerThread, nullptr));
}

}  // namespace

TEST(VMMAutoGrowthBestFitAllocatorV2, ReuseSmallestSufficientFreeBlock) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  // Layout after allocation:
  //   [ACTIVE 4MB] [ACTIVE 2MB separator] [ACTIVE 2MB small]
  // The separator prevents TryMerge from coalescing large and small on free.
  auto large = allocator.Allocate(underlying->handle_size() * 2);
  auto separator = allocator.Allocate(underlying->handle_size());
  auto small = allocator.Allocate(underlying->handle_size());
  ASSERT_NE(large, nullptr);
  ASSERT_NE(separator, nullptr);
  ASSERT_NE(small, nullptr);

  auto* small_ptr = small->ptr();
  large.reset();
  small.reset();
  // Layout: [FREE 4MB] [ACTIVE 2MB separator] [FREE 2MB]
  // free_blocks_: {(2MB, ptr_small), (4MB, ptr_large)}

  auto reused = allocator.Allocate(underlying->handle_size());
  ASSERT_NE(reused, nullptr);

  // lower_bound({2MB, nullptr}) picks the exact-fit 2MB free block over the
  // larger 4MB one.
  EXPECT_EQ(reused->ptr(), small_ptr);
  // Layout: [FREE 4MB] [ACTIVE 2MB separator] [ACTIVE 2MB reused]
  ASSERT_EQ(allocator.all_blocks().size(), 3UL);
  size_t free_block_count = 0;
  for (const auto& block : allocator.all_blocks()) {
    if (block.type_ == BlockType::kFree) {
      ++free_block_count;
      EXPECT_EQ(block.size_, underlying->handle_size() * 2);
    }
  }
  EXPECT_EQ(free_block_count, 1UL);
}

TEST(VMMAutoGrowthBestFitAllocatorV2, RejectsInvalidInternalOperations) {
  ScopedVLogLevel vlog_guard(6);
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);
  auto allocation = allocator.Allocate(underlying->handle_size());
  ASSERT_NE(allocation, nullptr);

  EXPECT_FALSE(allocator.SetBlockRemapEvent(
      allocator.all_blocks_.end(), cudaStreamPerThread, nullptr));
  ASSERT_TRUE(allocator.SetBlockRemapEvent(
      allocator.all_blocks_.begin(), cudaStreamPerThread, nullptr));
  ASSERT_NE(allocator.underlying_allocations_.begin(),
            allocator.underlying_allocations_.end());
  const auto& underlying_allocation =
      *allocator.underlying_allocations_.begin();
  EXPECT_FALSE(allocator.IsRemapDestinationAllocation(underlying_allocation));

  EXPECT_EQ(allocator.Release(phi::GPUPlace()), 0UL);
}

TEST(VMMAutoGrowthBestFitAllocatorV2, SplitGrowBlockAcrossTwoHandles) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  const size_t requested_size = underlying->handle_size() + 256UL;
  auto allocation = allocator.Allocate(requested_size);
  ASSERT_NE(allocation, nullptr);

  ASSERT_EQ(allocator.all_blocks().size(), 2UL);
  auto it = allocator.all_blocks().begin();
  ASSERT_EQ(it->type_, BlockType::kActive);
  EXPECT_EQ(it->size_, requested_size);
  ExpectBlockView(*it);

  ++it;
  ASSERT_EQ(it, std::prev(allocator.all_blocks().end()));
  ASSERT_EQ(it->type_, BlockType::kFree);
  EXPECT_EQ(it->size_, underlying->handle_size() - 256UL);
  ExpectBlockView(*it);
}

TEST(VMMAutoGrowthBestFitAllocatorV2, MergeSplitFreeSlicesAsBlockView) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  auto allocation = allocator.Allocate(256UL);
  ASSERT_NE(allocation, nullptr);
  allocation.reset();

  ASSERT_EQ(allocator.all_blocks().size(), 1UL);
  const auto& merged = allocator.all_blocks().front();
  EXPECT_EQ(merged.type_, BlockType::kFree);
  EXPECT_EQ(merged.size_, underlying->handle_size());
  ExpectBlockView(merged);
}

TEST(VMMAutoGrowthBestFitAllocatorV2, SplitFreeBlockAfterRemapEvent) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  auto allocation = allocator.Allocate(underlying->handle_size());
  ASSERT_NE(allocation, nullptr);

  // Simulate StreamSafeCUDAAllocator injecting remap-safety metadata on free.
  gpuEvent_t event = nullptr;
  ASSERT_EQ(cudaEventCreateWithFlags(&event, cudaEventDisableTiming),
            cudaSuccess);
  auto guard = std::make_shared<CUDAEventGuard>(event);
  auto* ptr = allocation->ptr();
  gpuStream_t fake_stream = reinterpret_cast<gpuStream_t>(0x1);
  ASSERT_TRUE(allocator.SetBlockRemapEvent(ptr, fake_stream, guard));

  allocation.reset();

  // Reuse with a smaller size triggers split. Pending-event state is now
  // tracked by BackingMap rather than handle metadata.
  auto reused = allocator.Allocate(256UL);
  ASSERT_NE(reused, nullptr);

  ASSERT_EQ(allocator.all_blocks().size(), 2UL);
  size_t free_count = 0;
  for (const auto& block : allocator.all_blocks()) {
    if (block.type_ != BlockType::kFree) {
      continue;
    }
    ++free_count;
    // owning_stream_ is cleared; nobody "owns" a free fragment.
    EXPECT_EQ(block.owning_stream_, nullptr);
    ExpectBlockView(block);
  }
  EXPECT_EQ(free_count, 1UL);

  reused.reset();
}

TEST(VMMAutoGrowthBestFitAllocatorV2, MergeFreeBlocksWithDifferentStreams) {
  ScopedVLogLevel vlog_guard(4);
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  auto first = allocator.Allocate(underlying->handle_size());
  auto second = allocator.Allocate(underlying->handle_size());
  auto tail_guard = allocator.Allocate(underlying->handle_size());
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  ASSERT_NE(tail_guard, nullptr);

  gpuStream_t first_stream;
  gpuStream_t second_stream;
  ASSERT_EQ(cudaStreamCreate(&first_stream), cudaSuccess);
  ASSERT_EQ(cudaStreamCreate(&second_stream), cudaSuccess);
  BusyWaitKernel<<<1, 1, 0, first_stream>>>(500000000ULL);
  BusyWaitKernel<<<1, 1, 0, second_stream>>>(500000000ULL);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);

  auto* first_remap = dynamic_cast<VMMRemapEventAllocation*>(first.get());
  auto* second_remap = dynamic_cast<VMMRemapEventAllocation*>(second.get());
  ASSERT_NE(first_remap, nullptr);
  ASSERT_NE(second_remap, nullptr);
  ASSERT_TRUE(first_remap->SetVMMRemapEvent(first_stream, nullptr));
  ASSERT_TRUE(second_remap->SetVMMRemapEvent(second_stream, nullptr));

  first.reset();
  second.reset();

  ASSERT_EQ(allocator.all_blocks().size(), 2UL);
  const auto& merged = allocator.all_blocks().front();
  EXPECT_EQ(merged.type_, BlockType::kFree);
  EXPECT_EQ(merged.size_, 2UL * underlying->handle_size());
  EXPECT_EQ(merged.remap_pending_states_.size(), 1UL);

  EXPECT_EQ(allocator.Compact(phi::GPUPlace()), 0UL);

  ASSERT_EQ(cudaStreamSynchronize(first_stream), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(second_stream), cudaSuccess);
  EXPECT_EQ(allocator.Compact(phi::GPUPlace()),
            2UL * underlying->handle_size());

  ASSERT_EQ(cudaStreamDestroy(first_stream), cudaSuccess);
  ASSERT_EQ(cudaStreamDestroy(second_stream), cudaSuccess);
}

TEST(VMMAutoGrowthBestFitAllocatorV2, MergeCopiesRemapSafetyFromNextBlock) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  auto first = allocator.Allocate(underlying->handle_size());
  auto second = allocator.Allocate(underlying->handle_size());
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);

  gpuStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  BusyWaitKernel<<<1, 1, 0, stream>>>(500000000ULL);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  auto* remap_allocation = dynamic_cast<VMMRemapEventAllocation*>(second.get());
  ASSERT_NE(remap_allocation, nullptr);
  ASSERT_TRUE(remap_allocation->SetVMMRemapEvent(stream, nullptr));
  first.reset();
  second.reset();

  ASSERT_EQ(allocator.all_blocks().size(), 1UL);
  const auto& merged = allocator.all_blocks().front();
  EXPECT_EQ(merged.size_, 2UL * underlying->handle_size());
  EXPECT_TRUE(merged.owning_stream_ != nullptr ||
              !merged.remap_pending_states_.empty());
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(VMMAutoGrowthBestFitAllocatorV2, RestoreUnmappedRangeToMappedFreeBlock) {
  ScopedVLogLevel vlog_guard(3);
  auto underlying = CreateUnderlyingAllocator();
  const size_t handle_size = underlying->handle_size();
  RemapTransaction transaction(underlying.get(), handle_size);
  RemapTransaction::BlockList blocks;
  auto base = underlying->virtual_mem_base();
  blocks.push_back(BlockV2::MakeMappedBlock(BlockType::kActive,
                                            reinterpret_cast<void*>(base),
                                            handle_size,
                                            PoolType::kLarge));
  blocks.push_back(BlockV2::MakeUnmappedFreeBlock(
      reinterpret_cast<void*>(base + handle_size),
      3UL * handle_size,
      PoolType::kLarge));

  EXPECT_TRUE(transaction.RestoreRangeAsMappedFree(
      &blocks, base + 2UL * handle_size, handle_size));
  ASSERT_EQ(blocks.size(), 4UL);
  auto it = blocks.begin();
  EXPECT_TRUE(it->IsActive());
  ++it;
  EXPECT_TRUE(it->IsUnmappedFree());
  EXPECT_EQ(it->size(), handle_size);
  ++it;
  EXPECT_TRUE(it->IsMappedFree());
  EXPECT_EQ(it->size(), handle_size);
  ++it;
  EXPECT_TRUE(it->IsUnmappedFree());
  EXPECT_EQ(it->size(), handle_size);

  RemapTransaction::BlockList exceeds_blocks;
  exceeds_blocks.push_back(BlockV2::MakeUnmappedFreeBlock(
      reinterpret_cast<void*>(base), handle_size, PoolType::kLarge));
  EXPECT_FALSE(transaction.RestoreRangeAsMappedFree(
      &exceeds_blocks, base, 2UL * handle_size));

  RemapTransaction::BlockList missing_blocks;
  missing_blocks.push_back(
      BlockV2::MakeMappedBlock(BlockType::kActive,
                               reinterpret_cast<void*>(base),
                               handle_size,
                               PoolType::kLarge));
  EXPECT_FALSE(transaction.RestoreRangeAsMappedFree(
      &missing_blocks, base + handle_size, handle_size));
}

TEST(VMMAutoGrowthBestFitAllocatorV2, ForceReleasedRemapSourceStaysUnmapped) {
  auto underlying = CreateUnderlyingAllocator();
  const size_t handle_size = underlying->handle_size();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  auto allocation = allocator.Allocate(handle_size);
  ASSERT_NE(allocation, nullptr);
  const auto source_va = reinterpret_cast<VMMDevicePtr>(allocation->ptr());
  allocation.reset();

  auto source_pages =
      underlying->CollectMappedPages({{source_va, handle_size}}, handle_size);
  ASSERT_EQ(source_pages.size(), 1UL);
  ASSERT_NE(source_pages[0].meta, nullptr);
  ASSERT_TRUE(underlying->UnmapMappedRangeForRemap(source_va, 1));
  source_pages[0].meta->MarkOwnedByRemapDestination();

  // Make source restoration fail after cuMemMap. The rollback must keep the
  // released source VA out of the mapped-free best-fit index.
  underlying->access_desc_.clear();
  RemapTransaction transaction(underlying.get(), handle_size);
  transaction.RestoreRemappedSourcesToFreeBlocks(&allocator.all_blocks_,
                                                 source_pages);
  allocator.RebuildFreeBlockIndex();

  ASSERT_EQ(allocator.all_blocks_.size(), 1UL);
  EXPECT_TRUE(allocator.all_blocks_.front().IsUnmappedFree());
  EXPECT_TRUE(underlying->IsRangeUnmapped(source_va, handle_size));
  ExpectIndexedFreeStats(&allocator, 0UL, 0UL);
  EXPECT_EQ(allocator.unmapped_free_blocks_.size(), 1UL);
}

TEST(VMMAutoGrowthBestFitAllocatorV2, FreeBlockTooSmallFallsBackToGrow) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  // Create a small free block (handle_size).
  auto small = allocator.Allocate(underlying->handle_size());
  ASSERT_NE(small, nullptr);
  small.reset();
  ExpectIndexedFreeStats(
      &allocator, underlying->handle_size(), underlying->handle_size());

  // Request 2*handle_size: free block is too small, must grow.
  auto large = allocator.Allocate(underlying->handle_size() * 2);
  ASSERT_NE(large, nullptr);

  // The old tail free block is used as the prefix of the new allocation, and
  // only the missing suffix is grown from the bottom allocator.
  ExpectIndexedFreeStats(&allocator, 0UL, 0UL);
  EXPECT_EQ(CountBlocksOfType(allocator, BlockType::kActive), 1UL);

  ASSERT_EQ(allocator.all_blocks().size(), 1UL);
  EXPECT_EQ(allocator.all_blocks().front().type_, BlockType::kActive);
  EXPECT_EQ(allocator.all_blocks().front().size_,
            underlying->handle_size() * 2);
}

TEST(VMMAutoGrowthBestFitAllocatorV2, ThreeWayMerge) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  // Allocate 3 consecutive handle-sized blocks.
  auto a = allocator.Allocate(underlying->handle_size());
  auto b = allocator.Allocate(underlying->handle_size());
  auto c = allocator.Allocate(underlying->handle_size());
  ASSERT_NE(a, nullptr);
  ASSERT_NE(b, nullptr);
  ASSERT_NE(c, nullptr);
  ASSERT_EQ(allocator.all_blocks().size(), 3UL);

  // Free first and last: creates 2 non-adjacent FREE blocks.
  a.reset();
  c.reset();
  ExpectIndexedFreeStats(
      &allocator, underlying->handle_size() * 2, underlying->handle_size());

  // Free middle: TryMerge merges prev+it (left), then merged+next (right)
  // into a single block spanning all 3 handles.
  b.reset();
  EXPECT_EQ(allocator.all_blocks().size(), 1UL);
  ExpectIndexedFreeStats(
      &allocator, underlying->handle_size() * 3, underlying->handle_size() * 3);

  const auto& merged = allocator.all_blocks().front();
  EXPECT_EQ(merged.type_, BlockType::kFree);
  EXPECT_EQ(merged.size_, underlying->handle_size() * 3);
  ExpectBlockView(merged);
}

TEST(VMMAutoGrowthBestFitAllocatorV2, CompactRemapsWholeFreeHandleToTail) {
  ScopedVLogLevel vlog_guard(10);
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  auto first = allocator.Allocate(underlying->handle_size());
  auto middle = allocator.Allocate(underlying->handle_size());
  auto last = allocator.Allocate(underlying->handle_size());
  ASSERT_NE(first, nullptr);
  ASSERT_NE(middle, nullptr);
  ASSERT_NE(last, nullptr);

  auto* first_ptr = first->ptr();
  auto* middle_ptr = middle->ptr();
  auto* last_ptr = last->ptr();
  std::vector<std::pair<VMMDevicePtr, size_t>> middle_range = {
      {reinterpret_cast<VMMDevicePtr>(middle_ptr), underlying->handle_size()}};
  const auto middle_pages =
      underlying->CollectMappedPages(middle_range, underlying->handle_size());
  ASSERT_EQ(middle_pages.size(), 1UL);

  MarkRemapSafeForTest(middle.get());
  middle.reset();
  const size_t remapped = allocator.Compact(phi::GPUPlace());
  EXPECT_EQ(remapped, underlying->handle_size());

  ASSERT_EQ(allocator.all_blocks().size(), 4UL);
  auto it = allocator.all_blocks().begin();
  ASSERT_EQ(it->type_, BlockType::kActive);
  EXPECT_EQ(it->ptr_, first_ptr);
  ++it;
  ASSERT_EQ(it->type_, BlockType::kUnmappedFree);
  EXPECT_EQ(it->ptr_, middle_ptr);
  EXPECT_EQ(it->size_, underlying->handle_size());
  ++it;
  ASSERT_EQ(it->type_, BlockType::kActive);
  EXPECT_EQ(it->ptr_, last_ptr);
  ++it;
  ASSERT_EQ(it->type_, BlockType::kFree);
  EXPECT_EQ(it->size_, underlying->handle_size());
  ExpectBlockView(*it);
  std::vector<std::pair<VMMDevicePtr, size_t>> tail_range = {
      {reinterpret_cast<VMMDevicePtr>(it->ptr_), underlying->handle_size()}};
  const auto tail_pages =
      underlying->CollectMappedPages(tail_range, underlying->handle_size());
  ASSERT_EQ(tail_pages.size(), 1UL);
  EXPECT_EQ(tail_pages[0].handle, middle_pages[0].handle);
  ExpectIndexedFreeStats(
      &allocator, underlying->handle_size(), underlying->handle_size());
}

TEST(VMMAutoGrowthBestFitAllocatorV2, SkipStaleUnmappedFreeRange) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  auto first = allocator.Allocate(underlying->handle_size());
  auto middle = allocator.Allocate(underlying->handle_size());
  auto last = allocator.Allocate(underlying->handle_size());
  ASSERT_NE(first, nullptr);
  ASSERT_NE(middle, nullptr);
  ASSERT_NE(last, nullptr);

  auto* middle_ptr = middle->ptr();
  MarkRemapSafeForTest(middle.get());
  middle.reset();

  ASSERT_EQ(allocator.Compact(phi::GPUPlace()), underlying->handle_size());
  ExpectIndexedFreeStats(
      &allocator, underlying->handle_size(), underlying->handle_size());

  auto tail_reuse = allocator.Allocate(underlying->handle_size());
  ASSERT_NE(tail_reuse, nullptr);
  EXPECT_NE(tail_reuse->ptr(), middle_ptr);
  ExpectIndexedFreeStats(&allocator, 0UL, 0UL);

  const size_t tail_before_unmapped_reuse = underlying->tail_offset();
  auto unmapped_reuse = allocator.Allocate(underlying->handle_size());
  ASSERT_NE(unmapped_reuse, nullptr);
  EXPECT_NE(unmapped_reuse->ptr(), middle_ptr);
  EXPECT_GT(underlying->tail_offset(), tail_before_unmapped_reuse);
}

TEST(VMMAutoGrowthBestFitAllocatorV2, ReleaseMiddleChunk) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  auto first = allocator.Allocate(underlying->handle_size());
  auto middle = allocator.Allocate(underlying->handle_size());
  auto last = allocator.Allocate(underlying->handle_size());
  ASSERT_NE(first, nullptr);
  ASSERT_NE(middle, nullptr);
  ASSERT_NE(last, nullptr);

  auto* middle_ptr = middle->ptr();
  const size_t tail_after_allocs = underlying->tail_offset();
  middle.reset();

  const auto idle_ranges =
      allocator.CollectReleasePlans(/*require_event_ready=*/false)
          .whole_backings;
  ASSERT_EQ(idle_ranges.size(), 1UL);
  EXPECT_EQ(idle_ranges.front().first,
            reinterpret_cast<VMMDevicePtr>(middle_ptr));
  EXPECT_EQ(idle_ranges.front().second, underlying->handle_size());

  const uint64_t released = allocator.Release(phi::GPUPlace());
  EXPECT_EQ(released, underlying->handle_size());
  ASSERT_EQ(allocator.all_blocks().size(), 3UL);
  auto it = allocator.all_blocks().begin();
  EXPECT_TRUE(it->IsActive());
  ++it;
  ASSERT_TRUE(it->IsUnmappedFree());
  EXPECT_EQ(it->ptr_, middle_ptr);
  EXPECT_EQ(it->size_, underlying->handle_size());
  ++it;
  EXPECT_TRUE(it->IsActive());

  auto reused = allocator.Allocate(underlying->handle_size());
  ASSERT_NE(reused, nullptr);
  EXPECT_EQ(reused->ptr(), middle_ptr);
  EXPECT_EQ(underlying->tail_offset(), tail_after_allocs);
}

TEST(VMMAutoGrowthBestFitAllocatorV2, ReleaseNonAdjacentChunks) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);
  const size_t handle_size = underlying->handle_size();

  auto first = allocator.Allocate(handle_size);
  auto second = allocator.Allocate(handle_size);
  auto third = allocator.Allocate(handle_size);
  auto fourth = allocator.Allocate(handle_size);
  auto fifth = allocator.Allocate(handle_size);
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  ASSERT_NE(third, nullptr);
  ASSERT_NE(fourth, nullptr);
  ASSERT_NE(fifth, nullptr);

  auto* second_ptr = second->ptr();
  auto* fourth_ptr = fourth->ptr();
  second.reset();
  fourth.reset();

  const auto idle_ranges =
      allocator.CollectReleasePlans(/*require_event_ready=*/false)
          .whole_backings;
  ASSERT_EQ(idle_ranges.size(), 2UL);
  EXPECT_EQ(idle_ranges[0].first, reinterpret_cast<VMMDevicePtr>(second_ptr));
  EXPECT_EQ(idle_ranges[1].first, reinterpret_cast<VMMDevicePtr>(fourth_ptr));

  EXPECT_EQ(allocator.Release(phi::GPUPlace()), handle_size * 2);
  EXPECT_EQ(allocator.unmapped_free_blocks_.size(), 2UL);
  ASSERT_NE(FindBlockByPtr(allocator, second_ptr), nullptr);
  EXPECT_TRUE(FindBlockByPtr(allocator, second_ptr)->IsUnmappedFree());
  ASSERT_NE(FindBlockByPtr(allocator, fourth_ptr), nullptr);
  EXPECT_TRUE(FindBlockByPtr(allocator, fourth_ptr)->IsUnmappedFree());
}

TEST(VMMAutoGrowthBestFitAllocatorV2, ReleaseTailChunkRetreatsTailOffset) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kSmall);
  const size_t handle_size = underlying->handle_size();

  auto head = allocator.Allocate(handle_size);
  auto tail = allocator.Allocate(handle_size);
  ASSERT_NE(head, nullptr);
  ASSERT_NE(tail, nullptr);
  auto* expected_next_tail =
      reinterpret_cast<uint8_t*>(head->ptr()) + handle_size;

  tail.reset();
  EXPECT_EQ(allocator.Release(phi::GPUPlace()), handle_size);
  EXPECT_EQ(underlying->tail_offset(), handle_size);
  EXPECT_EQ(allocator.all_blocks().size(), 1UL);
  EXPECT_FALSE(allocator.all_blocks().back().IsUnmappedFree());

  auto grow = allocator.Allocate(handle_size * 2);
  ASSERT_NE(grow, nullptr);
  EXPECT_EQ(grow->ptr(), expected_next_tail);
  EXPECT_EQ(underlying->tail_offset(), handle_size * 3);
}

TEST(VMMAutoGrowthBestFitAllocatorV2, ReleaseWithNoIdleChunkReturnsZero) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  auto active = allocator.Allocate(underlying->handle_size());
  ASSERT_NE(active, nullptr);
  const size_t tail_before_release = underlying->tail_offset();

  EXPECT_EQ(allocator.Release(phi::GPUPlace()), 0UL);
  EXPECT_EQ(underlying->tail_offset(), tail_before_release);
  ASSERT_EQ(allocator.all_blocks().size(), 1UL);
  EXPECT_TRUE(allocator.all_blocks().front().IsActive());
}

TEST(VMMAutoGrowthBestFitAllocatorV2,
     ReleaseStatsIdentifyCrossBackingActiveBlock) {
  ScopedVLogLevel vlog_guard(3);
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);
  const size_t half_handle = underlying->handle_size() / 2;

  auto first = allocator.Allocate(half_handle);
  auto crossing = allocator.Allocate(underlying->handle_size());
  ASSERT_NE(first, nullptr);
  ASSERT_NE(crossing, nullptr);

  auto stats = allocator.CollectReleaseStats();
  EXPECT_TRUE(allocator.CollectReleasePlans(/*require_event_ready=*/false)
                  .whole_backings.empty());
  EXPECT_EQ(stats.backing_count, 2UL);
  EXPECT_EQ(stats.backing_bytes, underlying->handle_size() * 2);
  EXPECT_EQ(stats.releasable_backing_count, 0UL);
  EXPECT_EQ(stats.mixed_backing_count, 1UL);
  EXPECT_EQ(stats.active_bytes, half_handle + underlying->handle_size());
  EXPECT_EQ(stats.mapped_free_bytes, half_handle);
  EXPECT_EQ(stats.stranded_mapped_free_bytes, half_handle);
  EXPECT_EQ(stats.active_blocks_crossing_backings, 1UL);
  EXPECT_EQ(stats.active_bytes_crossing_backings, underlying->handle_size());
  EXPECT_EQ(allocator.Release(phi::GPUPlace()), 0UL);

  first.reset();
  crossing.reset();
  EXPECT_EQ(allocator.CollectReleasePlans(/*require_event_ready=*/false)
                .whole_backings.size(),
            2UL);
  stats = allocator.CollectReleaseStats();
  EXPECT_EQ(stats.releasable_backing_count, 2UL);
  EXPECT_EQ(stats.releasable_backing_bytes, underlying->handle_size() * 2);
  EXPECT_EQ(stats.stranded_mapped_free_bytes, 0UL);
  EXPECT_EQ(allocator.Release(phi::GPUPlace()), underlying->handle_size() * 2);
}

TEST(VMMAutoGrowthBestFitAllocatorV2, ReleaseFreeHandlesFromMixedBacking) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);
  const size_t handle_size = underlying->handle_size();

  auto whole_backing = allocator.Allocate(3UL * handle_size);
  auto tail_guard = allocator.Allocate(handle_size);
  ASSERT_NE(whole_backing, nullptr);
  ASSERT_NE(tail_guard, nullptr);
  auto* base = reinterpret_cast<uint8_t*>(whole_backing->ptr());
  whole_backing.reset();

  auto live_prefix = allocator.Allocate(handle_size / 2);
  ASSERT_NE(live_prefix, nullptr);
  ASSERT_EQ(live_prefix->ptr(), base);

  const auto release_plans =
      allocator.CollectReleasePlans(/*require_event_ready=*/true);
  const auto release_stats = allocator.CollectReleaseStats(&release_plans);
  EXPECT_EQ(release_stats.partial_releasable_bytes, 2UL * handle_size);
  EXPECT_EQ(release_stats.stranded_mapped_free_bytes, handle_size / 2);

  EXPECT_EQ(allocator.Release(phi::GPUPlace()), 2UL * handle_size);
  ASSERT_EQ(allocator.all_blocks().size(), 4UL);
  auto block_it = allocator.all_blocks().begin();
  EXPECT_TRUE(block_it->IsActive());
  EXPECT_EQ(block_it->ptr(), base);
  EXPECT_EQ(block_it->size(), handle_size / 2);
  ++block_it;
  EXPECT_TRUE(block_it->IsMappedFree());
  EXPECT_EQ(block_it->ptr(), base + handle_size / 2);
  EXPECT_EQ(block_it->size(), handle_size / 2);
  ++block_it;
  EXPECT_TRUE(block_it->IsUnmappedFree());
  EXPECT_EQ(block_it->ptr(), base + handle_size);
  EXPECT_EQ(block_it->size(), 2UL * handle_size);
  ++block_it;
  EXPECT_TRUE(block_it->IsActive());
  EXPECT_EQ(underlying->tail_offset(), 4UL * handle_size);

  const std::vector<std::pair<VMMDevicePtr, size_t>> released_range = {
      {reinterpret_cast<VMMDevicePtr>(base + handle_size), 2UL * handle_size}};
  EXPECT_TRUE(underlying->CollectMappedPages(released_range, 0).empty());

  auto reused = allocator.Allocate(2UL * handle_size);
  ASSERT_NE(reused, nullptr);
  EXPECT_EQ(reused->ptr(), base + handle_size);
  EXPECT_EQ(underlying->CollectMappedPages(released_range, 0).size(), 2UL);

  live_prefix.reset();
  reused.reset();
  tail_guard.reset();
  EXPECT_EQ(allocator.Release(phi::GPUPlace()), 4UL * handle_size);
  EXPECT_TRUE(allocator.all_blocks().empty());
  EXPECT_EQ(underlying->tail_offset(), 0UL);
}

TEST(VMMAutoGrowthBestFitAllocatorV2, ReleaseMiddleHandleSplitsBackingOwner) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);
  const size_t handle_size = underlying->handle_size();

  auto whole_backing = allocator.Allocate(3UL * handle_size);
  ASSERT_NE(whole_backing, nullptr);
  auto* base = reinterpret_cast<uint8_t*>(whole_backing->ptr());
  whole_backing.reset();

  auto head = allocator.Allocate(handle_size);
  auto middle = allocator.Allocate(handle_size);
  auto tail = allocator.Allocate(handle_size);
  ASSERT_NE(head, nullptr);
  ASSERT_NE(middle, nullptr);
  ASSERT_NE(tail, nullptr);
  ASSERT_EQ(head->ptr(), base);
  ASSERT_EQ(middle->ptr(), base + handle_size);
  ASSERT_EQ(tail->ptr(), base + 2UL * handle_size);

  middle.reset();
  EXPECT_EQ(allocator.Release(phi::GPUPlace()), handle_size);
  const auto remaining_ranges =
      allocator.underlying_allocations_.CollectRangesByAddress();
  ASSERT_EQ(remaining_ranges.size(), 2UL);
  EXPECT_EQ(remaining_ranges[0].first, reinterpret_cast<VMMDevicePtr>(base));
  EXPECT_EQ(remaining_ranges[1].first,
            reinterpret_cast<VMMDevicePtr>(base + 2UL * handle_size));

  const auto* gap = FindBlockByPtr(allocator, base + handle_size);
  ASSERT_NE(gap, nullptr);
  EXPECT_TRUE(gap->IsUnmappedFree());
  EXPECT_EQ(gap->size(), handle_size);

  auto reused = allocator.Allocate(handle_size);
  ASSERT_NE(reused, nullptr);
  EXPECT_EQ(reused->ptr(), base + handle_size);

  head.reset();
  reused.reset();
  tail.reset();
  EXPECT_EQ(allocator.Release(phi::GPUPlace()), 3UL * handle_size);
  EXPECT_TRUE(allocator.all_blocks().empty());
}

TEST(VMMAutoGrowthBestFitAllocatorV2,
     PartialReleaseCommitFailurePreservesBackingOwner) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);
  const size_t handle_size = underlying->handle_size();

  auto whole_backing = allocator.Allocate(3UL * handle_size);
  ASSERT_NE(whole_backing, nullptr);
  auto* base = reinterpret_cast<uint8_t*>(whole_backing->ptr());
  whole_backing.reset();

  auto head = allocator.Allocate(handle_size);
  auto middle = allocator.Allocate(handle_size);
  auto tail = allocator.Allocate(handle_size);
  ASSERT_NE(head, nullptr);
  ASSERT_NE(middle, nullptr);
  ASSERT_NE(tail, nullptr);
  middle.reset();

  const auto plans =
      allocator.CollectReleasePlans(/*require_event_ready=*/true);
  ASSERT_EQ(plans.partial_backings.size(), 1UL);
  auto owner_it = allocator.underlying_allocations_.FindByAddress(
      reinterpret_cast<VMMDevicePtr>(base));
  ASSERT_NE(owner_it, allocator.underlying_allocations_.end());
  auto owner = allocator.underlying_allocations_.Take(owner_it);
  EXPECT_THROW(
      underlying->ReleaseFreeHandleRanges(
          &owner,
          plans.partial_backings[0].ranges,
          [](std::vector<DecoratedAllocationPtr>*) {
            throw std::runtime_error("injected registry commit failure");
          }),
      std::runtime_error);
  ASSERT_NE(owner, nullptr);
  allocator.underlying_allocations_.Add(&owner);

  const std::vector<std::pair<VMMDevicePtr, size_t>> whole_range = {
      {reinterpret_cast<VMMDevicePtr>(base), 3UL * handle_size}};
  EXPECT_EQ(underlying->CollectMappedPages(whole_range, 0).size(), 3UL);
  const auto* middle_block = FindBlockByPtr(allocator, base + handle_size);
  ASSERT_NE(middle_block, nullptr);
  EXPECT_TRUE(middle_block->IsMappedFree());

  auto reused = allocator.Allocate(handle_size);
  ASSERT_NE(reused, nullptr);
  EXPECT_EQ(reused->ptr(), base + handle_size);

  head.reset();
  reused.reset();
  tail.reset();
  EXPECT_EQ(allocator.Release(phi::GPUPlace()), 3UL * handle_size);
  EXPECT_TRUE(allocator.all_blocks().empty());
}

TEST(VMMAutoGrowthBestFitAllocatorV2,
     PartialReleaseUnmapFailureRestoresEarlierRanges) {
  auto underlying = std::make_shared<FaultInjectingReleaseAllocator>();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);
  const size_t handle_size = underlying->handle_size();

  auto backing = allocator.Allocate(5UL * handle_size);
  ASSERT_NE(backing, nullptr);
  auto* base = reinterpret_cast<uint8_t*>(backing->ptr());
  backing.reset();

  std::vector<AllocationPtr> handles;
  for (size_t i = 0; i < 5; ++i) {
    handles.push_back(allocator.Allocate(handle_size));
    ASSERT_NE(handles.back(), nullptr);
  }
  handles[1].reset();
  handles[3].reset();
  underlying->FailUnmapCall(2);

  EXPECT_THROW(allocator.Release(phi::GPUPlace()),
               common::enforce::EnforceNotMet);

  const std::vector<std::pair<VMMDevicePtr, size_t>> whole_range = {
      {reinterpret_cast<VMMDevicePtr>(base), 5UL * handle_size}};
  EXPECT_EQ(underlying->CollectMappedPages(whole_range, 0).size(), 5UL);
  EXPECT_TRUE(FindBlockByPtr(allocator, base + handle_size)->IsMappedFree());
  EXPECT_TRUE(
      FindBlockByPtr(allocator, base + 3UL * handle_size)->IsMappedFree());

  auto reused_second = allocator.Allocate(handle_size);
  auto reused_fourth = allocator.Allocate(handle_size);
  ASSERT_NE(reused_second, nullptr);
  ASSERT_NE(reused_fourth, nullptr);
  EXPECT_EQ(reused_second->ptr(), base + handle_size);
  EXPECT_EQ(reused_fourth->ptr(), base + 3UL * handle_size);

  for (auto& handle : handles) {
    handle.reset();
  }
  reused_second.reset();
  reused_fourth.reset();
  EXPECT_EQ(allocator.Release(phi::GPUPlace()), 5UL * handle_size);
}

TEST(VMMAutoGrowthBestFitAllocatorV2,
     PartialReleaseDriverFailureNeverIndexesUnmappedVA) {
  auto underlying = std::make_shared<FaultInjectingReleaseAllocator>();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);
  const size_t handle_size = underlying->handle_size();

  auto backing = allocator.Allocate(3UL * handle_size);
  ASSERT_NE(backing, nullptr);
  auto* base = reinterpret_cast<uint8_t*>(backing->ptr());
  backing.reset();
  auto head = allocator.Allocate(handle_size);
  auto middle = allocator.Allocate(handle_size);
  auto tail = allocator.Allocate(handle_size);
  ASSERT_NE(head, nullptr);
  ASSERT_NE(middle, nullptr);
  ASSERT_NE(tail, nullptr);
  middle.reset();

  // The failed handle remains owned until the next release call.
  underlying->FailReleaseCalls(1);
  EXPECT_EQ(allocator.Release(phi::GPUPlace()), 0UL);
  const auto* middle_block = FindBlockByPtr(allocator, base + handle_size);
  ASSERT_NE(middle_block, nullptr);
  EXPECT_TRUE(middle_block->IsUnmappedFree());
  EXPECT_EQ(
      allocator.free_blocks_.count({middle_block->size_, middle_block->ptr_}),
      0UL);
  EXPECT_TRUE(underlying->IsRangeUnmapped(
      reinterpret_cast<VMMDevicePtr>(base + handle_size), handle_size));

  auto reused = allocator.Allocate(handle_size);
  ASSERT_NE(reused, nullptr);
  EXPECT_EQ(reused->ptr(), base + handle_size);
  EXPECT_EQ(allocator.Release(phi::GPUPlace()), handle_size);
  const std::vector<std::pair<VMMDevicePtr, size_t>> reused_range = {
      {reinterpret_cast<VMMDevicePtr>(base + handle_size), handle_size}};
  EXPECT_EQ(underlying->CollectMappedPages(reused_range, 0).size(), 1UL);

  head.reset();
  reused.reset();
  tail.reset();
  EXPECT_EQ(allocator.Release(phi::GPUPlace()), 3UL * handle_size);
}

TEST(VMMAutoGrowthBestFitAllocatorV2,
     WholeReleaseUnmapFailureRestoresBackingOwner) {
  auto underlying = std::make_shared<FaultInjectingReleaseAllocator>();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);
  const size_t handle_size = underlying->handle_size();

  auto allocation = allocator.Allocate(2UL * handle_size);
  ASSERT_NE(allocation, nullptr);
  auto* base = reinterpret_cast<uint8_t*>(allocation->ptr());
  allocation.reset();
  underlying->FailUnmapCall(1);

  EXPECT_THROW(allocator.Release(phi::GPUPlace()),
               common::enforce::EnforceNotMet);
  EXPECT_NE(allocator.underlying_allocations_.FindByAddress(
                reinterpret_cast<VMMDevicePtr>(base)),
            allocator.underlying_allocations_.end());
  const std::vector<std::pair<VMMDevicePtr, size_t>> whole_range = {
      {reinterpret_cast<VMMDevicePtr>(base), 2UL * handle_size}};
  EXPECT_EQ(underlying->CollectMappedPages(whole_range, 0).size(), 2UL);
  const auto* free_block = FindBlockByPtr(allocator, base);
  ASSERT_NE(free_block, nullptr);
  EXPECT_TRUE(free_block->IsMappedFree());

  auto reused = allocator.Allocate(2UL * handle_size);
  ASSERT_NE(reused, nullptr);
  EXPECT_EQ(reused->ptr(), base);
  reused.reset();
  EXPECT_EQ(allocator.Release(phi::GPUPlace()), 2UL * handle_size);
}

TEST(VMMAutoGrowthBestFitAllocatorV2,
     WholeReleaseReportsOnlyDriverReleasedBytes) {
  auto underlying = std::make_shared<FaultInjectingReleaseAllocator>();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);
  const size_t handle_size = underlying->handle_size();

  auto allocation = allocator.Allocate(handle_size);
  ASSERT_NE(allocation, nullptr);
  allocation.reset();

  // The VA can be retired, but empty_cache must not report physical memory as
  // released until the next maintenance call drains the retained handle.
  underlying->FailReleaseCalls(1);
  EXPECT_EQ(allocator.Release(phi::GPUPlace()), 0UL);
  EXPECT_TRUE(allocator.all_blocks().empty());
  EXPECT_TRUE(underlying->HasDeferredHandleReleases());

  const auto before_retry = underlying->GetReleaseDriverStats();
  EXPECT_EQ(allocator.Release(phi::GPUPlace()), handle_size);
  EXPECT_FALSE(underlying->HasDeferredHandleReleases());
  const auto after_retry = underlying->GetReleaseDriverStats();
  EXPECT_EQ(after_retry.allocation_count - before_retry.allocation_count, 1UL);
  EXPECT_EQ(after_retry.handle_count - before_retry.handle_count, 1UL);
  EXPECT_EQ(after_retry.released_bytes - before_retry.released_bytes,
            handle_size);
}

TEST(VMMAutoGrowthBestFitAllocatorV2,
     DestructorDrainsDeferredHandleWithoutThrowing) {
  auto underlying = std::make_shared<FaultInjectingReleaseAllocator>();
  const size_t handle_size = underlying->handle_size();
  auto allocation = underlying->Allocate(handle_size);
  ASSERT_NE(allocation, nullptr);

  underlying->FailReleaseCalls(1);
  allocation.reset();
  ASSERT_TRUE(underlying->HasDeferredHandleReleases());

  EXPECT_NO_THROW(underlying.reset());
}

TEST(VMMAutoGrowthBestFitAllocatorV2,
     DestructorSkipsDeferredDrainWhenDeviceSwitchFails) {
  int original_device = -1;
  int device_count = 0;
  ASSERT_EQ(cudaGetDevice(&original_device), cudaSuccess);
  ASSERT_EQ(cudaGetDeviceCount(&device_count), cudaSuccess);
  ASSERT_GT(device_count, 0);
  const int allocator_device = phi::GPUPlace().device;
  const int caller_device = device_count > 1
                                ? (allocator_device + 1) % device_count
                                : allocator_device;
  ASSERT_EQ(cudaSetDevice(caller_device), cudaSuccess);
  DEFINE_PADDLE_SCOPE_GUARD([&] { (void)cudaSetDevice(original_device); });

  auto underlying = std::make_shared<FaultInjectingReleaseAllocator>();
  const size_t handle_size = underlying->handle_size();
  auto allocation = underlying->Allocate(handle_size);
  ASSERT_NE(allocation, nullptr);

  underlying->FailReleaseCalls(1);
  allocation.reset();
  ASSERT_EQ(underlying->deferred_handle_releases_.size(), 1UL);
  auto deferred_handle = underlying->deferred_handle_releases_.front();
  const int handle_device = deferred_handle->device();
  ASSERT_EQ(handle_device, underlying->place_.device);

  underlying->place_ = phi::GPUPlace(device_count);
  EXPECT_NO_THROW(underlying.reset());
  cudaGetLastError();

  ASSERT_EQ(cudaSetDevice(handle_device), cudaSuccess);
  const auto release_status = platform::RecordedGpuMemRelease(
      deferred_handle->handle(), deferred_handle->size(), handle_device);
  const auto restore_status = cudaSetDevice(caller_device);
  EXPECT_EQ(release_status, CUDA_SUCCESS);
  EXPECT_EQ(restore_status, cudaSuccess);
}

TEST(VMMAutoGrowthBestFitAllocatorV2,
     DestructorSkipsTrackedReleaseWhenCudaContextIsUnavailable) {
  auto underlying = std::make_shared<FaultInjectingReleaseAllocator>();
  const size_t handle_size = underlying->handle_size();
  auto allocator = std::make_unique<VMMAutoGrowthBestFitAllocatorV2>(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);
  auto allocation = allocator->Allocate(handle_size);
  ASSERT_NE(allocation, nullptr);
  allocation.reset();

  ASSERT_NE(allocator->underlying_allocations_.begin(),
            allocator->underlying_allocations_.end());
  auto* tracked = static_cast<Allocation*>(
      allocator->underlying_allocations_.begin()->get());
  void* tracked_ptr = tracked->ptr();
  const auto layout = underlying->RequireHandleLayout(tracked);
  ASSERT_EQ(layout.size(), 1UL);

  underlying->FailGetCurrentDevice(cudaErrorInitializationError);
  EXPECT_NO_THROW(allocator.reset());

  HandleLayout ignored;
  EXPECT_FALSE(
      underlying->CollectAllocationHandleLayout(tracked_ptr, &ignored));

  underlying->FailGetCurrentDevice(cudaSuccess);
  EXPECT_NO_THROW(underlying->ReleaseMappedHandles(layout));
}

TEST(VMMAutoGrowthBestFitAllocatorV2, ReleaseRecordsLazyEventBeforeDeviceSync) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);
  const size_t handle_size = underlying->handle_size();

  auto backing = allocator.Allocate(3UL * handle_size);
  ASSERT_NE(backing, nullptr);
  backing.reset();
  auto head = allocator.Allocate(handle_size);
  auto middle = allocator.Allocate(handle_size);
  auto tail = allocator.Allocate(handle_size);
  ASSERT_NE(head, nullptr);
  ASSERT_NE(middle, nullptr);
  ASSERT_NE(tail, nullptr);

  cudaStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  BusyWaitKernel<<<1, 1, 0, stream>>>(500000000ULL);
  auto* remap_allocation = dynamic_cast<VMMRemapEventAllocation*>(middle.get());
  ASSERT_NE(remap_allocation, nullptr);
  ASSERT_TRUE(remap_allocation->SetVMMRemapEvent(stream, nullptr));
  middle.reset();

  EXPECT_EQ(allocator.Release(phi::GPUPlace()), handle_size);
  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  head.reset();
  tail.reset();
  EXPECT_EQ(allocator.Release(phi::GPUPlace()), 2UL * handle_size);
}

TEST(VMMAutoGrowthBestFitAllocatorV2, ReuseUnmappedFreeBlock) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);
  const size_t handle_size = underlying->handle_size();

  auto first = allocator.Allocate(handle_size);
  auto middle = allocator.Allocate(handle_size * 2);
  auto last = allocator.Allocate(handle_size);
  ASSERT_NE(first, nullptr);
  ASSERT_NE(middle, nullptr);
  ASSERT_NE(last, nullptr);

  auto* middle_ptr = middle->ptr();
  middle.reset();
  EXPECT_EQ(allocator.Release(phi::GPUPlace()), handle_size * 2);
  ASSERT_EQ(allocator.unmapped_free_blocks_.size(), 1UL);

  auto reused = allocator.Allocate(256UL);
  ASSERT_NE(reused, nullptr);
  EXPECT_EQ(reused->ptr(), middle_ptr);

  size_t active_count = 0;
  size_t mapped_free_bytes = 0;
  size_t unmapped_free_bytes = 0;
  for (const auto& block : allocator.all_blocks()) {
    if (block.IsActive()) {
      ++active_count;
    } else if (block.IsMappedFree()) {
      mapped_free_bytes += block.size_;
    } else if (block.IsUnmappedFree()) {
      unmapped_free_bytes += block.size_;
    }
  }
  EXPECT_EQ(active_count, 3UL);
  EXPECT_EQ(mapped_free_bytes, handle_size - 256UL);
  EXPECT_EQ(unmapped_free_bytes, handle_size);
}

TEST(VMMAutoGrowthBestFitAllocatorV2, ReplaceRangeSplitsFreeBlock) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);
  const size_t handle_size = underlying->handle_size();

  auto allocation = allocator.Allocate(handle_size * 3);
  ASSERT_NE(allocation, nullptr);
  auto* base = reinterpret_cast<uint8_t*>(allocation->ptr());
  allocation.reset();
  ASSERT_EQ(allocator.all_blocks().size(), 1UL);

  allocator.ReplaceRangeWithUnmappedFree(
      base + handle_size, handle_size, allocator.all_blocks_.begin());

  ASSERT_EQ(allocator.all_blocks().size(), 3UL);
  auto it = allocator.all_blocks().begin();
  EXPECT_TRUE(it->IsMappedFree());
  EXPECT_EQ(it->size_, handle_size);
  ++it;
  ASSERT_TRUE(it->IsUnmappedFree());
  EXPECT_EQ(it->ptr_, base + handle_size);
  EXPECT_EQ(it->size_, handle_size);
  ++it;
  EXPECT_TRUE(it->IsMappedFree());
  EXPECT_EQ(it->size_, handle_size);
  EXPECT_EQ(allocator.free_blocks_.size(), 2UL);
  EXPECT_EQ(allocator.unmapped_free_blocks_.size(), 1UL);
}

TEST(VMMAutoGrowthBestFitAllocatorV2, ReplaceRangeTrimsBoundaryBlocks) {
  const size_t handle_size = 2UL << 20;

  {
    auto underlying = CreateUnderlyingAllocator();
    VMMAutoGrowthBestFitAllocatorV2 allocator(
        underlying, 256, phi::GPUPlace(), PoolType::kLarge);

    auto allocation = allocator.Allocate(handle_size * 3);
    ASSERT_NE(allocation, nullptr);
    auto* base = reinterpret_cast<uint8_t*>(allocation->ptr());
    allocation.reset();

    allocator.ReplaceRangeWithUnmappedFree(
        base + handle_size, handle_size * 2, allocator.all_blocks_.begin());

    ASSERT_EQ(allocator.all_blocks().size(), 2UL);
    auto it = allocator.all_blocks().begin();
    EXPECT_TRUE(it->IsMappedFree());
    EXPECT_EQ(it->ptr_, base);
    EXPECT_EQ(it->size_, handle_size);
    ++it;
    EXPECT_TRUE(it->IsUnmappedFree());
    EXPECT_EQ(it->ptr_, base + handle_size);
    EXPECT_EQ(it->size_, handle_size * 2);
  }

  {
    auto underlying = CreateUnderlyingAllocator();
    VMMAutoGrowthBestFitAllocatorV2 allocator(
        underlying, 256, phi::GPUPlace(), PoolType::kLarge);

    auto allocation = allocator.Allocate(handle_size * 3);
    ASSERT_NE(allocation, nullptr);
    auto* base = reinterpret_cast<uint8_t*>(allocation->ptr());
    allocation.reset();

    allocator.ReplaceRangeWithUnmappedFree(
        base, handle_size * 2, allocator.all_blocks_.begin());

    ASSERT_EQ(allocator.all_blocks().size(), 2UL);
    auto it = allocator.all_blocks().begin();
    EXPECT_TRUE(it->IsUnmappedFree());
    EXPECT_EQ(it->ptr_, base);
    EXPECT_EQ(it->size_, handle_size * 2);
    ++it;
    EXPECT_TRUE(it->IsMappedFree());
    EXPECT_EQ(it->ptr_, base + handle_size * 2);
    EXPECT_EQ(it->size_, handle_size);
  }
}

TEST(VMMAutoGrowthBestFitAllocatorV2, ReplaceRangeBeforeSearchHint) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);
  const size_t handle_size = underlying->handle_size();

  auto allocation = allocator.Allocate(handle_size * 3);
  ASSERT_NE(allocation, nullptr);
  auto* base = reinterpret_cast<uint8_t*>(allocation->ptr());
  allocation.reset();
  ASSERT_EQ(allocator.all_blocks().size(), 1UL);

  // Release plans run in backing-base order, so a later range can lie before
  // the hint returned for an earlier one.
  auto hint = allocator.ReplaceRangeWithUnmappedFree(
      base + handle_size * 2, handle_size, allocator.all_blocks_.begin());
  ASSERT_EQ(hint->ptr_, base + handle_size * 2);
  allocator.ReplaceRangeWithUnmappedFree(base, handle_size, hint);

  ASSERT_EQ(allocator.all_blocks().size(), 3UL);
  auto it = allocator.all_blocks().begin();
  EXPECT_TRUE(it->IsUnmappedFree());
  EXPECT_EQ(it->ptr_, base);
  EXPECT_EQ(it->size_, handle_size);
  ++it;
  EXPECT_TRUE(it->IsMappedFree());
  EXPECT_EQ(it->ptr_, base + handle_size);
  EXPECT_EQ(it->size_, handle_size);
  ++it;
  EXPECT_TRUE(it->IsUnmappedFree());
  EXPECT_EQ(it->ptr_, base + handle_size * 2);
  EXPECT_EQ(it->size_, handle_size);
  EXPECT_EQ(allocator.free_blocks_.size(), 1UL);
  EXPECT_EQ(allocator.unmapped_free_blocks_.size(), 2UL);
}

TEST(VMMAutoGrowthBestFitAllocatorV2, ReleaseWaitsBeforeUnmappingBacking) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  auto allocation = allocator.Allocate(underlying->handle_size());
  ASSERT_NE(allocation, nullptr);
  auto* ptr = reinterpret_cast<uint8_t*>(allocation->ptr());

  DelayedStoreKernel<<<1, 1>>>(ptr, 20000000ULL);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);

  allocation.reset();
  EXPECT_EQ(allocator.Release(phi::GPUPlace()), underlying->handle_size());
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

TEST(VMMAutoGrowthBestFitAllocatorV2, IPCExportAllowsRelease) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  auto allocation = allocator.Allocate(underlying->handle_size() * 2);
  ASSERT_NE(allocation, nullptr);
  auto* ptr = allocation->ptr();
  const size_t tail_after_first_alloc = underlying->tail_offset();
  auto* tensor_ptr = reinterpret_cast<uint8_t*>(ptr) + 128UL;
  const size_t tensor_size = underlying->handle_size() - 128UL + 2048UL;

  std::vector<BlockPart> parts;
  ASSERT_TRUE(allocator.CollectTensorParts(tensor_ptr, tensor_size, &parts));
  ASSERT_EQ(parts.size(), 2UL);
  EXPECT_EQ(parts[0].chunk_rel_off, 128UL);
  EXPECT_EQ(parts[0].len, underlying->handle_size() - 128UL);
  EXPECT_EQ(parts[1].chunk_rel_off, 0UL);
  EXPECT_EQ(parts[1].len, 2048UL);

  EXPECT_EQ(parts[0].chunk->base, reinterpret_cast<VMMDevicePtr>(ptr));
  EXPECT_EQ(parts[0].chunk->size, underlying->handle_size());
  EXPECT_EQ(parts[1].chunk->base,
            reinterpret_cast<VMMDevicePtr>(ptr) + underlying->handle_size());
  std::vector<std::pair<VMMDevicePtr, size_t>> exported_ranges = {
      {reinterpret_cast<VMMDevicePtr>(ptr), underlying->handle_size() * 2}};
  EXPECT_TRUE(
      underlying
          ->CollectMappedPages(exported_ranges, underlying->handle_size() * 2)
          .empty());

  allocation.reset();
  ASSERT_EQ(allocator.all_blocks().size(), 1UL);
  EXPECT_TRUE(allocator.all_blocks().front().IsFree());
  EXPECT_TRUE(underlying->HasIPCExportedRange(
      reinterpret_cast<VMMDevicePtr>(ptr), underlying->handle_size() * 2));
  ExpectIndexedFreeStats(
      &allocator, underlying->handle_size() * 2, underlying->handle_size() * 2);

  auto released = allocator.Release(phi::GPUPlace());
  EXPECT_EQ(released, underlying->handle_size() * 2);
  EXPECT_TRUE(allocator.all_blocks().empty());
  EXPECT_EQ(underlying->tail_offset(), 0UL);
  EXPECT_FALSE(underlying->HasIPCExportedRange(
      reinterpret_cast<VMMDevicePtr>(ptr), underlying->handle_size() * 2));

  auto remapped = allocator.RemapForAllocation(phi::GPUPlace(),
                                               underlying->handle_size() * 2);
  EXPECT_EQ(remapped, 0UL);

  auto next = allocator.Allocate(underlying->handle_size() * 2);
  ASSERT_NE(next, nullptr);
  EXPECT_EQ(next->ptr(), ptr);
  EXPECT_EQ(underlying->tail_offset(), tail_after_first_alloc);
}

TEST(VMMAutoGrowthBestFitAllocatorV2, CollectTensorPartsRejectsFreeRange) {
  ScopedVLogLevel vlog_guard(8);
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  auto allocation = allocator.Allocate(underlying->handle_size());
  ASSERT_NE(allocation, nullptr);
  auto* ptr = allocation->ptr();
  allocation.reset();

  std::vector<BlockPart> parts;
  EXPECT_FALSE(
      allocator.CollectTensorParts(ptr, underlying->handle_size(), &parts));
  EXPECT_TRUE(parts.empty());
}

TEST(VMMAutoGrowthBestFitAllocatorV2, IPCExportAllowsNeighborRelease) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  auto exported = allocator.Allocate(underlying->handle_size());
  auto regular = allocator.Allocate(underlying->handle_size());
  ASSERT_NE(exported, nullptr);
  ASSERT_NE(regular, nullptr);
  auto* exported_ptr = exported->ptr();

  std::vector<BlockPart> parts;
  ASSERT_TRUE(allocator.CollectTensorParts(
      exported_ptr, underlying->handle_size(), &parts));

  regular.reset();
  ASSERT_EQ(allocator.all_blocks().size(), 2UL);
  ExpectIndexedFreeStats(
      &allocator, underlying->handle_size(), underlying->handle_size());

  exported.reset();
  ASSERT_EQ(allocator.all_blocks().size(), 1UL);
  EXPECT_TRUE(allocator.all_blocks().front().IsFree());
  EXPECT_TRUE(underlying->HasIPCExportedRange(
      reinterpret_cast<VMMDevicePtr>(exported_ptr), underlying->handle_size()));
  EXPECT_EQ(allocator.all_blocks().front().size_,
            underlying->handle_size() * 2);
  ExpectIndexedFreeStats(
      &allocator, underlying->handle_size() * 2, underlying->handle_size() * 2);

  auto released = allocator.Release(phi::GPUPlace());
  EXPECT_EQ(released, underlying->handle_size() * 2);
  EXPECT_TRUE(allocator.all_blocks().empty());
  EXPECT_EQ(underlying->tail_offset(), 0UL);
  EXPECT_FALSE(underlying->HasIPCExportedRange(
      reinterpret_cast<VMMDevicePtr>(exported_ptr), underlying->handle_size()));

  auto next = allocator.Allocate(underlying->handle_size());
  ASSERT_NE(next, nullptr);
  EXPECT_EQ(next->ptr(), exported_ptr);
  EXPECT_EQ(underlying->tail_offset(), underlying->handle_size());
}

TEST(VMMAutoGrowthBestFitAllocatorV2, IPCPinAllowsNeighborCompact) {
  ScopedVLogLevel vlog_guard(4);
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  auto exported = allocator.Allocate(underlying->handle_size());
  auto regular = allocator.Allocate(underlying->handle_size());
  auto anchor = allocator.Allocate(underlying->handle_size());
  ASSERT_NE(exported, nullptr);
  ASSERT_NE(regular, nullptr);
  ASSERT_NE(anchor, nullptr);
  auto* exported_ptr = exported->ptr();
  auto* regular_ptr = regular->ptr();

  std::vector<BlockPart> parts;
  ASSERT_TRUE(allocator.CollectTensorParts(
      exported_ptr, underlying->handle_size(), &parts));

  MarkRemapSafeForTest(regular.get());
  MarkRemapSafeForTest(exported.get());
  regular.reset();
  exported.reset();
  ASSERT_EQ(allocator.all_blocks().size(), 2UL);
  EXPECT_TRUE(allocator.all_blocks().front().IsFree());
  EXPECT_TRUE(underlying->HasIPCExportedRange(
      reinterpret_cast<VMMDevicePtr>(exported_ptr), underlying->handle_size()));
  EXPECT_EQ(allocator.all_blocks().front().size_,
            underlying->handle_size() * 2);
  ExpectIndexedFreeStats(
      &allocator, underlying->handle_size() * 2, underlying->handle_size() * 2);

  auto remapped = allocator.RemapForAllocation(phi::GPUPlace(),
                                               underlying->handle_size() * 3);
  EXPECT_EQ(remapped, underlying->handle_size());

  const auto* exported_block = FindBlockByPtr(allocator, exported_ptr);
  ASSERT_NE(exported_block, nullptr);
  EXPECT_TRUE(exported_block->IsFree());
  EXPECT_EQ(exported_block->size_, underlying->handle_size());
  EXPECT_TRUE(underlying->HasIPCExportedRange(
      reinterpret_cast<VMMDevicePtr>(exported_ptr), underlying->handle_size()));

  const auto* regular_block = FindBlockByPtr(allocator, regular_ptr);
  ASSERT_NE(regular_block, nullptr);
  EXPECT_TRUE(regular_block->IsUnmappedFree());
  EXPECT_EQ(regular_block->size_, underlying->handle_size());
}

TEST(VMMAutoGrowthBestFitAllocatorV2, CompactMergesUnmappedSources) {
  ScopedVLogLevel vlog_guard(4);
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  auto first = allocator.Allocate(underlying->handle_size());
  auto second = allocator.Allocate(underlying->handle_size());
  auto anchor = allocator.Allocate(underlying->handle_size());
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  ASSERT_NE(anchor, nullptr);
  auto* first_ptr = first->ptr();
  auto* second_ptr = second->ptr();

  MarkRemapSafeForTest(first.get());
  first.reset();
  auto first_compacted = allocator.Compact(phi::GPUPlace());
  EXPECT_EQ(first_compacted, underlying->handle_size());

  auto first_block = allocator.all_blocks().begin();
  ASSERT_NE(first_block, allocator.all_blocks().end());
  ASSERT_TRUE(first_block->IsUnmappedFree());
  EXPECT_EQ(first_block->ptr_, first_ptr);
  EXPECT_EQ(first_block->size_, underlying->handle_size());

  MarkRemapSafeForTest(second.get());
  second.reset();
  auto second_compacted = allocator.Compact(phi::GPUPlace());
  // The previous compacted tail mapped-free block is a valid source again
  // after its BackingMap meta is refreshed to the destination layout. This
  // call may therefore remap more than only the newly freed second block.
  EXPECT_GE(second_compacted, underlying->handle_size());
  EXPECT_EQ(second_compacted % underlying->handle_size(), 0UL);

  first_block = allocator.all_blocks().begin();
  ASSERT_NE(first_block, allocator.all_blocks().end());
  ASSERT_TRUE(first_block->IsUnmappedFree());
  EXPECT_EQ(first_block->ptr_, first_ptr);
  EXPECT_EQ(first_block->size_, underlying->handle_size() * 2);

  auto next = std::next(first_block);
  ASSERT_NE(next, allocator.all_blocks().end());
  EXPECT_FALSE(next->IsUnmappedFree());
  EXPECT_EQ(reinterpret_cast<uint8_t*>(first_ptr) + underlying->handle_size(),
            second_ptr);
}

TEST(VMMAutoGrowthBestFitAllocatorV2, CompactSkipsPartialFreeHandle) {
  ScopedVLogLevel vlog_guard(4);
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  auto allocation = allocator.Allocate(256UL);
  ASSERT_NE(allocation, nullptr);

  ASSERT_EQ(allocator.all_blocks().size(), 2UL);
  VMMRemapAttemptResult attempt_result;
  const size_t remapped = allocator.RemapForAllocation(
      phi::GPUPlace(), 0, nullptr, &attempt_result);
  EXPECT_EQ(remapped, 0UL);
  EXPECT_EQ(attempt_result.status, VMMRemapAttemptStatus::kNoMovableMemory);

  ASSERT_EQ(allocator.all_blocks().size(), 2UL);
  auto it = allocator.all_blocks().begin();
  ASSERT_EQ(it->type_, BlockType::kActive);
  ++it;
  ASSERT_EQ(it->type_, BlockType::kFree);
  EXPECT_EQ(it->ptr_,
            reinterpret_cast<uint8_t*>(allocation->ptr()) + allocation->size());
  EXPECT_EQ(it->size_, underlying->handle_size() - 256UL);
  ExpectBlockView(*it);
}

TEST(VMMAutoGrowthBestFitAllocatorV2, CompactSkipsMappedFreeTail) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  auto allocation = allocator.Allocate(underlying->handle_size());
  ASSERT_NE(allocation, nullptr);
  MarkRemapSafeForTest(allocation.get());
  allocation.reset();

  const size_t tail_offset = underlying->tail_offset();
  EXPECT_EQ(allocator.Compact(phi::GPUPlace()), 0UL);
  EXPECT_EQ(underlying->tail_offset(), tail_offset);
}

TEST(VMMAutoGrowthBestFitAllocatorV2, CompactRollsBackCommitException) {
  ScopedVLogLevel vlog_guard(4);
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);
  const size_t handle_size = underlying->handle_size();

  auto first = allocator.Allocate(handle_size);
  auto middle = allocator.Allocate(handle_size);
  auto separator = allocator.Allocate(handle_size);
  auto last = allocator.Allocate(handle_size);
  ASSERT_NE(first, nullptr);
  ASSERT_NE(middle, nullptr);
  ASSERT_NE(separator, nullptr);
  ASSERT_NE(last, nullptr);
  MarkRemapSafeForTest(middle.get());
  auto* middle_ptr = middle->ptr();
  auto* last_ptr = last->ptr();
  middle.reset();
  last.reset();

  auto source_pages = underlying->CollectRemapSourcePages(
      {{reinterpret_cast<VMMDevicePtr>(middle_ptr), handle_size}}, handle_size);
  ASSERT_EQ(source_pages.size(), 1UL);
  const VMMDevicePtr destination_va =
      underlying->virtual_mem_base() + underlying->tail_offset();
  const size_t tail_offset = underlying->tail_offset();

  FreeBlockRemapCompactor compactor(
      underlying, PoolType::kLarge, [](std::vector<DecoratedAllocationPtr>*) {
        throw std::runtime_error("injected compact commit failure");
      });
  EXPECT_THROW(
      compactor.Compact(&allocator.all_blocks_, handle_size, source_pages),
      std::runtime_error);

  EXPECT_EQ(underlying->tail_offset(), tail_offset);
  EXPECT_TRUE(underlying->IsRangeUnmapped(destination_va, handle_size));
  for (const auto& block : allocator.all_blocks()) {
    EXPECT_FALSE(block.ContainsVARange(destination_va, handle_size));
  }
  allocator.RebuildFreeBlockIndex();
  ASSERT_EQ(allocator.free_blocks_.size(), 2UL);
  EXPECT_TRUE(allocator.unmapped_free_blocks_.empty());
  const auto* restored_source = FindBlockByPtr(allocator, middle_ptr);
  ASSERT_NE(restored_source, nullptr);
  EXPECT_TRUE(restored_source->IsMappedFree());
  const auto* original_tail = FindBlockByPtr(allocator, last_ptr);
  ASSERT_NE(original_tail, nullptr);
  EXPECT_TRUE(original_tail->IsMappedFree());
  EXPECT_EQ(original_tail->size_, handle_size);

  auto reused = allocator.Allocate(handle_size);
  ASSERT_NE(reused, nullptr);
  EXPECT_EQ(reused->ptr(), middle_ptr);
}

TEST(VMMAutoGrowthBestFitAllocatorV2,
     CompactRestoresUnmappedGapAfterCommitException) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);
  const size_t handle_size = underlying->handle_size();

  auto source = allocator.Allocate(handle_size);
  auto gap = allocator.Allocate(handle_size);
  auto anchor = allocator.Allocate(handle_size);
  ASSERT_NE(source, nullptr);
  ASSERT_NE(gap, nullptr);
  ASSERT_NE(anchor, nullptr);
  auto* source_ptr = source->ptr();
  auto* gap_ptr = gap->ptr();

  gap.reset();
  ASSERT_EQ(allocator.Release(phi::GPUPlace()), handle_size);
  MarkRemapSafeForTest(source.get());
  source.reset();

  auto source_pages = underlying->CollectRemapSourcePages(
      {{reinterpret_cast<VMMDevicePtr>(source_ptr), handle_size}}, handle_size);
  ASSERT_EQ(source_pages.size(), 1UL);

  const VMMDevicePtr terminal_va = underlying->virtual_mem_base() +
                                   underlying->virtual_mem_size() - handle_size;
  allocator.all_blocks_.push_back(
      BlockV2::MakeMappedBlock(BlockType::kActive,
                               reinterpret_cast<void*>(terminal_va),
                               handle_size,
                               PoolType::kLarge));

  FreeBlockRemapCompactor compactor(
      underlying, PoolType::kLarge, [](std::vector<DecoratedAllocationPtr>*) {
        throw std::runtime_error("injected compact commit failure");
      });
  EXPECT_THROW(
      compactor.Compact(&allocator.all_blocks_, handle_size, source_pages),
      std::runtime_error);

  EXPECT_TRUE(underlying->IsRangeUnmapped(
      reinterpret_cast<VMMDevicePtr>(gap_ptr), handle_size));
  const auto* restored_gap = FindBlockByPtr(allocator, gap_ptr);
  ASSERT_NE(restored_gap, nullptr);
  EXPECT_TRUE(restored_gap->IsUnmappedFree());
  const auto* restored_source = FindBlockByPtr(allocator, source_ptr);
  ASSERT_NE(restored_source, nullptr);
  EXPECT_TRUE(restored_source->IsMappedFree());

  allocator.RebuildFreeBlockIndex();
  ASSERT_EQ(allocator.free_blocks_.size(), 1UL);
  ASSERT_EQ(allocator.unmapped_free_blocks_.size(), 1UL);
  EXPECT_EQ(allocator.free_blocks_.begin()->second->ptr_, source_ptr);
  EXPECT_EQ(allocator.unmapped_free_blocks_.begin()->second->ptr_, gap_ptr);
}

TEST(VMMAutoGrowthBestFitAllocatorV2, BoundedCompactSkipsLargeFreeBlock) {
  ScopedVLogLevel vlog_guard(4);
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  const size_t handle_size = underlying->handle_size();
  auto allocation = allocator.Allocate(handle_size);
  ASSERT_NE(allocation, nullptr);
  allocation.reset();

  EXPECT_EQ(allocator.RemapForAllocation(phi::GPUPlace(), handle_size), 0UL);
  ASSERT_EQ(allocator.all_blocks().size(), 1UL);
  EXPECT_TRUE(allocator.all_blocks().front().IsMappedFree());
}

TEST(VMMAutoGrowthBestFitAllocatorV2, BoundedCompactSkipsTailOnlyFree) {
  ScopedVLogLevel vlog_guard(4);
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  const size_t handle_size = underlying->handle_size();
  auto active = allocator.Allocate(handle_size);
  auto tail = allocator.Allocate(handle_size);
  ASSERT_NE(active, nullptr);
  ASSERT_NE(tail, nullptr);
  tail.reset();

  EXPECT_EQ(allocator.RemapForAllocation(phi::GPUPlace(), handle_size + 1UL),
            0UL);
  ASSERT_EQ(allocator.all_blocks().size(), 2UL);
  EXPECT_TRUE(allocator.all_blocks().back().IsMappedFree());
  EXPECT_EQ(allocator.all_blocks().back().size_, handle_size);
}

TEST(VMMAutoGrowthBestFitAllocatorV2, BoundedCompactSkipsInsufficientSource) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  auto first = allocator.Allocate(underlying->handle_size());
  auto second = allocator.Allocate(underlying->handle_size());
  auto separator = allocator.Allocate(underlying->handle_size());
  auto third = allocator.Allocate(underlying->handle_size());
  auto fourth = allocator.Allocate(underlying->handle_size());
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  ASSERT_NE(separator, nullptr);
  ASSERT_NE(third, nullptr);
  ASSERT_NE(fourth, nullptr);

  second.reset();
  third.reset();
  auto partial = allocator.Allocate(256UL);
  ASSERT_NE(partial, nullptr);
  const size_t block_count_before = allocator.all_blocks().size();
  const size_t requested_size = underlying->handle_size() + 1UL;

  const size_t remapped =
      allocator.RemapForAllocation(phi::GPUPlace(), requested_size);
  EXPECT_EQ(remapped, 0UL);
  EXPECT_EQ(allocator.all_blocks().size(), block_count_before);
  for (const auto& block : allocator.all_blocks()) {
    EXPECT_FALSE(block.IsUnmappedFree());
  }
}

TEST(VMMAutoGrowthBestFitAllocatorV2, BoundedCompactUsesDriverTopUp) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  const size_t handle_size = underlying->handle_size();
  auto first = allocator.Allocate(handle_size);
  auto movable = allocator.Allocate(handle_size);
  auto tail_guard = allocator.Allocate(handle_size);
  ASSERT_NE(first, nullptr);
  ASSERT_NE(movable, nullptr);
  ASSERT_NE(tail_guard, nullptr);

  auto* movable_ptr = movable->ptr();
  MarkRemapSafeForTest(movable.get());
  movable.reset();

  const size_t requested_size = 3UL * handle_size;
  const size_t remapped =
      allocator.RemapForAllocation(phi::GPUPlace(), requested_size);
  EXPECT_EQ(remapped, handle_size);

  bool found_old_source = false;
  bool found_tail_free = false;
  for (const auto& block : allocator.all_blocks()) {
    if (block.ptr_ == movable_ptr) {
      found_old_source = true;
      EXPECT_TRUE(block.IsUnmappedFree());
      EXPECT_EQ(block.size_, handle_size);
    }
    if (block.IsMappedFree() && block.ptr_ != movable_ptr) {
      found_tail_free = true;
      EXPECT_EQ(block.size_, handle_size);
    }
  }
  EXPECT_TRUE(found_old_source);
  EXPECT_TRUE(found_tail_free);
}

TEST(VMMAutoGrowthBestFitAllocatorV2,
     BoundedCompactReportsInsufficientDriverTopUp) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  const size_t handle_size = underlying->handle_size();
  auto movable = allocator.Allocate(handle_size);
  auto tail_guard = allocator.Allocate(handle_size);
  ASSERT_NE(movable, nullptr);
  ASSERT_NE(tail_guard, nullptr);
  MarkRemapSafeForTest(movable.get());
  movable.reset();

  VMMRemapAttemptResult attempt_result;
  EXPECT_EQ(allocator.RemapForAllocation(phi::GPUPlace(),
                                         underlying->virtual_mem_size(),
                                         nullptr,
                                         &attempt_result),
            0UL);
  EXPECT_EQ(attempt_result.status,
            VMMRemapAttemptStatus::kInsufficientMovableMemory);
  EXPECT_EQ(attempt_result.movable_bytes, handle_size);
  EXPECT_GT(attempt_result.required_bytes, handle_size);
  EXPECT_EQ(CountBlocksOfType(allocator, BlockType::kUnmappedFree), 0UL);
}

TEST(VMMAutoGrowthBestFitAllocatorV2, BoundedCompactUsesFailedGrowProgress) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  const size_t handle_size = underlying->handle_size();
  auto movable = allocator.Allocate(handle_size);
  auto tail_guard = allocator.Allocate(handle_size);
  ASSERT_NE(movable, nullptr);
  ASSERT_NE(tail_guard, nullptr);

  MarkRemapSafeForTest(movable.get());
  movable.reset();

  const size_t requested_size = 3UL * handle_size;
  VMMGrowOOMInfo grow_oom{/*requested_handles=*/3,
                          /*created_handles=*/1,
                          handle_size,
                          /*device=*/0,
                          PoolType::kLarge};

  // Two handles are required, but only one source handle is ready. Partial
  // remap cannot make this failed grow succeed, so it must not mutate blocks.
  VMMRemapAttemptResult attempt_result;
  EXPECT_EQ(allocator.RemapForAllocation(
                phi::GPUPlace(), requested_size, &grow_oom, &attempt_result),
            0UL);
  EXPECT_EQ(attempt_result.status,
            VMMRemapAttemptStatus::kInsufficientMovableMemory);
  EXPECT_EQ(attempt_result.movable_bytes, handle_size);
  EXPECT_EQ(attempt_result.required_bytes, 2UL * handle_size);
  EXPECT_EQ(CountBlocksOfType(allocator, BlockType::kUnmappedFree), 0UL);

  // The same grow had capacity for two handles, so moving exactly one existing
  // handle is sufficient to reduce the retry grow from three handles to two.
  grow_oom.created_handles = 2;
  EXPECT_EQ(allocator.RemapForAllocation(
                phi::GPUPlace(), requested_size, &grow_oom, &attempt_result),
            handle_size);
  EXPECT_EQ(attempt_result.status, VMMRemapAttemptStatus::kAttempted);
  EXPECT_EQ(CountBlocksOfType(allocator, BlockType::kUnmappedFree), 1UL);
}

TEST(VMMAutoGrowthBestFitAllocatorV2,
     BoundedCompactIgnoresMismatchedGrowProgress) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  const size_t handle_size = underlying->handle_size();
  auto movable = allocator.Allocate(handle_size);
  auto tail_guard = allocator.Allocate(handle_size);
  ASSERT_NE(movable, nullptr);
  ASSERT_NE(tail_guard, nullptr);

  MarkRemapSafeForTest(movable.get());
  movable.reset();

  // This snapshot describes another pool. It must not affect this request;
  // the normal driver-memory fallback still permits the one-handle remap.
  const VMMGrowOOMInfo mismatched_grow_oom{/*requested_handles=*/3,
                                           /*created_handles=*/1,
                                           handle_size,
                                           /*device=*/0,
                                           PoolType::kSmall};
  EXPECT_EQ(allocator.RemapForAllocation(
                phi::GPUPlace(), 3UL * handle_size, &mismatched_grow_oom),
            handle_size);
}

TEST(VMMAutoGrowthBestFitAllocatorV2, BoundedCompactCountsTailFree) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  const size_t handle_size = underlying->handle_size();
  auto unmapped_first = allocator.Allocate(handle_size);
  auto unmapped_second = allocator.Allocate(handle_size);
  auto separator = allocator.Allocate(handle_size);
  auto movable = allocator.Allocate(handle_size);
  auto tail_guard = allocator.Allocate(handle_size);
  ASSERT_NE(unmapped_first, nullptr);
  ASSERT_NE(unmapped_second, nullptr);
  ASSERT_NE(separator, nullptr);
  ASSERT_NE(movable, nullptr);
  ASSERT_NE(tail_guard, nullptr);

  auto* unmapped_ptr = unmapped_first->ptr();
  MarkRemapSafeForTest(unmapped_first.get());
  MarkRemapSafeForTest(unmapped_second.get());
  unmapped_first.reset();
  unmapped_second.reset();
  ASSERT_EQ(allocator.Compact(phi::GPUPlace()), 2UL * handle_size);

  MarkRemapSafeForTest(movable.get());
  movable.reset();
  const size_t requested_size = 2UL * handle_size + 1UL;
  const size_t remapped =
      allocator.RemapForAllocation(phi::GPUPlace(), requested_size);
  // The existing 2-handle tail free range already contributes to this
  // 3-handle aligned request. Only the one-handle non-tail gap must move.
  EXPECT_EQ(remapped, handle_size);

  bool found_unmapped_range = false;
  bool found_movable_source = false;
  for (const auto& block : allocator.all_blocks()) {
    if (block.ptr_ == unmapped_ptr) {
      found_unmapped_range = true;
      EXPECT_TRUE(block.IsUnmappedFree());
      EXPECT_EQ(block.size_, 2UL * handle_size);
    }
    if (block.IsUnmappedFree() && block.size_ == handle_size &&
        block.ptr_ != unmapped_ptr) {
      found_movable_source = true;
    }
  }
  EXPECT_TRUE(found_unmapped_range);
  EXPECT_TRUE(found_movable_source);

  auto recovered = allocator.Allocate(requested_size);
  ASSERT_NE(recovered, nullptr);
}

TEST(VMMAutoGrowthBestFitAllocatorV2, ExplicitCompactAll) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  auto first = allocator.Allocate(underlying->handle_size());
  auto second = allocator.Allocate(underlying->handle_size());
  auto separator = allocator.Allocate(underlying->handle_size());
  auto third = allocator.Allocate(underlying->handle_size());
  auto fourth = allocator.Allocate(underlying->handle_size());
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  ASSERT_NE(separator, nullptr);
  ASSERT_NE(third, nullptr);
  ASSERT_NE(fourth, nullptr);

  auto* third_ptr = third->ptr();
  MarkRemapSafeForTest(second.get());
  MarkRemapSafeForTest(third.get());
  second.reset();
  third.reset();
  auto partial = allocator.Allocate(256UL);
  ASSERT_NE(partial, nullptr);

  const size_t remapped = allocator.Compact(phi::GPUPlace());

  EXPECT_EQ(remapped, underlying->handle_size());
  bool found_third_unmapped = false;
  for (const auto& block : allocator.all_blocks()) {
    if (block.ptr_ == third_ptr) {
      found_third_unmapped = block.IsUnmappedFree();
      EXPECT_EQ(block.size_, underlying->handle_size());
    }
  }
  EXPECT_TRUE(found_third_unmapped);
}

TEST(VMMAutoGrowthBestFitAllocatorV2, CompactSkipsBackingMapPendingEvent) {
  ScopedVLogLevel vlog_guard(4);
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  auto allocation = allocator.Allocate(underlying->handle_size());
  auto tail_guard = allocator.Allocate(underlying->handle_size());
  ASSERT_NE(allocation, nullptr);
  ASSERT_NE(tail_guard, nullptr);

  gpuStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  BusyWaitKernel<<<1, 1, 0, stream>>>(500000000ULL);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);

  gpuEvent_t event;
  ASSERT_EQ(cudaEventCreateWithFlags(&event, cudaEventDisableTiming),
            cudaSuccess);
  ASSERT_EQ(cudaEventRecord(event, stream), cudaSuccess);
  auto guard = std::make_shared<CUDAEventGuard>(event);
  auto* remap_allocation =
      dynamic_cast<VMMRemapEventAllocation*>(allocation.get());
  ASSERT_NE(remap_allocation, nullptr);
  ASSERT_TRUE(remap_allocation->SetVMMRemapEvent(stream, guard));

  allocation.reset();
  EXPECT_EQ(allocator.Compact(phi::GPUPlace()), 0UL);

  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  EXPECT_EQ(allocator.Compact(phi::GPUPlace()), underlying->handle_size());

  ASSERT_EQ(allocator.all_blocks().size(), 3UL);
  auto it = allocator.all_blocks().begin();
  ASSERT_EQ(it->type_, BlockType::kUnmappedFree);
  ++it;
  ASSERT_EQ(it->type_, BlockType::kActive);
  ++it;
  ASSERT_EQ(it->type_, BlockType::kFree);
  EXPECT_EQ(it->size_, underlying->handle_size());
  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(VMMAutoGrowthBestFitAllocatorV2, CompactSkipsPendingOwningStream) {
  ScopedVLogLevel vlog_guard(4);
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  auto allocation = allocator.Allocate(underlying->handle_size());
  auto tail_guard = allocator.Allocate(underlying->handle_size());
  ASSERT_NE(allocation, nullptr);
  ASSERT_NE(tail_guard, nullptr);

  gpuStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  BusyWaitKernel<<<1, 1, 0, stream>>>(500000000ULL);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);

  auto* remap_allocation =
      dynamic_cast<VMMRemapEventAllocation*>(allocation.get());
  ASSERT_NE(remap_allocation, nullptr);
  ASSERT_TRUE(remap_allocation->SetVMMRemapEvent(stream, nullptr));

  allocation.reset();
  EXPECT_EQ(allocator.Compact(phi::GPUPlace()), 0UL);

  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  EXPECT_EQ(allocator.Compact(phi::GPUPlace()), underlying->handle_size());

  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(VMMAutoGrowthBestFitAllocatorV2, OOMRemapSkipsPendingOwningStreamEvents) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  auto first = allocator.Allocate(underlying->handle_size());
  auto separator = allocator.Allocate(underlying->handle_size());
  auto second = allocator.Allocate(underlying->handle_size());
  auto tail_guard = allocator.Allocate(underlying->handle_size());
  ASSERT_NE(first, nullptr);
  ASSERT_NE(separator, nullptr);
  ASSERT_NE(second, nullptr);
  ASSERT_NE(tail_guard, nullptr);

  gpuStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  BusyWaitKernel<<<1, 1, 0, stream>>>(500000000ULL);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);

  auto* first_remap = dynamic_cast<VMMRemapEventAllocation*>(first.get());
  auto* second_remap = dynamic_cast<VMMRemapEventAllocation*>(second.get());
  ASSERT_NE(first_remap, nullptr);
  ASSERT_NE(second_remap, nullptr);
  ASSERT_TRUE(first_remap->SetVMMRemapEvent(stream, nullptr));
  ASSERT_TRUE(second_remap->SetVMMRemapEvent(stream, nullptr));
  first.reset();
  second.reset();

  EXPECT_EQ(allocator.RemapForAllocation(phi::GPUPlace(),
                                         2UL * underlying->handle_size()),
            0UL);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  EXPECT_EQ(allocator.RemapForAllocation(phi::GPUPlace(),
                                         2UL * underlying->handle_size()),
            2UL * underlying->handle_size());
  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(VMMAutoGrowthBestFitAllocatorV2,
     BoundedRemapSkipsPendingBlockAndUsesLaterReadyBlock) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);
  const size_t handle_size = underlying->handle_size();

  auto pending = allocator.Allocate(handle_size);
  auto separator = allocator.Allocate(handle_size);
  auto ready = allocator.Allocate(handle_size);
  auto tail_active = allocator.Allocate(256UL);
  ASSERT_NE(pending, nullptr);
  ASSERT_NE(separator, nullptr);
  ASSERT_NE(ready, nullptr);
  ASSERT_NE(tail_active, nullptr);

  gpuStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  BusyWaitKernel<<<1, 1, 0, stream>>>(500000000ULL);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);

  auto* pending_remap = dynamic_cast<VMMRemapEventAllocation*>(pending.get());
  ASSERT_NE(pending_remap, nullptr);
  ASSERT_TRUE(pending_remap->SetVMMRemapEvent(stream, nullptr));
  MarkRemapSafeForTest(ready.get());
  pending.reset();
  ready.reset();

  // The partial tail leaves a 256-byte deficit beyond one handle. Rounded to
  // backing granularity, bounded remap needs one source page. The earlier
  // pending block must not consume that page budget before the later ready
  // block is considered.
  EXPECT_EQ(allocator.RemapForAllocation(phi::GPUPlace(), handle_size + 256UL),
            handle_size);

  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(VMMAutoGrowthBestFitAllocatorV2, CompactUsesBlockListTailPlacement) {
  ScopedVLogLevel vlog_guard(4);
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  auto first = allocator.Allocate(underlying->handle_size());
  auto middle = allocator.Allocate(underlying->handle_size());
  auto last = allocator.Allocate(underlying->handle_size());
  ASSERT_NE(first, nullptr);
  ASSERT_NE(middle, nullptr);
  ASSERT_NE(last, nullptr);

  MarkRemapSafeForTest(middle.get());
  middle.reset();
  const size_t remaining_tail =
      underlying->virtual_mem_size() - underlying->tail_offset();
  underlying->AdvanceTailOffset(remaining_tail);

  const size_t remapped = allocator.Compact(phi::GPUPlace());
  EXPECT_EQ(remapped, underlying->handle_size());

  void* remapped_free_ptr = nullptr;
  for (const auto& block : allocator.all_blocks()) {
    if (block.type_ == BlockType::kFree &&
        block.size_ == underlying->handle_size()) {
      ExpectBlockView(block);
      remapped_free_ptr = block.ptr_;
      break;
    }
  }
  ASSERT_NE(remapped_free_ptr, nullptr)
      << "expected one remapped tail free block";

  auto remap_sources = underlying->CollectRemapSourcePages(
      {{reinterpret_cast<VMMDevicePtr>(remapped_free_ptr),
        underlying->handle_size()}},
      underlying->handle_size());
  ASSERT_EQ(remap_sources.size(), 1UL);
  EXPECT_EQ(remap_sources[0].remap_source_state,
            VMMBackingMap::RemapSourceState::kRemapDestinationOwned);

  auto remapped_active = allocator.Allocate(underlying->handle_size());
  ASSERT_NE(remapped_active, nullptr);
  std::vector<BlockPart> ipc_parts;
  EXPECT_TRUE(allocator.CollectTensorParts(
      remapped_active->ptr(), underlying->handle_size(), &ipc_parts));
  ASSERT_EQ(ipc_parts.size(), 1UL);
  EXPECT_EQ(ipc_parts[0].chunk->base,
            reinterpret_cast<VMMDevicePtr>(remapped_active->ptr()));
}

TEST(VMMAutoGrowthBestFitAllocatorV2, CompactKeepsMappedFreeBlocksAsViews) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  const size_t handle_size = underlying->handle_size();
  auto large = allocator.Allocate(3UL * handle_size);
  auto tail_guard = allocator.Allocate(handle_size);
  ASSERT_NE(large, nullptr);
  ASSERT_NE(tail_guard, nullptr);
  MarkRemapSafeForTest(large.get());
  large.reset();

  auto prefix = allocator.Allocate(256);
  ASSERT_NE(prefix, nullptr);

  const size_t remapped = allocator.Compact(phi::GPUPlace());
  ASSERT_EQ(remapped, 2UL * handle_size);

  for (const auto& block : allocator.all_blocks()) {
    if (block.IsMappedFree()) {
      ExpectBlockView(block);
    }
  }

  prefix.reset();
  tail_guard.reset();
  for (const auto& block : allocator.all_blocks()) {
    if (block.IsMappedFree()) {
      ExpectBlockView(block);
    }
  }

  const size_t tail_before_release = underlying->tail_offset();
  EXPECT_GT(allocator.Release(phi::GPUPlace()), 0UL);
  std::vector<std::pair<VMMDevicePtr, size_t>> released_range = {
      {underlying->virtual_mem_base(), tail_before_release}};
  EXPECT_TRUE(underlying->CollectMappedPages(released_range, 0).empty());
}

TEST(VMMAutoGrowthBestFitAllocatorV2, BoundedCompactPrefersDirectGap) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  const size_t handle_size = underlying->handle_size();
  auto target = allocator.Allocate(2UL * handle_size);
  auto source_a = allocator.Allocate(handle_size);
  auto separator = allocator.Allocate(handle_size);
  auto source_b = allocator.Allocate(handle_size);
  auto tail_guard = allocator.Allocate(handle_size);
  ASSERT_NE(target, nullptr);
  ASSERT_NE(source_a, nullptr);
  ASSERT_NE(separator, nullptr);
  ASSERT_NE(source_b, nullptr);
  ASSERT_NE(tail_guard, nullptr);
  auto* target_ptr = target->ptr();

  target.reset();
  ASSERT_EQ(allocator.Release(phi::GPUPlace()), 2UL * handle_size);
  const auto* target_gap = FindBlockByPtr(allocator, target_ptr);
  ASSERT_NE(target_gap, nullptr);
  ASSERT_TRUE(target_gap->IsUnmappedFree());

  MarkRemapSafeForTest(source_a.get());
  MarkRemapSafeForTest(source_b.get());
  source_a.reset();
  source_b.reset();
  const size_t tail_offset = underlying->tail_offset();

  EXPECT_EQ(allocator.RemapForAllocation(phi::GPUPlace(), 2UL * handle_size),
            2UL * handle_size);
  EXPECT_EQ(underlying->tail_offset(), tail_offset);

  auto recovered = allocator.Allocate(2UL * handle_size);
  ASSERT_NE(recovered, nullptr);
  EXPECT_EQ(recovered->ptr(), target_ptr);
}

TEST(VMMAutoGrowthBestFitAllocatorV2, BoundedCompactFallsBackToUsefulScatter) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  const size_t handle_size = underlying->handle_size();
  auto target_a = allocator.Allocate(handle_size);
  auto mapped_bridge = allocator.Allocate(handle_size);
  auto target_b = allocator.Allocate(2UL * handle_size);
  auto separator_a = allocator.Allocate(handle_size);
  auto source_a = allocator.Allocate(2UL * handle_size);
  auto separator_b = allocator.Allocate(handle_size);
  auto source_b = allocator.Allocate(handle_size);
  auto tail_guard = allocator.Allocate(handle_size);
  ASSERT_NE(target_a, nullptr);
  ASSERT_NE(mapped_bridge, nullptr);
  ASSERT_NE(target_b, nullptr);
  ASSERT_NE(separator_a, nullptr);
  ASSERT_NE(source_a, nullptr);
  ASSERT_NE(separator_b, nullptr);
  ASSERT_NE(source_b, nullptr);
  ASSERT_NE(tail_guard, nullptr);
  auto* target_ptr = target_a->ptr();

  target_a.reset();
  target_b.reset();
  ASSERT_EQ(allocator.Release(phi::GPUPlace()), 3UL * handle_size);

  // Keep the bridge mapped-free but ineligible as a remap source. Filling the
  // one- and two-handle gaps around it will form one four-handle free range.
  mapped_bridge.reset();
  MarkRemapSafeForTest(source_a.get());
  MarkRemapSafeForTest(source_b.get());
  source_a.reset();
  source_b.reset();

  // Advance the underlying tail outside the block view so neither target gap
  // nor the allocator tail can hold the complete three-handle destination.
  auto hidden_tail_mapping = underlying->AppendWithBlock(handle_size);
  ASSERT_TRUE(hidden_tail_mapping.HasAllocation());

  const size_t requested_size = 3UL * handle_size;
  EXPECT_EQ(allocator.RemapForAllocation(phi::GPUPlace(), requested_size),
            requested_size);

  auto recovered = allocator.Allocate(requested_size);
  ASSERT_NE(recovered, nullptr);
  EXPECT_EQ(recovered->ptr(), target_ptr);
}

TEST(VMMAutoGrowthBestFitAllocatorV2, BoundedCompactPrefersContiguousSources) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  const size_t handle_size = underlying->handle_size();
  auto target = allocator.Allocate(3UL * handle_size);
  auto scattered_a = allocator.Allocate(handle_size);
  auto separator_a = allocator.Allocate(handle_size);
  auto scattered_b = allocator.Allocate(handle_size);
  auto separator_b = allocator.Allocate(handle_size);
  auto contiguous = allocator.Allocate(2UL * handle_size);
  auto tail_guard = allocator.Allocate(handle_size);
  ASSERT_NE(target, nullptr);
  ASSERT_NE(scattered_a, nullptr);
  ASSERT_NE(separator_a, nullptr);
  ASSERT_NE(scattered_b, nullptr);
  ASSERT_NE(separator_b, nullptr);
  ASSERT_NE(contiguous, nullptr);
  ASSERT_NE(tail_guard, nullptr);

  auto* target_ptr = target->ptr();
  auto* scattered_a_ptr = scattered_a->ptr();
  auto* scattered_b_ptr = scattered_b->ptr();
  auto* contiguous_ptr = contiguous->ptr();

  target.reset();
  ASSERT_EQ(allocator.Release(phi::GPUPlace()), 3UL * handle_size);

  MarkRemapSafeForTest(scattered_a.get());
  MarkRemapSafeForTest(scattered_b.get());
  MarkRemapSafeForTest(contiguous.get());
  scattered_a.reset();
  scattered_b.reset();
  contiguous.reset();

  EXPECT_EQ(allocator.RemapForAllocation(phi::GPUPlace(), 3UL * handle_size),
            3UL * handle_size);

  const auto* contiguous_gap = FindBlockByPtr(allocator, contiguous_ptr);
  ASSERT_NE(contiguous_gap, nullptr);
  EXPECT_TRUE(contiguous_gap->IsUnmappedFree());
  EXPECT_EQ(contiguous_gap->size(), 2UL * handle_size);

  const auto* scattered_a_block = FindBlockByPtr(allocator, scattered_a_ptr);
  ASSERT_NE(scattered_a_block, nullptr);
  EXPECT_TRUE(scattered_a_block->IsUnmappedFree());
  const auto* scattered_b_block = FindBlockByPtr(allocator, scattered_b_ptr);
  ASSERT_NE(scattered_b_block, nullptr);
  EXPECT_TRUE(scattered_b_block->IsMappedFree());

  auto recovered = allocator.Allocate(3UL * handle_size);
  ASSERT_NE(recovered, nullptr);
  EXPECT_EQ(recovered->ptr(), target_ptr);
}

TEST(VMMAutoGrowthBestFitAllocatorV2, BoundedCompactRequiresTail) {
  ScopedVLogLevel vlog_guard(4);
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  const size_t handle_size = underlying->handle_size();
  auto target_a = allocator.Allocate(handle_size);
  auto source_a = allocator.Allocate(handle_size);
  auto target_b = allocator.Allocate(handle_size);
  auto source_b = allocator.Allocate(handle_size);
  ASSERT_NE(target_a, nullptr);
  ASSERT_NE(source_a, nullptr);
  ASSERT_NE(target_b, nullptr);
  ASSERT_NE(source_b, nullptr);
  auto* target_a_ptr = target_a->ptr();
  auto* source_a_ptr = source_a->ptr();
  auto* target_b_ptr = target_b->ptr();
  auto* source_b_ptr = source_b->ptr();

  MarkRemapSafeForTest(target_a.get());
  MarkRemapSafeForTest(target_b.get());
  target_a.reset();
  target_b.reset();
  ASSERT_EQ(allocator.Compact(phi::GPUPlace()), 2UL * handle_size);
  auto tail_active = allocator.Allocate(2UL * handle_size);
  ASSERT_NE(tail_active, nullptr);

  auto hidden_tail_mapping = underlying->AppendWithBlock(handle_size);
  ASSERT_TRUE(hidden_tail_mapping.HasAllocation());

  MarkRemapSafeForTest(source_a.get());
  MarkRemapSafeForTest(source_b.get());
  source_a.reset();
  source_b.reset();
  EXPECT_EQ(allocator.RemapForAllocation(phi::GPUPlace(), 2UL * handle_size),
            0UL);
  EXPECT_EQ(allocator.Compact(phi::GPUPlace()), 2UL * handle_size);

  const auto* target_a_block = FindBlockByPtr(allocator, target_a_ptr);
  ASSERT_NE(target_a_block, nullptr);
  EXPECT_TRUE(target_a_block->IsFree());
  ExpectBlockView(*target_a_block);

  const auto* target_b_block = FindBlockByPtr(allocator, target_b_ptr);
  ASSERT_NE(target_b_block, nullptr);
  EXPECT_TRUE(target_b_block->IsFree());
  ExpectBlockView(*target_b_block);

  const auto* source_a_block = FindBlockByPtr(allocator, source_a_ptr);
  ASSERT_NE(source_a_block, nullptr);
  EXPECT_TRUE(source_a_block->IsUnmappedFree());
  EXPECT_EQ(source_a_block->size(), handle_size);

  const auto* source_b_block = FindBlockByPtr(allocator, source_b_ptr);
  ASSERT_NE(source_b_block, nullptr);
  EXPECT_TRUE(source_b_block->IsUnmappedFree());
  EXPECT_EQ(source_b_block->size(), handle_size);
}

TEST(VMMAutoGrowthBestFitAllocatorV2, RemapUsesStaleUnmappedRange) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  const size_t handle_size = underlying->handle_size();
  auto large = allocator.Allocate(4UL * handle_size);
  ASSERT_NE(large, nullptr);
  auto* base_ptr = large->ptr();
  large.reset();

  auto target = allocator.Allocate(handle_size);
  auto first_source = allocator.Allocate(handle_size);
  auto second_source = allocator.Allocate(handle_size);
  auto tail_guard_source = allocator.Allocate(handle_size);
  ASSERT_NE(target, nullptr);
  ASSERT_NE(first_source, nullptr);
  ASSERT_NE(second_source, nullptr);
  ASSERT_NE(tail_guard_source, nullptr);
  EXPECT_EQ(target->ptr(), base_ptr);
  auto* first_source_ptr = first_source->ptr();
  auto* second_source_ptr = second_source->ptr();

  MarkRemapSafeForTest(first_source.get());
  first_source.reset();
  ASSERT_EQ(allocator.RemapForAllocation(phi::GPUPlace(), handle_size + 1UL),
            handle_size);

  auto consume_tail_destination = allocator.Allocate(handle_size);
  ASSERT_NE(consume_tail_destination, nullptr);
  auto hidden_tail_mapping = underlying->AppendWithBlock(handle_size);
  ASSERT_TRUE(hidden_tail_mapping.HasAllocation());

  MarkRemapSafeForTest(second_source.get());
  second_source.reset();
  ASSERT_EQ(allocator.RemapForAllocation(phi::GPUPlace(), handle_size + 1UL),
            0UL);
  ASSERT_EQ(allocator.Compact(phi::GPUPlace()), handle_size);

  const auto* first_source_block = FindBlockByPtr(allocator, first_source_ptr);
  ASSERT_NE(first_source_block, nullptr);
  EXPECT_TRUE(first_source_block->IsFree());

  const auto* second_source_block =
      FindBlockByPtr(allocator, second_source_ptr);
  ASSERT_NE(second_source_block, nullptr);
  EXPECT_TRUE(second_source_block->IsUnmappedFree());

  target.reset();
  tail_guard_source.reset();
  consume_tail_destination.reset();
  hidden_tail_mapping.allocation.reset();
  EXPECT_GT(allocator.Release(phi::GPUPlace()), 0UL);
}

// Regression: after an OOM-remap places a destination D@Y inside an existing
// backing S@X (reusing the stale unmapped range left by an earlier remap that
// moved Y away as a source), empty_cache's release path could crash with
//   AlreadyExists: Duplicate underlying allocation base %p in VMM V2 registry.
//
// Here D@Y is kept ACTIVE (its tensor is not freed) when empty_cache runs.
// An active D@Y is never a release candidate, so CollectReleasePlans excludes
// Y from S@X's partial release plan and ReleaseFreeHandleRanges never visits
// Y's stale source meta. Before the fix that retained meta was rebuilt into a
// "remaining" allocation with base == Y and collided with the still-registered
// D@Y on UnderlyingAllocationRegistry::Add. This models the single-machine
// scenario purely through D@Y being held active, needing no event injection.
TEST(VMMAutoGrowthBestFitAllocatorV2,
     RemapDestActiveStaleMetaDuplicatesBackingBaseOnRelease) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);

  const size_t handle_size = underlying->handle_size();

  // Establish backing S@X = [X, X+4*hs).
  auto large = allocator.Allocate(4UL * handle_size);
  ASSERT_NE(large, nullptr);
  auto* base_ptr = large->ptr();
  large.reset();

  // Carve into 4 handles: target@X, first_source@Y, second_source@X+2hs,
  // tail_guard@X+3hs.
  auto target = allocator.Allocate(handle_size);
  auto first_source = allocator.Allocate(handle_size);
  auto second_source = allocator.Allocate(handle_size);
  auto tail_guard_source = allocator.Allocate(handle_size);
  ASSERT_EQ(target->ptr(), base_ptr);
  auto* first_source_ptr = first_source->ptr();
  ASSERT_EQ(first_source_ptr,
            reinterpret_cast<uint8_t*>(base_ptr) + handle_size);

  // Step 1: remap Y away as source → stale meta at Y in S@X's layout.
  MarkRemapSafeForTest(first_source.get());
  first_source.reset();
  ASSERT_EQ(allocator.RemapForAllocation(phi::GPUPlace(), handle_size + 1UL),
            handle_size);

  // Consume tail dest + block the tail so next remap reuses Y.
  auto consume_tail_destination = allocator.Allocate(handle_size);
  ASSERT_NE(consume_tail_destination, nullptr);
  auto hidden_tail_mapping = underlying->AppendWithBlock(handle_size);
  ASSERT_TRUE(hidden_tail_mapping.HasAllocation());

  // Step 2: remap second_source → destination lands at Y → D@Y registered.
  MarkRemapSafeForTest(second_source.get());
  second_source.reset();
  ASSERT_EQ(allocator.RemapForAllocation(phi::GPUPlace(), handle_size + 1UL),
            0UL);
  ASSERT_EQ(allocator.Compact(phi::GPUPlace()), handle_size);

  // Confirm overlap: S@X and D@Y both in registry.
  const auto ranges =
      allocator.underlying_allocations_.CollectRangesByAddress();
  bool has_sx = false, has_dy = false;
  for (const auto& r : ranges) {
    if (r.first == reinterpret_cast<VMMDevicePtr>(base_ptr)) has_sx = true;
    if (r.first == reinterpret_cast<VMMDevicePtr>(first_source_ptr))
      has_dy = true;
  }
  ASSERT_TRUE(has_sx);
  ASSERT_TRUE(has_dy);

  // Force D@Y's block ACTIVE to model a live tensor still holding the remap
  // destination. In this harness the destination is never wrapped by an
  // upper-layer allocation, so D@Y's block would otherwise be mapped-free and
  // merge into freed X. Marking it active keeps Y an independent, non-free
  // block so it is skipped by CollectReleasePlans (active blocks are never
  // release candidates) — reproducing the single-machine "Y not in plan" path.
  {
    bool marked = false;
    for (auto& block : allocator.all_blocks_) {
      if (block.ptr_ == first_source_ptr) {
        block.MarkActive();
        marked = true;
        break;
      }
    }
    ASSERT_TRUE(marked) << "Could not locate Y block to mark active";
  }

  // Step 3: Free target@X → mapped-free, enters release plan.
  // DO NOT free D@Y — it stays ACTIVE (the tensor is still alive).
  // tail_guard stays active → S@X is a partial backing.
  target.reset();

  // Confirm the load-bearing precondition: Y is active (not a release
  // candidate) while X is mapped-free, so the release plan for S@X covers
  // ONLY X's handle range and leaves Y's stale meta out of the plan.
  {
    const auto* y_block = FindBlockByPtr(allocator, first_source_ptr);
    ASSERT_NE(y_block, nullptr);
    EXPECT_TRUE(y_block->IsActive());
    const auto* x_block = FindBlockByPtr(allocator, base_ptr);
    ASSERT_NE(x_block, nullptr);
    EXPECT_TRUE(x_block->IsMappedFree());

    const auto plans =
        allocator.CollectReleasePlans(/*require_event_ready=*/true);
    ASSERT_EQ(plans.partial_backings.size(), 1UL);
    const auto& pb = plans.partial_backings.front();
    ASSERT_EQ(pb.ranges.size(), 1UL);
    // Plan range covers X only (offset 0), NOT Y (offset handle_size).
    EXPECT_EQ(pb.ranges.front().first,
              reinterpret_cast<VMMDevicePtr>(base_ptr));
    EXPECT_EQ(pb.ranges.front().second, handle_size);
  }

  // Step 4: Release. Y is active → excluded from the plan → its stale meta at
  // Y is never dropped (retain_mask stays true) → a "remaining" group is
  // rebuilt with base == Y → Add(Y) collides with the still-registered D@Y →
  // Duplicate crash, driven purely by D@Y being held active.
  // Before the fix, Release rebuilt the retained stale meta at Y into a
  // remaining backing with base == Y that collided with the still-active D@Y,
  // throwing "Duplicate underlying allocation base". With the
  // ReleaseFreeHandleRanges fix, the stale meta at Y (whose handle is no longer
  // mapped at meta->base()) is pruned instead of rebuilt, so no duplicate
  // base == Y allocation is registered and Release succeeds even with D@Y
  // still active.
  EXPECT_NO_THROW(allocator.Release(phi::GPUPlace()))
      << "Release must not throw a Duplicate collision after the "
         "ReleaseFreeHandleRanges stale-meta pruning fix.";
}

// Regression: an OOM remap moves the leading pages of backing A@X away, so X
// becomes an unmapped gap while the registry still keys A at X. A later OOM
// remap (kDirectGapThenTail prefers gaps) used to pick X as the destination
// and fail on commit with "Duplicate underlying allocation base".
TEST(VMMAutoGrowthBestFitAllocatorV2,
     OOMRemapDoesNotPlaceDestinationAtRetainedBackingBase) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);
  const size_t handle_size = underlying->handle_size();

  // Backing A@X = [X, X+4hs), carved into four one-handle blocks.
  auto whole = allocator.Allocate(4UL * handle_size);
  ASSERT_NE(whole, nullptr);
  auto* base_ptr = whole->ptr();
  whole.reset();
  auto a0 = allocator.Allocate(handle_size);
  auto a1 = allocator.Allocate(handle_size);
  auto a2 = allocator.Allocate(handle_size);
  auto a3 = allocator.Allocate(handle_size);
  ASSERT_EQ(a0->ptr(), base_ptr);

  // Remap A's two leading pages to the tail. X becomes an unmapped gap of
  // 2hs, but A stays registered at X because a2/a3 are still active.
  MarkRemapSafeForTest(a0.get());
  MarkRemapSafeForTest(a1.get());
  a0.reset();
  a1.reset();
  ASSERT_EQ(
      allocator.RemapForAllocation(phi::GPUPlace(), 2UL * handle_size + 1),
      2UL * handle_size);
  const auto* gap = FindBlockByPtr(allocator, base_ptr);
  ASSERT_NE(gap, nullptr);
  ASSERT_TRUE(gap->IsUnmappedFree());
  ASSERT_EQ(gap->size_, 2UL * handle_size);

  // Occupy the remapped tail pages, then create two non-adjacent free pages
  // in fresh backings so the largest free block stays below the request.
  auto tail_destination = allocator.Allocate(2UL * handle_size);
  ASSERT_NE(tail_destination, nullptr);
  auto b0 = allocator.Allocate(handle_size);
  auto b1 = allocator.Allocate(handle_size);
  auto b2 = allocator.Allocate(handle_size);
  auto b3 = allocator.Allocate(handle_size);
  for (auto* allocation : {b0.get(), b1.get(), b2.get(), b3.get()}) {
    ASSERT_FALSE(RangesOverlap(
        allocation->ptr(), handle_size, base_ptr, 2UL * handle_size));
  }
  MarkRemapSafeForTest(b0.get());
  MarkRemapSafeForTest(b2.get());
  b0.reset();
  b2.reset();

  // Two pages cover the request, so the policy is kDirectGapThenTail and the
  // 2hs gap at X is the first fitting gap. It must be skipped.
  size_t remapped = 0;
  ASSERT_NO_THROW(remapped = allocator.RemapForAllocation(phi::GPUPlace(),
                                                          handle_size + 1));
  EXPECT_EQ(remapped, 2UL * handle_size);

  gap = FindBlockByPtr(allocator, base_ptr);
  ASSERT_NE(gap, nullptr);
  EXPECT_TRUE(gap->IsUnmappedFree());
  auto alloc_it = allocator.underlying_allocations_.FindByAddress(
      reinterpret_cast<VMMDevicePtr>(base_ptr));
  ASSERT_NE(alloc_it, allocator.underlying_allocations_.end());
  EXPECT_EQ((*alloc_it)->size(), 4UL * handle_size);

  auto retry = allocator.Allocate(handle_size + 1);
  ASSERT_NE(retry, nullptr);
  EXPECT_FALSE(
      RangesOverlap(retry->ptr(), retry->size(), base_ptr, 2UL * handle_size));
}

TEST(VMMAutoGrowthBestFitAllocatorV2,
     UnderlyingAllocationRegistryFindsEarlierLongRange) {
  constexpr uintptr_t kBase = 0x100000000ULL;
  constexpr size_t kHandle = 2UL << 20;
  VMMAutoGrowthBestFitAllocatorV2::UnderlyingAllocationRegistry registry;
  auto add = [&registry](uintptr_t base, size_t size) {
    DecoratedAllocationPtr owner(
        new Allocation(reinterpret_cast<void*>(base), size, phi::GPUPlace()),
        [](phi::Allocation* allocation) { delete allocation; });
    registry.Add(&owner);
    EXPECT_EQ(owner.get(), nullptr);
  };

  // Nested registrations left after a remap destination is placed inside an
  // older backing's stale VA range: A=[0H,5H), D=[1H,2H).
  add(kBase, 5 * kHandle);
  add(kBase + kHandle, kHandle);
  EXPECT_TRUE(
      registry.Overlaps(reinterpret_cast<void*>(kBase + 3 * kHandle), kHandle));
  EXPECT_FALSE(
      registry.Overlaps(reinterpret_cast<void*>(kBase + 5 * kHandle), kHandle));
}

TEST(VMMAutoGrowthBestFitAllocatorV2,
     TailHoleCoveredByNestedRegistryRangeIsKept) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);
  const size_t handle_size = underlying->handle_size();

  auto original = underlying->AppendWithBlock(5 * handle_size);
  ASSERT_TRUE(original.HasAllocation());
  const auto base = reinterpret_cast<VMMDevicePtr>(original.block.ptr_);
  auto old_owner = original.TakeAllocation();
  (void)original.TakeBlock();
  allocator.underlying_allocations_.Add(&old_owner);

  DecoratedAllocationPtr nested(
      new Allocation(reinterpret_cast<void*>(base + handle_size),
                     handle_size,
                     phi::GPUPlace()),
      [](phi::Allocation* allocation) { delete allocation; });
  allocator.underlying_allocations_.Add(&nested);

  allocator.all_blocks_.push_back(BlockV2::MakeUnmappedFreeBlock(
      reinterpret_cast<void*>(base + 3 * handle_size),
      2 * handle_size,
      PoolType::kLarge));
  EXPECT_EQ(allocator.ComputeTailOffset(), 5 * handle_size);
  allocator.TrimTrailingUnmappedFreeBlocks();
  EXPECT_EQ(allocator.all_blocks_.size(), 1UL);
}

TEST(VMMAutoGrowthBestFitAllocatorV2, RealNestedRemapTailKeepsHoleAndRelease) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);
  const size_t handle_size = underlying->handle_size();

  auto original = underlying->AppendWithBlock(5 * handle_size);
  ASSERT_TRUE(original.HasAllocation());
  const auto base = reinterpret_cast<VMMDevicePtr>(original.block.ptr_);
  auto old_owner = original.TakeAllocation();
  (void)original.TakeBlock();
  allocator.underlying_allocations_.Add(&old_owner);

  const uint8_t original_values[] = {0x10, 0x11, 0x12, 0x13, 0x14};
  for (size_t i = 0; i < 5; ++i) {
    ASSERT_EQ(cudaMemset(reinterpret_cast<void*>(base + i * handle_size),
                         original_values[i],
                         handle_size),
              cudaSuccess);
  }
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  // Model the post-remap state with real CUDA VMM handles: page 1 is an
  // unmapped destination hole; page 3 is moved into it.
  ASSERT_TRUE(underlying->UnmapMappedRangeForRemap(base + handle_size, 1));
  auto source_pages = underlying->CollectRemapSourcePages(
      {{base + 3 * handle_size, handle_size}}, handle_size);
  auto target_pages = underlying->CollectUnmappedPages(
      {{base + handle_size, handle_size}}, handle_size);
  ASSERT_EQ(source_pages.size(), 1UL);
  ASSERT_EQ(target_pages.size(), 1UL);
  ASSERT_TRUE(underlying->MoveBackingPageForRemap(
      source_pages.front(), target_pages.front(), source_pages.front().meta));
  auto staged = underlying->CreateStagedRemapDestination(
      base + handle_size, source_pages, 0, 1, PoolType::kLarge);
  auto destination_owner =
      underlying->AdoptRemapDestinationAllocation(staged.allocation);
  allocator.underlying_allocations_.Add(&destination_owner);

  ASSERT_TRUE(underlying->UnmapMappedRangeForRemap(base + 4 * handle_size, 1));
  allocator.all_blocks_.push_back(
      BlockV2::MakeMappedBlock(BlockType::kActive,
                               reinterpret_cast<void*>(base),
                               handle_size,
                               PoolType::kLarge));
  allocator.all_blocks_.push_back(
      BlockV2::MakeMappedBlock(BlockType::kActive,
                               reinterpret_cast<void*>(base + handle_size),
                               handle_size,
                               PoolType::kLarge));
  allocator.all_blocks_.push_back(
      BlockV2::MakeMappedBlock(BlockType::kActive,
                               reinterpret_cast<void*>(base + 2 * handle_size),
                               handle_size,
                               PoolType::kLarge));
  auto hole = allocator.all_blocks_.insert(
      allocator.all_blocks_.end(),
      BlockV2::MakeUnmappedFreeBlock(
          reinterpret_cast<void*>(base + 3 * handle_size),
          2 * handle_size,
          PoolType::kLarge));
  allocator.InsertUnmappedFreeBlock(hole);
  allocator.RebuildFreeBlockIndex();

  EXPECT_TRUE(allocator.underlying_allocations_.Overlaps(
      reinterpret_cast<void*>(base + 3 * handle_size), 2 * handle_size));
  allocator.TrimTrailingUnmappedFreeBlocks();
  ASSERT_EQ(allocator.all_blocks_.size(), 4UL);
  EXPECT_EQ(allocator.ComputeTailOffset(), 5 * handle_size);
  underlying->SetTailOffset(allocator.ComputeTailOffset());

  auto appended = allocator.Allocate(handle_size);
  ASSERT_NE(appended, nullptr);
  EXPECT_EQ(reinterpret_cast<VMMDevicePtr>(appended->ptr()),
            base + 5 * handle_size);
  ASSERT_EQ(cudaMemset(appended->ptr(), 0x7f, handle_size), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  auto read_byte = [](VMMDevicePtr va) {
    uint8_t value = 0;
    EXPECT_EQ(cudaMemcpy(&value,
                         reinterpret_cast<void*>(va),
                         sizeof(value),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    return value;
  };
  EXPECT_EQ(read_byte(base), original_values[0]);
  EXPECT_EQ(read_byte(base + handle_size), original_values[3]);
  EXPECT_EQ(read_byte(base + 2 * handle_size), original_values[2]);
  EXPECT_EQ(read_byte(base + 5 * handle_size), 0x7f);

  appended.reset();
  for (auto& block : allocator.all_blocks_) {
    block.MarkFree();
  }
  allocator.RebuildFreeBlockIndex();
  EXPECT_TRUE(allocator.PrepareBackingRelease());
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_NO_THROW(allocator.ReleaseAfterDeviceSynchronize(phi::GPUPlace()));
  EXPECT_TRUE(underlying->IsRangeUnmapped(base, 6 * handle_size));
}

TEST(VMMAutoGrowthBestFitAllocatorV2, RealNestedRemapHoleAllocationAndRelease) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);
  const size_t handle_size = underlying->handle_size();

  auto original = underlying->AppendWithBlock(5 * handle_size);
  ASSERT_TRUE(original.HasAllocation());
  const auto base = reinterpret_cast<VMMDevicePtr>(original.block.ptr_);
  auto old_owner = original.TakeAllocation();
  (void)original.TakeBlock();
  allocator.underlying_allocations_.Add(&old_owner);

  const uint8_t original_values[] = {0x20, 0x21, 0x22, 0x23, 0x24};
  for (size_t i = 0; i < 5; ++i) {
    ASSERT_EQ(cudaMemset(reinterpret_cast<void*>(base + i * handle_size),
                         original_values[i],
                         handle_size),
              cudaSuccess);
  }
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  ASSERT_TRUE(underlying->UnmapMappedRangeForRemap(base + handle_size, 1));
  auto source_pages = underlying->CollectRemapSourcePages(
      {{base + 3 * handle_size, handle_size}}, handle_size);
  auto target_pages = underlying->CollectUnmappedPages(
      {{base + handle_size, handle_size}}, handle_size);
  ASSERT_EQ(source_pages.size(), 1UL);
  ASSERT_EQ(target_pages.size(), 1UL);
  ASSERT_TRUE(underlying->MoveBackingPageForRemap(
      source_pages.front(), target_pages.front(), source_pages.front().meta));
  auto staged = underlying->CreateStagedRemapDestination(
      base + handle_size, source_pages, 0, 1, PoolType::kLarge);
  auto destination_owner =
      underlying->AdoptRemapDestinationAllocation(staged.allocation);
  allocator.underlying_allocations_.Add(&destination_owner);

  allocator.all_blocks_.push_back(
      BlockV2::MakeMappedBlock(BlockType::kActive,
                               reinterpret_cast<void*>(base),
                               handle_size,
                               PoolType::kLarge));
  allocator.all_blocks_.push_back(
      BlockV2::MakeMappedBlock(BlockType::kActive,
                               reinterpret_cast<void*>(base + handle_size),
                               handle_size,
                               PoolType::kLarge));
  allocator.all_blocks_.push_back(
      BlockV2::MakeMappedBlock(BlockType::kActive,
                               reinterpret_cast<void*>(base + 2 * handle_size),
                               handle_size,
                               PoolType::kLarge));
  auto hole = allocator.all_blocks_.insert(
      allocator.all_blocks_.end(),
      BlockV2::MakeUnmappedFreeBlock(
          reinterpret_cast<void*>(base + 3 * handle_size),
          handle_size,
          PoolType::kLarge));
  allocator.InsertUnmappedFreeBlock(hole);
  allocator.all_blocks_.push_back(
      BlockV2::MakeMappedBlock(BlockType::kActive,
                               reinterpret_cast<void*>(base + 4 * handle_size),
                               handle_size,
                               PoolType::kLarge));
  allocator.RebuildFreeBlockIndex();

  EXPECT_TRUE(allocator.underlying_allocations_.Overlaps(
      reinterpret_cast<void*>(base + 3 * handle_size), handle_size));
  EXPECT_EQ(allocator.AllocFromUnmappedFreeBlocks(handle_size), nullptr);
  EXPECT_TRUE(underlying->IsRangeUnmapped(base + 3 * handle_size, handle_size));

  auto check_byte = [](VMMDevicePtr va) {
    uint8_t value = 0;
    EXPECT_EQ(
        cudaMemcpy(
            &value, reinterpret_cast<void*>(va), 1, cudaMemcpyDeviceToHost),
        cudaSuccess);
    return value;
  };
  EXPECT_EQ(check_byte(base), original_values[0]);
  EXPECT_EQ(check_byte(base + handle_size), original_values[3]);
  EXPECT_EQ(check_byte(base + 2 * handle_size), original_values[2]);
  EXPECT_EQ(check_byte(base + 4 * handle_size), original_values[4]);

  for (auto& block : allocator.all_blocks_) {
    block.MarkFree();
  }
  allocator.RebuildFreeBlockIndex();
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_NO_THROW(allocator.ReleaseAfterDeviceSynchronize(phi::GPUPlace()));
  EXPECT_TRUE(underlying->IsRangeUnmapped(base, 5 * handle_size));
}

TEST(VMMAutoGrowthBestFitAllocatorV2,
     PartialStaleDestinationHolePreservesLiveOwner) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);
  const size_t handle_size = underlying->handle_size();

  auto original = underlying->AppendWithBlock(6 * handle_size);
  ASSERT_TRUE(original.HasAllocation());
  const auto base = reinterpret_cast<VMMDevicePtr>(original.block.ptr_);
  auto owner = original.TakeAllocation();
  (void)original.TakeBlock();

  ASSERT_TRUE(underlying->UnmapMappedRangeForRemap(base + 4 * handle_size, 2));
  auto sources = underlying->CollectRemapSourcePages({{base, 2 * handle_size}},
                                                     2 * handle_size);
  auto targets = underlying->CollectUnmappedPages(
      {{base + 4 * handle_size, 2 * handle_size}}, 2 * handle_size);
  ASSERT_EQ(sources.size(), 2UL);
  ASSERT_EQ(targets.size(), 2UL);
  for (size_t i = 0; i < 2; ++i) {
    ASSERT_TRUE(underlying->MoveBackingPageForRemap(
        sources[i], targets[i], sources[i].meta));
  }
  auto staged = underlying->CreateStagedRemapDestination(
      base + 4 * handle_size, sources, 0, 2, PoolType::kLarge);
  auto destination =
      underlying->AdoptRemapDestinationAllocation(staged.allocation);
  allocator.underlying_allocations_.Add(&destination);
  ASSERT_TRUE(underlying->UnmapMappedRangeForRemap(base + 5 * handle_size, 1));

  EXPECT_TRUE(allocator.PrepareDestinationRange(
      reinterpret_cast<void*>(base + 5 * handle_size), handle_size));
  EXPECT_TRUE(allocator.underlying_allocations_.HasBaseIf(
      reinterpret_cast<void*>(base + 4 * handle_size),
      [](const DecoratedAllocationPtr&) { return true; }));
  EXPECT_TRUE(underlying->backing_map_.IsRangeMapped(base + 4 * handle_size,
                                                     handle_size));
  HandleLayout preserved_layout;
  EXPECT_TRUE(underlying->allocation_layouts_.Lookup(
      reinterpret_cast<void*>(base + 4 * handle_size), &preserved_layout));
}

TEST(VMMAutoGrowthBestFitAllocatorV2,
     PartialStaleDestinationBaseHoleIsRejected) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);
  const size_t handle_size = underlying->handle_size();

  auto original = underlying->AppendWithBlock(6 * handle_size);
  ASSERT_TRUE(original.HasAllocation());
  const auto base = reinterpret_cast<VMMDevicePtr>(original.block.ptr_);
  auto owner = original.TakeAllocation();
  (void)original.TakeBlock();

  ASSERT_TRUE(underlying->UnmapMappedRangeForRemap(base + 4 * handle_size, 2));
  auto sources = underlying->CollectRemapSourcePages({{base, 2 * handle_size}},
                                                     2 * handle_size);
  auto targets = underlying->CollectUnmappedPages(
      {{base + 4 * handle_size, 2 * handle_size}}, 2 * handle_size);
  ASSERT_EQ(sources.size(), 2UL);
  ASSERT_EQ(targets.size(), 2UL);
  for (size_t i = 0; i < 2; ++i) {
    ASSERT_TRUE(underlying->MoveBackingPageForRemap(
        sources[i], targets[i], sources[i].meta));
  }
  auto staged = underlying->CreateStagedRemapDestination(
      base + 4 * handle_size, sources, 0, 2, PoolType::kLarge);
  auto destination =
      underlying->AdoptRemapDestinationAllocation(staged.allocation);
  allocator.underlying_allocations_.Add(&destination);
  ASSERT_TRUE(underlying->UnmapMappedRangeForRemap(base + 4 * handle_size, 1));

  EXPECT_FALSE(allocator.CanPrepareDestinationRange(
      reinterpret_cast<void*>(base + 4 * handle_size), handle_size));
  EXPECT_FALSE(allocator.PrepareDestinationRange(
      reinterpret_cast<void*>(base + 4 * handle_size), handle_size));
  EXPECT_TRUE(allocator.underlying_allocations_.HasBaseIf(
      reinterpret_cast<void*>(base + 4 * handle_size),
      [](const DecoratedAllocationPtr&) { return true; }));
  EXPECT_TRUE(underlying->backing_map_.IsRangeMapped(base + 5 * handle_size,
                                                     handle_size));
}

TEST(VMMAutoGrowthBestFitAllocatorV2,
     PruneStaleBaseOwnerRemovesFullyStaleBacking) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);
  const size_t handle_size = underlying->handle_size();

  auto original = underlying->AppendWithBlock(2 * handle_size);
  ASSERT_TRUE(original.HasAllocation());
  const auto base = reinterpret_cast<VMMDevicePtr>(original.block.ptr_);
  auto owner = original.TakeAllocation();
  (void)original.TakeBlock();
  allocator.underlying_allocations_.Add(&owner);
  ASSERT_NE(allocator.underlying_allocations_.FindByAddress(base),
            allocator.underlying_allocations_.end());

  ASSERT_TRUE(underlying->UnmapMappedRangeForRemap(base, 2));
  allocator.PruneStaleBaseOwner(reinterpret_cast<void*>(base));
  EXPECT_EQ(allocator.underlying_allocations_.FindByAddress(base),
            allocator.underlying_allocations_.end());
}

TEST(VMMAutoGrowthBestFitAllocatorV2,
     PruneStaleBaseOwnerKeepsLiveRemainingHandles) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);
  const size_t handle_size = underlying->handle_size();

  auto original = underlying->AppendWithBlock(2 * handle_size);
  ASSERT_TRUE(original.HasAllocation());
  const auto base = reinterpret_cast<VMMDevicePtr>(original.block.ptr_);
  auto owner = original.TakeAllocation();
  (void)original.TakeBlock();
  allocator.underlying_allocations_.Add(&owner);
  ASSERT_TRUE(underlying->UnmapMappedRangeForRemap(base, 1));

  allocator.PruneStaleBaseOwner(reinterpret_cast<void*>(base));
  EXPECT_EQ(allocator.underlying_allocations_.FindByAddress(base),
            allocator.underlying_allocations_.end());
  auto remaining_it =
      allocator.underlying_allocations_.FindByAddress(base + handle_size);
  ASSERT_NE(remaining_it, allocator.underlying_allocations_.end());
  EXPECT_EQ((*remaining_it)->size(), handle_size);
}

// Regression: partial release of a remap destination can split it so that a
// remaining run starts at the base of an older backing that is still
// registered (only a stale handle entry remains there after a remap moved its
// page away). ReleaseFreeHandleRanges registers that remaining run before
// invoking the commit callback; without TrackRemainingAllocationsOrRestore
// pruning the older stale owner first, adding the new owner would trip
// "Duplicate underlying allocation base". Exercise the real Release path.
TEST(VMMAutoGrowthBestFitAllocatorV2,
     PartialReleaseDestinationPrunesStaleBaseOwner) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);
  const size_t handle_size = underlying->handle_size();

  // Skip one untouched VA page so the destination can start below the older
  // backing's base: [destination_base, destination_base + 2h) covers the hole
  // at destination_base and the stale leading page of the older backing.
  underlying->AdvanceTailOffset(handle_size);

  // Older backing O@old_base = [old_base, old_base + 2h). Page old_base will
  // be moved away, leaving a stale handle entry at O's registry base; page
  // old_base + h stays live.
  auto old_with_block = underlying->AppendWithBlock(2 * handle_size);
  ASSERT_TRUE(old_with_block.HasAllocation());
  const auto old_base =
      reinterpret_cast<VMMDevicePtr>(old_with_block.block.ptr_);
  auto old_owner = old_with_block.TakeAllocation();
  (void)old_with_block.TakeBlock();
  allocator.underlying_allocations_.Add(&old_owner);
  const auto destination_base = underlying->virtual_mem_base();
  ASSERT_EQ(old_base, destination_base + handle_size);

  // Move O's leading page to the untouched VA below it. This creates the
  // unmapped hole at old_base while O@old_base remains registered with its
  // stale meta at old_base.
  auto old_source = underlying->CollectRemapSourcePages(
      {{old_base, handle_size}}, handle_size);
  auto lower_target = underlying->CollectUnmappedPages(
      {{destination_base, handle_size}}, handle_size);
  ASSERT_EQ(old_source.size(), 1UL);
  ASSERT_EQ(lower_target.size(), 1UL);
  ASSERT_TRUE(underlying->MoveBackingPageForRemap(
      old_source.front(), lower_target.front(), old_source.front().meta));

  // Move a second source page into old_base to complete a two-handle remap
  // destination D@destination_base covering [destination_base,
  // destination_base + 2h). Its second page starts exactly at O's base.
  auto source_with_block = underlying->AppendWithBlock(handle_size);
  ASSERT_TRUE(source_with_block.HasAllocation());
  const auto source_base =
      reinterpret_cast<VMMDevicePtr>(source_with_block.block.ptr_);
  auto source_owner = source_with_block.TakeAllocation();
  (void)source_with_block.TakeBlock();
  auto source_pages = underlying->CollectRemapSourcePages(
      {{source_base, handle_size}}, handle_size);
  auto old_base_target =
      underlying->CollectUnmappedPages({{old_base, handle_size}}, handle_size);
  ASSERT_EQ(source_pages.size(), 1UL);
  ASSERT_EQ(old_base_target.size(), 1UL);
  ASSERT_TRUE(underlying->MoveBackingPageForRemap(source_pages.front(),
                                                  old_base_target.front(),
                                                  source_pages.front().meta));

  std::vector<VMMBackingMap::MappedPage> destination_sources = {
      old_source.front(), source_pages.front()};
  auto staged = underlying->CreateStagedRemapDestination(
      destination_base, destination_sources, 0, 2, PoolType::kLarge);
  auto destination_owner =
      underlying->AdoptRemapDestinationAllocation(staged.allocation);
  allocator.underlying_allocations_.Add(&destination_owner);
  // Mirror RemapTransaction::Commit clearing the temporary destination meta
  // ownership marker after the destination owner is registered.
  underlying->ClearRemapDestinationOwnership(destination_base, 2 * handle_size);

  // Model the destination's block layout: first page mapped-free (will be
  // partially released), second page active (stays and becomes a remaining
  // run at old_base). O's live page at old_base + h is active too, so neither
  // O nor D is a whole-backing release candidate.
  auto destination_first = allocator.all_blocks_.insert(
      allocator.all_blocks_.end(),
      BlockV2::MakeMappedBlock(BlockType::kFree,
                               reinterpret_cast<void*>(destination_base),
                               handle_size,
                               PoolType::kLarge));
  allocator.InsertFreeBlock(destination_first);
  allocator.all_blocks_.push_back(
      BlockV2::MakeMappedBlock(BlockType::kActive,
                               reinterpret_cast<void*>(old_base),
                               handle_size,
                               PoolType::kLarge));
  allocator.all_blocks_.push_back(
      BlockV2::MakeMappedBlock(BlockType::kActive,
                               reinterpret_cast<void*>(old_base + handle_size),
                               handle_size,
                               PoolType::kLarge));
  allocator.RebuildFreeBlockIndex();

  // Precondition: D is split by a partial release plan that covers only its
  // first page; the remaining run starts at O's still-registered base.
  const auto plans =
      allocator.CollectReleasePlans(/*require_event_ready=*/true);
  ASSERT_EQ(plans.whole_backings.size(), 0UL);
  ASSERT_EQ(plans.partial_backings.size(), 1UL);
  const auto& plan = plans.partial_backings.front();
  EXPECT_EQ(plan.allocation_base, destination_base);
  ASSERT_EQ(plan.ranges.size(), 1UL);
  EXPECT_EQ(plan.ranges.front().first, destination_base);
  EXPECT_EQ(plan.ranges.front().second, handle_size);
  auto old_owner_it = allocator.underlying_allocations_.FindByAddress(old_base);
  ASSERT_NE(old_owner_it, allocator.underlying_allocations_.end());
  EXPECT_EQ((*old_owner_it)->size(), 2 * handle_size);

  // End-to-end: Release -> ReleasePartialBacking -> ReleaseFreeHandleRanges ->
  // TrackRemainingAllocationsOrRestore -> PruneStaleBaseOwner. Without the
  // stale-owner pruning this Add collides on base old_base.
  EXPECT_NO_THROW(allocator.Release(phi::GPUPlace()));

  EXPECT_TRUE(underlying->IsRangeUnmapped(destination_base, handle_size));
  EXPECT_FALSE(underlying->IsRangeUnmapped(old_base, handle_size));
  EXPECT_FALSE(
      underlying->IsRangeUnmapped(old_base + handle_size, handle_size));

  auto destination_remaining =
      allocator.underlying_allocations_.FindByAddress(old_base);
  ASSERT_NE(destination_remaining, allocator.underlying_allocations_.end());
  EXPECT_EQ((*destination_remaining)->size(), handle_size);
  auto old_remaining =
      allocator.underlying_allocations_.FindByAddress(old_base + handle_size);
  ASSERT_NE(old_remaining, allocator.underlying_allocations_.end());
  EXPECT_EQ((*old_remaining)->size(), handle_size);
  EXPECT_EQ(allocator.underlying_allocations_.FindByAddress(destination_base),
            allocator.underlying_allocations_.end());
  EXPECT_EQ(std::distance(allocator.underlying_allocations_.begin(),
                          allocator.underlying_allocations_.end()),
            2L);
}

TEST(VMMAutoGrowthBestFitAllocatorV2,
     ReleasePartialBackingSkipsMismatchedPlanSize) {
  auto underlying = CreateUnderlyingAllocator();
  VMMAutoGrowthBestFitAllocatorV2 allocator(
      underlying, 256, phi::GPUPlace(), PoolType::kLarge);
  const size_t handle_size = underlying->handle_size();

  auto allocation = allocator.Allocate(2 * handle_size);
  ASSERT_NE(allocation, nullptr);
  const auto base = reinterpret_cast<VMMDevicePtr>(allocation->ptr());
  allocation.reset();

  VMMAutoGrowthBestFitAllocatorV2::PartialReleasePlan plan;
  plan.allocation_base = base;
  plan.allocation_size = 3 * handle_size;
  plan.ranges.emplace_back(base, handle_size);
  VMMAutoGrowthBestFitAllocatorV2::PartialReleasePlans plans{plan};
  auto block_search_begin = allocator.all_blocks_.begin();
  EXPECT_EQ(allocator.ReleasePartialBacking(plans, &block_search_begin), 0UL);
  auto it = allocator.underlying_allocations_.FindByAddress(base);
  ASSERT_NE(it, allocator.underlying_allocations_.end());
  EXPECT_EQ((*it)->size(), 2 * handle_size);
}

}  // namespace allocation
}  // namespace memory
}  // namespace paddle
