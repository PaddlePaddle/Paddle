// Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.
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

#include "paddle/phi/core/memory/mem_visitor.h"

#include <mutex>  // NOLINT

#include "paddle/phi/core/memory/allocation/allocator.h"
#include "paddle/phi/core/memory/allocation/auto_growth_best_fit_allocator.h"
#include "paddle/phi/core/memory/allocation/retry_allocator.h"
#include "paddle/phi/core/memory/allocation/spin_lock.h"
#include "paddle/phi/core/memory/allocation/stat_allocator.h"

#include "glog/logging.h"

#ifdef PADDLE_WITH_CUDA
#include "paddle/phi/core/memory/allocation/dual_end_virtual_memory_auto_growth_best_fit_allocator.h"
#include "paddle/phi/core/memory/allocation/stream_safe_cuda_allocator.h"
#include "paddle/phi/core/memory/allocation/virtual_memory_auto_growth_best_fit_allocator.h"
#include "paddle/phi/core/memory/allocation/vmm_auto_growth_best_fit_allocator_v2.h"
#include "paddle/phi/core/memory/allocation/vmm_auto_growth_best_fit_multi_pool_allocator_v2.h"
#endif

namespace paddle {
namespace memory {

void allocation::Allocator::Accept(AllocatorVisitor* visitor) {
  visitor->Visit(this);
}

void AllocatorVisitor::Visit(AutoGrowthBestFitAllocator*) {}

void AllocatorVisitor::Visit(RetryAllocator* allocator) {
  allocator->GetUnderLyingAllocator()->Accept(this);
}

void AllocatorVisitor::Visit(StatAllocator* allocator) {
  allocator->GetUnderLyingAllocator()->Accept(this);
}

#ifdef PADDLE_WITH_CUDA
void AllocatorVisitor::Visit(StreamSafeCUDAAllocator* allocator) {
  const std::vector<StreamSafeCUDAAllocator*>& allocators =
      allocator->GetAllocatorByPlace();
  for (StreamSafeCUDAAllocator* allocator : allocators) {
    allocator->GetUnderLyingAllocator()->Accept(this);
  }
}

void AllocatorVisitor::Visit(
    VirtualMemoryAutoGrowthBestFitAllocator* allocator) {
  allocator->GetUnderLyingAllocator()->Accept(this);
}

void AllocatorVisitor::Visit(
    VirtualMemoryAutoGrowthBestFitMultiScalePoolAllocator* allocator) {
  if (allocator->GetSmallAllocator())
    allocator->GetSmallAllocator()->Accept(this);
  if (allocator->GetLargeAllocator())
    allocator->GetLargeAllocator()->Accept(this);
}

void AllocatorVisitor::Visit(VMMAutoGrowthBestFitAllocatorV2* allocator) {
  (void)allocator;
}

void AllocatorVisitor::Visit(
    DualEndVirtualMemoryAutoGrowthBestFitAllocator* allocator) {
  // Default: no-op. The dual-end allocator owns its shared block list directly;
  // only visitors that specifically inspect block layout (e.g.
  // AllBlocksInfoVisitor) override this. Recursing into the low-end underlying
  // AlignedAllocator would not expose the shared blocks, so we skip it here to
  // keep other visitors' behavior identical to the plain-Allocator fallback.
  (void)allocator;
}

void AllocatorVisitor::Visit(
    VMMAutoGrowthBestFitMultiPoolAllocatorV2* allocator) {
  if (allocator->small_allocator()) {
    allocator->small_allocator()->Accept(this);
  }
  if (allocator->large_pool_allocator()) {
    allocator->large_pool_allocator()->Accept(this);
  }
}

void AllocatorComputeStreamVisitor::Visit(StreamSafeCUDAAllocator* allocator) {
  const std::vector<StreamSafeCUDAAllocator*>& allocators =
      allocator->GetAllocatorByPlace();
  assert(!allocators.empty());
  // NOTE(liujinnan): Currently, the Allocator initialization sequence is as
  // follows: the compute stream Allocator is initialized at program startup,
  // and then, when multiple streams are encountered at runtime, additional
  // Allocators are created and added to the end of the `allocator_map_` in
  // `StreamSafeCUDAAllocator`. Therefore, we can use the first allocator in
  // `allocator_map_` as the compute stream allocator. Although this approach is
  // somewhat ugly and may not be robust, it is currently effective.
  allocators[0]->GetUnderLyingAllocator()->Accept(this);
}

void FreeMemoryMetricsVisitor::Visit(
    VirtualMemoryAutoGrowthBestFitAllocator* allocator) {
  const size_t num_blocks = static_cast<size_t>(std::max(nums_blocks_, 0));
  auto [large_size, sum_size] = allocator->SumLargestFreeBlockSizes(num_blocks);
  large_size_ = std::max(large_size_, large_size);
  sum_size_ = std::max(sum_size_, sum_size);
}

#ifdef PADDLE_WITH_CUDA
void FreeMemoryMetricsVisitor::Visit(
    VMMAutoGrowthBestFitAllocatorV2* allocator) {
  // The v2 allocator tracks blocks at page granularity and exposes aggregate
  // free stats directly. total_free is the sum of all mapped-free bytes and
  // max_free is the largest single contiguous mapped-free block. Accumulate
  // with std::max across pools, mirroring the v1 visit path.
  size_t total_free = 0;
  size_t max_free = 0;
  allocator->GetFreeBlockStats(&total_free, &max_free);
  large_size_ = std::max(large_size_, max_free);
  sum_size_ = std::max(sum_size_, total_free);
}
#endif

void TryAllocVisitor::Visit(
    VirtualMemoryAutoGrowthBestFitAllocator* allocator) {
  // TODO(liujinnan): More detailed handling of multi-stream and MultiScalePool
  // scenarios.
  is_try_alloc_success_ |= allocator->TryAllocateBatch(sizes_);
}

void VMMFreeBlocksInfoVisitor::Visit(
    VirtualMemoryAutoGrowthBestFitAllocator* allocator) {
  std::vector<std::pair<size_t, uintptr_t>> keys;
  for (const auto& item : allocator->GetFreeBlocks()) {
    size_t size = item.first.first;
    uintptr_t addr = reinterpret_cast<uintptr_t>(item.first.second);
    keys.emplace_back(size, addr);
  }
  if (!keys.empty()) {
    free_blocks_info_.push_back(keys);
  }
}

void VMMFreeBlocksInfoVisitor::Visit(
    VMMAutoGrowthBestFitAllocatorV2* allocator) {
  auto info = allocator->SnapshotFreeBlockInfo();
  if (!info.empty()) {
    free_blocks_info_.push_back(std::move(info));
  }
}

void AllBlocksInfoVisitor::Visit(
    VirtualMemoryAutoGrowthBestFitMultiScalePoolAllocator* allocator) {
  if (pool_filter_ != PoolFilter::kLargeOnly) {
    if (allocator->GetSmallAllocator())
      allocator->GetSmallAllocator()->Accept(this);
  }
  if (pool_filter_ != PoolFilter::kSmallOnly) {
    if (allocator->GetLargeAllocator())
      allocator->GetLargeAllocator()->Accept(this);
  }
}

void AllBlocksInfoVisitor::Visit(
    VMMAutoGrowthBestFitMultiPoolAllocatorV2* allocator) {
  if (pool_filter_ != PoolFilter::kLargeOnly && allocator->small_allocator()) {
    allocator->small_allocator()->Accept(this);
  }
  if (pool_filter_ != PoolFilter::kSmallOnly &&
      allocator->large_pool_allocator()) {
    allocator->large_pool_allocator()->Accept(this);
  }
}

void AllBlocksInfoVisitor::Visit(
    VirtualMemoryAutoGrowthBestFitAllocator* allocator) {
  std::vector<std::tuple<size_t, uintptr_t, bool>> info;
  for (const auto& item : allocator->GetAllBlocks()) {
    size_t size = item.size_;
    uintptr_t addr = reinterpret_cast<uintptr_t>(item.ptr_);
    bool is_free = item.is_free_;
    info.emplace_back(size, addr, is_free);
  }
  if (!info.empty()) {
    all_blocks_info_.push_back(info);
  }
}

void AllBlocksInfoVisitor::Visit(VMMAutoGrowthBestFitAllocatorV2* allocator) {
  auto info = allocator->SnapshotBlockInfo();
  if (!info.empty()) {
    all_blocks_info_.push_back(std::move(info));
  }
}

void AllBlocksInfoVisitor::Visit(
    DualEndVirtualMemoryAutoGrowthBestFitAllocator* allocator) {
  auto info = allocator->SnapshotBlockInfo();
  if (!info.empty()) {
    all_blocks_info_.push_back(std::move(info));
  }
}

void AllBlocksInfoVisitor::Visit(AutoGrowthBestFitAllocator* allocator) {
  std::lock_guard<SpinLock> guard(allocator->spinlock_);
  for (const auto& chunk : allocator->chunks_) {
    std::vector<std::tuple<size_t, uintptr_t, bool>> info;
    for (const auto& block : chunk.blocks_) {
      info.emplace_back(
          block.size_, reinterpret_cast<uintptr_t>(block.ptr_), block.is_free_);
    }
    if (!info.empty()) {
      all_blocks_info_.push_back(std::move(info));
    }
  }
}

void VMMAllocateRecordEventsVisitor::Visit(
    VirtualMemoryAutoGrowthBestFitMultiScalePoolAllocator* allocator) {
  allocate_record_event_ = allocator->GetEvents();
}

void VMMAllocateCompactSizeVisitor::Visit(
    VirtualMemoryAutoGrowthBestFitMultiScalePoolAllocator* allocator) {
  allocate_compact_size_ = allocator->GetCompactSize();
}

void VmmTensorPartsVisitor::Visit(
    VirtualMemoryAutoGrowthBestFitAllocator* allocator) {
  if (found_) {
    return;
  }
  std::vector<BlockPart> parts;
  if (allocator->CollectTensorParts(target_ptr_, target_size_, &parts)) {
    found_ = true;
    parts_ = std::move(parts);
    return;
  }
  allocator->GetUnderLyingAllocator()->Accept(this);
}

void VmmTensorPartsVisitor::Visit(VMMAutoGrowthBestFitAllocatorV2* allocator) {
  if (found_) {
    return;
  }
  std::vector<BlockPart> parts;
  if (allocator->CollectTensorParts(
          target_ptr_, target_size_, &parts, mark_ipc_exported_)) {
    found_ = true;
    parts_ = std::move(parts);
  }
}

void VmmTensorPartsVisitor::Visit(
    VMMAutoGrowthBestFitMultiPoolAllocatorV2* allocator) {
  if (found_) {
    return;
  }
  if (allocator->small_allocator()) {
    allocator->small_allocator()->Accept(this);
  }
  if (found_) {
    return;
  }
  if (allocator->large_pool_allocator()) {
    allocator->large_pool_allocator()->Accept(this);
  }
}
#endif
}  // namespace memory
}  // namespace paddle
