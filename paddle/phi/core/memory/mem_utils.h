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

#pragma once

#include <cstdint>
#include <list>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "paddle/phi/core/memory/allocation/allocator.h"
#include "paddle/phi/core/memory/allocation/memory_history_recorder.h"
#include "paddle/phi/core/memory/allocation/spin_lock.h"
#include "paddle/phi/core/memory/allocation/vmm_ipc_allocation.h"

namespace paddle {

namespace memory {
namespace allocation {

struct BlockAllocation;
struct Block {
  Block(void* ptr,
        size_t size,
        bool is_free,
        BlockAllocation* allocation = nullptr)
      : ptr_(ptr), size_(size), is_free_(is_free), allocation_(allocation) {}

  void* ptr_;
  size_t size_;
  bool is_free_;
  BlockAllocation* allocation_;
  std::vector<BlockPart> parts_;
};

struct BlockAllocation : public Allocation {
  explicit BlockAllocation(const std::list<Block>::iterator& it, Place place)
      : Allocation(it->ptr_, it->size_, place), block_it_(it) {
    it->allocation_ = this;
  }
  std::list<Block>::iterator block_it_;
};

// Whether a free block of `block_size` should be split when serving an
// `alloc_size` request under `alignment`. Shared by the VMM best-fit and
// dual-end allocators.
bool NeedSplit(size_t block_size, size_t alignment, size_t alloc_size);

#if defined(PADDLE_WITH_CUDA)
// Build a BlockPart describing a single VMM chunk `[ptr, ptr+size)` on `device`
// by looking up the backing handle registered by CUDAVirtualMemAllocator.
BlockPart MakeBlockPart(void* ptr, size_t size, int device);
#endif
}  // namespace allocation

using allocation::Block;
using allocation::BlockAllocation;
/*!
 * Author: liujinnan
 * Note: MemoryCompactionStrategy is an abstract class that defines the
 * interface for memory compaction strategies. All memory compaction strategies
 * should inherit this base class and implement the corresponding interface.
 * Currently only supports the `TotalMemoryCompactor` strategy.
 */
class MemoryCompactionStrategy {
 public:
  virtual ~MemoryCompactionStrategy() = default;

  /*!
   * \brief TryFuse will create new IterMark and returns an aggregated IterSum
   * that only has one IterSplit with the new IterMark.
   * \param blocks A list of memory blocks to be compacted.
   * \param start_ptr A pointer to the start of the memory blocks.
   * \param end_ptr A pointer to the end of the memory blocks.
   * \return if return -1 mean compact failed, else return compacted size.
   */
  virtual size_t Compact(std::list<Block>& blocks,  // NOLINT
                         void* start_ptr,
                         void* end_ptr) = 0;
};

// `TotalMemoryCompactor` strategy will compact all free blocks to the
// whole memory pool by moving the non-free blocks.
class TotalMemoryCompactor final : public MemoryCompactionStrategy {
 public:
  size_t Compact(std::list<Block>& blocks,  // NOLINT
                 void* start_ptr,
                 void* end_ptr) override;
};

#if defined(PADDLE_WITH_CUDA)
// return a pair of <largest_free_block_size, sum_of_n_largest_free_block_size>
PADDLE_API extern std::pair<size_t, size_t> VmmMaxFreeSize(
    const GPUPlace& place, int32_t n);

// Try using Allocator to simulate an allocation, simulating a request for
// vector<size>.
PADDLE_API extern bool TryAllocBatch(const GPUPlace& place,
                                     const std::vector<size_t>& sizes);

// Compact memory of free blocks held by the VmmAllocator.
PADDLE_API extern size_t VmmCompact(const GPUPlace& place);

// Get VMM allocator free block info.
PADDLE_API extern std::vector<std::vector<std::pair<size_t, uintptr_t>>>
FreeBlockInfoOfVmmAllocator(const GPUPlace& place);

// Get allocator all block info.
PADDLE_API extern std::vector<std::vector<std::tuple<size_t, uintptr_t, bool>>>
AllBlockInfoOfAllocator(const GPUPlace& place);

// Get large pool block info only (skip small pool traversal).
PADDLE_API extern std::vector<std::vector<std::tuple<size_t, uintptr_t, bool>>>
LargePoolBlockInfo(const GPUPlace& place);

// Get small pool block info only (skip large pool traversal).
PADDLE_API extern std::vector<std::vector<std::tuple<size_t, uintptr_t, bool>>>
SmallPoolBlockInfo(const GPUPlace& place);

// Get allocate event when start FLAGS_record_alloc_event.
PADDLE_API extern std::vector<
    std::tuple<uintptr_t, bool, uint64_t, size_t, int64_t, int64_t>>
GetAllocateEvent(const GPUPlace& place);

// Get compact count and size when start FLAGS_enable_compact_mem.
PADDLE_API extern std::vector<size_t> GetCompactSize(const GPUPlace& place);

// Get the unified memory history trace (ALLOC / FREE_REQUESTED /
// FREE_COMPLETED events) for the given device, in chronological order. Only
// populated when memory history recording is enabled via
// MemoryHistoryRecorder::SetEnabled.
PADDLE_API extern std::vector<MemHistoryTraceEntry> GpuMemoryHistoryTrace(
    const GPUPlace& place);

namespace allocation {
class VMMAutoGrowthBestFitMultiPoolAllocatorV2;
}  // namespace allocation

// Return `title` framed like the "Error Message Summary:" section of Paddle
// error messages: "\n" + dashes + "\n" + title + "\n" + dashes + "\n". The
// dash lines are at least as long as the title.
PADDLE_API extern std::string MessageSectionHeader(const std::string& title);

// Write `blocks` (all_block_info layout: one inner list of
// (size, address, is_free) per group) as a Python literal to a new file
// mem_info.core.<YYYYmmdd_HHMMSS>_<usec>_gpu<device>_pid<pid>_<seq> in the
// current working directory. Never overwrites an existing file and removes a
// partially written one. Return "all_block_info saved to <absolute path>\n",
// or a "Failed to write all_block_info to <path>: <reason>.\n" line.
PADDLE_API extern std::string DumpAllBlockInfoToFile(
    const std::vector<std::vector<std::tuple<size_t, uintptr_t, bool>>>& blocks,
    int device);

// Return a one-line summary of `blocks`: group count with `group_names`,
// block count, mapped / used / free bytes, free block count and the largest
// free block.
PADDLE_API extern std::string AllBlockInfoSummary(
    const std::vector<std::vector<std::tuple<size_t, uintptr_t, bool>>>& blocks,
    const std::vector<std::string>& group_names);

// Return the three paddle.device.cuda.memory_summary tables (Global Memory
// Snapshot, Allocator Summary Statistics, Block Size Distribution) for
// `blocks`, using the same columns, size format and bucket boundaries as
// python/paddle/device/cuda/memory_analyzer.py. `allocated` and `reserved`
// are current device statistics; peaks are read from the device stats.
PADDLE_API extern std::string MemorySummaryTables(
    const std::vector<std::vector<std::tuple<size_t, uintptr_t, bool>>>& blocks,
    const GPUPlace& place,
    int64_t allocated,
    int64_t reserved,
    size_t driver_available,
    size_t driver_total);

// Build the diagnostics appended to a VMM V2 final OOM message: snapshot the
// failing allocator's nonempty pools (small, then large), then emit the
// summary line, the dump file result (also logged as a WARNING) and the
// memory_summary tables. Never throws; returns a single "diagnostics
// unavailable" line if the diagnostics cannot be built.
PADDLE_API extern std::string BuildOOMMemoryDiagnostics(
    allocation::VMMAutoGrowthBestFitMultiPoolAllocatorV2* allocator,
    const GPUPlace& place,
    int64_t allocated,
    int64_t reserved,
    size_t driver_available,
    size_t driver_total);
#endif

}  // namespace memory
}  // namespace paddle
