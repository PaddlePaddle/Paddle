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

#include <cstddef>

#include "paddle/common/macros.h"

namespace paddle::memory::allocation {

// Upper bound on free-block entries inspected per allocation.
constexpr std::size_t kFreeBlockMaxProbes = 32;

// Optional thread-local callback consulted by VMM free-block allocators to
// pick a clean (non-peer-busy) aligned sub-range
// `[ptr + *offset_out, ptr + *offset_out + alloc_size)` inside a free block.
//
// Contract: executes while the allocator holds its internal lock; MUST be
// non-allocating, non-blocking (try_lock only), and MUST NOT invoke CUDA APIs
// or re-enter any allocator. Returns true and writes a valid aligned offset
// into `offset_out` if a clean slice exists, or false to keep scanning.
using FreeBlockCleanOffsetFn = bool (*)(void* ctx,
                                        void* ptr,
                                        std::size_t block_size,
                                        std::size_t alloc_size,
                                        std::size_t alignment,
                                        std::size_t* offset_out);

struct FreeBlockPreference {
  FreeBlockCleanOffsetFn find_clean_offset_fn{nullptr};
  void* ctx{nullptr};
};

// Exported single-definition TLS accessor shared across hidden-visibility DSOs.
PADDLE_API FreeBlockPreference& GetThreadLocalFreeBlockPreference();

// RAII guard that temporarily overrides the thread-local FreeBlockPreference.
class ScopedFreeBlockPreference {
 public:
  explicit ScopedFreeBlockPreference(FreeBlockPreference pref)
      : prev_(GetThreadLocalFreeBlockPreference()) {
    GetThreadLocalFreeBlockPreference() = pref;
  }
  ~ScopedFreeBlockPreference() { GetThreadLocalFreeBlockPreference() = prev_; }

  ScopedFreeBlockPreference(const ScopedFreeBlockPreference&) = delete;
  ScopedFreeBlockPreference& operator=(const ScopedFreeBlockPreference&) =
      delete;

 private:
  FreeBlockPreference prev_;
};

// Scan ascending from `*it` (best-fit start) up to `kFreeBlockMaxProbes`
// entries and pick the smallest free block with a clean slice, updating `*it`
// and returning the slice's byte offset. Falls back to original `*it` at
// offset 0 if the hook is inactive or no clean slice is found.
//
// `free_blocks` maps `(block_size, block_ptr) -> block_iter`.
// `is_eligible(it)` skips stale index entries (e.g. VMM V2), and
// `can_split(block_size)` reports whether the allocator splits a larger block
// rather than returning the entire block (e.g. VMM V1 `NeedSplit`).
template <typename MapT, typename IsEligibleFn, typename CanSplitFn>
std::size_t SelectCleanFreeBlock(const MapT& free_blocks,
                                 typename MapT::iterator* it,
                                 std::size_t size,
                                 std::size_t alignment,
                                 IsEligibleFn is_eligible,
                                 CanSplitFn can_split) {
  const auto& pref = GetThreadLocalFreeBlockPreference();
  if (LIKELY(pref.find_clean_offset_fn == nullptr)) {
    return 0;
  }

  std::size_t probes = 0;
  for (auto scan = *it;
       scan != free_blocks.end() && probes < kFreeBlockMaxProbes;
       ++scan, ++probes) {
    if (scan != *it && !is_eligible(scan)) {
      continue;
    }
    const std::size_t cand_size = scan->first.first;
    const std::size_t req = can_split(cand_size) ? size : cand_size;
    std::size_t off = 0;
    if (pref.find_clean_offset_fn(
            pref.ctx, scan->first.second, cand_size, req, alignment, &off) &&
        off <= cand_size - req && (alignment <= 1 || off % alignment == 0)) {
      *it = scan;
      return off;
    }
  }
  return 0;
}

}  // namespace paddle::memory::allocation
