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
#include <cstdint>
#include <limits>

#include "paddle/common/macros.h"

namespace paddle {
namespace memory {
namespace allocation {

// Sentinel returned when no clean slice of the requested size exists in a
// candidate free block.
constexpr std::size_t kFreeBlockNoCleanOffset =
    std::numeric_limits<std::size_t>::max();

// Sentinel returned when inspection is temporarily unavailable (e.g., lock
// contention).
constexpr std::size_t kFreeBlockOffsetUnavailable =
    std::numeric_limits<std::size_t>::max() - 1;

// Optional thread-local hook consulted by free-block allocators inside
// AllocFromFreeBlocks (peek-then-take) to find the lowest-address aligned
// clean (same-stream or GPU-idle) slice inside a free block without allocating
// and re-freeing candidates.
//
// Contract: executes while the underlying allocator holds its internal lock.
// Implementations MUST be non-allocating, non-blocking (use try_lock if
// touching external state), and MUST NOT invoke CUDA runtime/driver calls or
// re-enter any allocator. Callers guarantee candidate block bases are aligned
// to `alignment`.
using FreeBlockCleanOffsetFn = std::size_t (*)(void* ctx,
                                               void* ptr,
                                               std::size_t block_size,
                                               std::size_t alloc_size,
                                               std::size_t alignment);

struct FreeBlockPreference {
  FreeBlockCleanOffsetFn find_clean_offset_fn{nullptr};
  void* ctx{nullptr};
  std::size_t max_probes{32};
  // When true, the underlying pool refuses physical memory growth and returns
  // nullptr on miss so the caller can reclaim completed deferred frees first.
  bool no_grow{false};
};

// Exported single-definition accessor for the current thread's
// FreeBlockPreference across -fvisibility=hidden shared libraries.
PADDLE_API FreeBlockPreference& GetThreadLocalFreeBlockPreference();

// RAII guard that temporarily overrides the thread-local FreeBlockPreference.
class PADDLE_API ScopedFreeBlockPreference {
 public:
  explicit ScopedFreeBlockPreference(const FreeBlockPreference& pref);
  ~ScopedFreeBlockPreference();

  ScopedFreeBlockPreference(const ScopedFreeBlockPreference&) = delete;
  ScopedFreeBlockPreference& operator=(const ScopedFreeBlockPreference&) =
      delete;

 private:
  FreeBlockPreference prev_;
};

template <typename Iterator>
struct FreeBlockChoice {
  Iterator it;
  std::size_t offset{0};
  bool found{false};
};

// Stream-aware free-block selector shared by VMM V1, VMM V2, and
// AutoGrowthBestFit backends.
//
// Single rule (always pack low-to-high): scan ascending from `first_fit` up to
// `pref.max_probes` eligible free blocks and take the smallest block with a
// clean slice `[ptr + offset, ptr + offset + req)` (skipping any peer-busy
// prefix while keeping the high end of the block free for VMM tail_reuse).
// If no clean slice is found within `max_probes` (or inspection contends),
// fall back to `first_fit` at offset 0 so the caller synchronizes rather than
// growing the pool.
template <typename MapT,
          typename IsEligibleFn,
          typename CanSplitFn,
          typename GetPtrFn,
          typename GetSizeFn>
FreeBlockChoice<typename MapT::iterator> SelectFreeBlock(
    MapT* free_blocks,
    typename MapT::iterator first_fit,
    std::size_t size,
    std::size_t alignment,
    const FreeBlockPreference& pref,
    IsEligibleFn is_eligible,
    CanSplitFn can_split,
    GetPtrFn get_ptr,
    GetSizeFn get_size) {
  if (first_fit == free_blocks->end()) {
    return {free_blocks->end(), 0, false};
  }
  if (LIKELY(pref.find_clean_offset_fn == nullptr || pref.max_probes <= 1)) {
    return {first_fit, 0, true};
  }

  constexpr std::size_t kMaxStaleSkips = 16;
  std::size_t probes = 0;
  std::size_t stale_skips = 0;

  for (auto scan = first_fit;
       scan != free_blocks->end() && probes < pref.max_probes;
       ++scan) {
    if (scan != first_fit && !is_eligible(scan)) {
      if (++stale_skips >= kMaxStaleSkips) {
        break;
      }
      continue;
    }
    ++probes;
    const std::size_t cand_size = get_size(scan);
    const std::size_t req = can_split(scan) ? size : cand_size;
    const std::size_t off = pref.find_clean_offset_fn(
        pref.ctx, get_ptr(scan), cand_size, req, alignment);
    if (off == kFreeBlockOffsetUnavailable) {
      break;
    }
    if (off != kFreeBlockNoCleanOffset) {
      return {scan, off, true};
    }
  }

  return {first_fit, 0, true};
}

}  // namespace allocation
}  // namespace memory
}  // namespace paddle
