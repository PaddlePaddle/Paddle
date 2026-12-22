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

// Arguments of the GIN primitives of ProcessGroupNCCL, one struct per
// primitive, used by callers and by the kernels of comm.h alike.
//
// A window is a handle returned by ProcessGroupNCCL.register_comm_buffer() or
// ProcessGroupNCCL::AllocHostWindow() on the group; it names the window of
// this rank, and the same handle addresses the matching window on every peer.
// `peer` is a rank of the group. Offsets and sizes are in bytes.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace paddle {
namespace distributed {

// ProcessGroupNCCL::Put: a GIN put of `bytes` bytes from `src_offset` of this
// rank's `src_window` to `dst_offset` of `dst_window` on `peer`, followed by
// an increment by 1 of the u64 counter at `counter_offset` of `counter_window`
// on `peer`.
struct PutArgs {
  void* src_window{nullptr};
  size_t src_offset{0};
  void* dst_window{nullptr};
  size_t dst_offset{0};
  size_t bytes{0};
  int peer{0};
  void* counter_window{nullptr};
  size_t counter_offset{0};
};

// ProcessGroupNCCL::IncrementPeerCounter: an increment by 1 of the u64 counter
// at `counter_offset` of `counter_window` on `peer`.
struct IncrementPeerCounterArgs {
  int peer{0};
  void* counter_window{nullptr};
  size_t counter_offset{0};
  // Set by ProcessGroupNCCL, callers leave it empty: the LSA address of the
  // counter when `peer` is in this rank's LSA team (the increment is then a
  // system-scope atomic add), nullptr otherwise (a GIN signal).
  uint64_t* lsa_counter{nullptr};
};

// ProcessGroupNCCL::CopyToPeers: a copy of `bytes` bytes from `src_offset` of
// this rank's `src_window` to `dst_offset` of `dst_window` on `peer`, which
// must be in this rank's LSA team.
struct CopyToPeersArgs {
  void* src_window{nullptr};
  size_t src_offset{0};
  void* dst_window{nullptr};
  size_t dst_offset{0};
  int peer{0};
  size_t bytes{0};
};

namespace gin_overlap {

constexpr int kMaxOpsPerLaunch = 32;

// The operations of one launch: puts[0, count) / increments[0, count).
struct PutBatch {
  PutArgs puts[kMaxOpsPerLaunch];
  int count{0};
  int context_offset{0};
};

struct IncrementPeerCounterBatch {
  IncrementPeerCounterArgs increments[kMaxOpsPerLaunch];
  int count{0};
};

// Resolves the grid size of PutKernel: 0 (or non-positive) defaults to a
// single warp block (<<<1, kMaxOpsPerLaunch>>>).
inline int ResolvePutGridBlocks(int num_blocks) {
  return num_blocks > 0 ? num_blocks : 1;
}

// Computes the starting GIN context index for a prepared PutBatch without
// signed integer overflow.
inline int ComputePutBatchContextOffset(int base_context_offset,
                                        int batch_context_offset,
                                        int num_gin_contexts) {
  return (base_context_offset % num_gin_contexts +
          batch_context_offset % num_gin_contexts) %
         num_gin_contexts;
}

// Splits `puts` into PutBatch chunks of at most kMaxOpsPerLaunch entries.
// Each batch stores its starting op index in `puts` as context_offset
// (0, kMaxOpsPerLaunch, 2 * kMaxOpsPerLaunch, ...).
inline std::vector<PutBatch> PackPutBatches(const std::vector<PutArgs>& puts) {
  std::vector<PutBatch> batches;
  if (puts.empty()) {
    return batches;
  }
  batches.reserve((puts.size() + kMaxOpsPerLaunch - 1) / kMaxOpsPerLaunch);
  PutBatch batch{};
  int batch_start = 0;
  for (size_t i = 0; i < puts.size(); ++i) {
    batch.puts[batch.count++] = puts[i];
    if (batch.count == kMaxOpsPerLaunch) {
      batch.context_offset = batch_start;
      batches.push_back(batch);
      batch = PutBatch{};
      batch_start += kMaxOpsPerLaunch;
    }
  }
  if (batch.count > 0) {
    batch.context_offset = batch_start;
    batches.push_back(batch);
  }
  return batches;
}

// Splits `increments` into IncrementPeerCounterBatch chunks of at most
// kMaxOpsPerLaunch entries, resolving each entry's lsa_counter via
// `resolve_lsa_counter(index, increment)`.
template <typename ResolveLsaCounter>
inline std::vector<IncrementPeerCounterBatch> PackIncrementPeerCounterBatches(
    const std::vector<IncrementPeerCounterArgs>& increments,
    ResolveLsaCounter&& resolve_lsa_counter) {
  std::vector<IncrementPeerCounterBatch> batches;
  if (increments.empty()) {
    return batches;
  }
  batches.reserve((increments.size() + kMaxOpsPerLaunch - 1) /
                  kMaxOpsPerLaunch);
  IncrementPeerCounterBatch batch{};
  for (size_t i = 0; i < increments.size(); ++i) {
    IncrementPeerCounterArgs& batched = batch.increments[batch.count++];
    batched = increments[i];
    batched.lsa_counter = resolve_lsa_counter(i, increments[i]);
    if (batch.count == kMaxOpsPerLaunch) {
      batches.push_back(batch);
      batch = IncrementPeerCounterBatch{};
    }
  }
  if (batch.count > 0) {
    batches.push_back(batch);
  }
  return batches;
}

}  // namespace gin_overlap

}  // namespace distributed
}  // namespace paddle
