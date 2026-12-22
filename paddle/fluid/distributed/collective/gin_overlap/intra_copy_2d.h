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
#include <vector>

namespace paddle {
namespace distributed {

// Computes the tight byte span accessed by a 2D strided copy of `height` rows
// of `width` bytes with row stride `pitch`: (height - 1) * pitch + width.
// Returns false on invalid geometry (zero width/height or pitch < width) or
// size_t overflow.
inline bool ComputeCopy2DSpan(size_t width,
                              size_t height,
                              size_t pitch,
                              size_t* span_out) {
  if (span_out == nullptr || width == 0 || height == 0 || pitch < width) {
    return false;
  }
  const size_t rows_minus_one = height - 1;
  const size_t max_stride_bytes = std::numeric_limits<size_t>::max() - width;
  if (rows_minus_one > max_stride_bytes / pitch) {
    return false;
  }
  *span_out = rows_minus_one * pitch + width;
  return true;
}

// Returns true when intra-node copies should use per-peer 2D strided copies
// (Copy2DToPeers) instead of a single batched 1D copy (CopyToPeers).
// When num_nodes == 1, each peer only has one contiguous block, so a single
// cudaMemcpyBatchAsync submits all (ranks_per_node - 1) copies in one API call.
// When num_nodes > 1, 2D copies collapse (ranks_per_node - 1) * num_nodes
// discrete blocks into (ranks_per_node - 1) strided 2D copies.
inline bool UseGinIntraCopy2D(int num_nodes) { return num_nodes > 1; }

// One peer's intra-node copy geometry for
// GinGradCommScheduler::SubmitIntraCopy.
struct GinIntraCopy2DSpec {
  int local_rank{0};
  int peer{0};
  int row{0};
  size_t src_offset{0};
  size_t src_pitch{0};
  size_t dst_offset{0};
  size_t dst_pitch{0};
  size_t width{0};
  size_t height{0};
};

// Builds the (ranks_per_node - 1) 2D copy descriptors for one rank in
// ring-rotated peer order: step = 1 .. ranks_per_node - 1 targets
// local_rank = (rank_in_node + step) % ranks_per_node. Each descriptor packs
// all `num_nodes` strided blocks of column `local_rank` from the local send
// window into `num_nodes` contiguous blocks at row `row` of the peer's
// intra-node recv segment.
inline std::vector<GinIntraCopy2DSpec> BuildGinIntraCopy2DSpecs(
    int node_index,
    int rank_in_node,
    int ranks_per_node,
    int num_nodes,
    int64_t send_offset,
    int64_t recv_intra_offset,
    int64_t block_bytes) {
  std::vector<GinIntraCopy2DSpec> specs;
  if (ranks_per_node < 2 || num_nodes <= 0 || block_bytes <= 0) {
    return specs;
  }
  specs.reserve(static_cast<size_t>(ranks_per_node - 1));
  const size_t width = static_cast<size_t>(block_bytes);
  const size_t src_pitch =
      static_cast<size_t>(static_cast<int64_t>(ranks_per_node) * block_bytes);
  const size_t height = static_cast<size_t>(num_nodes);
  for (int step = 1; step < ranks_per_node; ++step) {
    const int local_rank = (rank_in_node + step) % ranks_per_node;
    const int peer = node_index * ranks_per_node + local_rank;
    // This rank's row on receiver `local_rank`.
    const int row = local_rank > rank_in_node ? rank_in_node : rank_in_node - 1;
    GinIntraCopy2DSpec spec;
    spec.local_rank = local_rank;
    spec.peer = peer;
    spec.row = row;
    spec.src_offset = static_cast<size_t>(
        send_offset + static_cast<int64_t>(local_rank) * block_bytes);
    spec.src_pitch = src_pitch;
    spec.dst_offset =
        static_cast<size_t>(recv_intra_offset + static_cast<int64_t>(row) *
                                                    num_nodes * block_bytes);
    spec.dst_pitch = width;
    spec.width = width;
    spec.height = height;
    specs.push_back(spec);
  }
  return specs;
}

}  // namespace distributed
}  // namespace paddle
