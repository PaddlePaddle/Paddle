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

#include <cstdint>
#include <vector>

namespace paddle {
namespace distributed {

// Algorithm used by GinGradCommScheduler for 2D gradient bucket gather.
enum class GinGatherAlgo {
  kFlat = 0,
  kHierarchical = 1,
};

// Per-rank routing table entry for one 2D gather bucket.
struct GinGatherRoute {
  GinGatherAlgo algo{GinGatherAlgo::kFlat};
  bool is_owner{false};
  // True on a non-owner node's local rank matching the owner's rank_in_node
  // when hierarchical gather is selected.
  bool is_relay{false};
  // Group rank in [0, num_nodes * ranks_per_node) that a non-owner, non-relay
  // rank sends its shard to (the node's relay in hierarchical mode, or the
  // owner in flat mode). Set to -1 for the owner and relays.
  int send_target{-1};
  // Owner only: number of inter-node senders (num_nodes - 1 when hierarchical,
  // else (num_nodes - 1) * ranks_per_node).
  int num_inter_senders{0};
  // Owner or relay: node-local indices in [0, ranks_per_node) of same-node
  // peers that copy their shards to this rank.
  std::vector<int> intra_senders;
};

// One gather write (CopyToPeers intra-node or Put inter-node) produced by a
// non-owner rank (either a regular sender or a hierarchical relay).
struct GinGatherTransfer {
  bool valid{false};
  bool is_intra{false};
  int peer{-1};
  int64_t offset{0};
  int64_t bytes{0};
  int64_t counter_offset{0};
};

// Status returned by CheckGinIntraArrivals().
enum class GinArriveStatus {
  kReady = 0,
  kWaiting = 1,
  kOverflow = 2,
};

struct GinIntraArriveCheck {
  GinArriveStatus status{GinArriveStatus::kReady};
  int local_rank{-1};
  uint64_t value{0};
  uint64_t target{0};
};

inline GinGatherAlgo SelectGinGatherAlgo(bool is_dense,
                                         int num_nodes,
                                         int ranks_per_node) {
  if (is_dense && num_nodes > 1 && ranks_per_node > 1) {
    return GinGatherAlgo::kHierarchical;
  }
  return GinGatherAlgo::kFlat;
}

inline GinGatherRoute BuildGinGatherRoute(
    bool is_dense, int rank, int num_nodes, int ranks_per_node, int owner) {
  const GinGatherAlgo algo =
      SelectGinGatherAlgo(is_dense, num_nodes, ranks_per_node);
  const bool use_hier = algo == GinGatherAlgo::kHierarchical;
  const int node_index = rank / ranks_per_node;
  const int rank_in_node = rank % ranks_per_node;
  const int owner_node = owner / ranks_per_node;
  const int owner_local = owner % ranks_per_node;

  GinGatherRoute route;
  route.algo = algo;
  route.is_owner = rank == owner;
  route.is_relay =
      use_hier && (node_index != owner_node) && (rank_in_node == owner_local);
  if (!route.is_owner && !route.is_relay) {
    route.send_target =
        use_hier ? (node_index * ranks_per_node + owner_local) : owner;
  }
  if (route.is_owner) {
    route.num_inter_senders =
        use_hier ? (num_nodes - 1) : (num_nodes - 1) * ranks_per_node;
  }
  if (route.is_owner || route.is_relay) {
    for (int local_rank = 0; local_rank < ranks_per_node; ++local_rank) {
      if (local_rank != rank_in_node) {
        route.intra_senders.push_back(local_rank);
      }
    }
  }
  return route;
}

inline GinGatherTransfer BuildGinGatherTransfer(const GinGatherRoute& route,
                                                int rank,
                                                int ranks_per_node,
                                                int owner,
                                                int64_t send_offset,
                                                int64_t shard_bytes,
                                                int64_t arrive_offset,
                                                int64_t intra_arrive_offset,
                                                int64_t counter_bytes) {
  GinGatherTransfer xfer;
  if (route.is_owner) return xfer;
  const int node_index = rank / ranks_per_node;
  const int rank_in_node = rank % ranks_per_node;
  xfer.valid = true;
  if (route.is_relay) {
    const int64_t node_bytes =
        static_cast<int64_t>(ranks_per_node) * shard_bytes;
    xfer.is_intra = false;
    xfer.peer = owner;
    xfer.offset = send_offset + static_cast<int64_t>(node_index) * node_bytes;
    xfer.bytes = node_bytes;
    xfer.counter_offset = arrive_offset;
    return xfer;
  }
  xfer.peer = route.send_target;
  xfer.is_intra = (xfer.peer / ranks_per_node == node_index);
  xfer.offset = send_offset + static_cast<int64_t>(rank) * shard_bytes;
  xfer.bytes = shard_bytes;
  xfer.counter_offset =
      xfer.is_intra ? (intra_arrive_offset + counter_bytes * rank_in_node)
                    : arrive_offset;
  return xfer;
}

// Checks every same-node sender's arrival counter against `target`. Returns
// the first sender whose counter != target (kOverflow if above target,
// kWaiting if below), or kReady if every sender has reached target.
template <typename ReadCounter>
inline GinIntraArriveCheck CheckGinIntraArrivals(
    const std::vector<int>& intra_senders,
    uint64_t target,
    ReadCounter&& read_counter) {
  for (const int local_rank : intra_senders) {
    const uint64_t value = read_counter(local_rank);
    if (value != target) {
      return GinIntraArriveCheck{value > target ? GinArriveStatus::kOverflow
                                                : GinArriveStatus::kWaiting,
                                 local_rank,
                                 value,
                                 target};
    }
  }
  return GinIntraArriveCheck{};
}

}  // namespace distributed
}  // namespace paddle
