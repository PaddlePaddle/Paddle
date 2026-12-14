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
  // Group rank in [0, group_size) that a non-owner, non-relay rank sends its
  // shard to (the node's relay in hierarchical mode, or the owner in flat
  // mode). Set to -1 for the owner and relays.
  int send_target{-1};
  // Owner only: number of inter-node senders (num_nodes - 1 when hierarchical,
  // else (num_nodes - 1) * ranks_per_node).
  int num_inter_senders{0};
  // Owner or relay: node-local indices in [0, ranks_per_node) of same-node
  // peers that copy their shards to this rank.
  std::vector<int> intra_senders;
};

inline GinGatherAlgo SelectGinGatherAlgo(bool is_dense,
                                         int num_nodes,
                                         int ranks_per_node) {
  if (is_dense && num_nodes > 1 && ranks_per_node > 1) {
    return GinGatherAlgo::kHierarchical;
  }
  return GinGatherAlgo::kFlat;
}

inline GinGatherRoute BuildGinGatherRoute(bool is_dense,
                                          int rank,
                                          int ranks_per_node,
                                          int num_nodes,
                                          int owner) {
  const GinGatherAlgo algo =
      SelectGinGatherAlgo(is_dense, num_nodes, ranks_per_node);
  const bool use_hier = algo == GinGatherAlgo::kHierarchical;
  const int node_index = rank / ranks_per_node;
  const int rank_in_node = rank % ranks_per_node;
  const int owner_node = owner / ranks_per_node;
  const int owner_local = owner % ranks_per_node;
  const int group_size = num_nodes * ranks_per_node;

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
    if (use_hier) {
      route.num_inter_senders = num_nodes - 1;
      for (int local_rank = 0; local_rank < ranks_per_node; ++local_rank) {
        if (local_rank != rank_in_node) {
          route.intra_senders.push_back(local_rank);
        }
      }
    } else {
      for (int peer = 0; peer < group_size; ++peer) {
        if (peer == rank) continue;
        if (peer / ranks_per_node != node_index) {
          ++route.num_inter_senders;
        } else {
          route.intra_senders.push_back(peer % ranks_per_node);
        }
      }
    }
  } else if (route.is_relay) {
    for (int local_rank = 0; local_rank < ranks_per_node; ++local_rank) {
      if (local_rank != rank_in_node) {
        route.intra_senders.push_back(local_rank);
      }
    }
  }
  return route;
}

}  // namespace distributed
}  // namespace paddle
