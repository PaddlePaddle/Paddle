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
  kMesh2D = 2,
};

// Role of a rank in a 2D gradient bucket gather.
enum class GinGatherRole {
  kOwner = 0,
  // Direct flat sender, or intra-node sender to local relay/owner.
  kSender = 1,
  // Direct hierarchical node relay (waits intra-node, puts node chunk to
  // owner).
  kRelay = 2,
  // Mesh2D row_group transfer:
  //   - Row-major (col_major == false, dense): Hop-1 relay (l == owner_l,
  //     c != owner_c); optionally waits intra-node (when ranks_per_node > 1),
  //     then puts its contiguous node chunk (L * shard) via row_group to
  //     (r, owner_c, owner_l).
  //   - Column-major (col_major == true, expert L == 1): Hop-2 relay
  //     (r == owner_r, c != owner_c); waits for R - 1 same-col Hop-1 puts on
  //     col_group, then puts its contiguous column chunk (R * shard) via
  //     row_group to owner (owner_r, owner_c).
  kMeshRowRelay = 3,
  // Mesh2D col_group transfer:
  //   - Row-major (col_major == false, dense): Hop-2 relay (l == owner_l,
  //     c == owner_c, r != owner_r); waits intra-node (when ranks_per_node > 1)
  //     and C - 1 same-row Hop-1 puts, then puts its contiguous row chunk
  //     (C * L * shard) via col_group to owner.
  //   - Column-major (col_major == true, expert L == 1): Hop-1 sender
  //     (r != owner_r); immediately puts its own shard via col_group to
  //     (owner_r, c) (owner when c == owner_c, else Hop-2 kMeshRowRelay).
  kMeshColRelay = 4,
};

// Per-rank routing table entry for one 2D gather bucket.
struct GinGatherRoute {
  GinGatherAlgo algo{GinGatherAlgo::kFlat};
  GinGatherRole role{GinGatherRole::kSender};
  bool is_owner{false};
  // True when this rank must wait for remote arrival(s) before issuing its
  // gather Put (direct hierarchical relay, row-major mesh2d row relay with
  // ranks_per_node > 1, row-major mesh2d col relay, or col-major mesh2d row
  // relay).
  bool is_relay{false};
  // True when this rank's outgoing Put targets col_group instead of
  // group/row_group (mesh2d kMeshColRelay only).
  bool use_col_group{false};
  // True when this mesh2d route uses column-major rank indexing (L == 1,
  // rank = col * mesh_rows + row), where columns are contiguous in send_window.
  bool col_major{false};
  // Target rank in the communicator of this rank's outgoing transfer:
  //   - kFlat / kHierarchical: group rank in [0, num_nodes * ranks_per_node)
  //     (-1 for owner and relays).
  //   - kMesh2D:
  //       kSender / kMeshRowRelay: row_group rank in [0, mesh_cols * L)
  //       kMeshColRelay:           col_group rank in [0, mesh_rows)
  //       kOwner:                  -1
  int send_target{-1};
  // Owner only (direct flat/hierarchical): number of inter-node senders
  // (num_nodes - 1 when hierarchical, else (num_nodes - 1) * ranks_per_node).
  int num_inter_senders{0};
  // Mesh2D owner or row-major kMeshColRelay: number of puts (mesh_cols - 1)
  // arriving on row_group host window.
  int num_row_senders{0};
  // Mesh2D owner or col-major kMeshRowRelay: number of puts (mesh_rows - 1)
  // arriving on col_group host window.
  int num_col_senders{0};
  // Owner or relay: node-local indices in [0, ranks_per_node) of same-node
  // peers that copy their shards to this rank.
  std::vector<int> intra_senders;
};

// One gather write (CopyToPeers intra-node or Put inter-node) produced by a
// non-owner rank (either a regular sender or a relay).
struct GinGatherTransfer {
  bool valid{false};
  bool is_intra{false};
  bool use_col_group{false};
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
  if (route.is_owner) {
    route.role = GinGatherRole::kOwner;
  } else if (route.is_relay) {
    route.role = GinGatherRole::kRelay;
  } else {
    route.role = GinGatherRole::kSender;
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

inline GinGatherRoute BuildGinMesh2DGatherRoute(int rank,
                                                int mesh_rows,
                                                int mesh_cols,
                                                int ranks_per_node,
                                                int owner,
                                                bool col_major = false) {
  GinGatherRoute route;
  route.algo = GinGatherAlgo::kMesh2D;
  route.col_major = col_major;
  if (col_major) {
    // Column-major (L == 1): rank = col * mesh_rows + row.
    const int row = rank % mesh_rows;
    const int owner_col = owner / mesh_rows;
    const int owner_row = owner % mesh_rows;
    if (rank == owner) {
      route.role = GinGatherRole::kOwner;
      route.is_owner = true;
      route.is_relay = false;
      route.num_row_senders = mesh_cols - 1;
      route.num_col_senders = mesh_rows - 1;
    } else if (row != owner_row) {
      // Hop 1 along col_group: send own shard directly to (owner_row, col).
      route.role = GinGatherRole::kMeshColRelay;
      route.is_owner = false;
      route.is_relay = false;
      route.use_col_group = true;
      route.send_target = owner_row;
    } else {
      // row == owner_row && col != owner_col: Hop 2 relay along row_group.
      route.role = GinGatherRole::kMeshRowRelay;
      route.is_owner = false;
      route.is_relay = true;
      route.use_col_group = false;
      route.send_target = owner_col;
      route.num_col_senders = mesh_rows - 1;
    }
    return route;
  }

  const int node_index = rank / ranks_per_node;
  const int rank_in_node = rank % ranks_per_node;
  const int col = node_index % mesh_cols;

  const int owner_node = owner / ranks_per_node;
  const int owner_local = owner % ranks_per_node;
  const int owner_row = owner_node / mesh_cols;
  const int owner_col = owner_node % mesh_cols;

  if (rank == owner) {
    route.role = GinGatherRole::kOwner;
    route.is_owner = true;
    route.is_relay = false;
    route.num_row_senders = mesh_cols - 1;
    route.num_col_senders = mesh_rows - 1;
  } else if (rank_in_node != owner_local) {
    route.role = GinGatherRole::kSender;
    route.is_owner = false;
    route.is_relay = false;
    route.send_target = col * ranks_per_node + owner_local;
  } else if (col != owner_col) {
    route.role = GinGatherRole::kMeshRowRelay;
    route.is_owner = false;
    // Only needs to wait as a relay when same-node peers copy into this rank.
    route.is_relay = ranks_per_node > 1;
    route.use_col_group = false;
    route.send_target = owner_col * ranks_per_node + owner_local;
  } else {
    // rank_in_node == owner_local && col == owner_col && row != owner_row
    route.role = GinGatherRole::kMeshColRelay;
    route.is_owner = false;
    route.is_relay = true;
    route.use_col_group = true;
    route.send_target = owner_row;
    route.num_row_senders = mesh_cols - 1;
  }

  if (route.role == GinGatherRole::kOwner ||
      route.role == GinGatherRole::kMeshRowRelay ||
      route.role == GinGatherRole::kMeshColRelay) {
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

inline GinGatherTransfer BuildGinMesh2DGatherTransfer(
    const GinGatherRoute& route,
    int rank,
    int mesh_rows,
    int mesh_cols,
    int ranks_per_node,
    int64_t send_offset,
    int64_t shard_bytes,
    int64_t row_arrive_offset,
    int64_t col_arrive_offset,
    int64_t intra_arrive_offset,
    int64_t counter_bytes) {
  GinGatherTransfer xfer;
  if (route.role == GinGatherRole::kOwner) return xfer;
  xfer.valid = true;
  if (route.col_major) {
    xfer.is_intra = false;
    xfer.use_col_group = route.use_col_group;
    xfer.peer = route.send_target;
    if (route.role == GinGatherRole::kMeshColRelay) {
      // Hop 1 along col_group: 1 shard.
      xfer.offset = send_offset + static_cast<int64_t>(rank) * shard_bytes;
      xfer.bytes = shard_bytes;
      xfer.counter_offset = col_arrive_offset;
      return xfer;
    }
    // kMeshRowRelay (Hop 2 along row_group): contiguous column of R shards.
    const int col = rank / mesh_rows;
    const int64_t col_bytes = static_cast<int64_t>(mesh_rows) * shard_bytes;
    xfer.offset = send_offset + static_cast<int64_t>(col) * col_bytes;
    xfer.bytes = col_bytes;
    xfer.counter_offset = row_arrive_offset;
    return xfer;
  }
  const int node_index = rank / ranks_per_node;
  const int rank_in_node = rank % ranks_per_node;
  const int row = node_index / mesh_cols;
  if (route.role == GinGatherRole::kSender) {
    xfer.is_intra = true;
    xfer.use_col_group = false;
    xfer.peer = route.send_target;
    xfer.offset = send_offset + static_cast<int64_t>(rank) * shard_bytes;
    xfer.bytes = shard_bytes;
    xfer.counter_offset = intra_arrive_offset + counter_bytes * rank_in_node;
    return xfer;
  }
  if (route.role == GinGatherRole::kMeshRowRelay) {
    const int64_t node_bytes =
        static_cast<int64_t>(ranks_per_node) * shard_bytes;
    xfer.is_intra = false;
    xfer.use_col_group = false;
    xfer.peer = route.send_target;
    xfer.offset = send_offset + static_cast<int64_t>(node_index) * node_bytes;
    xfer.bytes = node_bytes;
    xfer.counter_offset = row_arrive_offset;
    return xfer;
  }
  // kMeshColRelay
  const int64_t row_bytes =
      static_cast<int64_t>(mesh_cols) * ranks_per_node * shard_bytes;
  xfer.is_intra = false;
  xfer.use_col_group = true;
  xfer.peer = route.send_target;
  xfer.offset = send_offset + static_cast<int64_t>(row) * row_bytes;
  xfer.bytes = row_bytes;
  xfer.counter_offset = col_arrive_offset;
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
