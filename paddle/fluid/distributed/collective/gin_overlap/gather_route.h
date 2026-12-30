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
// Note: kMesh2D routing/transfer helpers below are unit-tested here and wired
// into GinGradCommScheduler in a follow-up PR; callers using kMesh2D must
// dispatch on route.algo and route.WaitsForArrivals() (not route.is_relay).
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
  // Mesh2D Hop-1 sender along the fast axis (row_group in row-major, col_group
  // in column-major): optionally waits intra-node when ranks_per_node > 1,
  // then puts its contiguous node chunk (ranks_per_node * shard) to the
  // same-slow-axis relay or owner.
  kMeshFirstHopSender = 3,
  // Mesh2D Hop-2 relay along the slow axis (col_group in row-major, row_group
  // in column-major): waits intra-node when ranks_per_node > 1 and waits for
  // FastSize - 1 Hop-1 puts, then puts its contiguous slow-axis block
  // (SlowStride * shard) to the owner.
  kMeshSecondHopRelay = 4,
};

// Strided coordinate layout of a 2D node mesh (rows x cols nodes, each with
// ranks_per_node local ranks):
//   rank = row * row_stride + col * col_stride + local_rank.
// Row-major:    row_stride = cols * ranks_per_node, col_stride = ranks_per_node
// Column-major: row_stride = 1, col_stride = rows (requires ranks_per_node ==
// 1).
struct GinMeshLayout {
  int rows{1};
  int cols{1};
  int ranks_per_node{1};
  int row_stride{1};
  int col_stride{1};

  static GinMeshLayout RowMajor(int rows, int cols, int ranks_per_node) {
    return GinMeshLayout{
        rows, cols, ranks_per_node, cols * ranks_per_node, ranks_per_node};
  }

  static GinMeshLayout ColMajor(int rows, int cols) {
    return GinMeshLayout{rows, cols, 1, 1, rows};
  }

  bool IsColMajor() const { return col_stride > row_stride; }
  int TotalNodes() const { return rows * cols; }
  int TotalSize() const { return rows * cols * ranks_per_node; }
  int Rank(int row, int col, int local_rank = 0) const {
    return row * row_stride + col * col_stride + local_rank;
  }
  int Local(int rank) const { return rank % ranks_per_node; }
  int Row(int rank) const { return (rank / row_stride) % rows; }
  int Col(int rank) const { return (rank / col_stride) % cols; }
  // Fast axis (contiguous in send_window, traversed in Hop 1 of gather):
  // col in row-major, row in column-major.
  int FastSize() const { return IsColMajor() ? rows : cols; }
  int SlowStride() const { return IsColMajor() ? col_stride : row_stride; }
  int FastCoord(int rank) const { return IsColMajor() ? Row(rank) : Col(rank); }
  int SlowCoord(int rank) const { return IsColMajor() ? Col(rank) : Row(rank); }
};

// Per-rank routing table entry for one 2D gather bucket.
struct GinGatherRoute {
  GinGatherAlgo algo{GinGatherAlgo::kFlat};
  GinGatherRole role{GinGatherRole::kSender};
  bool is_owner{false};
  // True only for a direct kHierarchical node relay (role == kRelay). Always
  // false for kMesh2D so mesh routes cannot be confused with direct relays;
  // callers that handle both direct and mesh2d routes should check
  // WaitsForArrivals().
  bool is_relay{false};
  // True when this rank's outgoing Put targets col_group instead of
  // group/row_group.
  bool use_col_group{false};
  // Target rank in the communicator of this rank's outgoing transfer:
  //   - kFlat / kHierarchical: group rank in [0, num_nodes * ranks_per_node)
  //     (-1 for owner and relays).
  //   - kMesh2D:
  //       use_col_group == false: row_group rank in [0, cols * ranks_per_node)
  //       use_col_group == true:  col_group rank in [0, rows)
  //       kOwner:                 -1
  int send_target{-1};
  // Owner only (direct flat/hierarchical): number of inter-node senders
  // (num_nodes - 1 when hierarchical, else (num_nodes - 1) * ranks_per_node).
  int num_inter_senders{0};
  // Mesh2D: number of puts (cols - 1) arriving on row_group host window
  // (owner, or Hop-2 relay when Hop 1 ran along row_group).
  int num_row_senders{0};
  // Mesh2D: number of puts (rows - 1) arriving on col_group host window
  // (owner, or Hop-2 relay when Hop 1 ran along col_group).
  int num_col_senders{0};
  // Owner or relay: node-local indices in [0, ranks_per_node) of same-node
  // peers that copy their shards to this rank.
  std::vector<int> intra_senders;

  // True when this non-owner rank must wait for arrival counter(s) before
  // issuing its outgoing Put (direct kHierarchical relay, kMesh2D Hop-1 sender
  // when ranks_per_node > 1, or kMesh2D Hop-2 relay).
  bool WaitsForArrivals() const {
    return !is_owner && (is_relay || !intra_senders.empty() ||
                         num_row_senders > 0 || num_col_senders > 0);
  }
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

// Builds a two-hop 2D-mesh gather route for `rank` in `layout` (rows x cols x
// ranks_per_node). Leaves `route.is_relay` false so kMesh2D routes are never
// misclassified as direct kHierarchical relays; callers check
// `route.WaitsForArrivals()` to defer sending and dispatch on `route.algo` to
// `BuildGinMesh2DGatherTransfer()`. (Not yet wired into GinGradCommScheduler;
// scheduler integration lands in a follow-up PR.)
inline GinGatherRoute BuildGinMesh2DGatherRoute(int rank,
                                                const GinMeshLayout& layout,
                                                int owner) {
  GinGatherRoute route;
  route.algo = GinGatherAlgo::kMesh2D;
  const bool first_hop_uses_col = layout.IsColMajor();
  const int local = layout.Local(rank);
  const int fast = layout.FastCoord(rank);
  const int owner_local = layout.Local(owner);
  const int owner_fast = layout.FastCoord(owner);
  const int owner_slow = layout.SlowCoord(owner);

  if (rank == owner) {
    route.role = GinGatherRole::kOwner;
    route.is_owner = true;
    route.num_row_senders = layout.cols - 1;
    route.num_col_senders = layout.rows - 1;
  } else if (local != owner_local) {
    route.role = GinGatherRole::kSender;
    route.send_target = layout.Col(rank) * layout.ranks_per_node + owner_local;
  } else if (fast != owner_fast) {
    route.role = GinGatherRole::kMeshFirstHopSender;
    route.use_col_group = first_hop_uses_col;
    route.send_target =
        route.use_col_group
            ? owner_fast
            : (owner_fast * layout.ranks_per_node + owner_local);
  } else {
    route.role = GinGatherRole::kMeshSecondHopRelay;
    route.use_col_group = !first_hop_uses_col;
    route.send_target =
        route.use_col_group
            ? owner_slow
            : (owner_slow * layout.ranks_per_node + owner_local);
    if (first_hop_uses_col) {
      route.num_col_senders = layout.FastSize() - 1;
    } else {
      route.num_row_senders = layout.FastSize() - 1;
    }
  }

  if (route.role != GinGatherRole::kSender) {
    for (int local_rank = 0; local_rank < layout.ranks_per_node; ++local_rank) {
      if (local_rank != local) {
        route.intra_senders.push_back(local_rank);
      }
    }
  }
  return route;
}

// Builds a direct (kFlat / kHierarchical) gather transfer. Returns an invalid
// transfer for owners and for kMesh2D routes (use BuildGinMesh2DGatherTransfer
// for kMesh2D).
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
  if (route.is_owner || route.algo == GinGatherAlgo::kMesh2D) return xfer;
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

// Builds a two-hop kMesh2D gather transfer operating on the post-FINAL_SUM
// bucket send_window (layout.TotalSize() shards indexed by global rank
// layout.Rank(row, col, local_rank), where each rank's FINAL_SUM wrote its
// single reduced shard at send_offset + rank * shard_bytes). Note that this
// buffer is the full-bucket grad_storage send_window, NOT the reduce-scatter
// [mesh_cols][mesh_rows] row_send scratch buffer produced by
// LaunchMeshIntraSum. Returns an invalid transfer for owners or non-kMesh2D
// routes.
inline GinGatherTransfer BuildGinMesh2DGatherTransfer(
    const GinGatherRoute& route,
    int rank,
    const GinMeshLayout& layout,
    int64_t send_offset,
    int64_t shard_bytes,
    int64_t row_arrive_offset,
    int64_t col_arrive_offset,
    int64_t intra_arrive_offset,
    int64_t counter_bytes) {
  GinGatherTransfer xfer;
  if (route.role == GinGatherRole::kOwner ||
      route.algo != GinGatherAlgo::kMesh2D) {
    return xfer;
  }
  xfer.valid = true;
  xfer.peer = route.send_target;
  xfer.use_col_group = route.use_col_group;
  if (route.role == GinGatherRole::kSender) {
    xfer.is_intra = true;
    xfer.offset = send_offset + static_cast<int64_t>(rank) * shard_bytes;
    xfer.bytes = shard_bytes;
    xfer.counter_offset =
        intra_arrive_offset + counter_bytes * layout.Local(rank);
    return xfer;
  }
  xfer.is_intra = false;
  xfer.counter_offset =
      xfer.use_col_group ? col_arrive_offset : row_arrive_offset;
  if (route.role == GinGatherRole::kMeshFirstHopSender) {
    const int node_base_rank = rank - layout.Local(rank);
    xfer.offset =
        send_offset + static_cast<int64_t>(node_base_rank) * shard_bytes;
    xfer.bytes = static_cast<int64_t>(layout.ranks_per_node) * shard_bytes;
    return xfer;
  }
  // kMeshSecondHopRelay: contiguous slow-axis block of SlowStride shards.
  const int slow_index = layout.SlowCoord(rank);
  const int64_t block_bytes =
      static_cast<int64_t>(layout.SlowStride()) * shard_bytes;
  xfer.offset = send_offset + static_cast<int64_t>(slow_index) * block_bytes;
  xfer.bytes = block_bytes;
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
