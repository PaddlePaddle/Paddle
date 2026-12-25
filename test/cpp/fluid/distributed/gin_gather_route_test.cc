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

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#include "gtest/gtest.h"
#include "paddle/fluid/distributed/collective/gin_overlap/gather_route.h"

namespace paddle {
namespace distributed {
namespace {

TEST(GinGatherRouteTest, SelectAlgo) {
  EXPECT_EQ(SelectGinGatherAlgo(/*is_dense=*/true, 1, 8), GinGatherAlgo::kFlat);
  EXPECT_EQ(SelectGinGatherAlgo(/*is_dense=*/true, 4, 1), GinGatherAlgo::kFlat);
  EXPECT_EQ(SelectGinGatherAlgo(/*is_dense=*/false, 4, 8),
            GinGatherAlgo::kFlat);
  EXPECT_EQ(SelectGinGatherAlgo(/*is_dense=*/true, 2, 2),
            GinGatherAlgo::kHierarchical);
  EXPECT_EQ(SelectGinGatherAlgo(/*is_dense=*/true, 8, 8),
            GinGatherAlgo::kHierarchical);
}

TEST(GinGatherRouteTest, HierarchicalRouteExhaustive) {
  struct Topology {
    int num_nodes;
    int ranks_per_node;
  };
  const Topology topologies[] = {{2, 2}, {2, 4}, {4, 8}};

  for (const Topology& topo : topologies) {
    const int n = topo.num_nodes;
    const int r = topo.ranks_per_node;
    const int world_size = n * r;
    for (int owner = 0; owner < world_size; ++owner) {
      const int owner_node = owner / r;
      const int owner_local = owner % r;

      std::vector<GinGatherRoute> routes(world_size);
      std::vector<std::vector<int>> received_intra(world_size);
      int owner_count = 0;
      int relay_count = 0;
      int inter_puts_to_owner = 0;

      for (int rank = 0; rank < world_size; ++rank) {
        routes[rank] =
            BuildGinGatherRoute(/*is_dense=*/true, rank, n, r, owner);
        const GinGatherRoute& route = routes[rank];
        const int node = rank / r;
        const int local = rank % r;

        EXPECT_EQ(route.algo, GinGatherAlgo::kHierarchical);
        if (route.is_owner) {
          ++owner_count;
          EXPECT_EQ(rank, owner);
          EXPECT_FALSE(route.is_relay);
          EXPECT_EQ(route.send_target, -1);
          EXPECT_EQ(route.num_inter_senders, n - 1);
          EXPECT_EQ(static_cast<int>(route.intra_senders.size()), r - 1);
        } else if (route.is_relay) {
          ++relay_count;
          EXPECT_NE(node, owner_node);
          EXPECT_EQ(local, owner_local);
          EXPECT_EQ(route.send_target, -1);
          EXPECT_EQ(route.num_inter_senders, 0);
          EXPECT_EQ(static_cast<int>(route.intra_senders.size()), r - 1);
          ++inter_puts_to_owner;
        } else {
          const int expected_target = node * r + owner_local;
          EXPECT_EQ(route.send_target, expected_target);
          EXPECT_EQ(route.send_target / r, node);
          EXPECT_EQ(route.num_inter_senders, 0);
          EXPECT_TRUE(route.intra_senders.empty());
          received_intra[route.send_target].push_back(local);
        }
      }

      EXPECT_EQ(owner_count, 1);
      EXPECT_EQ(relay_count, n - 1);
      EXPECT_EQ(inter_puts_to_owner, routes[owner].num_inter_senders);

      for (int rank = 0; rank < world_size; ++rank) {
        std::sort(received_intra[rank].begin(), received_intra[rank].end());
        std::vector<int> expected = routes[rank].intra_senders;
        std::sort(expected.begin(), expected.end());
        EXPECT_EQ(received_intra[rank], expected);
      }
    }
  }
}

TEST(GinGatherRouteTest, FlatRouteExhaustive) {
  struct Case {
    bool is_dense;
    int num_nodes;
    int ranks_per_node;
  };
  const Case cases[] = {
      {/*is_dense=*/true, 1, 4},
      {/*is_dense=*/true, 4, 1},
      {/*is_dense=*/false, 2, 4},
  };

  for (const Case& c : cases) {
    const int n = c.num_nodes;
    const int r = c.ranks_per_node;
    const int world_size = n * r;
    for (int owner = 0; owner < world_size; ++owner) {
      const int owner_node = owner / r;
      std::vector<int> received_intra;
      int inter_puts_to_owner = 0;

      for (int rank = 0; rank < world_size; ++rank) {
        const GinGatherRoute route =
            BuildGinGatherRoute(c.is_dense, rank, n, r, owner);
        EXPECT_EQ(route.algo, GinGatherAlgo::kFlat);
        EXPECT_FALSE(route.is_relay);
        if (rank == owner) {
          EXPECT_TRUE(route.is_owner);
          EXPECT_EQ(route.send_target, -1);
          EXPECT_EQ(route.num_inter_senders, (n - 1) * r);
          EXPECT_EQ(static_cast<int>(route.intra_senders.size()), r - 1);
        } else {
          EXPECT_FALSE(route.is_owner);
          EXPECT_EQ(route.send_target, owner);
          EXPECT_EQ(route.num_inter_senders, 0);
          EXPECT_TRUE(route.intra_senders.empty());
          if (rank / r == owner_node) {
            received_intra.push_back(rank % r);
          } else {
            ++inter_puts_to_owner;
          }
        }
      }

      const GinGatherRoute owner_route =
          BuildGinGatherRoute(c.is_dense, owner, n, r, owner);
      EXPECT_EQ(inter_puts_to_owner, owner_route.num_inter_senders);
      EXPECT_EQ(received_intra, owner_route.intra_senders);
    }
  }
}

TEST(GinGatherRouteTest, HierarchicalTransferAndRelaySimulation) {
  struct Topology {
    int num_nodes;
    int ranks_per_node;
  };
  const Topology topologies[] = {{2, 2}, {2, 4}, {4, 8}};
  constexpr int64_t kSendBase = 64;
  constexpr int64_t kShardBytes = 16;
  constexpr int64_t kCounterBytes = 8;
  constexpr int64_t kArriveOffset = 16;
  constexpr int64_t kIntraArriveOffset = 32;

  for (const Topology& topo : topologies) {
    const int n = topo.num_nodes;
    const int r = topo.ranks_per_node;
    const int world_size = n * r;
    const int64_t send_win_bytes = kSendBase + world_size * kShardBytes;
    const int64_t host_win_slots = (kIntraArriveOffset / kCounterBytes) + r;

    for (int owner = 0; owner < world_size; ++owner) {
      std::vector<GinGatherRoute> routes(world_size);
      for (int rank = 0; rank < world_size; ++rank) {
        routes[rank] =
            BuildGinGatherRoute(/*is_dense=*/true, rank, n, r, owner);
      }

      // Persistent per-rank host counters across steps.
      std::vector<std::vector<uint64_t>> host_counters(
          world_size, std::vector<uint64_t>(host_win_slots, 0));

      for (uint64_t step = 1; step <= 2; ++step) {
        std::vector<std::vector<uint8_t>> send_windows(
            world_size, std::vector<uint8_t>(send_win_bytes, 0xFF));
        for (int rank = 0; rank < world_size; ++rank) {
          const uint8_t tag = static_cast<uint8_t>((step * 37 + rank) & 0x7F);
          std::memset(send_windows[rank].data() + kSendBase +
                          static_cast<int64_t>(rank) * kShardBytes,
                      tag,
                      kShardBytes);
        }

        // Before intra-node senders copy, every relay must wait.
        for (int rank = 0; rank < world_size; ++rank) {
          if (!routes[rank].is_relay) continue;
          const GinIntraArriveCheck before = CheckGinIntraArrivals(
              routes[rank].intra_senders, step, [&](int local_rank) {
                return host_counters[rank]
                                    [(kIntraArriveOffset / kCounterBytes) +
                                     local_rank];
              });
          EXPECT_EQ(before.status, GinArriveStatus::kWaiting);
        }

        // Phase 1: all non-owner, non-relay ranks issue intra-node copies.
        for (int rank = 0; rank < world_size; ++rank) {
          if (routes[rank].is_owner || routes[rank].is_relay) continue;
          const GinGatherTransfer xfer =
              BuildGinGatherTransfer(routes[rank],
                                     rank,
                                     r,
                                     owner,
                                     kSendBase,
                                     kShardBytes,
                                     kArriveOffset,
                                     kIntraArriveOffset,
                                     kCounterBytes);
          EXPECT_TRUE(xfer.valid);
          EXPECT_TRUE(xfer.is_intra);
          EXPECT_EQ(xfer.peer, routes[rank].send_target);
          EXPECT_EQ(xfer.bytes, kShardBytes);
          EXPECT_EQ(xfer.offset,
                    kSendBase + static_cast<int64_t>(rank) * kShardBytes);
          ASSERT_LE(xfer.offset + xfer.bytes, send_win_bytes);
          std::memcpy(send_windows[xfer.peer].data() + xfer.offset,
                      send_windows[rank].data() + xfer.offset,
                      xfer.bytes);
          host_counters[xfer.peer][xfer.counter_offset / kCounterBytes] += 1;
        }

        // Phase 2: every relay is now unblocked and puts its contiguous node
        // slice (r * kShardBytes) to the owner on the same local rail.
        for (int rank = 0; rank < world_size; ++rank) {
          if (!routes[rank].is_relay) continue;
          const GinIntraArriveCheck ready = CheckGinIntraArrivals(
              routes[rank].intra_senders, step, [&](int local_rank) {
                return host_counters[rank]
                                    [(kIntraArriveOffset / kCounterBytes) +
                                     local_rank];
              });
          EXPECT_EQ(ready.status, GinArriveStatus::kReady);

          const GinGatherTransfer xfer =
              BuildGinGatherTransfer(routes[rank],
                                     rank,
                                     r,
                                     owner,
                                     kSendBase,
                                     kShardBytes,
                                     kArriveOffset,
                                     kIntraArriveOffset,
                                     kCounterBytes);
          EXPECT_TRUE(xfer.valid);
          EXPECT_FALSE(xfer.is_intra);
          EXPECT_EQ(xfer.peer, owner);
          EXPECT_EQ(rank % r, owner % r);
          EXPECT_EQ(xfer.bytes, static_cast<int64_t>(r) * kShardBytes);
          EXPECT_EQ(
              xfer.offset,
              kSendBase + static_cast<int64_t>(rank / r) * r * kShardBytes);
          EXPECT_EQ(xfer.counter_offset, kArriveOffset);
          ASSERT_LE(xfer.offset + xfer.bytes, send_win_bytes);
          std::memcpy(send_windows[xfer.peer].data() + xfer.offset,
                      send_windows[rank].data() + xfer.offset,
                      xfer.bytes);
          host_counters[xfer.peer][xfer.counter_offset / kCounterBytes] += 1;
        }

        // Owner's transfer builder is a no-op.
        const GinGatherTransfer owner_xfer =
            BuildGinGatherTransfer(routes[owner],
                                   owner,
                                   r,
                                   owner,
                                   kSendBase,
                                   kShardBytes,
                                   kArriveOffset,
                                   kIntraArriveOffset,
                                   kCounterBytes);
        EXPECT_FALSE(owner_xfer.valid);

        // Phase 3: owner arrival counters and full gathered buffer match.
        const GinIntraArriveCheck owner_intra = CheckGinIntraArrivals(
            routes[owner].intra_senders, step, [&](int local_rank) {
              return host_counters[owner][(kIntraArriveOffset / kCounterBytes) +
                                          local_rank];
            });
        EXPECT_EQ(owner_intra.status, GinArriveStatus::kReady);
        EXPECT_EQ(
            host_counters[owner][kArriveOffset / kCounterBytes],
            step * static_cast<uint64_t>(routes[owner].num_inter_senders));

        for (int rank = 0; rank < world_size; ++rank) {
          const uint8_t expected =
              static_cast<uint8_t>((step * 37 + rank) & 0x7F);
          const int64_t off =
              kSendBase + static_cast<int64_t>(rank) * kShardBytes;
          for (int64_t b = 0; b < kShardBytes; ++b) {
            EXPECT_EQ(send_windows[owner][off + b], expected);
          }
        }
      }
    }
  }
}

TEST(GinGatherRouteTest, FlatTransferSimulation) {
  struct Case {
    bool is_dense;
    int num_nodes;
    int ranks_per_node;
  };
  const Case cases[] = {
      {/*is_dense=*/true, 1, 4},
      {/*is_dense=*/true, 4, 1},
      {/*is_dense=*/false, 2, 4},
  };
  constexpr int64_t kSendBase = 32;
  constexpr int64_t kShardBytes = 8;
  constexpr int64_t kCounterBytes = 8;
  constexpr int64_t kArriveOffset = 8;
  constexpr int64_t kIntraArriveOffset = 16;

  for (const Case& c : cases) {
    const int n = c.num_nodes;
    const int r = c.ranks_per_node;
    const int world_size = n * r;
    const int64_t send_win_bytes = kSendBase + world_size * kShardBytes;
    const int64_t host_win_slots = (kIntraArriveOffset / kCounterBytes) + r;

    for (int owner = 0; owner < world_size; ++owner) {
      std::vector<uint8_t> owner_window(send_win_bytes, 0xFF);
      std::vector<uint64_t> owner_counters(host_win_slots, 0);
      std::memset(owner_window.data() + kSendBase +
                      static_cast<int64_t>(owner) * kShardBytes,
                  static_cast<uint8_t>(owner + 1),
                  kShardBytes);

      for (int rank = 0; rank < world_size; ++rank) {
        const GinGatherRoute route =
            BuildGinGatherRoute(c.is_dense, rank, n, r, owner);
        const GinGatherTransfer xfer =
            BuildGinGatherTransfer(route,
                                   rank,
                                   r,
                                   owner,
                                   kSendBase,
                                   kShardBytes,
                                   kArriveOffset,
                                   kIntraArriveOffset,
                                   kCounterBytes);
        if (rank == owner) {
          EXPECT_FALSE(xfer.valid);
          continue;
        }
        EXPECT_TRUE(xfer.valid);
        EXPECT_EQ(xfer.peer, owner);
        EXPECT_EQ(xfer.is_intra, rank / r == owner / r);
        EXPECT_EQ(xfer.bytes, kShardBytes);
        EXPECT_EQ(xfer.offset,
                  kSendBase + static_cast<int64_t>(rank) * kShardBytes);
        std::memset(owner_window.data() + xfer.offset,
                    static_cast<uint8_t>(rank + 1),
                    xfer.bytes);
        owner_counters[xfer.counter_offset / kCounterBytes] += 1;
      }

      const GinGatherRoute owner_route =
          BuildGinGatherRoute(c.is_dense, owner, n, r, owner);
      const GinIntraArriveCheck intra = CheckGinIntraArrivals(
          owner_route.intra_senders, 1, [&](int local_rank) {
            return owner_counters[(kIntraArriveOffset / kCounterBytes) +
                                  local_rank];
          });
      EXPECT_EQ(intra.status, GinArriveStatus::kReady);
      EXPECT_EQ(owner_counters[kArriveOffset / kCounterBytes],
                static_cast<uint64_t>(owner_route.num_inter_senders));
      for (int rank = 0; rank < world_size; ++rank) {
        const int64_t off =
            kSendBase + static_cast<int64_t>(rank) * kShardBytes;
        for (int64_t b = 0; b < kShardBytes; ++b) {
          EXPECT_EQ(owner_window[off + b], static_cast<uint8_t>(rank + 1));
        }
      }
    }
  }
}

TEST(GinGatherRouteTest, IntraArrivalOverflowDetection) {
  const std::vector<int> intra_senders = {0, 2, 3};
  std::vector<uint64_t> counters = {1, 0, 1, 0};

  const GinIntraArriveCheck waiting = CheckGinIntraArrivals(
      intra_senders, 1, [&](int local_rank) { return counters[local_rank]; });
  EXPECT_EQ(waiting.status, GinArriveStatus::kWaiting);
  EXPECT_EQ(waiting.local_rank, 3);
  EXPECT_EQ(waiting.value, 0U);
  EXPECT_EQ(waiting.target, 1U);

  counters[3] = 1;
  const GinIntraArriveCheck ready = CheckGinIntraArrivals(
      intra_senders, 1, [&](int local_rank) { return counters[local_rank]; });
  EXPECT_EQ(ready.status, GinArriveStatus::kReady);

  counters[2] = 2;
  const GinIntraArriveCheck overflow = CheckGinIntraArrivals(
      intra_senders, 1, [&](int local_rank) { return counters[local_rank]; });
  EXPECT_EQ(overflow.status, GinArriveStatus::kOverflow);
  EXPECT_EQ(overflow.local_rank, 2);
  EXPECT_EQ(overflow.value, 2U);
  EXPECT_EQ(overflow.target, 1U);
}

TEST(GinGatherRouteTest, MeshLayoutRoundTrip) {
  struct MeshTopo {
    int rows;
    int cols;
    int ranks_per_node;
  };
  for (const MeshTopo& topo :
       {MeshTopo{2, 4, 2}, MeshTopo{3, 4, 2}, MeshTopo{4, 3, 1}}) {
    const GinMeshLayout layout =
        GinMeshLayout::RowMajor(topo.rows, topo.cols, topo.ranks_per_node);
    EXPECT_FALSE(layout.IsColMajor());
    EXPECT_EQ(layout.TotalNodes(), topo.rows * topo.cols);
    EXPECT_EQ(layout.TotalSize(), topo.rows * topo.cols * topo.ranks_per_node);
    EXPECT_EQ(layout.FastSize(), topo.cols);
    EXPECT_EQ(layout.SlowSize(), topo.rows);
    EXPECT_EQ(layout.SlowStride(), topo.cols * topo.ranks_per_node);
    for (int row = 0; row < topo.rows; ++row) {
      for (int col = 0; col < topo.cols; ++col) {
        for (int local = 0; local < topo.ranks_per_node; ++local) {
          const int rank = layout.Rank(row, col, local);
          EXPECT_EQ(rank,
                    (row * topo.cols + col) * topo.ranks_per_node + local);
          EXPECT_EQ(layout.Row(rank), row);
          EXPECT_EQ(layout.Col(rank), col);
          EXPECT_EQ(layout.Local(rank), local);
          EXPECT_EQ(layout.FastCoord(rank), col);
          EXPECT_EQ(layout.SlowCoord(rank), row);
        }
      }
    }
  }
  for (const MeshTopo& topo :
       {MeshTopo{2, 4, 1}, MeshTopo{3, 4, 1}, MeshTopo{4, 3, 1}}) {
    const GinMeshLayout layout = GinMeshLayout::ColMajor(topo.rows, topo.cols);
    EXPECT_TRUE(layout.IsColMajor());
    EXPECT_EQ(layout.TotalNodes(), topo.rows * topo.cols);
    EXPECT_EQ(layout.TotalSize(), topo.rows * topo.cols);
    EXPECT_EQ(layout.FastSize(), topo.rows);
    EXPECT_EQ(layout.SlowSize(), topo.cols);
    EXPECT_EQ(layout.SlowStride(), topo.rows);
    for (int row = 0; row < topo.rows; ++row) {
      for (int col = 0; col < topo.cols; ++col) {
        const int rank = layout.Rank(row, col);
        EXPECT_EQ(rank, col * topo.rows + row);
        EXPECT_EQ(layout.Row(rank), row);
        EXPECT_EQ(layout.Col(rank), col);
        EXPECT_EQ(layout.Local(rank), 0);
        EXPECT_EQ(layout.FastCoord(rank), row);
        EXPECT_EQ(layout.SlowCoord(rank), col);
      }
    }
  }
}

TEST(GinGatherRouteTest, Mesh2DRouteExhaustive) {
  struct MeshTopo {
    int rows;
    int cols;
    int ranks_per_node;
  };
  const MeshTopo topologies[] = {{2, 4, 2}, {3, 4, 2}, {2, 4, 1}, {3, 2, 4}};

  for (const MeshTopo& topo : topologies) {
    const GinMeshLayout layout =
        GinMeshLayout::RowMajor(topo.rows, topo.cols, topo.ranks_per_node);
    const int mesh_rows = topo.rows;
    const int mesh_cols = topo.cols;
    const int ranks_per_node = topo.ranks_per_node;
    const int world_size = layout.TotalSize();
    for (int owner = 0; owner < world_size; ++owner) {
      const int owner_local = layout.Local(owner);
      const int owner_row = layout.Row(owner);
      const int owner_col = layout.Col(owner);

      int owner_cnt = 0;
      int first_hop_cnt = 0;
      int second_hop_cnt = 0;
      int intra_sender_cnt = 0;

      for (int rank = 0; rank < world_size; ++rank) {
        const GinGatherRoute route =
            BuildGinMesh2DGatherRoute(rank, layout, owner);
        const int local = layout.Local(rank);
        const int row = layout.Row(rank);
        const int col = layout.Col(rank);

        EXPECT_EQ(route.algo, GinGatherAlgo::kMesh2D);
        if (rank == owner) {
          ++owner_cnt;
          EXPECT_EQ(route.role, GinGatherRole::kOwner);
          EXPECT_TRUE(route.is_owner);
          EXPECT_FALSE(route.is_relay);
          EXPECT_EQ(route.send_target, -1);
          EXPECT_EQ(route.num_row_senders, mesh_cols - 1);
          EXPECT_EQ(route.num_col_senders, mesh_rows - 1);
          EXPECT_EQ(static_cast<int>(route.intra_senders.size()),
                    ranks_per_node - 1);
        } else if (local != owner_local) {
          ++intra_sender_cnt;
          EXPECT_EQ(route.role, GinGatherRole::kSender);
          EXPECT_FALSE(route.is_owner);
          EXPECT_FALSE(route.is_relay);
          EXPECT_FALSE(route.use_col_group);
          EXPECT_EQ(route.send_target, col * ranks_per_node + owner_local);
          EXPECT_TRUE(route.intra_senders.empty());
        } else if (col != owner_col) {
          ++first_hop_cnt;
          EXPECT_EQ(route.role, GinGatherRole::kMeshFirstHopSender);
          EXPECT_FALSE(route.is_owner);
          EXPECT_EQ(route.is_relay, ranks_per_node > 1);
          EXPECT_FALSE(route.use_col_group);
          EXPECT_EQ(route.send_target,
                    owner_col * ranks_per_node + owner_local);
          EXPECT_EQ(static_cast<int>(route.intra_senders.size()),
                    ranks_per_node - 1);
        } else {
          ++second_hop_cnt;
          EXPECT_NE(row, owner_row);
          EXPECT_EQ(route.role, GinGatherRole::kMeshSecondHopRelay);
          EXPECT_FALSE(route.is_owner);
          EXPECT_TRUE(route.is_relay);
          EXPECT_TRUE(route.use_col_group);
          EXPECT_EQ(route.send_target, owner_row);
          EXPECT_EQ(route.num_row_senders, mesh_cols - 1);
          EXPECT_EQ(static_cast<int>(route.intra_senders.size()),
                    ranks_per_node - 1);
        }
      }
      EXPECT_EQ(owner_cnt, 1);
      EXPECT_EQ(second_hop_cnt, mesh_rows - 1);
      EXPECT_EQ(first_hop_cnt, mesh_rows * (mesh_cols - 1));
      EXPECT_EQ(intra_sender_cnt, mesh_rows * mesh_cols * (ranks_per_node - 1));
    }
  }
}

TEST(GinGatherRouteTest, Mesh2DTransferTwoHopSimulation) {
  struct MeshTopo {
    int rows;
    int cols;
    int ranks_per_node;
  };
  const MeshTopo topologies[] = {{2, 4, 2}, {3, 4, 2}, {2, 4, 1}};
  constexpr int64_t kSendBase = 64;
  constexpr int64_t kShardBytes = 16;
  constexpr int64_t kCounterBytes = 8;
  constexpr int64_t kRowArriveOff = 16;
  constexpr int64_t kColArriveOff = 8;
  constexpr int64_t kIntraArriveOff = 32;

  for (const MeshTopo& topo : topologies) {
    const GinMeshLayout layout =
        GinMeshLayout::RowMajor(topo.rows, topo.cols, topo.ranks_per_node);
    const int mesh_cols = topo.cols;
    const int ranks_per_node = topo.ranks_per_node;
    const int world_size = layout.TotalSize();
    const int64_t send_win_bytes = kSendBase + world_size * kShardBytes;
    const int64_t row_host_slots =
        (kIntraArriveOff / kCounterBytes) + ranks_per_node;
    const int64_t col_host_slots = (kColArriveOff / kCounterBytes) + 1;

    for (int owner = 0; owner < world_size; ++owner) {
      std::vector<GinGatherRoute> routes(world_size);
      for (int rank = 0; rank < world_size; ++rank) {
        routes[rank] = BuildGinMesh2DGatherRoute(rank, layout, owner);
      }
      std::vector<std::vector<uint64_t>> row_host(
          world_size, std::vector<uint64_t>(row_host_slots, 0));
      std::vector<std::vector<uint64_t>> col_host(
          world_size, std::vector<uint64_t>(col_host_slots, 0));

      for (uint64_t step = 1; step <= 2; ++step) {
        std::vector<std::vector<uint8_t>> send_windows(
            world_size, std::vector<uint8_t>(send_win_bytes, 0xFF));
        for (int rank = 0; rank < world_size; ++rank) {
          const uint8_t tag = static_cast<uint8_t>((step * 53 + rank) & 0x7F);
          std::memset(send_windows[rank].data() + kSendBase +
                          static_cast<int64_t>(rank) * kShardBytes,
                      tag,
                      kShardBytes);
        }

        auto build_xfer = [&](int rank) {
          return BuildGinMesh2DGatherTransfer(routes[rank],
                                              rank,
                                              layout,
                                              kSendBase,
                                              kShardBytes,
                                              kRowArriveOff,
                                              kColArriveOff,
                                              kIntraArriveOff,
                                              kCounterBytes);
        };
        auto expect_intra_ready = [&](int rank, const char* phase) {
          SCOPED_TRACE(phase);
          const GinIntraArriveCheck intra = CheckGinIntraArrivals(
              routes[rank].intra_senders, step, [&](int local_rank) {
                return row_host[rank]
                               [(kIntraArriveOff / kCounterBytes) + local_rank];
              });
          EXPECT_EQ(intra.status, GinArriveStatus::kReady);
        };
        auto apply_xfer = [&](int rank,
                              const GinGatherTransfer& xfer,
                              int peer_global,
                              std::vector<std::vector<uint64_t>>& host) {
          std::memcpy(send_windows[peer_global].data() + xfer.offset,
                      send_windows[rank].data() + xfer.offset,
                      xfer.bytes);
          host[peer_global][xfer.counter_offset / kCounterBytes] += 1;
        };

        // Phase 1: intra-node senders
        for (int rank = 0; rank < world_size; ++rank) {
          if (routes[rank].role != GinGatherRole::kSender) continue;
          const GinGatherTransfer xfer = build_xfer(rank);
          EXPECT_TRUE(xfer.valid);
          EXPECT_TRUE(xfer.is_intra);
          EXPECT_FALSE(xfer.use_col_group);
          const int row = layout.Row(rank);
          const int peer_col = xfer.peer / ranks_per_node;
          const int peer_local = xfer.peer % ranks_per_node;
          apply_xfer(
              rank, xfer, layout.Rank(row, peer_col, peer_local), row_host);
        }

        // Phase 2: Hop-1 fast-axis senders (along row_group)
        for (int rank = 0; rank < world_size; ++rank) {
          if (routes[rank].role != GinGatherRole::kMeshFirstHopSender) continue;
          expect_intra_ready(rank, "phase 2 first-hop sender");
          const GinGatherTransfer xfer = build_xfer(rank);
          EXPECT_TRUE(xfer.valid);
          EXPECT_FALSE(xfer.is_intra);
          EXPECT_FALSE(xfer.use_col_group);
          EXPECT_EQ(xfer.bytes,
                    static_cast<int64_t>(ranks_per_node) * kShardBytes);
          const int row = layout.Row(rank);
          const int peer_col = xfer.peer / ranks_per_node;
          const int peer_local = xfer.peer % ranks_per_node;
          apply_xfer(
              rank, xfer, layout.Rank(row, peer_col, peer_local), row_host);
        }

        // Phase 3: Hop-2 slow-axis relays (along col_group)
        for (int rank = 0; rank < world_size; ++rank) {
          if (routes[rank].role != GinGatherRole::kMeshSecondHopRelay) continue;
          expect_intra_ready(rank, "phase 3 second-hop relay");
          EXPECT_EQ(row_host[rank][kRowArriveOff / kCounterBytes],
                    step * static_cast<uint64_t>(routes[rank].num_row_senders));
          const GinGatherTransfer xfer = build_xfer(rank);
          EXPECT_TRUE(xfer.valid);
          EXPECT_FALSE(xfer.is_intra);
          EXPECT_TRUE(xfer.use_col_group);
          EXPECT_EQ(
              xfer.bytes,
              static_cast<int64_t>(mesh_cols * ranks_per_node) * kShardBytes);
          const int col = layout.Col(rank);
          const int local = layout.Local(rank);
          const int peer_global = layout.Rank(xfer.peer, col, local);
          EXPECT_EQ(peer_global, owner);
          apply_xfer(rank, xfer, peer_global, col_host);
        }

        // Phase 4: Owner verification
        expect_intra_ready(owner, "phase 4 owner");
        EXPECT_EQ(row_host[owner][kRowArriveOff / kCounterBytes],
                  step * static_cast<uint64_t>(routes[owner].num_row_senders));
        EXPECT_EQ(col_host[owner][kColArriveOff / kCounterBytes],
                  step * static_cast<uint64_t>(routes[owner].num_col_senders));
        for (int rank = 0; rank < world_size; ++rank) {
          const uint8_t expected =
              static_cast<uint8_t>((step * 53 + rank) & 0x7F);
          const int64_t offset =
              kSendBase + static_cast<int64_t>(rank) * kShardBytes;
          for (int64_t byte_index = 0; byte_index < kShardBytes; ++byte_index) {
            EXPECT_EQ(send_windows[owner][offset + byte_index], expected);
          }
        }
      }
    }
  }
}

TEST(GinGatherRouteTest, Mesh2DRouteExhaustiveColMajor) {
  struct MeshTopo {
    int rows;
    int cols;
  };
  const MeshTopo topologies[] = {{2, 4}, {3, 4}, {4, 3}};

  for (const MeshTopo& topo : topologies) {
    const GinMeshLayout layout = GinMeshLayout::ColMajor(topo.rows, topo.cols);
    const int mesh_rows = topo.rows;
    const int mesh_cols = topo.cols;
    const int world_size = layout.TotalSize();
    for (int owner = 0; owner < world_size; ++owner) {
      const int owner_col = layout.Col(owner);
      const int owner_row = layout.Row(owner);

      int owner_cnt = 0;
      int first_hop_cnt = 0;
      int second_hop_cnt = 0;

      for (int rank = 0; rank < world_size; ++rank) {
        const GinGatherRoute route =
            BuildGinMesh2DGatherRoute(rank, layout, owner);
        const int col = layout.Col(rank);
        const int row = layout.Row(rank);

        EXPECT_EQ(route.algo, GinGatherAlgo::kMesh2D);
        EXPECT_TRUE(route.intra_senders.empty());
        if (rank == owner) {
          ++owner_cnt;
          EXPECT_EQ(route.role, GinGatherRole::kOwner);
          EXPECT_TRUE(route.is_owner);
          EXPECT_FALSE(route.is_relay);
          EXPECT_EQ(route.send_target, -1);
          EXPECT_EQ(route.num_row_senders, mesh_cols - 1);
          EXPECT_EQ(route.num_col_senders, mesh_rows - 1);
        } else if (row != owner_row) {
          ++first_hop_cnt;
          EXPECT_EQ(route.role, GinGatherRole::kMeshFirstHopSender);
          EXPECT_FALSE(route.is_owner);
          EXPECT_FALSE(route.is_relay);
          EXPECT_TRUE(route.use_col_group);
          EXPECT_EQ(route.send_target, owner_row);
          EXPECT_EQ(route.num_row_senders, 0);
          EXPECT_EQ(route.num_col_senders, 0);
        } else {
          ++second_hop_cnt;
          EXPECT_NE(col, owner_col);
          EXPECT_EQ(route.role, GinGatherRole::kMeshSecondHopRelay);
          EXPECT_FALSE(route.is_owner);
          EXPECT_TRUE(route.is_relay);
          EXPECT_FALSE(route.use_col_group);
          EXPECT_EQ(route.send_target, owner_col);
          EXPECT_EQ(route.num_row_senders, 0);
          EXPECT_EQ(route.num_col_senders, mesh_rows - 1);
        }
      }
      EXPECT_EQ(owner_cnt, 1);
      EXPECT_EQ(first_hop_cnt, (mesh_rows - 1) * mesh_cols);
      EXPECT_EQ(second_hop_cnt, mesh_cols - 1);
    }
  }
}

TEST(GinGatherRouteTest, Mesh2DTransferTwoHopSimulationColMajor) {
  struct MeshTopo {
    int rows;
    int cols;
  };
  const MeshTopo topologies[] = {{2, 4}, {3, 4}, {4, 3}, {8, 12}};
  constexpr int64_t kSendBase = 64;
  constexpr int64_t kShardBytes = 16;
  constexpr int64_t kCounterBytes = 8;
  constexpr int64_t kRowArriveOff = 16;
  constexpr int64_t kColArriveOff = 8;
  constexpr int64_t kIntraArriveOff = 32;

  for (const MeshTopo& topo : topologies) {
    const GinMeshLayout layout = GinMeshLayout::ColMajor(topo.rows, topo.cols);
    const int mesh_rows = topo.rows;
    const int world_size = layout.TotalSize();
    const int64_t send_win_bytes = kSendBase + world_size * kShardBytes;
    const int64_t row_host_slots = (kIntraArriveOff / kCounterBytes) + 1;
    const int64_t col_host_slots = (kColArriveOff / kCounterBytes) + 1;

    for (int owner = 0; owner < world_size; ++owner) {
      std::vector<GinGatherRoute> routes(world_size);
      for (int rank = 0; rank < world_size; ++rank) {
        routes[rank] = BuildGinMesh2DGatherRoute(rank, layout, owner);
      }
      std::vector<std::vector<uint64_t>> row_host(
          world_size, std::vector<uint64_t>(row_host_slots, 0));
      std::vector<std::vector<uint64_t>> col_host(
          world_size, std::vector<uint64_t>(col_host_slots, 0));

      for (uint64_t step = 1; step <= 2; ++step) {
        std::vector<std::vector<uint8_t>> send_windows(
            world_size, std::vector<uint8_t>(send_win_bytes, 0xFF));
        for (int rank = 0; rank < world_size; ++rank) {
          const uint8_t tag = static_cast<uint8_t>((step * 59 + rank) & 0x7F);
          std::memset(send_windows[rank].data() + kSendBase +
                          static_cast<int64_t>(rank) * kShardBytes,
                      tag,
                      kShardBytes);
        }

        auto build_xfer = [&](int rank) {
          return BuildGinMesh2DGatherTransfer(routes[rank],
                                              rank,
                                              layout,
                                              kSendBase,
                                              kShardBytes,
                                              kRowArriveOff,
                                              kColArriveOff,
                                              kIntraArriveOff,
                                              kCounterBytes);
        };

        int64_t owner_received_bytes = 0;
        // Phase 1: Hop-1 fast-axis senders (r != owner_r) put 1 shard along
        // col_group to (owner_r, c).
        for (int rank = 0; rank < world_size; ++rank) {
          if (routes[rank].role != GinGatherRole::kMeshFirstHopSender) continue;
          EXPECT_FALSE(routes[rank].is_relay);
          const GinGatherTransfer xfer = build_xfer(rank);
          EXPECT_TRUE(xfer.valid);
          EXPECT_FALSE(xfer.is_intra);
          EXPECT_TRUE(xfer.use_col_group);
          EXPECT_EQ(xfer.bytes, kShardBytes);
          EXPECT_EQ(xfer.offset,
                    kSendBase + static_cast<int64_t>(rank) * kShardBytes);
          EXPECT_EQ(xfer.counter_offset, kColArriveOff);
          ASSERT_GE(xfer.offset, kSendBase);
          ASSERT_LE(xfer.offset + xfer.bytes, send_win_bytes);
          const int col = layout.Col(rank);
          const int peer_global = layout.Rank(xfer.peer, col);
          std::memcpy(send_windows[peer_global].data() + xfer.offset,
                      send_windows[rank].data() + xfer.offset,
                      xfer.bytes);
          col_host[peer_global][xfer.counter_offset / kCounterBytes] += 1;
          if (peer_global == owner) owner_received_bytes += xfer.bytes;
        }

        // Phase 2: Hop-2 slow-axis relays (r == owner_r, c != owner_c) wait
        // for R - 1 same-col arrivals on col_group, then put contiguous column
        // R * kShardBytes along row_group to owner.
        for (int rank = 0; rank < world_size; ++rank) {
          if (routes[rank].role != GinGatherRole::kMeshSecondHopRelay) continue;
          EXPECT_TRUE(routes[rank].is_relay);
          EXPECT_EQ(col_host[rank][kColArriveOff / kCounterBytes],
                    step * static_cast<uint64_t>(routes[rank].num_col_senders));
          const GinGatherTransfer xfer = build_xfer(rank);
          EXPECT_TRUE(xfer.valid);
          EXPECT_FALSE(xfer.is_intra);
          EXPECT_FALSE(xfer.use_col_group);
          EXPECT_EQ(xfer.bytes, static_cast<int64_t>(mesh_rows) * kShardBytes);
          const int col = layout.Col(rank);
          const int row = layout.Row(rank);
          EXPECT_EQ(
              xfer.offset,
              kSendBase + static_cast<int64_t>(col * mesh_rows) * kShardBytes);
          EXPECT_EQ(xfer.counter_offset, kRowArriveOff);
          ASSERT_GE(xfer.offset, kSendBase);
          ASSERT_LE(xfer.offset + xfer.bytes, send_win_bytes);
          const int peer_global = layout.Rank(row, xfer.peer);
          EXPECT_EQ(peer_global, owner);
          std::memcpy(send_windows[peer_global].data() + xfer.offset,
                      send_windows[rank].data() + xfer.offset,
                      xfer.bytes);
          row_host[peer_global][xfer.counter_offset / kCounterBytes] += 1;
          owner_received_bytes += xfer.bytes;
        }

        // Owner transfer is a no-op; verify counters, total bytes, and payload.
        EXPECT_FALSE(build_xfer(owner).valid);
        EXPECT_EQ(col_host[owner][kColArriveOff / kCounterBytes],
                  step * static_cast<uint64_t>(routes[owner].num_col_senders));
        EXPECT_EQ(row_host[owner][kRowArriveOff / kCounterBytes],
                  step * static_cast<uint64_t>(routes[owner].num_row_senders));
        EXPECT_EQ(owner_received_bytes,
                  static_cast<int64_t>(world_size - 1) * kShardBytes);
        for (int rank = 0; rank < world_size; ++rank) {
          const uint8_t expected =
              static_cast<uint8_t>((step * 59 + rank) & 0x7F);
          const int64_t offset =
              kSendBase + static_cast<int64_t>(rank) * kShardBytes;
          for (int64_t byte_index = 0; byte_index < kShardBytes; ++byte_index) {
            EXPECT_EQ(send_windows[owner][offset + byte_index], expected);
          }
        }
      }
    }
  }
}

}  // namespace
}  // namespace distributed
}  // namespace paddle
