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
        EXPECT_EQ(route.WaitsForArrivals(), route.is_relay);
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
        EXPECT_FALSE(route.WaitsForArrivals());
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
  const GinMeshLayout layouts[] = {
      GinMeshLayout::RowMajor(2, 4, 2),
      GinMeshLayout::RowMajor(3, 4, 2),
      GinMeshLayout::RowMajor(4, 3, 1),
      GinMeshLayout::ColMajor(2, 4),
      GinMeshLayout::ColMajor(3, 4),
      GinMeshLayout::ColMajor(4, 3),
  };
  for (const GinMeshLayout& layout : layouts) {
    const bool cm = layout.IsColMajor();
    EXPECT_EQ(layout.TotalNodes(), layout.rows * layout.cols);
    EXPECT_EQ(layout.TotalSize(),
              layout.rows * layout.cols * layout.ranks_per_node);
    EXPECT_EQ(layout.FastSize(), cm ? layout.rows : layout.cols);
    EXPECT_EQ(layout.SlowStride(),
              cm ? layout.rows : layout.cols * layout.ranks_per_node);
    for (int row = 0; row < layout.rows; ++row) {
      for (int col = 0; col < layout.cols; ++col) {
        for (int local = 0; local < layout.ranks_per_node; ++local) {
          const int rank = layout.Rank(row, col, local);
          const int expected_rank =
              cm ? (col * layout.rows + row)
                 : ((row * layout.cols + col) * layout.ranks_per_node + local);
          EXPECT_EQ(rank, expected_rank);
          EXPECT_EQ(layout.Row(rank), row);
          EXPECT_EQ(layout.Col(rank), col);
          EXPECT_EQ(layout.Local(rank), local);
          EXPECT_EQ(layout.FastCoord(rank), cm ? row : col);
          EXPECT_EQ(layout.SlowCoord(rank), cm ? col : row);
        }
      }
    }
  }
}

void VerifyMesh2DRoute(const GinMeshLayout& layout) {
  const bool cm = layout.IsColMajor();
  const int rpn = layout.ranks_per_node;
  const int world_size = layout.TotalSize();
  const int slow_size = cm ? layout.cols : layout.rows;
  for (int owner = 0; owner < world_size; ++owner) {
    const int owner_local = layout.Local(owner);
    const int owner_fast = layout.FastCoord(owner);
    const int owner_slow = layout.SlowCoord(owner);
    int owner_cnt = 0;
    int first_hop_cnt = 0;
    int second_hop_cnt = 0;
    int intra_cnt = 0;

    for (int rank = 0; rank < world_size; ++rank) {
      const GinGatherRoute route =
          BuildGinMesh2DGatherRoute(rank, layout, owner);
      EXPECT_EQ(route.algo, GinGatherAlgo::kMesh2D);
      EXPECT_FALSE(route.is_relay);
      if (rank == owner) {
        ++owner_cnt;
        EXPECT_EQ(route.role, GinGatherRole::kOwner);
        EXPECT_TRUE(route.is_owner);
        EXPECT_FALSE(route.WaitsForArrivals());
        EXPECT_EQ(route.send_target, -1);
        EXPECT_EQ(route.num_row_senders, layout.cols - 1);
        EXPECT_EQ(route.num_col_senders, layout.rows - 1);
        EXPECT_EQ(static_cast<int>(route.intra_senders.size()), rpn - 1);
      } else if (layout.Local(rank) != owner_local) {
        ++intra_cnt;
        EXPECT_EQ(route.role, GinGatherRole::kSender);
        EXPECT_FALSE(route.is_owner);
        EXPECT_FALSE(route.WaitsForArrivals());
        EXPECT_FALSE(route.use_col_group);
        EXPECT_EQ(route.send_target, layout.Col(rank) * rpn + owner_local);
        EXPECT_TRUE(route.intra_senders.empty());
      } else if (layout.FastCoord(rank) != owner_fast) {
        ++first_hop_cnt;
        EXPECT_EQ(route.role, GinGatherRole::kMeshFirstHopSender);
        EXPECT_FALSE(route.is_owner);
        EXPECT_EQ(route.WaitsForArrivals(), rpn > 1);
        EXPECT_EQ(route.use_col_group, cm);
        EXPECT_EQ(route.send_target,
                  cm ? owner_fast : (owner_fast * rpn + owner_local));
        EXPECT_EQ(route.num_row_senders, 0);
        EXPECT_EQ(route.num_col_senders, 0);
        EXPECT_EQ(static_cast<int>(route.intra_senders.size()), rpn - 1);
      } else {
        ++second_hop_cnt;
        EXPECT_NE(layout.SlowCoord(rank), owner_slow);
        EXPECT_EQ(route.role, GinGatherRole::kMeshSecondHopRelay);
        EXPECT_FALSE(route.is_owner);
        EXPECT_TRUE(route.WaitsForArrivals());
        EXPECT_EQ(route.use_col_group, !cm);
        EXPECT_EQ(route.send_target,
                  cm ? (owner_slow * rpn + owner_local) : owner_slow);
        EXPECT_EQ(route.num_row_senders, cm ? 0 : (layout.cols - 1));
        EXPECT_EQ(route.num_col_senders, cm ? (layout.rows - 1) : 0);
        EXPECT_EQ(static_cast<int>(route.intra_senders.size()), rpn - 1);
      }
    }
    EXPECT_EQ(owner_cnt, 1);
    EXPECT_EQ(second_hop_cnt, slow_size - 1);
    EXPECT_EQ(first_hop_cnt, slow_size * (layout.FastSize() - 1));
    EXPECT_EQ(intra_cnt, layout.TotalNodes() * (rpn - 1));
  }
}

void SimulateMesh2DGather(const GinMeshLayout& layout) {
  constexpr int64_t kSendBase = 64;
  constexpr int64_t kShardBytes = 16;
  constexpr int64_t kCounterBytes = 8;
  constexpr int64_t kRowArriveOff = 16;
  constexpr int64_t kColArriveOff = 8;
  constexpr int64_t kIntraArriveOff = 32;

  const bool cm = layout.IsColMajor();
  const int rpn = layout.ranks_per_node;
  const int world_size = layout.TotalSize();
  const int64_t send_win_bytes = kSendBase + world_size * kShardBytes;
  const int64_t row_host_slots = (kIntraArriveOff / kCounterBytes) + rpn;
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
      auto expect_intra_ready = [&](int rank) {
        const GinIntraArriveCheck intra = CheckGinIntraArrivals(
            routes[rank].intra_senders, step, [&](int local_rank) {
              return row_host[rank]
                             [(kIntraArriveOff / kCounterBytes) + local_rank];
            });
        EXPECT_EQ(intra.status, GinArriveStatus::kReady);
      };
      int64_t owner_received_bytes = 0;
      auto apply_xfer = [&](int rank, const GinGatherTransfer& xfer) -> int {
        EXPECT_GE(xfer.offset, kSendBase);
        EXPECT_LE(xfer.offset + xfer.bytes, send_win_bytes);
        if (xfer.offset < kSendBase ||
            xfer.offset + xfer.bytes > send_win_bytes) {
          return -1;
        }
        const int peer_global =
            xfer.use_col_group
                ? layout.Rank(xfer.peer, layout.Col(rank), layout.Local(rank))
                : layout.Rank(
                      layout.Row(rank), xfer.peer / rpn, xfer.peer % rpn);
        auto& host = xfer.use_col_group ? col_host : row_host;
        std::memcpy(send_windows[peer_global].data() + xfer.offset,
                    send_windows[rank].data() + xfer.offset,
                    xfer.bytes);
        host[peer_global][xfer.counter_offset / kCounterBytes] += 1;
        if (peer_global == owner) owner_received_bytes += xfer.bytes;
        return peer_global;
      };

      // Phase 1: intra-node senders
      for (int rank = 0; rank < world_size; ++rank) {
        if (routes[rank].role != GinGatherRole::kSender) continue;
        const GinGatherTransfer xfer = build_xfer(rank);
        EXPECT_TRUE(xfer.valid);
        EXPECT_TRUE(xfer.is_intra);
        EXPECT_FALSE(xfer.use_col_group);
        apply_xfer(rank, xfer);
      }
      // Phase 2: Hop-1 fast-axis senders
      for (int rank = 0; rank < world_size; ++rank) {
        if (routes[rank].role != GinGatherRole::kMeshFirstHopSender) continue;
        expect_intra_ready(rank);
        const GinGatherTransfer xfer = build_xfer(rank);
        EXPECT_TRUE(xfer.valid);
        EXPECT_FALSE(xfer.is_intra);
        EXPECT_EQ(xfer.use_col_group, cm);
        EXPECT_EQ(xfer.bytes, static_cast<int64_t>(rpn) * kShardBytes);
        apply_xfer(rank, xfer);
      }
      // Phase 3: Hop-2 slow-axis relays
      for (int rank = 0; rank < world_size; ++rank) {
        if (routes[rank].role != GinGatherRole::kMeshSecondHopRelay) continue;
        expect_intra_ready(rank);
        if (cm) {
          EXPECT_EQ(col_host[rank][kColArriveOff / kCounterBytes],
                    step * static_cast<uint64_t>(routes[rank].num_col_senders));
        } else {
          EXPECT_EQ(row_host[rank][kRowArriveOff / kCounterBytes],
                    step * static_cast<uint64_t>(routes[rank].num_row_senders));
        }
        const GinGatherTransfer xfer = build_xfer(rank);
        EXPECT_TRUE(xfer.valid);
        EXPECT_FALSE(xfer.is_intra);
        EXPECT_EQ(xfer.use_col_group, !cm);
        EXPECT_EQ(xfer.bytes,
                  static_cast<int64_t>(layout.SlowStride()) * kShardBytes);
        EXPECT_EQ(apply_xfer(rank, xfer), owner);
      }
      // Phase 4: Owner verification
      EXPECT_FALSE(build_xfer(owner).valid);
      expect_intra_ready(owner);
      EXPECT_EQ(row_host[owner][kRowArriveOff / kCounterBytes],
                step * static_cast<uint64_t>(routes[owner].num_row_senders));
      EXPECT_EQ(col_host[owner][kColArriveOff / kCounterBytes],
                step * static_cast<uint64_t>(routes[owner].num_col_senders));
      EXPECT_EQ(owner_received_bytes,
                static_cast<int64_t>(world_size - 1) * kShardBytes);
      for (int rank = 0; rank < world_size; ++rank) {
        const uint8_t expected =
            static_cast<uint8_t>((step * 53 + rank) & 0x7F);
        const int64_t off =
            kSendBase + static_cast<int64_t>(rank) * kShardBytes;
        for (int64_t b = 0; b < kShardBytes; ++b) {
          EXPECT_EQ(send_windows[owner][off + b], expected);
        }
      }
    }
  }
}

TEST(GinGatherRouteTest, Mesh2DRouteExhaustive) {
  for (const GinMeshLayout& layout : {GinMeshLayout::RowMajor(2, 4, 2),
                                      GinMeshLayout::RowMajor(3, 4, 2),
                                      GinMeshLayout::RowMajor(2, 4, 1),
                                      GinMeshLayout::RowMajor(3, 2, 4),
                                      GinMeshLayout::ColMajor(2, 4),
                                      GinMeshLayout::ColMajor(3, 4),
                                      GinMeshLayout::ColMajor(4, 3)}) {
    VerifyMesh2DRoute(layout);
  }
}

TEST(GinGatherRouteTest, Mesh2DTransferTwoHopSimulation) {
  for (const GinMeshLayout& layout : {GinMeshLayout::RowMajor(2, 4, 2),
                                      GinMeshLayout::RowMajor(3, 4, 2),
                                      GinMeshLayout::RowMajor(2, 4, 1),
                                      GinMeshLayout::ColMajor(2, 4),
                                      GinMeshLayout::ColMajor(3, 4),
                                      GinMeshLayout::ColMajor(4, 3),
                                      GinMeshLayout::ColMajor(8, 12)}) {
    SimulateMesh2DGather(layout);
  }
}

TEST(GinGatherRouteTest, TransferBuildersRejectMismatchedAlgo) {
  const GinMeshLayout layout = GinMeshLayout::RowMajor(2, 3, 2);
  const GinGatherRoute mesh_route =
      BuildGinMesh2DGatherRoute(/*rank=*/2, layout, /*owner=*/0);
  EXPECT_EQ(mesh_route.algo, GinGatherAlgo::kMesh2D);
  EXPECT_FALSE(mesh_route.is_relay);
  EXPECT_TRUE(mesh_route.WaitsForArrivals());
  EXPECT_FALSE(
      BuildGinGatherTransfer(mesh_route, 2, 2, 0, 64, 16, 16, 32, 8).valid);

  const GinGatherRoute hier_route =
      BuildGinGatherRoute(/*is_dense=*/true, 2, 6, 2, 0);
  EXPECT_EQ(hier_route.algo, GinGatherAlgo::kHierarchical);
  EXPECT_TRUE(hier_route.is_relay);
  EXPECT_TRUE(hier_route.WaitsForArrivals());
  EXPECT_FALSE(
      BuildGinMesh2DGatherTransfer(hier_route, 2, layout, 64, 16, 16, 8, 32, 8)
          .valid);

  const GinGatherRoute flat_route =
      BuildGinGatherRoute(/*is_dense=*/false, 1, 6, 2, 0);
  EXPECT_EQ(flat_route.algo, GinGatherAlgo::kFlat);
  EXPECT_FALSE(flat_route.WaitsForArrivals());
  EXPECT_FALSE(
      BuildGinMesh2DGatherTransfer(flat_route, 1, layout, 64, 16, 16, 8, 32, 8)
          .valid);
}

}  // namespace
}  // namespace distributed
}  // namespace paddle
