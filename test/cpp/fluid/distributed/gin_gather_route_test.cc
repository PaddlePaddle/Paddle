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

TEST(GinGatherRouteTest, Mesh2DRouteExhaustive) {
  struct MeshTopo {
    int rows;
    int cols;
    int rpn;
  };
  const MeshTopo topologies[] = {{2, 4, 2}, {3, 4, 2}, {2, 4, 1}, {3, 2, 4}};

  for (const MeshTopo& topo : topologies) {
    const int R = topo.rows;
    const int C = topo.cols;
    const int L = topo.rpn;
    const int world_size = R * C * L;
    for (int owner = 0; owner < world_size; ++owner) {
      const int owner_node = owner / L;
      const int owner_l = owner % L;
      const int owner_r = owner_node / C;
      const int owner_c = owner_node % C;

      int owner_cnt = 0;
      int row_relay_cnt = 0;
      int col_relay_cnt = 0;
      int intra_sender_cnt = 0;

      for (int rank = 0; rank < world_size; ++rank) {
        const GinGatherRoute route =
            BuildGinMesh2DGatherRoute(rank, R, C, L, owner);
        const int node = rank / L;
        const int loc = rank % L;
        const int r = node / C;
        const int c = node % C;

        EXPECT_EQ(route.algo, GinGatherAlgo::kMesh2D);
        if (rank == owner) {
          ++owner_cnt;
          EXPECT_EQ(route.role, GinGatherRole::kOwner);
          EXPECT_TRUE(route.is_owner);
          EXPECT_FALSE(route.is_relay);
          EXPECT_EQ(route.send_target, -1);
          EXPECT_EQ(route.num_row_senders, C - 1);
          EXPECT_EQ(route.num_col_senders, R - 1);
          EXPECT_EQ(static_cast<int>(route.intra_senders.size()), L - 1);
        } else if (loc != owner_l) {
          ++intra_sender_cnt;
          EXPECT_EQ(route.role, GinGatherRole::kSender);
          EXPECT_FALSE(route.is_owner);
          EXPECT_FALSE(route.is_relay);
          EXPECT_FALSE(route.use_col_group);
          EXPECT_EQ(route.send_target, c * L + owner_l);
          EXPECT_TRUE(route.intra_senders.empty());
        } else if (c != owner_c) {
          ++row_relay_cnt;
          EXPECT_EQ(route.role, GinGatherRole::kMeshRowRelay);
          EXPECT_FALSE(route.is_owner);
          EXPECT_EQ(route.is_relay, L > 1);
          EXPECT_FALSE(route.use_col_group);
          EXPECT_EQ(route.send_target, owner_c * L + owner_l);
          EXPECT_EQ(static_cast<int>(route.intra_senders.size()), L - 1);
        } else {
          ++col_relay_cnt;
          EXPECT_NE(r, owner_r);
          EXPECT_EQ(route.role, GinGatherRole::kMeshColRelay);
          EXPECT_FALSE(route.is_owner);
          EXPECT_TRUE(route.is_relay);
          EXPECT_TRUE(route.use_col_group);
          EXPECT_EQ(route.send_target, owner_r);
          EXPECT_EQ(route.num_row_senders, C - 1);
          EXPECT_EQ(static_cast<int>(route.intra_senders.size()), L - 1);
        }
      }
      EXPECT_EQ(owner_cnt, 1);
      EXPECT_EQ(col_relay_cnt, R - 1);
      EXPECT_EQ(row_relay_cnt, R * (C - 1));
      EXPECT_EQ(intra_sender_cnt, R * C * (L - 1));
    }
  }
}

TEST(GinGatherRouteTest, Mesh2DTransferTwoHopSimulation) {
  struct MeshTopo {
    int rows;
    int cols;
    int rpn;
  };
  const MeshTopo topologies[] = {{2, 4, 2}, {3, 4, 2}, {2, 4, 1}};
  constexpr int64_t kSendBase = 64;
  constexpr int64_t kShardBytes = 16;
  constexpr int64_t kCounterBytes = 8;
  constexpr int64_t kRowArriveOff = 16;
  constexpr int64_t kColArriveOff = 8;
  constexpr int64_t kIntraArriveOff = 32;

  for (const MeshTopo& topo : topologies) {
    const int R = topo.rows;
    const int C = topo.cols;
    const int L = topo.rpn;
    const int world_size = R * C * L;
    const int64_t send_win_bytes = kSendBase + world_size * kShardBytes;
    const int64_t row_host_slots = (kIntraArriveOff / kCounterBytes) + L;
    const int64_t col_host_slots = (kColArriveOff / kCounterBytes) + 1;

    for (int owner = 0; owner < world_size; ++owner) {
      std::vector<GinGatherRoute> routes(world_size);
      for (int rank = 0; rank < world_size; ++rank) {
        routes[rank] = BuildGinMesh2DGatherRoute(rank, R, C, L, owner);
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
                                              R,
                                              C,
                                              L,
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
          apply_xfer(
              rank, xfer, ((rank / L) / C) * C * L + xfer.peer, row_host);
        }

        // Phase 2: Hop-1 row relays
        for (int rank = 0; rank < world_size; ++rank) {
          if (routes[rank].role != GinGatherRole::kMeshRowRelay) continue;
          expect_intra_ready(rank);
          const GinGatherTransfer xfer = build_xfer(rank);
          EXPECT_TRUE(xfer.valid);
          EXPECT_FALSE(xfer.is_intra);
          EXPECT_FALSE(xfer.use_col_group);
          EXPECT_EQ(xfer.bytes, static_cast<int64_t>(L) * kShardBytes);
          apply_xfer(
              rank, xfer, ((rank / L) / C) * C * L + xfer.peer, row_host);
        }

        // Phase 3: Hop-2 col relays
        for (int rank = 0; rank < world_size; ++rank) {
          if (routes[rank].role != GinGatherRole::kMeshColRelay) continue;
          expect_intra_ready(rank);
          EXPECT_EQ(row_host[rank][kRowArriveOff / kCounterBytes],
                    step * static_cast<uint64_t>(routes[rank].num_row_senders));
          const GinGatherTransfer xfer = build_xfer(rank);
          EXPECT_TRUE(xfer.valid);
          EXPECT_FALSE(xfer.is_intra);
          EXPECT_TRUE(xfer.use_col_group);
          EXPECT_EQ(xfer.bytes, static_cast<int64_t>(C * L) * kShardBytes);
          const int peer_global =
              (xfer.peer * C + (rank / L) % C) * L + (rank % L);
          EXPECT_EQ(peer_global, owner);
          apply_xfer(rank, xfer, peer_global, col_host);
        }

        // Phase 4: Owner verification
        expect_intra_ready(owner);
        EXPECT_EQ(row_host[owner][kRowArriveOff / kCounterBytes],
                  step * static_cast<uint64_t>(routes[owner].num_row_senders));
        EXPECT_EQ(col_host[owner][kColArriveOff / kCounterBytes],
                  step * static_cast<uint64_t>(routes[owner].num_col_senders));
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
}

TEST(GinGatherRouteTest, Mesh2DRouteExhaustiveColMajor) {
  struct MeshTopo {
    int rows;
    int cols;
  };
  const MeshTopo topologies[] = {{2, 4}, {3, 4}, {4, 3}};

  for (const MeshTopo& topo : topologies) {
    const int R = topo.rows;
    const int C = topo.cols;
    const int world_size = R * C;
    for (int owner = 0; owner < world_size; ++owner) {
      const int owner_c = owner / R;
      const int owner_r = owner % R;

      int owner_cnt = 0;
      int hop1_col_sender_cnt = 0;
      int hop2_row_relay_cnt = 0;

      for (int rank = 0; rank < world_size; ++rank) {
        const GinGatherRoute route = BuildGinMesh2DGatherRoute(
            rank, R, C, /*ranks_per_node=*/1, owner, /*col_major=*/true);
        const int c = rank / R;
        const int r = rank % R;

        EXPECT_EQ(route.algo, GinGatherAlgo::kMesh2D);
        EXPECT_TRUE(route.col_major);
        EXPECT_TRUE(route.intra_senders.empty());
        if (rank == owner) {
          ++owner_cnt;
          EXPECT_EQ(route.role, GinGatherRole::kOwner);
          EXPECT_TRUE(route.is_owner);
          EXPECT_FALSE(route.is_relay);
          EXPECT_EQ(route.send_target, -1);
          EXPECT_EQ(route.num_row_senders, C - 1);
          EXPECT_EQ(route.num_col_senders, R - 1);
        } else if (r != owner_r) {
          ++hop1_col_sender_cnt;
          EXPECT_EQ(route.role, GinGatherRole::kMeshColRelay);
          EXPECT_FALSE(route.is_owner);
          EXPECT_FALSE(route.is_relay);
          EXPECT_TRUE(route.use_col_group);
          EXPECT_EQ(route.send_target, owner_r);
          EXPECT_EQ(route.num_row_senders, 0);
          EXPECT_EQ(route.num_col_senders, 0);
        } else {
          ++hop2_row_relay_cnt;
          EXPECT_NE(c, owner_c);
          EXPECT_EQ(route.role, GinGatherRole::kMeshRowRelay);
          EXPECT_FALSE(route.is_owner);
          EXPECT_TRUE(route.is_relay);
          EXPECT_FALSE(route.use_col_group);
          EXPECT_EQ(route.send_target, owner_c);
          EXPECT_EQ(route.num_row_senders, 0);
          EXPECT_EQ(route.num_col_senders, R - 1);
        }
      }
      EXPECT_EQ(owner_cnt, 1);
      EXPECT_EQ(hop1_col_sender_cnt, (R - 1) * C);
      EXPECT_EQ(hop2_row_relay_cnt, C - 1);
    }
  }
}

TEST(GinGatherRouteTest, Mesh2DTransferTwoHopSimulationColMajor) {
  struct MeshTopo {
    int rows;
    int cols;
  };
  const MeshTopo topologies[] = {{2, 4}, {3, 4}, {8, 12}};
  constexpr int64_t kSendBase = 64;
  constexpr int64_t kShardBytes = 16;
  constexpr int64_t kCounterBytes = 8;
  constexpr int64_t kRowArriveOff = 16;
  constexpr int64_t kColArriveOff = 8;
  constexpr int64_t kIntraArriveOff = 32;

  for (const MeshTopo& topo : topologies) {
    const int R = topo.rows;
    const int C = topo.cols;
    const int world_size = R * C;
    const int64_t send_win_bytes = kSendBase + world_size * kShardBytes;
    const int64_t row_host_slots = (kIntraArriveOff / kCounterBytes) + 1;
    const int64_t col_host_slots = (kColArriveOff / kCounterBytes) + 1;

    for (int owner = 0; owner < world_size; ++owner) {
      std::vector<GinGatherRoute> routes(world_size);
      for (int rank = 0; rank < world_size; ++rank) {
        routes[rank] = BuildGinMesh2DGatherRoute(
            rank, R, C, /*ranks_per_node=*/1, owner, /*col_major=*/true);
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
                                              R,
                                              C,
                                              /*ranks_per_node=*/1,
                                              kSendBase,
                                              kShardBytes,
                                              kRowArriveOff,
                                              kColArriveOff,
                                              kIntraArriveOff,
                                              kCounterBytes);
        };

        int64_t owner_received_bytes = 0;
        // Phase 1: Hop-1 col senders (r != owner_r) put 1 shard along
        // col_group to (owner_r, c).
        for (int rank = 0; rank < world_size; ++rank) {
          if (routes[rank].role != GinGatherRole::kMeshColRelay) continue;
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
          const int col = rank / R;
          const int peer_global = col * R + xfer.peer;
          std::memcpy(send_windows[peer_global].data() + xfer.offset,
                      send_windows[rank].data() + xfer.offset,
                      xfer.bytes);
          col_host[peer_global][xfer.counter_offset / kCounterBytes] += 1;
          if (peer_global == owner) owner_received_bytes += xfer.bytes;
        }

        // Phase 2: Hop-2 row relays (r == owner_r, c != owner_c) wait for
        // R - 1 same-col arrivals on col_group, then put contiguous column
        // R * kShardBytes along row_group to owner.
        for (int rank = 0; rank < world_size; ++rank) {
          if (routes[rank].role != GinGatherRole::kMeshRowRelay) continue;
          EXPECT_TRUE(routes[rank].is_relay);
          EXPECT_EQ(col_host[rank][kColArriveOff / kCounterBytes],
                    step * static_cast<uint64_t>(routes[rank].num_col_senders));
          const GinGatherTransfer xfer = build_xfer(rank);
          EXPECT_TRUE(xfer.valid);
          EXPECT_FALSE(xfer.is_intra);
          EXPECT_FALSE(xfer.use_col_group);
          EXPECT_EQ(xfer.bytes, static_cast<int64_t>(R) * kShardBytes);
          const int col = rank / R;
          const int row = rank % R;
          EXPECT_EQ(xfer.offset,
                    kSendBase + static_cast<int64_t>(col * R) * kShardBytes);
          EXPECT_EQ(xfer.counter_offset, kRowArriveOff);
          ASSERT_GE(xfer.offset, kSendBase);
          ASSERT_LE(xfer.offset + xfer.bytes, send_win_bytes);
          const int peer_global = xfer.peer * R + row;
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

}  // namespace
}  // namespace distributed
}  // namespace paddle
