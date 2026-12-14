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
            BuildGinGatherRoute(/*is_dense=*/true, rank, r, n, owner);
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
            BuildGinGatherRoute(c.is_dense, rank, r, n, owner);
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
          BuildGinGatherRoute(c.is_dense, owner, r, n, owner);
      EXPECT_EQ(inter_puts_to_owner, owner_route.num_inter_senders);
      EXPECT_EQ(received_intra, owner_route.intra_senders);
    }
  }
}

}  // namespace
}  // namespace distributed
}  // namespace paddle
