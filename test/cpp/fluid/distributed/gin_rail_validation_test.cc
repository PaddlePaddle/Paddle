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

#include <string>

#include "gtest/gtest.h"
#include "paddle/fluid/distributed/collective/gin_overlap/rail_validation.h"

#if defined(PADDLE_WITH_NCCL) && !defined(PADDLE_WITH_HIP) && \
    !defined(PADDLE_WITH_GIN_OVERLAP)
#include "paddle/common/enforce.h"
#include "paddle/phi/backends/dynload/nccl.h"
#include "paddle/phi/backends/gpu/gpu_info.h"
#include "paddle/phi/core/distributed/nccl_comm_context.h"
#endif

namespace paddle {
namespace distributed {
namespace {

TEST(GinRailValidationTest, IsGinRailAlignedPeer) {
  EXPECT_TRUE(IsGinRailAlignedPeer(/*peer=*/0, /*lsa_rank=*/0, /*lsa_size=*/1));
  EXPECT_TRUE(IsGinRailAlignedPeer(/*peer=*/5, /*lsa_rank=*/0, /*lsa_size=*/1));
  EXPECT_TRUE(IsGinRailAlignedPeer(/*peer=*/8, /*lsa_rank=*/0, /*lsa_size=*/8));
  EXPECT_TRUE(
      IsGinRailAlignedPeer(/*peer=*/19, /*lsa_rank=*/3, /*lsa_size=*/8));
  EXPECT_FALSE(
      IsGinRailAlignedPeer(/*peer=*/1, /*lsa_rank=*/0, /*lsa_size=*/2));
  EXPECT_FALSE(
      IsGinRailAlignedPeer(/*peer=*/9, /*lsa_rank=*/0, /*lsa_size=*/8));
  EXPECT_FALSE(
      IsGinRailAlignedPeer(/*peer=*/-1, /*lsa_rank=*/0, /*lsa_size=*/8));
  EXPECT_FALSE(
      IsGinRailAlignedPeer(/*peer=*/0, /*lsa_rank=*/0, /*lsa_size=*/0));
}

TEST(GinRailValidationTest, ValidateGinPutRailTarget) {
  // Full-mesh mode permits any peer regardless of rail alignment.
  EXPECT_TRUE(ValidateGinPutRailTarget(/*gin_rail_only=*/false,
                                       /*rank=*/0,
                                       /*peer=*/1,
                                       /*lsa_rank=*/0,
                                       /*lsa_size=*/8)
                  .empty());
  EXPECT_TRUE(ValidateGinPutRailTarget(/*gin_rail_only=*/false,
                                       /*rank=*/3,
                                       /*peer=*/12,
                                       /*lsa_rank=*/3,
                                       /*lsa_size=*/8)
                  .empty());

  // Rail-only mode allows same-rail peers across nodes.
  for (int lsa_size : {1, 2, 4, 8}) {
    for (int node = 0; node < 4; ++node) {
      for (int lsa_rank = 0; lsa_rank < lsa_size; ++lsa_rank) {
        const int rank = node * lsa_size + lsa_rank;
        for (int peer_node = 0; peer_node < 4; ++peer_node) {
          for (int peer_local = 0; peer_local < lsa_size; ++peer_local) {
            const int peer = peer_node * lsa_size + peer_local;
            if (peer == rank) continue;
            const std::string err = ValidateGinPutRailTarget(
                /*gin_rail_only=*/true, rank, peer, lsa_rank, lsa_size);
            if (peer_local == lsa_rank) {
              EXPECT_TRUE(err.empty()) << err;
            } else {
              EXPECT_FALSE(err.empty());
              EXPECT_NE(err.find("NCCL_GIN_CONNECTION_RAIL"),
                        std::string::npos);
              EXPECT_NE(err.find("peer % lsa_size == lsa_rank"),
                        std::string::npos);
            }
          }
        }
      }
    }
  }
}

TEST(GinRailValidationTest, ValidateGinIncrementPeerCounterRailTarget) {
  // Full-mesh mode permits both intra-node and inter-node cross-rail targets.
  EXPECT_TRUE(ValidateGinIncrementPeerCounterRailTarget(/*gin_rail_only=*/false,
                                                        /*lsa_index=*/-1,
                                                        /*rank=*/0,
                                                        /*peer=*/9,
                                                        /*lsa_rank=*/0,
                                                        /*lsa_size=*/8)
                  .empty());

  // Rail-only mode allows same-node targets (lsa_index >= 0) even when
  // peer % lsa_size != lsa_rank because same-node increments use LSA.
  EXPECT_TRUE(ValidateGinIncrementPeerCounterRailTarget(/*gin_rail_only=*/true,
                                                        /*lsa_index=*/1,
                                                        /*rank=*/0,
                                                        /*peer=*/1,
                                                        /*lsa_rank=*/0,
                                                        /*lsa_size=*/8)
                  .empty());

  // Rail-only mode allows inter-node targets (lsa_index < 0) on the same rail.
  EXPECT_TRUE(ValidateGinIncrementPeerCounterRailTarget(/*gin_rail_only=*/true,
                                                        /*lsa_index=*/-1,
                                                        /*rank=*/2,
                                                        /*peer=*/10,
                                                        /*lsa_rank=*/2,
                                                        /*lsa_size=*/8)
                  .empty());

  // Rail-only mode rejects inter-node targets (lsa_index < 0) on another rail.
  const std::string err =
      ValidateGinIncrementPeerCounterRailTarget(/*gin_rail_only=*/true,
                                                /*lsa_index=*/-1,
                                                /*rank=*/2,
                                                /*peer=*/11,
                                                /*lsa_rank=*/2,
                                                /*lsa_size=*/8);
  EXPECT_FALSE(err.empty());
  EXPECT_NE(err.find("IncrementPeerCounter()"), std::string::npos);
  EXPECT_NE(err.find("NCCL_GIN_CONNECTION_RAIL"), std::string::npos);
  EXPECT_NE(err.find("lsa_rank=2, lsa_size=8"), std::string::npos);
  EXPECT_NE(err.find("targeted peer 11 (peer % lsa_size=3)"),
            std::string::npos);
}

TEST(GinRailValidationTest, ValidateGinGroupRailTopology) {
  // Dense (sharding) groups allow ranks_per_node > 1 under rail-only mode
  // because intra-node ops use LSA and inter-node puts stay same-rail.
  for (int rpn : {1, 2, 4, 8}) {
    EXPECT_TRUE(ValidateGinGroupRailTopology(/*is_expert_group=*/false,
                                             /*ranks_per_node=*/rpn,
                                             /*gin_rail_only=*/true)
                    .empty());
    EXPECT_TRUE(ValidateGinGroupRailTopology(/*is_expert_group=*/false,
                                             /*ranks_per_node=*/rpn,
                                             /*gin_rail_only=*/false)
                    .empty());
  }

  // Expert (moe_sharding) group with ranks_per_node == 1 is allowed under rail.
  EXPECT_TRUE(ValidateGinGroupRailTopology(/*is_expert_group=*/true,
                                           /*ranks_per_node=*/1,
                                           /*gin_rail_only=*/true)
                  .empty());

  // Expert group with ranks_per_node > 1 is allowed under full mode.
  EXPECT_TRUE(ValidateGinGroupRailTopology(/*is_expert_group=*/true,
                                           /*ranks_per_node=*/2,
                                           /*gin_rail_only=*/false)
                  .empty());

  // Expert group with ranks_per_node > 1 is rejected under rail-only mode.
  for (int rpn : {2, 4, 8}) {
    const std::string err =
        ValidateGinGroupRailTopology(/*is_expert_group=*/true,
                                     /*ranks_per_node=*/rpn,
                                     /*gin_rail_only=*/true);
    EXPECT_FALSE(err.empty());
    EXPECT_NE(err.find("ranks_per_node=" + std::to_string(rpn)),
              std::string::npos);
    EXPECT_NE(err.find("NCCL_GIN_CONNECTION_RAIL"), std::string::npos);
    EXPECT_NE(err.find("ranks_per_node == 1"), std::string::npos);
    EXPECT_NE(err.find("sharding_configs.gin_overlap_connection_type='full'"),
              std::string::npos);
    EXPECT_EQ(err.find("PADDLE_GIN_CONNECTION_TYPE"), std::string::npos);
  }
}

#if defined(PADDLE_WITH_NCCL) && !defined(PADDLE_WITH_HIP) && \
    !defined(PADDLE_WITH_GIN_OVERLAP)
TEST(GinRailValidationTest, GetOrCreateDevCommUnavailableWithoutGinOverlap) {
  if (phi::backends::gpu::GetGPUDeviceCount() < 1) {
    return;
  }
  phi::backends::gpu::SetDeviceId(0);
  ncclUniqueId nccl_id{};
  ASSERT_EQ(phi::dynload::ncclGetUniqueId(&nccl_id), ncclSuccess);
  phi::distributed::NCCLCommContext comm_ctx(/*rank=*/0, /*size=*/1, nccl_id);
  bool threw = false;
  std::string err_msg;
  try {
    comm_ctx.GetOrCreateDevComm(/*gin_context_count=*/2, /*rail_only=*/true);
  } catch (const common::enforce::EnforceNotMet& err) {
    threw = true;
    err_msg = err.what();
  }
  comm_ctx.DestroyNCCLComm();
  EXPECT_TRUE(threw);
  EXPECT_NE(err_msg.find("PADDLE_WITH_GIN_OVERLAP"), std::string::npos);
}
#endif

}  // namespace
}  // namespace distributed
}  // namespace paddle
