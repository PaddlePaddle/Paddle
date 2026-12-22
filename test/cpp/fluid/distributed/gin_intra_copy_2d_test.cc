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

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "gtest/gtest.h"
#include "paddle/fluid/distributed/collective/gin_overlap/intra_copy_2d.h"

namespace paddle {
namespace distributed {
namespace {

TEST(GinIntraCopy2DTest, ComputeCopy2DSpanInvalidAndValid) {
  size_t span = 123;
  EXPECT_FALSE(ComputeCopy2DSpan(16, 1, 16, nullptr));
  EXPECT_FALSE(ComputeCopy2DSpan(0, 1, 16, &span));
  EXPECT_FALSE(ComputeCopy2DSpan(16, 0, 16, &span));
  EXPECT_FALSE(ComputeCopy2DSpan(16, 2, 15, &span));

  EXPECT_TRUE(ComputeCopy2DSpan(16, 1, 16, &span));
  EXPECT_EQ(span, static_cast<size_t>(16));

  EXPECT_TRUE(ComputeCopy2DSpan(16, 1, 128, &span));
  EXPECT_EQ(span, static_cast<size_t>(16));

  EXPECT_TRUE(ComputeCopy2DSpan(64, 4, 64, &span));
  EXPECT_EQ(span, static_cast<size_t>(256));

  EXPECT_TRUE(ComputeCopy2DSpan(64, 4, 512, &span));
  EXPECT_EQ(span, static_cast<size_t>(3 * 512 + 64));
}

TEST(GinIntraCopy2DTest, ComputeCopy2DSpanOverflowBoundaries) {
  constexpr size_t kMax = std::numeric_limits<size_t>::max();
  size_t span = 0;

  // height == 1 never overflows regardless of width / pitch (for pitch >=
  // width).
  EXPECT_TRUE(ComputeCopy2DSpan(kMax, 1, kMax, &span));
  EXPECT_EQ(span, kMax);

  // Exact upper bound with height == 2: 1 * (kMax - 1) + 1 == kMax.
  EXPECT_TRUE(ComputeCopy2DSpan(1, 2, kMax - 1, &span));
  EXPECT_EQ(span, kMax);

  // Addition overflow: 1 * (kMax - 1) + 2 wraps past kMax.
  EXPECT_FALSE(ComputeCopy2DSpan(2, 2, kMax - 1, &span));
  EXPECT_FALSE(ComputeCopy2DSpan(1, 2, kMax, &span));

  // Multiplication overflow: (height - 1) * pitch wraps.
  EXPECT_FALSE(ComputeCopy2DSpan(1, (kMax / 2) + 2, 2, &span));

  // Non-overflowing product followed by addition overflow vs exact fit.
  constexpr size_t kPitch = 1024;
  constexpr size_t kRowsMinusOne = kMax / kPitch;
  constexpr size_t kRemainder = kMax - kRowsMinusOne * kPitch;
  if (kRemainder > 0) {
    EXPECT_TRUE(
        ComputeCopy2DSpan(kRemainder, kRowsMinusOne + 1, kPitch, &span));
    EXPECT_EQ(span, kMax);
  }
  EXPECT_FALSE(
      ComputeCopy2DSpan(kRemainder + 1, kRowsMinusOne + 1, kPitch, &span));
}

TEST(GinIntraCopy2DTest, PathSelectionSingleNodeVsMultiNode) {
  EXPECT_FALSE(UseGinIntraCopy2D(0));
  EXPECT_FALSE(UseGinIntraCopy2D(1));
  EXPECT_TRUE(UseGinIntraCopy2D(2));
  EXPECT_TRUE(UseGinIntraCopy2D(8));
  EXPECT_TRUE(UseGinIntraCopy2D(256));
}

TEST(GinIntraCopy2DTest, DegenerateTopologiesReturnEmpty) {
  EXPECT_TRUE(BuildGinIntraCopy2DSpecs(0, 0, 1, 4, 0, 0, 64).empty());
  EXPECT_TRUE(BuildGinIntraCopy2DSpecs(0, 0, 0, 4, 0, 0, 64).empty());
  EXPECT_TRUE(BuildGinIntraCopy2DSpecs(0, 0, 8, 0, 0, 0, 64).empty());
  EXPECT_TRUE(BuildGinIntraCopy2DSpecs(0, 0, 8, 4, 0, 0, 0).empty());
}

TEST(GinIntraCopy2DTest, SingleNodeBatched1DGeometryAndRingOrder) {
  constexpr int kNumNodes = 1;
  constexpr int kRanksPerNode = 8;
  constexpr int64_t kSendOffset = 256;
  constexpr int64_t kRecvOffset = 512;
  constexpr int64_t kBlockBytes = 64;

  ASSERT_FALSE(UseGinIntraCopy2D(kNumNodes));
  for (int r = 0; r < kRanksPerNode; ++r) {
    const auto specs = BuildGinIntraCopy2DSpecs(/*node_index=*/0,
                                                r,
                                                kRanksPerNode,
                                                kNumNodes,
                                                kSendOffset,
                                                kRecvOffset,
                                                kBlockBytes);
    ASSERT_EQ(static_cast<int>(specs.size()), kRanksPerNode - 1);
    for (int step = 0; step < kRanksPerNode - 1; ++step) {
      const GinIntraCopy2DSpec& spec = specs[step];
      const int expected_local = (r + step + 1) % kRanksPerNode;
      const int expected_row = expected_local > r ? r : r - 1;
      EXPECT_EQ(spec.local_rank, expected_local);
      EXPECT_EQ(spec.peer, expected_local);
      EXPECT_EQ(spec.row, expected_row);
      EXPECT_EQ(spec.height, static_cast<size_t>(1));
      EXPECT_EQ(spec.width, static_cast<size_t>(kBlockBytes));
      EXPECT_EQ(
          spec.src_offset,
          static_cast<size_t>(kSendOffset + expected_local * kBlockBytes));
      EXPECT_EQ(spec.dst_offset,
                static_cast<size_t>(kRecvOffset + expected_row * kBlockBytes));
    }
  }
}

TEST(GinIntraCopy2DTest, MultiNode2DGeometryAndPitch) {
  constexpr int kNumNodes = 4;
  constexpr int kRanksPerNode = 8;
  constexpr int kNodeIndex = 2;
  constexpr int64_t kSendOffset = 128;
  constexpr int64_t kRecvOffset = 1024;
  constexpr int64_t kBlockBytes = 96;

  ASSERT_TRUE(UseGinIntraCopy2D(kNumNodes));
  for (int r = 0; r < kRanksPerNode; ++r) {
    const auto specs = BuildGinIntraCopy2DSpecs(kNodeIndex,
                                                r,
                                                kRanksPerNode,
                                                kNumNodes,
                                                kSendOffset,
                                                kRecvOffset,
                                                kBlockBytes);
    ASSERT_EQ(static_cast<int>(specs.size()), kRanksPerNode - 1);
    for (int step = 0; step < kRanksPerNode - 1; ++step) {
      const GinIntraCopy2DSpec& spec = specs[step];
      const int expected_local = (r + step + 1) % kRanksPerNode;
      const int expected_row = expected_local > r ? r : r - 1;
      EXPECT_EQ(spec.local_rank, expected_local);
      EXPECT_EQ(spec.peer, kNodeIndex * kRanksPerNode + expected_local);
      EXPECT_EQ(spec.row, expected_row);
      EXPECT_EQ(spec.width, static_cast<size_t>(kBlockBytes));
      EXPECT_EQ(spec.height, static_cast<size_t>(kNumNodes));
      EXPECT_EQ(spec.src_pitch,
                static_cast<size_t>(kRanksPerNode * kBlockBytes));
      EXPECT_EQ(spec.dst_pitch, static_cast<size_t>(kBlockBytes));
      EXPECT_EQ(
          spec.src_offset,
          static_cast<size_t>(kSendOffset + expected_local * kBlockBytes));
      EXPECT_EQ(spec.dst_offset,
                static_cast<size_t>(kRecvOffset +
                                    expected_row * kNumNodes * kBlockBytes));
    }
  }
}

TEST(GinIntraCopy2DTest, RingRotationAndWindowBounds) {
  struct Topology {
    int num_nodes;
    int ranks_per_node;
  };
  const Topology topologies[] = {
      {1, 2}, {1, 8}, {2, 4}, {4, 8}, {16, 8}, {3, 16}};
  constexpr int64_t kSendOffset = 256;
  constexpr int64_t kRecvOffset = 512;
  constexpr int64_t kBlockBytes = 64;

  for (const Topology& topo : topologies) {
    const int n = topo.num_nodes;
    const int l = topo.ranks_per_node;
    const size_t bucket_send_bytes =
        static_cast<size_t>(n) * static_cast<size_t>(l) * kBlockBytes;
    const size_t bucket_recv_bytes =
        static_cast<size_t>(l - 1) * static_cast<size_t>(n) * kBlockBytes;

    for (int node_index = 0; node_index < n; ++node_index) {
      std::vector<std::vector<GinIntraCopy2DSpec>> per_rank(l);
      for (int r = 0; r < l; ++r) {
        per_rank[r] = BuildGinIntraCopy2DSpecs(
            node_index, r, l, n, kSendOffset, kRecvOffset, kBlockBytes);
        // Copy count is strictly (L - 1), independent of N.
        ASSERT_EQ(static_cast<int>(per_rank[r].size()), l - 1);
      }

      // At every rotation step, targets form a bijection across the node:
      // every local rank receives from exactly one sender (no incast).
      for (int step = 0; step < l - 1; ++step) {
        std::vector<int> in_degree(l, 0);
        for (int r = 0; r < l; ++r) {
          const GinIntraCopy2DSpec& spec = per_rank[r][step];
          const int expected_local = (r + step + 1) % l;
          EXPECT_EQ(spec.local_rank, expected_local);
          EXPECT_NE(spec.local_rank, r);
          EXPECT_EQ(spec.peer, node_index * l + expected_local);
          ++in_degree[spec.local_rank];

          size_t src_span = 0;
          size_t dst_span = 0;
          ASSERT_TRUE(ComputeCopy2DSpan(
              spec.width, spec.height, spec.src_pitch, &src_span));
          ASSERT_TRUE(ComputeCopy2DSpan(
              spec.width, spec.height, spec.dst_pitch, &dst_span));
          EXPECT_GE(spec.src_offset, static_cast<size_t>(kSendOffset));
          EXPECT_LE(spec.src_offset + src_span,
                    static_cast<size_t>(kSendOffset) + bucket_send_bytes);
          EXPECT_GE(spec.dst_offset, static_cast<size_t>(kRecvOffset));
          EXPECT_LE(spec.dst_offset + dst_span,
                    static_cast<size_t>(kRecvOffset) + bucket_recv_bytes);
        }
        for (int r = 0; r < l; ++r) {
          EXPECT_EQ(in_degree[r], 1);
        }
      }
    }
  }
}

TEST(GinIntraCopy2DTest, Simulated2DCopyMatchesDiscreteReference) {
  struct Case {
    int num_nodes;
    int ranks_per_node;
    int shard_numel;
  };
  const Case cases[] = {
      {1, 2, 4},
      {1, 8, 8},
      {3, 4, 12},
      {4, 8, 16},
  };
  constexpr int64_t kSendOffset = 128;
  constexpr int64_t kRecvOffset = 256;

  for (const Case& c : cases) {
    const int n = c.num_nodes;
    const int l = c.ranks_per_node;
    const int64_t block_bytes = static_cast<int64_t>(c.shard_numel) * 4;
    const size_t send_win_bytes =
        static_cast<size_t>(kSendOffset + n * l * block_bytes);
    const size_t recv_win_bytes =
        static_cast<size_t>(kRecvOffset + (l - 1) * n * block_bytes);

    // Prepare distinct byte patterns per (sender local_rank, node, col, elem).
    std::vector<std::vector<uint8_t>> send_bufs(
        l, std::vector<uint8_t>(send_win_bytes, 0));
    for (int sender = 0; sender < l; ++sender) {
      for (int node = 0; node < n; ++node) {
        for (int col = 0; col < l; ++col) {
          const size_t off = static_cast<size_t>(
              kSendOffset +
              (static_cast<int64_t>(node) * l + col) * block_bytes);
          for (int64_t b = 0; b < block_bytes; ++b) {
            send_bufs[sender][off + b] = static_cast<uint8_t>(
                (sender * 37 + node * 17 + col * 7 + b) & 0xFF);
          }
        }
      }
    }

    std::vector<std::vector<uint8_t>> recv_2d(
        l, std::vector<uint8_t>(recv_win_bytes, 0xA5));
    std::vector<std::vector<uint8_t>> recv_ref(
        l, std::vector<uint8_t>(recv_win_bytes, 0xA5));

    // Simulate SubmitIntraCopy dispatch: single batched 1D copy when
    // num_nodes == 1, and per-peer 2D strided copy when num_nodes > 1.
    for (int sender = 0; sender < l; ++sender) {
      const auto specs = BuildGinIntraCopy2DSpecs(
          /*node_index=*/0,
          sender,
          l,
          n,
          kSendOffset,
          kRecvOffset,
          block_bytes);
      if (UseGinIntraCopy2D(n)) {
        for (const GinIntraCopy2DSpec& spec : specs) {
          for (size_t row_idx = 0; row_idx < spec.height; ++row_idx) {
            std::memcpy(recv_2d[spec.local_rank].data() + spec.dst_offset +
                            row_idx * spec.dst_pitch,
                        send_bufs[sender].data() + spec.src_offset +
                            row_idx * spec.src_pitch,
                        spec.width);
          }
        }
      } else {
        for (const GinIntraCopy2DSpec& spec : specs) {
          ASSERT_EQ(spec.height, static_cast<size_t>(1));
          std::memcpy(recv_2d[spec.local_rank].data() + spec.dst_offset,
                      send_bufs[sender].data() + spec.src_offset,
                      spec.width);
        }
      }
    }

    // Simulate original discrete (L - 1) * N copy path.
    for (int sender = 0; sender < l; ++sender) {
      for (int local_rank = 0; local_rank < l; ++local_rank) {
        if (local_rank == sender) continue;
        const int row = local_rank > sender ? sender : sender - 1;
        for (int node = 0; node < n; ++node) {
          const size_t src_off = static_cast<size_t>(
              kSendOffset +
              (static_cast<int64_t>(node) * l + local_rank) * block_bytes);
          const size_t dst_off = static_cast<size_t>(
              kRecvOffset +
              (static_cast<int64_t>(row) * n + node) * block_bytes);
          std::memcpy(recv_ref[local_rank].data() + dst_off,
                      send_bufs[sender].data() + src_off,
                      static_cast<size_t>(block_bytes));
        }
      }
    }

    for (int r = 0; r < l; ++r) {
      EXPECT_EQ(recv_2d[r], recv_ref[r]);
    }
  }
}

}  // namespace
}  // namespace distributed
}  // namespace paddle
