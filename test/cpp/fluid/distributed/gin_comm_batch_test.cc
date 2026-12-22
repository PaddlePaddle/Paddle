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
#include <limits>
#include <type_traits>
#include <vector>

#include "gtest/gtest.h"
#include "paddle/fluid/distributed/collective/gin_overlap/kernels/comm_args.h"

namespace paddle {
namespace distributed {
namespace gin_overlap {
namespace {

static_assert(std::is_trivially_copyable<PutBatch>::value,
              "PutBatch must remain trivially copyable for kernel launch");
static_assert(std::is_trivially_copyable<IncrementPeerCounterBatch>::value,
              "IncrementPeerCounterBatch must remain trivially copyable");
static_assert(sizeof(PutBatch) < 4096,
              "PutBatch parameter size must stay well below 4 KB");

TEST(GinCommBatchTest, ResolvePutGridBlocks) {
  EXPECT_EQ(ResolvePutGridBlocks(0), 1);
  EXPECT_EQ(ResolvePutGridBlocks(-1), 1);
  EXPECT_EQ(ResolvePutGridBlocks(1), 1);
  EXPECT_EQ(ResolvePutGridBlocks(4), 4);
  EXPECT_EQ(ResolvePutGridBlocks(kMaxOpsPerLaunch), kMaxOpsPerLaunch);

  // Verify the grid-stride mapping used by PutKernel covers [0, count)
  // exactly once for both default (num_blocks=0) and explicit num_blocks > 0.
  for (int num_blocks : {0, 1, 2, 4, kMaxOpsPerLaunch}) {
    const int grid_blocks = ResolvePutGridBlocks(num_blocks);
    const int stride = grid_blocks * kMaxOpsPerLaunch;
    for (int count : {1, 2, 7, kMaxOpsPerLaunch - 1, kMaxOpsPerLaunch}) {
      std::vector<int> visits(static_cast<size_t>(count), 0);
      for (int block = 0; block < grid_blocks; ++block) {
        for (int thread = 0; thread < kMaxOpsPerLaunch; ++thread) {
          const int put_index = block * kMaxOpsPerLaunch + thread;
          for (int i = put_index; i < count; i += stride) {
            ++visits[static_cast<size_t>(i)];
          }
        }
      }
      for (int i = 0; i < count; ++i) {
        EXPECT_EQ(visits[static_cast<size_t>(i)], 1);
      }
    }
  }
}

TEST(GinCommBatchTest, ComputePutBatchContextOffset) {
  for (int num_ctx : {1, 2, 3, 4, 7, 8, 16}) {
    for (int base : {0, 1, 5, 31, 32, 33, 100}) {
      for (int batch_off : {0, 1, 32, 64, 96}) {
        const int expected =
            static_cast<int>((static_cast<int64_t>(base) + batch_off) %
                             static_cast<int64_t>(num_ctx));
        EXPECT_EQ(ComputePutBatchContextOffset(base, batch_off, num_ctx),
                  expected);
      }
    }
    // Overflow-safe with INT_MAX.
    const int max_int = std::numeric_limits<int>::max();
    const int expected_max =
        static_cast<int>((static_cast<int64_t>(max_int) + kMaxOpsPerLaunch) %
                         static_cast<int64_t>(num_ctx));
    EXPECT_EQ(ComputePutBatchContextOffset(max_int, kMaxOpsPerLaunch, num_ctx),
              expected_max);
  }
}

TEST(GinCommBatchTest, PackPutBatchesEmptyAndBoundaries) {
  EXPECT_TRUE(PackPutBatches({}).empty());

  const int counts[] = {1,
                        2,
                        kMaxOpsPerLaunch - 1,
                        kMaxOpsPerLaunch,
                        kMaxOpsPerLaunch + 1,
                        2 * kMaxOpsPerLaunch - 1,
                        2 * kMaxOpsPerLaunch,
                        2 * kMaxOpsPerLaunch + 1,
                        100};
  int dummy_src = 0;
  int dummy_dst = 0;
  int dummy_cnt = 0;

  for (int n : counts) {
    std::vector<PutArgs> puts;
    puts.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      PutArgs arg;
      arg.src_window = &dummy_src;
      arg.src_offset = static_cast<size_t>(i) * 256;
      arg.dst_window = &dummy_dst;
      arg.dst_offset = static_cast<size_t>(i) * 512 + 64;
      arg.bytes = static_cast<size_t>(i + 1) * 16;
      arg.peer = i + 1;
      arg.counter_window = &dummy_cnt;
      arg.counter_offset = static_cast<size_t>(i) * 8;
      puts.push_back(arg);
    }

    const std::vector<PutBatch> batches = PackPutBatches(puts);
    const int expected_batches = (n + kMaxOpsPerLaunch - 1) / kMaxOpsPerLaunch;
    ASSERT_EQ(static_cast<int>(batches.size()), expected_batches);

    int flat_idx = 0;
    for (int b = 0; b < expected_batches; ++b) {
      const int expected_count = (b + 1 < expected_batches)
                                     ? kMaxOpsPerLaunch
                                     : (n - b * kMaxOpsPerLaunch);
      EXPECT_EQ(batches[b].count, expected_count);
      EXPECT_EQ(batches[b].context_offset, b * kMaxOpsPerLaunch);
      for (int j = 0; j < batches[b].count; ++j, ++flat_idx) {
        const PutArgs& got = batches[b].puts[j];
        const PutArgs& exp = puts[flat_idx];
        EXPECT_EQ(got.src_window, exp.src_window);
        EXPECT_EQ(got.src_offset, exp.src_offset);
        EXPECT_EQ(got.dst_window, exp.dst_window);
        EXPECT_EQ(got.dst_offset, exp.dst_offset);
        EXPECT_EQ(got.bytes, exp.bytes);
        EXPECT_EQ(got.peer, exp.peer);
        EXPECT_EQ(got.counter_window, exp.counter_window);
        EXPECT_EQ(got.counter_offset, exp.counter_offset);
      }
    }
    EXPECT_EQ(flat_idx, n);

    // Verify per-op context assignment across multiple batches and a non-zero
    // caller context_offset without mutating the prepared batches.
    for (int num_ctx : {1, 3, 4, 7}) {
      const int caller_offset = 5;
      int op_idx = 0;
      for (const PutBatch& prepared : batches) {
        PutBatch launch_copy = prepared;
        launch_copy.context_offset = ComputePutBatchContextOffset(
            caller_offset, prepared.context_offset, num_ctx);
        for (int j = 0; j < launch_copy.count; ++j, ++op_idx) {
          const int actual_ctx = (launch_copy.context_offset + j) % num_ctx;
          const int expected_ctx = (caller_offset + op_idx) % num_ctx;
          EXPECT_EQ(actual_ctx, expected_ctx);
        }
      }
      // Original prepared batch offsets remain untouched.
      for (int b = 0; b < expected_batches; ++b) {
        EXPECT_EQ(batches[b].context_offset, b * kMaxOpsPerLaunch);
      }
    }
  }
}

TEST(GinCommBatchTest, PackIncrementPeerCounterBatches) {
  auto null_resolver = [](size_t,
                          const IncrementPeerCounterArgs&) -> uint64_t* {
    return nullptr;
  };
  EXPECT_TRUE(PackIncrementPeerCounterBatches({}, null_resolver).empty());

  const int counts[] = {1,
                        kMaxOpsPerLaunch - 1,
                        kMaxOpsPerLaunch,
                        kMaxOpsPerLaunch + 1,
                        2 * kMaxOpsPerLaunch + 5};
  int dummy_cnt = 0;
  std::vector<uint64_t> fake_lsa_storage(128, 0);

  for (int n : counts) {
    std::vector<IncrementPeerCounterArgs> increments;
    increments.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      IncrementPeerCounterArgs arg;
      arg.peer = i + 1;
      arg.counter_window = &dummy_cnt;
      arg.counter_offset = static_cast<size_t>(i) * 8;
      // Set a stale non-null sentinel on input to verify it is overwritten.
      arg.lsa_counter = &fake_lsa_storage[127];
      increments.push_back(arg);
    }

    const std::vector<IncrementPeerCounterBatch> batches =
        PackIncrementPeerCounterBatches(
            increments,
            [&](size_t idx, const IncrementPeerCounterArgs& inc) -> uint64_t* {
              EXPECT_EQ(inc.peer, static_cast<int>(idx) + 1);
              return (idx % 2 == 0) ? &fake_lsa_storage[idx] : nullptr;
            });

    const int expected_batches = (n + kMaxOpsPerLaunch - 1) / kMaxOpsPerLaunch;
    ASSERT_EQ(static_cast<int>(batches.size()), expected_batches);

    int flat_idx = 0;
    for (int b = 0; b < expected_batches; ++b) {
      const int expected_count = (b + 1 < expected_batches)
                                     ? kMaxOpsPerLaunch
                                     : (n - b * kMaxOpsPerLaunch);
      EXPECT_EQ(batches[b].count, expected_count);
      for (int j = 0; j < batches[b].count; ++j, ++flat_idx) {
        const IncrementPeerCounterArgs& got = batches[b].increments[j];
        const IncrementPeerCounterArgs& exp = increments[flat_idx];
        EXPECT_EQ(got.peer, exp.peer);
        EXPECT_EQ(got.counter_window, exp.counter_window);
        EXPECT_EQ(got.counter_offset, exp.counter_offset);
        uint64_t* expected_lsa =
            (flat_idx % 2 == 0) ? &fake_lsa_storage[flat_idx] : nullptr;
        EXPECT_EQ(got.lsa_counter, expected_lsa);
        // Caller input vector remains unmodified.
        EXPECT_EQ(exp.lsa_counter, &fake_lsa_storage[127]);
      }
    }
    EXPECT_EQ(flat_idx, n);
  }
}

}  // namespace
}  // namespace gin_overlap
}  // namespace distributed
}  // namespace paddle
