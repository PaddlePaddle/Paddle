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

#include <gtest/gtest.h>

#include <limits>

#include "paddle/phi/kernels/roi_align_deterministic_tmp.h"

TEST(RoiAlignDeterministicTmpTest, ItemBytesFollowsDtype) {
  // Five int64 index arrays plus one weight per contribution.
  EXPECT_EQ(phi::RoiAlignDeterministicItemBytes(256, 4), 256 * 44);
  EXPECT_EQ(phi::RoiAlignDeterministicItemBytes(256, 8), 256 * 48);
}

TEST(RoiAlignDeterministicTmpTest, AcceptsNormalCapacity) {
  EXPECT_TRUE(phi::CheckRoiAlignDeterministicItems(
        256, 4, 2, int64_t{8} << 30, 4096, 8192, 0)
        .empty());
  EXPECT_TRUE(
      phi::CheckRoiAlignDeterministicItems(
        1 << 20, 4, 512, int64_t{8} << 30, 1 << 20, 1 << 20, 1 << 20)
        .empty());
}

TEST(RoiAlignDeterministicTmpTest, RejectsIndexRangeOverflow) {
  const int64_t too_many =
      static_cast<int64_t>(phi::RoiAlignDeterministicLimits::kMaxItems) + 1;
  EXPECT_FALSE(phi::CheckRoiAlignDeterministicItems(
      too_many, 4, 1, int64_t{8} << 30, 0, 0, 0)
      .empty());
}

TEST(RoiAlignDeterministicTmpTest, RejectsBeyondDeviceCapacity) {
  // 1e8 fp32 contributions need about 4.4 GB, above a 1 GB device.
  EXPECT_FALSE(phi::CheckRoiAlignDeterministicItems(
      100000000, 4, 1, int64_t{1} << 30, 1 << 20, 1 << 20, 0)
                   .empty());
}

TEST(RoiAlignDeterministicTmpTest, CountsPixelsWorkspace) {
  // Few RoIs but many pixels: starts/ends dominate the fixed footprint.
  const int64_t pixels = 1 << 28;  // 16 bytes each -> 4 GiB
  EXPECT_FALSE(phi::CheckRoiAlignDeterministicItems(
      256, 4, 1, int64_t{2} << 30, 0, 0, pixels)
                   .empty());
  EXPECT_TRUE(phi::CheckRoiAlignDeterministicItems(
      256, 4, 1, int64_t{8} << 30, 0, 0, pixels)
                  .empty());
}

TEST(RoiAlignDeterministicTmpTest, SortWorkspaceOverflowsCapacity) {
  EXPECT_FALSE(phi::CheckRoiAlignDeterministicItems(
      1 << 20, 4, 64, int64_t{1} << 30, 1 << 20, int64_t{1} << 30, 0)
                   .empty());
}

TEST(RoiAlignDeterministicTmpTest, RejectsMultiplicationOverflow) {
  // items close to INT64_MAX must be rejected before the multiplication.
  const int64_t huge = std::numeric_limits<int64_t>::max() / 8;
  EXPECT_FALSE(phi::CheckRoiAlignDeterministicItems(
      huge, 4, 1, int64_t{8} << 30, 0, 0, 0)
                   .empty());
}

TEST(RoiAlignDeterministicTmpTest, RejectsAdditionOverflow) {
  // The fixed workspaces alone nearly fill int64, the addition must be
  // rejected before it overflows.
  const int64_t near_max = std::numeric_limits<int64_t>::max() - 1024;
  EXPECT_FALSE(phi::CheckRoiAlignDeterministicItems(
      1024, 4, 1, int64_t{8} << 30, near_max, 0, 0)
                   .empty());
  EXPECT_FALSE(phi::CheckRoiAlignDeterministicItems(
      1024, 4, 1, int64_t{8} << 30, 0, near_max, 0)
                   .empty());
  EXPECT_FALSE(phi::CheckRoiAlignDeterministicItems(
      1024, 4, 1, int64_t{8} << 30, 0, 0, near_max / 16)
                   .empty());
}
