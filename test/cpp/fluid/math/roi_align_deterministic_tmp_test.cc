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

#include "paddle/phi/kernels/roi_align_deterministic_tmp.h"

TEST(RoiAlignDeterministicTmpTest, ItemBytesFollowsDtype) {
  // Five int64 index arrays plus one weight per contribution.
  EXPECT_EQ(phi::RoiAlignDeterministicItemBytes(256, 4), 256 * 44);
  EXPECT_EQ(phi::RoiAlignDeterministicItemBytes(256, 8), 256 * 48);
}

TEST(RoiAlignDeterministicTmpTest, AcceptsNormalCapacity) {
  EXPECT_TRUE(phi::CheckRoiAlignDeterministicItems(
        256, 4, 2, int64_t{8} << 30, 4096)
        .empty());
  EXPECT_TRUE(
      phi::CheckRoiAlignDeterministicItems(1 << 20, 4, 512, int64_t{8} << 30).empty());
}

TEST(RoiAlignDeterministicTmpTest, RejectsIndexRangeOverflow) {
  const int64_t too_many =
      static_cast<int64_t>(phi::RoiAlignDeterministicLimits::kMaxItems) + 1;
  EXPECT_FALSE(phi::CheckRoiAlignDeterministicItems(
      too_many, 4, 1, int64_t{8} << 30, 0)
      .empty());
}

TEST(RoiAlignDeterministicTmpTest, RejectsBeyondDeviceCapacity) {
  // 1e8 fp32 contributions need about 4.4 GB, above a 1 GB device.
  EXPECT_FALSE(phi::CheckRoiAlignDeterministicItems(
      100000000, 4, 1, int64_t{1} << 30).empty());
}
