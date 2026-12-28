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

#include "paddle/common/enforce.h"

namespace phi {
namespace funcs {

// Validates boxes_num entries and fills box_batch_id_data[0..rois_num-1]
// with each ROI's batch index.
template <typename T>
inline void FillRoIPoolBatchIdFromBoxesNum(const T* boxes_num_data,
                                           int64_t boxes_batch_size,
                                           int64_t batch_size,
                                           int64_t rois_num,
                                           int* box_batch_id_data) {
  PADDLE_ENFORCE_EQ(
      boxes_batch_size,
      batch_size,
      common::errors::InvalidArgument(
          "The batch size of input(ROIs) and input(X) in RoIPool must be "
          "the same, but received %d and %d respectively.",
          boxes_batch_size,
          batch_size));
  int64_t start = 0;
  for (int64_t n = 0; n < boxes_batch_size; ++n) {
    const int64_t count = static_cast<int64_t>(boxes_num_data[n]);
    PADDLE_ENFORCE_GE(
        count,
        0,
        common::errors::InvalidArgument(
            "Each element of boxes_num in RoIPool must be >= 0, "
            "but received boxes_num[%d] = %d.",
            n,
            count));
    PADDLE_ENFORCE_LE(
        count,
        rois_num - start,
        common::errors::InvalidArgument(
            "The sum of boxes_num in RoIPool must not exceed the "
            "number of rois (%d), but received boxes_num[%d] = %d "
            "with prefix sum %d.",
            rois_num,
            n,
            count,
            start));
    for (int64_t i = start; i < start + count; ++i) {
      box_batch_id_data[i] = static_cast<int>(n);
    }
    start += count;
  }
  PADDLE_ENFORCE_EQ(
      start,
      rois_num,
      common::errors::InvalidArgument(
          "The sum of boxes_num in RoIPool must be equal to the "
          "number of rois (%d), but received sum = %d.",
          rois_num,
          start));
}

}  // namespace funcs
}  // namespace phi
