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
#include <limits>

#include "paddle/common/enforce.h"

namespace phi {
namespace funcs {

template <typename T>
inline void FillRoIBatchInfoFromBoxesNum(const T* boxes_num_data,
                                         int64_t boxes_batch_size,
                                         int64_t rois_num,
                                         int* roi_batch_id_data,
                                         int* cpu_lod) {
  PADDLE_ENFORCE_GE(
      boxes_batch_size,
      0,
      common::errors::InvalidArgument(
          "The batch size of boxes_num in RoIAlign must be >= 0, "
          "but received %d.",
          boxes_batch_size));
  PADDLE_ENFORCE_LE(
      boxes_batch_size,
      static_cast<int64_t>(std::numeric_limits<int>::max()),
      common::errors::InvalidArgument(
          "The batch size of boxes_num in RoIAlign must not exceed INT_MAX, "
          "but received %d.",
          boxes_batch_size));
  PADDLE_ENFORCE_GE(rois_num,
                    0,
                    common::errors::InvalidArgument(
                        "The number of rois in RoIAlign must be >= 0, "
                        "but received %d.",
                        rois_num));
  if (cpu_lod != nullptr) {
    PADDLE_ENFORCE_LE(
        rois_num,
        static_cast<int64_t>(std::numeric_limits<int>::max()),
        common::errors::InvalidArgument(
            "The number of rois in RoIAlign must not exceed INT_MAX, "
            "but received %d.",
            rois_num));
    cpu_lod[0] = 0;
  }

  int64_t start = 0;
  for (int64_t n = 0; n < boxes_batch_size; ++n) {
    const int64_t count = static_cast<int64_t>(boxes_num_data[n]);
    PADDLE_ENFORCE_GE(
        count,
        0,
        common::errors::InvalidArgument(
            "Each element of boxes_num in RoIAlign must be >= 0, "
            "but received boxes_num[%d] = %d.",
            n,
            count));
    PADDLE_ENFORCE_LE(
        count,
        rois_num - start,
        common::errors::InvalidArgument(
            "The sum of boxes_num in RoIAlign must not exceed the "
            "number of rois (%d), but received boxes_num[%d] = %d "
            "with prefix sum %d.",
            rois_num,
            n,
            count,
            start));
    if (roi_batch_id_data != nullptr) {
      const int batch_id = static_cast<int>(n);
      for (int64_t i = start; i < start + count; ++i) {
        roi_batch_id_data[i] = batch_id;
      }
    }
    start += count;
    if (cpu_lod != nullptr) {
      cpu_lod[n + 1] = static_cast<int>(start);
    }
  }
  PADDLE_ENFORCE_EQ(
      start,
      rois_num,
      common::errors::InvalidArgument(
          "The sum of boxes_num in RoIAlign must be equal to the "
          "number of rois (%d), but received sum = %d.",
          rois_num,
          start));
}

template <typename T>
inline void FillRoIBatchIdFromBoxesNum(const T* boxes_num_data,
                                       int64_t boxes_batch_size,
                                       int64_t rois_num,
                                       int* roi_batch_id_data) {
  FillRoIBatchInfoFromBoxesNum(
      boxes_num_data, boxes_batch_size, rois_num, roi_batch_id_data, nullptr);
}

template <typename T>
inline void FillRoIBatchLoDFromBoxesNum(const T* boxes_num_data,
                                        int64_t boxes_batch_size,
                                        int64_t rois_num,
                                        int* cpu_lod) {
  FillRoIBatchInfoFromBoxesNum(
      boxes_num_data, boxes_batch_size, rois_num, nullptr, cpu_lod);
}

}  // namespace funcs
}  // namespace phi
