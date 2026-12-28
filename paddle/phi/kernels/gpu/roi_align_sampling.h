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

#if defined(PADDLE_WITH_CUDA) && !defined(PADDLE_WITH_HIP)

#include "paddle/phi/backends/gpu/gpu_primitives.h"

namespace phi {

template <typename T>
struct RoiAlignSampling {
  T xmin, ymin, bin_h, bin_w;
  int grid_h, grid_w;
};

template <typename T>
__device__ RoiAlignSampling<T> GetRoiAlignSampling(
    const T* offset_input_rois,
    float spatial_scale,
    int pooled_height,
    int pooled_width,
    int sampling_ratio,
    bool continuous_coordinate) {
  T roi_offset = continuous_coordinate ? T(0.5) : 0;
    T roi_xmin = offset_input_rois[0] * spatial_scale - roi_offset;
    T roi_ymin = offset_input_rois[1] * spatial_scale - roi_offset;
    T roi_xmax = offset_input_rois[2] * spatial_scale - roi_offset;
    T roi_ymax = offset_input_rois[3] * spatial_scale - roi_offset;

    T roi_width = roi_xmax - roi_xmin;
    T roi_height = roi_ymax - roi_ymin;
    if (!continuous_coordinate) {
      roi_width = max(roi_width, static_cast<T>(1.));
      roi_height = max(roi_height, static_cast<T>(1.));
    }
    T bin_size_h = static_cast<T>(roi_height) / static_cast<T>(pooled_height);
    T bin_size_w = static_cast<T>(roi_width) / static_cast<T>(pooled_width);
    int roi_bin_grid_h = (sampling_ratio > 0)
                             ? sampling_ratio
                             : ceil(roi_height / pooled_height);
    int roi_bin_grid_w =
        (sampling_ratio > 0) ? sampling_ratio : ceil(roi_width / pooled_width);
  return {roi_xmin, roi_ymin, bin_size_h, bin_size_w,
          roi_bin_grid_h, roi_bin_grid_w};
}

}  // namespace phi

#endif  // PADDLE_WITH_CUDA && !PADDLE_WITH_HIP
