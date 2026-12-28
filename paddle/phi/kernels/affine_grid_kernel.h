// Copyright (c) 2022 PaddlePaddle Authors. All Rights Reserved.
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
#include <vector>

#include "paddle/common/enforce.h"
#include "paddle/phi/common/int_array.h"

namespace phi {

inline void ValidateAffineGridSpatialDims(
    const std::vector<int64_t>& size_attr, bool is_5d) {
  if (is_5d) {
    PADDLE_ENFORCE_GT(
        size_attr[2],
        0,
        common::errors::InvalidArgument(
            "The depth dimension of 'output_shape' in AffineGridOp must be "
            "greater than 0, but received %d.",
            size_attr[2]));
    PADDLE_ENFORCE_GT(
        size_attr[3],
        0,
        common::errors::InvalidArgument(
            "The height dimension of 'output_shape' in AffineGridOp must be "
            "greater than 0, but received %d.",
            size_attr[3]));
    PADDLE_ENFORCE_GT(
        size_attr[4],
        0,
        common::errors::InvalidArgument(
            "The width dimension of 'output_shape' in AffineGridOp must be "
            "greater than 0, but received %d.",
            size_attr[4]));
  } else {
    PADDLE_ENFORCE_GT(
        size_attr[2],
        0,
        common::errors::InvalidArgument(
            "The height dimension of 'output_shape' in AffineGridOp must be "
            "greater than 0, but received %d.",
            size_attr[2]));
    PADDLE_ENFORCE_GT(
        size_attr[3],
        0,
        common::errors::InvalidArgument(
            "The width dimension of 'output_shape' in AffineGridOp must be "
            "greater than 0, but received %d.",
            size_attr[3]));
  }
}

template <typename T, typename Context>
void AffineGridKernel(const Context& dev_ctx,
                      const DenseTensor& input,
                      const IntArray& outputShape,
                      bool align_corners,
                      DenseTensor* output);
}  // namespace phi
