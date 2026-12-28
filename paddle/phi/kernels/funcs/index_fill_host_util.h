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

template <typename IndT>
inline void ValidateIndexFillBounds(const IndT* index_data,
                                    int64_t index_size,
                                    int64_t dim_size,
                                    int dim) {
  for (int64_t i = 0; i < index_size; ++i) {
    const int64_t raw_idx = static_cast<int64_t>(index_data[i]);
    const int64_t idx = raw_idx < 0 ? raw_idx + dim_size : raw_idx;
    PADDLE_ENFORCE_GE(
        idx,
        0,
        common::errors::InvalidArgument(
            "The index %d is out of bounds for axis %d with size %d.",
            raw_idx,
            dim,
            dim_size));
    PADDLE_ENFORCE_LT(
        idx,
        dim_size,
        common::errors::InvalidArgument(
            "The index %d is out of bounds for axis %d with size %d.",
            raw_idx,
            dim,
            dim_size));
  }
}

}  // namespace funcs
}  // namespace phi
