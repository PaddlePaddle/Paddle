// Copyright (c) 2023 PaddlePaddle Authors. All Rights Reserved.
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

#include "paddle/common/hostdevice.h"
#include "paddle/phi/core/dense_tensor.h"
#include "paddle/phi/core/enforce.h"

namespace phi {

// Priority-ordered validation codes so atomicMax on GPU preserves higher-
// priority input_nodes errors over downstream CSC offset errors and both CPU
// and GPU report identical rule-specific messages.
enum WeightedSampleInputError : int {
  kWeightedSampleOk = 0,
  kWeightedSampleErrEidsExceed = 1,
  kWeightedSampleErrWeightExceed = 2,
  kWeightedSampleErrRowExceed = 3,
  kWeightedSampleErrColPtrDecreasing = 4,
  kWeightedSampleErrColPtrNegative = 5,
  kWeightedSampleErrNodeTooLarge = 6,
  kWeightedSampleErrNodeNegative = 7,
};

template <typename T>
HOSTDEVICE inline int CheckWeightedSampleNodeAndCsc(const T* col_ptr,
                                                    int64_t node,
                                                    int64_t len_col_ptr,
                                                    int64_t row_size,
                                                    int64_t weight_size,
                                                    int64_t eids_size,
                                                    bool return_eids,
                                                    int64_t* begin_out = nullptr,
                                                    int64_t* end_out = nullptr) {
  if (node < 0) {
    return kWeightedSampleErrNodeNegative;
  }
  if (node >= len_col_ptr - 1) {
    return kWeightedSampleErrNodeTooLarge;
  }
  const int64_t begin = static_cast<int64_t>(col_ptr[node]);
  const int64_t end = static_cast<int64_t>(col_ptr[node + 1]);
  if (begin_out != nullptr) *begin_out = begin;
  if (end_out != nullptr) *end_out = end;
  if (begin < 0) {
    return kWeightedSampleErrColPtrNegative;
  }
  if (begin > end) {
    return kWeightedSampleErrColPtrDecreasing;
  }
  if (end > row_size) {
    return kWeightedSampleErrRowExceed;
  }
  if (end > weight_size) {
    return kWeightedSampleErrWeightExceed;
  }
  if (return_eids && end > eids_size) {
    return kWeightedSampleErrEidsExceed;
  }
  return kWeightedSampleOk;
}

inline void ThrowWeightedSampleInputError(int err_code,
                                          int64_t len_col_ptr,
                                          int64_t row_size,
                                          int64_t weight_size,
                                          int64_t eids_size,
                                          int64_t index = -1,
                                          int64_t node = -1,
                                          int64_t begin = -1,
                                          int64_t end = -1) {
  switch (err_code) {
    case kWeightedSampleOk:
      return;
    case kWeightedSampleErrNodeNegative:
      if (index >= 0) {
        PADDLE_THROW(common::errors::InvalidArgument(
            "Each element of Input(input_nodes) must be >= 0, "
            "but received %d at index %d.",
            node,
            index));
      }
      PADDLE_THROW(common::errors::InvalidArgument(
          "Each element of Input(input_nodes) must be >= 0."));
    case kWeightedSampleErrNodeTooLarge:
      if (index >= 0) {
        PADDLE_THROW(common::errors::InvalidArgument(
            "Each element of Input(input_nodes) must be less than "
            "colptr.numel() - 1 (%d), but received %d at index %d.",
            len_col_ptr - 1,
            node,
            index));
      }
      PADDLE_THROW(common::errors::InvalidArgument(
          "Each element of Input(input_nodes) must be less than "
          "colptr.numel() - 1 (%d).",
          len_col_ptr > 0 ? len_col_ptr - 1 : 0));
    case kWeightedSampleErrColPtrNegative:
      if (node >= 0) {
        PADDLE_THROW(common::errors::InvalidArgument(
            "CSC colptr[%d] must be >= 0, but received %d.", node, begin));
      }
      PADDLE_THROW(common::errors::InvalidArgument(
          "CSC colptr offsets for queried nodes must be >= 0."));
    case kWeightedSampleErrColPtrDecreasing:
      if (node >= 0) {
        PADDLE_THROW(common::errors::InvalidArgument(
            "CSC colptr must be non-decreasing at node %d, "
            "but received colptr[%d] = %d > colptr[%d] = %d.",
            node,
            node,
            begin,
            node + 1,
            end));
      }
      PADDLE_THROW(common::errors::InvalidArgument(
          "CSC colptr must be non-decreasing for queried nodes."));
    case kWeightedSampleErrRowExceed:
      if (node >= 0) {
        PADDLE_THROW(common::errors::InvalidArgument(
            "CSC colptr[%d] (%d) exceeds row size (%d).",
            node + 1,
            end,
            row_size));
      }
      PADDLE_THROW(common::errors::InvalidArgument(
          "CSC colptr offset exceeds row size (%d).", row_size));
    case kWeightedSampleErrWeightExceed:
      if (node >= 0) {
        PADDLE_THROW(common::errors::InvalidArgument(
            "CSC colptr[%d] (%d) exceeds edge_weight size (%d).",
            node + 1,
            end,
            weight_size));
      }
      PADDLE_THROW(common::errors::InvalidArgument(
          "CSC colptr offset exceeds edge_weight size (%d).", weight_size));
    case kWeightedSampleErrEidsExceed:
      if (node >= 0) {
        PADDLE_THROW(common::errors::InvalidArgument(
            "CSC colptr[%d] (%d) exceeds eids size (%d).",
            node + 1,
            end,
            eids_size));
      }
      PADDLE_THROW(common::errors::InvalidArgument(
          "CSC colptr offset exceeds eids size (%d).", eids_size));
    default:
      PADDLE_THROW(common::errors::InvalidArgument(
          "Invalid input_nodes or CSC metadata in weighted_sample_neighbors."));
  }
}

template <typename T, typename Context>
void GraphWeightedSampleNeighborsKernel(const Context& dev_ctx,
                                        const DenseTensor& row,
                                        const DenseTensor& col_ptr,
                                        const DenseTensor& edge_weight,
                                        const DenseTensor& x,
                                        const optional<DenseTensor>& eids,
                                        int sample_size,
                                        bool return_eids,
                                        DenseTensor* out,
                                        DenseTensor* out_count,
                                        DenseTensor* out_eids);

template <typename T, typename Context>
void WeightedSampleNeighborsKernel(const Context& dev_ctx,
                                   const DenseTensor& row,
                                   const DenseTensor& col_ptr,
                                   const DenseTensor& edge_weight,
                                   const DenseTensor& x,
                                   const optional<DenseTensor>& eids,
                                   int sample_size,
                                   bool return_eids,
                                   DenseTensor* out,
                                   DenseTensor* out_count,
                                   DenseTensor* out_eids);
}  // namespace phi
