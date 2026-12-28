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

#include "paddle/common/ddim.h"
#include "paddle/common/enforce.h"

namespace phi {
namespace funcs {

struct LuSolveDims {
  int n;
  int nrhs;
  int64_t batchsize;
};

inline LuSolveDims ValidateLuSolveDims(const DDim& b_dims,
                                       const DDim& lu_dims,
                                       const DDim& pivots_dims,
                                       int64_t pivots_numel) {
  const int b_rank = b_dims.size();
  const int lu_rank = lu_dims.size();
  const int pivots_rank = pivots_dims.size();

  PADDLE_ENFORCE_GE(
      b_rank,
      2,
      common::errors::InvalidArgument(
          "The rank of Input(b) in lu_solve must be >= 2, but got %d.",
          b_rank));
  PADDLE_ENFORCE_GE(
      lu_rank,
      2,
      common::errors::InvalidArgument(
          "The rank of Input(lu) in lu_solve must be >= 2, but got %d.",
          lu_rank));
  PADDLE_ENFORCE_GE(
      pivots_rank,
      1,
      common::errors::InvalidArgument(
          "The rank of Input(pivots) in lu_solve must be >= 1, but got %d.",
          pivots_rank));
  PADDLE_ENFORCE_EQ(
      lu_dims[lu_rank - 2],
      lu_dims[lu_rank - 1],
      common::errors::InvalidArgument(
          "Input(lu) in lu_solve must be a batch of square matrices, "
          "but got last two dims (%d, %d).",
          lu_dims[lu_rank - 2],
          lu_dims[lu_rank - 1]));

  const int64_t n_last_dim = lu_dims[lu_rank - 1];
  PADDLE_ENFORCE_EQ(
      b_dims[b_rank - 2],
      n_last_dim,
      common::errors::InvalidArgument(
          "The second-to-last dim of Input(b) (%d) must equal the matrix "
          "size of Input(lu) (%d) in lu_solve.",
          b_dims[b_rank - 2],
          n_last_dim));
  const auto b_batch_dims = slice_ddim(b_dims, 0, b_rank - 2);
  const auto lu_batch_dims = slice_ddim(lu_dims, 0, lu_rank - 2);
  const auto pivots_batch_dims = slice_ddim(pivots_dims, 0, pivots_rank - 1);
  PADDLE_ENFORCE_EQ(
      b_batch_dims,
      lu_batch_dims,
      common::errors::InvalidArgument(
          "The batch dimensions of Input(b) (%s) and Input(lu) (%s) must "
          "match in lu_solve.",
          b_batch_dims,
          lu_batch_dims));
  PADDLE_ENFORCE_EQ(
      pivots_batch_dims,
      lu_batch_dims,
      common::errors::InvalidArgument(
          "The batch dimensions of Input(pivots) (%s) and Input(lu) (%s) "
          "must match in lu_solve.",
          pivots_batch_dims,
          lu_batch_dims));
  PADDLE_ENFORCE_EQ(
      pivots_dims[pivots_rank - 1],
      n_last_dim,
      common::errors::InvalidArgument(
          "The last dim of Input(pivots) (%d) must equal the matrix size "
          "of Input(lu) (%d) in lu_solve.",
          pivots_dims[pivots_rank - 1],
          n_last_dim));

  constexpr int64_t kIntMax =
      static_cast<int64_t>(std::numeric_limits<int>::max());
  PADDLE_ENFORCE_LE(
      n_last_dim,
      kIntMax,
      common::errors::InvalidArgument(
          "Input(lu) matrix size (%d) in lu_solve exceeds INT_MAX.",
          n_last_dim));
  const int64_t nrhs_last_dim = b_dims[b_rank - 1];
  PADDLE_ENFORCE_LE(
      nrhs_last_dim,
      kIntMax,
      common::errors::InvalidArgument(
          "Input(b) nrhs (%d) in lu_solve exceeds INT_MAX.", nrhs_last_dim));
  const int64_t batchsize_64 = product(b_batch_dims);
  PADDLE_ENFORCE_LE(
      batchsize_64,
      kIntMax,
      common::errors::InvalidArgument(
          "Batch size (%d) in lu_solve exceeds INT_MAX.", batchsize_64));
  const int64_t expected_pivots_numel = batchsize_64 * n_last_dim;
  PADDLE_ENFORCE_EQ(
      pivots_numel,
      expected_pivots_numel,
      common::errors::InvalidArgument(
          "The numel of Input(pivots) (%d) must equal batch_size * n (%d) "
          "in lu_solve.",
          pivots_numel,
          expected_pivots_numel));

  return LuSolveDims{
      static_cast<int>(n_last_dim),
      static_cast<int>(nrhs_last_dim),
      batchsize_64,
  };
}

inline void ValidateLuSolvePivots(const int* pivots_cpu_data,
                                  int64_t batchsize,
                                  int n) {
  if (batchsize <= 0 || n <= 0) {
    return;
  }
  const int64_t n64 = static_cast<int64_t>(n);
  for (int64_t i = 0; i < batchsize; ++i) {
    const int64_t row_offset = i * n64;
    for (int64_t j = 0; j < n64; ++j) {
      const int piv = pivots_cpu_data[row_offset + j];
      PADDLE_ENFORCE_GE(
          piv,
          1,
          common::errors::InvalidArgument(
              "The pivot values in lu_solve must be in [1, %d], but got %d "
              "at batch %d, index %d.",
              n,
              piv,
              i,
              j));
      PADDLE_ENFORCE_LE(
          piv,
          n,
          common::errors::InvalidArgument(
              "The pivot values in lu_solve must be in [1, %d], but got %d "
              "at batch %d, index %d.",
              n,
              piv,
              i,
              j));
    }
  }
}

}  // namespace funcs
}  // namespace phi
