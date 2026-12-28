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

#include <algorithm>
#include <cstdint>

#include "paddle/common/enforce.h"
#include "paddle/phi/common/place.h"
#include "paddle/phi/core/dense_tensor.h"
#include "paddle/phi/core/tensor_utils.h"
#include "paddle/phi/kernels/funcs/math_function.h"

namespace phi {
namespace funcs {

// Cast index tensor elements from type T (e.g. int32) to int64_t on GPU.
// This is needed because the index_fill kernel always works with int64 indices
// internally, but users may pass int32 index tensors.
template <typename T>
__global__ void CastToInt64Kernel(const T* input,
                                  int64_t* output,
                                  int64_t numel) {
  int64_t idx =
      static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
      static_cast<int64_t>(threadIdx.x);
  if (idx < numel) {
    output[idx] = static_cast<int64_t>(input[idx]);
  }
}

template <typename IndT>
__global__ void CheckIndexFillBoundsKernel(const IndT* index,
                                           const int64_t index_size,
                                           const int64_t dim_size,
                                           int* invalid_flag,
                                           int64_t* invalid_raw_idx) {
  const int64_t stride =
      static_cast<int64_t>(blockDim.x) * static_cast<int64_t>(gridDim.x);
  for (int64_t i =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < index_size;
       i += stride) {
    const int64_t raw_idx = static_cast<int64_t>(index[i]);
    const int64_t idx = raw_idx < 0 ? raw_idx + dim_size : raw_idx;
    if (idx < 0 || idx >= dim_size) {
      if (atomicCAS(invalid_flag, 0, 1) == 0) {
        *invalid_raw_idx = raw_idx;
      }
      return;
    }
  }
}

// Validate index bounds on GPU and read back only a 4-byte flag on
// dev_ctx.stream(). Note: this synchronizes dev_ctx.stream() once per call to
// preserve synchronous InvalidArgument (Python ValueError) parity with CPU
// without copying the full index tensor to host or poisoning the GPU context
// via a device-side trap.
template <typename IndT, typename Context>
inline void ValidateIndexFillBoundsGpu(const Context& dev_ctx,
                                       const DenseTensor& index,
                                       int64_t dim_size,
                                       int dim) {
  const int64_t index_size = index.numel();
  if (index_size <= 0) {
    return;
  }

  DenseTensor invalid_flag_dev;
  invalid_flag_dev.Resize({1});
  dev_ctx.template Alloc<int>(&invalid_flag_dev);
  SetConstant<Context, int>()(dev_ctx, &invalid_flag_dev, 0);

  DenseTensor invalid_idx_dev;
  invalid_idx_dev.Resize({1});
  dev_ctx.template Alloc<int64_t>(&invalid_idx_dev);

  constexpr int kThreads = 256;
  constexpr int64_t kMaxGridDim = 65535;
  const int64_t blocks_64 = (index_size + kThreads - 1) / kThreads;
  const uint32_t blocks =
      static_cast<uint32_t>(std::min<int64_t>(blocks_64, kMaxGridDim));
  CheckIndexFillBoundsKernel<IndT>
      <<<blocks, kThreads, 0, dev_ctx.stream()>>>(
          index.data<IndT>(),
          index_size,
          dim_size,
          invalid_flag_dev.data<int>(),
          invalid_idx_dev.data<int64_t>());

  DenseTensor invalid_flag_cpu;
  Copy(dev_ctx, invalid_flag_dev, CPUPlace(), false, &invalid_flag_cpu);
  dev_ctx.Wait();
  if (invalid_flag_cpu.data<int>()[0] != 0) {
    DenseTensor invalid_idx_cpu;
    Copy(dev_ctx, invalid_idx_dev, CPUPlace(), false, &invalid_idx_cpu);
    dev_ctx.Wait();
    const int64_t raw_idx = invalid_idx_cpu.data<int64_t>()[0];
    PADDLE_THROW(common::errors::InvalidArgument(
        "The index %d is out of bounds for axis %d with size %d.",
        raw_idx,
        dim,
        dim_size));
  }
}

}  // namespace funcs
}  // namespace phi
