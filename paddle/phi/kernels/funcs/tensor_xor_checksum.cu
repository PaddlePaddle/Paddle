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

#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

#include <cstdint>

#include "paddle/phi/backends/gpu/gpu_context.h"
#include "paddle/phi/backends/gpu/gpu_info.h"
#include "paddle/phi/common/memory_utils.h"
#include "paddle/phi/core/enforce.h"
#include "paddle/phi/kernels/funcs/cub.h"
#include "paddle/phi/kernels/funcs/tensor_xor_checksum.h"

namespace phi::funcs {

namespace {

struct BitXor {
  __host__ __device__ __forceinline__ uint32_t operator()(uint32_t a,
                                                          uint32_t b) const {
    return a ^ b;
  }
};

// Word i of the byte stream; the last word is zero padded.
struct LoadWord {
  const uint8_t* data;
  size_t nbytes;

  __device__ __forceinline__ uint32_t operator()(int64_t i) const {
    const size_t ofs = static_cast<size_t>(i) * 4;
    if (ofs + 4 <= nbytes) {
      return *reinterpret_cast<const uint32_t*>(data + ofs);
    }
    uint32_t w = 0;
    for (size_t k = ofs; k < nbytes; ++k) {
      w |= static_cast<uint32_t>(data[k]) << (8 * (k - ofs));
    }
    return w;
  }
};

}  // namespace

uint32_t XorChecksumGPU(const GPUContext& dev_ctx,
                        const void* data,
                        size_t nbytes) {
  const int64_t nwords = static_cast<int64_t>((nbytes + 3) / 4);
  // cub::DeviceReduce before 2.x takes an int item count.
  PADDLE_ENFORCE_LE(
      nwords,
      static_cast<int64_t>(INT32_MAX),
      common::errors::Unimplemented(
          "XOR checksum supports tensors up to 8GB, got %d bytes", nbytes));

  auto stream = dev_ctx.stream();
  // thrust iterators: cub's were removed in CCCL 3.
  auto words = thrust::make_transform_iterator(
      thrust::counting_iterator<int64_t>(0),
      LoadWord{static_cast<const uint8_t*>(data), nbytes});

  size_t temp_bytes = 0;
  PADDLE_ENFORCE_GPU_SUCCESS(
      cub::DeviceReduce::Reduce(nullptr,
                                temp_bytes,
                                words,
                                static_cast<uint32_t*>(nullptr),
                                static_cast<int>(nwords),
                                BitXor(),
                                0u,
                                stream));
  // [0, 256): the uint32 result; [256, ...): cub temp storage.
  constexpr size_t kOutBytes = 256;
  auto buf =
      memory_utils::Alloc(dev_ctx.GetPlace(),
                          kOutBytes + temp_bytes,
                          phi::Stream(reinterpret_cast<phi::StreamId>(stream)));
  auto* d_out = static_cast<uint32_t*>(buf->ptr());
  void* d_temp = static_cast<uint8_t*>(buf->ptr()) + kOutBytes;
  PADDLE_ENFORCE_GPU_SUCCESS(cub::DeviceReduce::Reduce(d_temp,
                                                       temp_bytes,
                                                       words,
                                                       d_out,
                                                       static_cast<int>(nwords),
                                                       BitXor(),
                                                       0u,
                                                       stream));
  uint32_t result = 0;
  phi::backends::gpu::GpuMemcpyAsync(
      &result, d_out, sizeof(result), gpuMemcpyDeviceToHost, stream);
  phi::backends::gpu::GpuStreamSync(stream);
  return result;
}

}  // namespace phi::funcs
