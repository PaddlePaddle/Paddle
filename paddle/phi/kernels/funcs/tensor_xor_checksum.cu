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

#include <algorithm>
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

std::vector<uint32_t> XorChecksumGPU(const GPUContext& dev_ctx,
                                     const void* data,
                                     size_t nbytes,
                                     int regions) {
  // cub::DeviceReduce takes an int item count, so each region is reduced in
  // chunks; every chunk writes one slot and the slots of a region are XORed
  // on the host (XOR is associative).
  constexpr int64_t kChunk = INT32_MAX;
  struct Chunk {
    int region;
    int64_t first;
    int n;
  };
  std::vector<Chunk> chunks;
  for (int r = 0; r < regions; ++r) {
    const auto [first, last] = XorRegionWords(nbytes, regions, r);
    for (int64_t s = first; s < last; s += kChunk) {
      chunks.push_back({r, s, static_cast<int>(std::min(last - s, kChunk))});
    }
  }

  auto stream = dev_ctx.stream();
  // thrust iterators: cub's were removed in CCCL 3.
  auto words = thrust::make_transform_iterator(
      thrust::counting_iterator<int64_t>(0),
      LoadWord{static_cast<const uint8_t*>(data), nbytes});

  // The first chunk (of region 0, the largest) is the longest, so its temp
  // size covers every chunk.
  size_t temp_bytes = 0;
  PADDLE_ENFORCE_GPU_SUCCESS(
      cub::DeviceReduce::Reduce(nullptr,
                                temp_bytes,
                                words,
                                static_cast<uint32_t*>(nullptr),
                                chunks[0].n,
                                BitXor(),
                                0u,
                                stream));
  // [0, out_bytes): one uint32 per chunk; [out_bytes, ...): cub temp storage.
  const size_t out_bytes = (chunks.size() * 4 + 255) / 256 * 256;
  auto buf =
      memory_utils::Alloc(dev_ctx.GetPlace(),
                          out_bytes + temp_bytes,
                          phi::Stream(reinterpret_cast<phi::StreamId>(stream)));
  auto* d_out = static_cast<uint32_t*>(buf->ptr());
  void* d_temp = static_cast<uint8_t*>(buf->ptr()) + out_bytes;
  for (size_t i = 0; i < chunks.size(); ++i) {
    PADDLE_ENFORCE_GPU_SUCCESS(
        cub::DeviceReduce::Reduce(d_temp,
                                  temp_bytes,
                                  words + chunks[i].first,
                                  d_out + i,
                                  chunks[i].n,
                                  BitXor(),
                                  0u,
                                  stream));
  }
  std::vector<uint32_t> parts(chunks.size());
  phi::backends::gpu::GpuMemcpyAsync(parts.data(),
                                     d_out,
                                     parts.size() * sizeof(uint32_t),
                                     gpuMemcpyDeviceToHost,
                                     stream);
  phi::backends::gpu::GpuStreamSync(stream);
  std::vector<uint32_t> out(regions, 0);
  for (size_t i = 0; i < parts.size(); ++i) out[chunks[i].region] ^= parts[i];
  return out;
}

}  // namespace phi::funcs
