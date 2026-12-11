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

#include "paddle/phi/kernels/funcs/tensor_md5_tree.h"

#include <cstdint>

#include "paddle/phi/backends/gpu/gpu_context.h"
#include "paddle/phi/backends/gpu/gpu_info.h"
#include "paddle/phi/common/data_type.h"
#include "paddle/phi/common/memory_utils.h"
#include "paddle/phi/core/enforce.h"

namespace phi::funcs {

namespace {

__device__ __constant__ uint32_t kMD5K[64] = {
    0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a,
    0xa8304613, 0xfd469501, 0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be,
    0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821, 0xf61e2562, 0xc040b340,
    0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
    0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8,
    0x676f02d9, 0x8d2a4c8a, 0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c,
    0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70, 0x289b7ec6, 0xeaa127fa,
    0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
    0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92,
    0xffeff47d, 0x85845dd1, 0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1,
    0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391};

__device__ __constant__ uint8_t kMD5S[16] = {
    7, 12, 17, 22, 5, 9, 14, 20, 4, 11, 16, 23, 6, 10, 15, 21};

__device__ __forceinline__ uint32_t RotL(uint32_t x, uint32_t s) {
  return (x << s) | (x >> (32 - s));
}

__device__ void MD5Block(uint32_t st[4], const uint32_t m[16]) {
  uint32_t a = st[0], b = st[1], c = st[2], d = st[3];
#pragma unroll
  for (int i = 0; i < 64; ++i) {
    uint32_t f;
    int g;
    if (i < 16) {
      f = d ^ (b & (c ^ d));
      g = i;
    } else if (i < 32) {
      f = c ^ (d & (b ^ c));
      g = (5 * i + 1) & 15;
    } else if (i < 48) {
      f = b ^ c ^ d;
      g = (3 * i + 5) & 15;
    } else {
      f = c ^ (b | ~d);
      g = (7 * i) & 15;
    }
    const uint32_t t = d;
    d = c;
    c = b;
    b = b + RotL(a + f + kMD5K[i] + m[g], kMD5S[(i >> 4) * 4 + (i & 3)]);
    a = t;
  }
  st[0] += a;
  st[1] += b;
  st[2] += c;
  st[3] += d;
}

// One thread per chunk: plain md5 of data[i*C, min((i+1)*C, nbytes)).
// ponytail: one thread per 64KB chunk, a warp-cooperative md5 if this ever
// shows up in a profile.
__global__ void MD5ChunksKernel(const uint8_t* data,
                                size_t nbytes,
                                size_t nchunks,
                                uint8_t* out) {
  const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i >= nchunks) return;
  const uint8_t* p = data + i * kMD5TreeChunkBytes;
  const size_t len = min(kMD5TreeChunkBytes, nbytes - i * kMD5TreeChunkBytes);

  uint32_t st[4] = {0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476};
  uint32_t m[16];
  size_t ofs = 0;
  for (; ofs + 64 <= len; ofs += 64) {
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const uint8_t* q = p + ofs + 4 * k;
      m[k] = q[0] | (q[1] << 8) | (q[2] << 16) |
             (static_cast<uint32_t>(q[3]) << 24);
    }
    MD5Block(st, m);
  }

  // Tail + padding: at most two blocks.
  uint8_t tail[128] = {0};
  const size_t rem = len - ofs;
  for (size_t k = 0; k < rem; ++k) tail[k] = p[ofs + k];
  tail[rem] = 0x80;
  const size_t tail_len = rem + 9 <= 64 ? 64 : 128;
  const uint64_t bits = static_cast<uint64_t>(len) * 8;
  for (int k = 0; k < 8; ++k) tail[tail_len - 8 + k] = bits >> (8 * k);
  for (size_t b = 0; b < tail_len; b += 64) {
    for (int k = 0; k < 16; ++k) {
      const uint8_t* q = tail + b + 4 * k;
      m[k] = q[0] | (q[1] << 8) | (q[2] << 16) |
             (static_cast<uint32_t>(q[3]) << 24);
    }
    MD5Block(st, m);
  }

  uint8_t* o = out + i * 16;
  for (int w = 0; w < 4; ++w) {
    for (int k = 0; k < 4; ++k) o[w * 4 + k] = st[w] >> (8 * k);
  }
}

}  // namespace

std::string TensorMD5TreeDigests(const phi::GPUContext& dev_ctx,
                                 const phi::DenseTensor& tensor) {
  const size_t nbytes = tensor.numel() * phi::SizeOf(tensor.dtype());
  if (nbytes == 0) return "";
  const size_t nchunks = (nbytes + kMD5TreeChunkBytes - 1) / kMD5TreeChunkBytes;

  auto stream = dev_ctx.stream();
  auto buf =
      memory_utils::Alloc(dev_ctx.GetPlace(),
                          nchunks * 16,
                          phi::Stream(reinterpret_cast<phi::StreamId>(stream)));
  auto* d_out = static_cast<uint8_t*>(buf->ptr());
  constexpr int kThreads = 128;
  const int blocks = static_cast<int>((nchunks + kThreads - 1) / kThreads);
  MD5ChunksKernel<<<blocks, kThreads, 0, stream>>>(
      static_cast<const uint8_t*>(tensor.data()), nbytes, nchunks, d_out);
#ifdef PADDLE_WITH_HIP
  PADDLE_ENFORCE_GPU_SUCCESS(hipGetLastError());
#else
  PADDLE_ENFORCE_GPU_SUCCESS(cudaGetLastError());
#endif

  std::string digests(nchunks * 16, '\0');
  phi::backends::gpu::GpuMemcpyAsync(
      digests.data(), d_out, digests.size(), gpuMemcpyDeviceToHost, stream);
  phi::backends::gpu::GpuStreamSync(stream);
  return digests;
}

}  // namespace phi::funcs
