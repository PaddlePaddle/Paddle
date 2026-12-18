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
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "paddle/phi/core/dense_tensor.h"

namespace phi {
class GPUContext;
}  // namespace phi

namespace phi::funcs {

// Word range [first, last) of region `r` when the (nbytes + 3) / 4 words are
// split into `regions` parts, earlier parts taking the remainder. This is
// OpGuard's "flat-u32-le-v1" layout; empty regions are kept.
inline std::pair<int64_t, int64_t> XorRegionWords(size_t nbytes,
                                                  int regions,
                                                  int r) {
  const int64_t nwords = static_cast<int64_t>((nbytes + 3) / 4);
  const int64_t base = nwords / regions, rem = nwords % regions;
  const int64_t first = r * base + std::min<int64_t>(r, rem);
  return {first, first + base + (r < rem ? 1 : 0)};
}

// XOR of the raw bytes of a contiguous tensor, read as little-endian uint32
// words, one value per region of XorRegionWords. A tail shorter than 4 bytes
// is zero padded; an empty region gives 0. `regions` must be in [1, 64]; the
// XOR of all regions equals the regions=1 value. GPU tensors of at least
// 4 KB that are 4-byte aligned are reduced on the device and only the
// results are copied back (one stream sync); smaller tensors and unaligned
// views are copied to the host.
PADDLE_API std::vector<uint32_t> TensorXorChecksumRegional(
    const DenseTensor& tensor, int regions);

#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
// `data` must be 4-byte aligned device memory of `nbytes` > 0 bytes.
std::vector<uint32_t> XorChecksumGPU(const GPUContext& dev_ctx,
                                     const void* data,
                                     size_t nbytes,
                                     int regions);
#endif

}  // namespace phi::funcs
