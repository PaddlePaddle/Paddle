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

#include <string>

#include "paddle/phi/core/dense_tensor.h"

namespace phi {
class GPUContext;
}  // namespace phi

namespace phi::funcs {

constexpr size_t kMD5TreeChunkBytes = 64 * 1024;

#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
// Splits the tensor buffer into kMD5TreeChunkBytes chunks, computes the md5 of
// every chunk on GPU (one thread per chunk) and returns the concatenated
// 16-byte raw digests. md5 of the returned string is the tree checksum.
std::string TensorMD5TreeDigests(const phi::GPUContext& dev_ctx,
                                 const phi::DenseTensor& tensor);
#endif

}  // namespace phi::funcs
