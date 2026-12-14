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

#include "paddle/phi/kernels/funcs/tensor_xor_checksum.h"

#include <cstring>

#include "paddle/phi/backends/all_context.h"
#include "paddle/phi/backends/context_pool.h"
#include "paddle/phi/common/data_type.h"
#include "paddle/phi/core/enforce.h"
#include "paddle/phi/core/tensor_utils.h"

namespace phi::funcs {

static std::vector<uint32_t> XorChecksumHost(const void* data,
                                             size_t nbytes,
                                             int regions) {
  const auto* p = static_cast<const uint8_t*>(data);
  std::vector<uint32_t> out(regions, 0);
  for (int r = 0; r < regions; ++r) {
    const auto [first, last] = XorRegionWords(nbytes, regions, r);
    for (int64_t i = first; i < last; ++i) {
      const size_t ofs = static_cast<size_t>(i) * 4;
      uint32_t w = 0;  // the tail word is zero padded
      std::memcpy(&w, p + ofs, std::min<size_t>(4, nbytes - ofs));
      out[r] ^= w;
    }
  }
  return out;
}

std::vector<uint32_t> TensorXorChecksumRegional(const DenseTensor& tensor,
                                                int regions) {
  PADDLE_ENFORCE_EQ(
      regions >= 1 && regions <= 64,
      true,
      common::errors::InvalidArgument(
          "XOR checksum regions must be in [1, 64], but got %d.", regions));
  PADDLE_ENFORCE_EQ(
      tensor.meta().is_contiguous(),
      true,
      common::errors::InvalidArgument(
          "XOR checksum expects a contiguous tensor; call Trans2Contiguous "
          "before TensorXorChecksumRegional."));
  const size_t nbytes =
      static_cast<size_t>(tensor.numel()) * SizeOf(tensor.dtype());
  if (nbytes == 0) return std::vector<uint32_t>(regions, 0);

  if (tensor.place().GetType() == AllocationType::CPU) {
    return XorChecksumHost(tensor.data(), nbytes, regions);
  }
  auto* dev_ctx = DeviceContextPool::Instance().Get(tensor.place());
#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
  // Small tensors are copied to the host: one copy is cheaper than the cub
  // query, workspace and launches. The device kernel loads aligned uint32
  // words, so a view with a byte offset that is not a multiple of 4 is
  // copied as well.
  constexpr size_t kMinDeviceBytes = 4096;
  if (tensor.place().GetType() == AllocationType::GPU &&
      nbytes >= kMinDeviceBytes &&
      reinterpret_cast<uintptr_t>(tensor.data()) % 4 == 0) {
    return XorChecksumGPU(*static_cast<const GPUContext*>(dev_ctx),
                          tensor.data(),
                          nbytes,
                          regions);
  }
#endif
  DenseTensor cpu_tensor;
  Copy(*dev_ctx, tensor, CPUPlace(), true, &cpu_tensor);
  return XorChecksumHost(cpu_tensor.data(), nbytes, regions);
}

}  // namespace phi::funcs
