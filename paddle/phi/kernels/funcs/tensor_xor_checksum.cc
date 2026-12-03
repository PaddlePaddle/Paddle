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
#include "paddle/phi/core/tensor_utils.h"

namespace phi::funcs {

static uint32_t XorChecksumHost(const void* data, size_t nbytes) {
  const auto* p = static_cast<const uint8_t*>(data);
  uint32_t acc = 0;
  size_t i = 0;
  for (; i + 4 <= nbytes; i += 4) {
    uint32_t w;
    std::memcpy(&w, p + i, 4);
    acc ^= w;
  }
  if (i < nbytes) {
    uint32_t w = 0;
    std::memcpy(&w, p + i, nbytes - i);
    acc ^= w;
  }
  return acc;
}

uint32_t TensorXorChecksum(const DenseTensor& tensor) {
  const size_t nbytes =
      static_cast<size_t>(tensor.numel()) * SizeOf(tensor.dtype());
  if (nbytes == 0) return 0;

  auto* dev_ctx = DeviceContextPool::Instance().Get(tensor.place());
#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
  // A misaligned view (nonzero byte offset) falls through to the host path.
  if (tensor.place().GetType() == AllocationType::GPU &&
      reinterpret_cast<uintptr_t>(tensor.data()) % 4 == 0) {
    return XorChecksumGPU(
        *static_cast<const GPUContext*>(dev_ctx), tensor.data(), nbytes);
  }
#endif
  if (tensor.place().GetType() == AllocationType::CPU) {
    return XorChecksumHost(tensor.data(), nbytes);
  }
  DenseTensor cpu_tensor;
  Copy(*dev_ctx, tensor, CPUPlace(), true, &cpu_tensor);
  return XorChecksumHost(cpu_tensor.data(), nbytes);
}

}  // namespace phi::funcs
