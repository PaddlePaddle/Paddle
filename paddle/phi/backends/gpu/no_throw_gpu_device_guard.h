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

#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)

#ifdef PADDLE_WITH_HIP
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif

namespace phi {
namespace backends {
namespace gpu {

// Non-throwing RAII device guard for destructors and teardown paths where the
// CUDA/HIP runtime may already be unloading. Callers check `ok()` before
// issuing device-scoped cleanup operations.
class NoThrowGPUDeviceGuard {
 public:
  explicit inline NoThrowGPUDeviceGuard(int dev_id) noexcept {
    int prev_id = -1;
#ifdef PADDLE_WITH_HIP
    if (hipGetDevice(&prev_id) != hipSuccess) {
      return;
    }
    if (prev_id != dev_id) {
      if (hipSetDevice(dev_id) != hipSuccess) {
        return;
      }
      prev_id_ = prev_id;
    }
    ok_ = true;
#else
    if (cudaGetDevice(&prev_id) != cudaSuccess) {
      return;
    }
    if (prev_id != dev_id) {
      if (cudaSetDevice(dev_id) != cudaSuccess) {
        return;
      }
      prev_id_ = prev_id;
    }
    ok_ = true;
#endif
  }

  inline ~NoThrowGPUDeviceGuard() noexcept {
    if (prev_id_ != -1) {
#ifdef PADDLE_WITH_HIP
      (void)hipSetDevice(prev_id_);
#else
      (void)cudaSetDevice(prev_id_);
#endif
    }
  }

  inline bool ok() const noexcept { return ok_; }

  NoThrowGPUDeviceGuard(const NoThrowGPUDeviceGuard&) = delete;
  NoThrowGPUDeviceGuard& operator=(const NoThrowGPUDeviceGuard&) = delete;

 private:
  int prev_id_{-1};
  bool ok_{false};
};

}  // namespace gpu
}  // namespace backends
}  // namespace phi

#endif  // PADDLE_WITH_CUDA || PADDLE_WITH_HIP
