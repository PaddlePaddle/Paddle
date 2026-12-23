// Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.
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

#include "paddle/phi/core/platform/cuda_device_guard.h"
#include "glog/logging.h"
#ifdef PADDLE_WITH_CUDA
#include "paddle/phi/backends/dynload/cuda_driver.h"
#endif

namespace paddle {
namespace platform {

CUDADeviceGuard::~CUDADeviceGuard() {
  static thread_local bool is_first_time_ = true;
  if (prev_id_ != -1) {
    // Do not set device back to 0 on the first restore if GPU 0 has no active
    // primary CUDA context: `cudaGetDevice` returns 0 before `cudaSetDevice`
    // is ever called, and switching to an unused GPU 0 can trigger unwanted
    // context creation in multi-process runs. If GPU 0 already has an active
    // primary context, restore cleanly so multi-GPU threads never leak device.
    bool skip_restore = (is_first_time_ && prev_id_ == 0);
#if defined(PADDLE_WITH_CUDA)
    if (skip_restore) {
      CUdevice dev0;
      unsigned int flags = 0;
      int active = 0;
      if (phi::dynload::cuDeviceGet(&dev0, 0) == CUDA_SUCCESS &&
          phi::dynload::cuDevicePrimaryCtxGetState(dev0, &flags, &active) ==
              CUDA_SUCCESS &&
          active != 0) {
        skip_restore = false;
      }
    }
#endif
    VLOG(10) << __func__ << " prev_id: " << prev_id_
             << ", is_first_time_: " << is_first_time_
             << ", skip_restore: " << skip_restore;
    if (!skip_restore) {
      phi::backends::gpu::SetDeviceId(prev_id_);
      is_first_time_ = false;
    }
  }
}

}  // namespace platform
}  // namespace paddle
