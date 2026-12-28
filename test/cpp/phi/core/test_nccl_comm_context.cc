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

#include <string>

#include "gtest/gtest.h"

#if defined(PADDLE_WITH_NCCL) && !defined(PADDLE_WITH_HIP) && \
    !defined(PADDLE_WITH_GIN_OVERLAP)
#include "paddle/common/enforce.h"
#include "paddle/phi/backends/dynload/nccl.h"
#include "paddle/phi/backends/gpu/gpu_info.h"
#include "paddle/phi/core/distributed/nccl_comm_context.h"

namespace phi {
namespace distributed {
namespace {

struct ScopedNCCLCommDestroyer {
  NCCLCommContext* comm_ctx;
  ~ScopedNCCLCommDestroyer() noexcept {
    try {
      comm_ctx->DestroyNCCLComm();
    } catch (...) {
    }
  }
};

TEST(NCCLCommContextTest, GetOrCreateDevCommUnavailableWithoutGinOverlap) {
  if (phi::backends::gpu::GetGPUDeviceCount() < 1) {
    return;
  }
  phi::backends::gpu::SetDeviceId(0);
  ncclUniqueId nccl_id{};
  ASSERT_EQ(phi::dynload::ncclGetUniqueId(&nccl_id), ncclSuccess);

  NCCLCommContext comm_ctx(/*rank=*/0, /*size=*/1, nccl_id);
  ScopedNCCLCommDestroyer guard{&comm_ctx};

  bool threw = false;
  std::string err_msg;
  try {
    comm_ctx.GetOrCreateDevComm(/*gin_context_count=*/2, /*rail_only=*/true);
  } catch (const common::enforce::EnforceNotMet& err) {
    threw = true;
    err_msg = err.what();
  }
  comm_ctx.DestroyNCCLComm();
  EXPECT_TRUE(threw);
  EXPECT_NE(err_msg.find("PADDLE_WITH_GIN_OVERLAP"), std::string::npos);
}

}  // namespace
}  // namespace distributed
}  // namespace phi
#endif
