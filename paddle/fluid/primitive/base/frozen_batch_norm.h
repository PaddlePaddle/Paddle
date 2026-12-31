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

#include "paddle/phi/common/data_type.h"

namespace paddle {
namespace prim {

// Returns true when the forward or backward BatchNorm primitive
// decomposition must be skipped so that the native global-stats kernel runs.
// Shared by the PIR forward transform and the generated backward VJP so both
// sides keep exactly the same condition.
inline bool ShouldPreserveGlobalStatsBatchNorm(bool use_global_stats,
                                               const std::string& data_format,
                                               int64_t rank,
                                               phi::DataType dtype) {
  return use_global_stats && data_format == "NCHW" && rank == 4 &&
         dtype == phi::DataType::FLOAT32;
}

}  // namespace prim
}  // namespace paddle
