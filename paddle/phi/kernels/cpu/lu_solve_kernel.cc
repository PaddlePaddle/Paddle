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

#include "paddle/phi/kernels/lu_solve_kernel.h"
#include "paddle/phi/kernels/funcs/lu_solve_utils.h"
#include "paddle/phi/backends/cpu/cpu_context.h"
#include "paddle/phi/core/enforce.h"
#include "paddle/phi/core/kernel_registry.h"
#include "paddle/phi/kernels/funcs/lapack/lapack_function.h"
#include "paddle/phi/kernels/impl/lu_kernel_impl.h"

namespace phi {

template <typename T, typename Context>
void LuSolveKernel(const Context& dev_ctx,
                   const DenseTensor& b,
                   const DenseTensor& lu,
                   const DenseTensor& pivots,
                   const std::string& trans,
                   DenseTensor* out) {
  const auto dims = funcs::ValidateLuSolveDims(
      b.dims(), lu.dims(), pivots.dims(), pivots.dtype());
  const int n_int = dims.n;
  const int nrhs_int = dims.nrhs;
  const int64_t batchsize_64 = dims.batchsize;
  if (batchsize_64 > 0 && n_int > 0) {
    funcs::ValidateLuSolvePivots(pivots.data<int>(), batchsize_64, n_int);
  }

  // Allocate output tensor
  dev_ctx.template Alloc<T>(out);
  // Copy RHS data to output (will be overwritten with solution)
  *out = Transpose2DTo6D<Context, T>(dev_ctx, b);
  DenseTensor tem_lu = Transpose2DTo6D<Context, T>(dev_ctx, lu);

  // Prepare LAPACK parameters
  char trans_char = (trans == "N") ? 'N' : ((trans == "T") ? 'T' : 'C');
  int lda = std::max(1, n_int);  // Leading dimension of A (LU matrix)
  int ldb = std::max(1, n_int);  // Leading dimension of B (RHS/solution matrix)
  int info = 0;

  auto out_data = out->data<T>();
  auto lu_data = tem_lu.data<T>();
  auto pivots_data =
      reinterpret_cast<int*>(const_cast<int*>(pivots.data<int>()));
  const int64_t out_stride =
      static_cast<int64_t>(ldb) * static_cast<int64_t>(nrhs_int);
  const int64_t lu_stride =
      static_cast<int64_t>(lda) * static_cast<int64_t>(n_int);
  const int64_t pivots_stride = static_cast<int64_t>(n_int);

  for (int64_t i = 0; i < batchsize_64; ++i) {
    auto* out_data_item = out_data + i * out_stride;
    auto* lu_data_item = lu_data + i * lu_stride;
    auto* pivots_data_item = pivots_data + i * pivots_stride;
    funcs::lapackLuSolve<T>(trans_char,
                            n_int,
                            nrhs_int,
                            lu_data_item,
                            lda,
                            pivots_data_item,
                            out_data_item,
                            ldb,
                            &info);
    PADDLE_ENFORCE_EQ(
        info,
        0,
        common::errors::PreconditionNotMet(
            "LU solve failed with error code %d. Check if matrix is singular.",
            info));
  }
  *out = Transpose2DTo6D<Context, T>(dev_ctx, *out);
}
}  // namespace phi

PD_REGISTER_KERNEL(lu_solve,
                   CPU,
                   ALL_LAYOUT,
                   phi::LuSolveKernel,
                   float,
                   double,
                   phi::complex64,
                   phi::complex128) {}
