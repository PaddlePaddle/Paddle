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

#ifdef PADDLE_WITH_HIP
#include "paddle/phi/backends/dynload/rocsolver.h"
#else
#include "paddle/phi/backends/dynload/cusolver.h"
#endif

#include <algorithm>

#include "paddle/phi/backends/gpu/gpu_context.h"
#include "paddle/phi/core/enforce.h"
#include "paddle/phi/core/kernel_registry.h"
#include "paddle/phi/core/tensor_utils.h"
#include "paddle/phi/kernels/funcs/lu_solve_utils.h"
#include "paddle/phi/kernels/funcs/math_function.h"
#include "paddle/phi/kernels/impl/lu_kernel_impl.h"
#include "paddle/phi/kernels/lu_solve_kernel.h"

namespace phi {

__global__ void CheckLuSolvePivotsKernel(const int* pivots,
                                         const int64_t numel,
                                         const int n,
                                         int* invalid_flag,
                                         int64_t* invalid_meta) {
  const int64_t stride =
      static_cast<int64_t>(blockDim.x) * static_cast<int64_t>(gridDim.x);
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < numel;
       idx += stride) {
    const int piv = pivots[idx];
    if (piv < 1 || piv > n) {
      if (atomicCAS(invalid_flag, 0, 1) == 0) {
        invalid_meta[0] = idx;
        invalid_meta[1] = static_cast<int64_t>(piv);
      }
      return;
    }
  }
}

// Validate pivot bounds on GPU and read back only a 4-byte error flag on
// dev_ctx.stream(). This preserves synchronous InvalidArgument (Python
// ValueError) before cusolver_getrs without copying the full pivots buffer to
// host or scanning on CPU.
template <typename Context>
void ValidateLuSolvePivotsGpu(const Context& dev_ctx,
                              const DenseTensor& pivots,
                              int64_t batchsize,
                              int n) {
  if (batchsize <= 0 || n <= 0) {
    return;
  }
  const int64_t n64 = static_cast<int64_t>(n);
  const int64_t numel = batchsize * n64;

  DenseTensor invalid_flag_dev;
  invalid_flag_dev.Resize({1});
  dev_ctx.template Alloc<int>(&invalid_flag_dev);
  funcs::SetConstant<Context, int>()(dev_ctx, &invalid_flag_dev, 0);

  DenseTensor invalid_meta_dev;
  invalid_meta_dev.Resize({2});
  dev_ctx.template Alloc<int64_t>(&invalid_meta_dev);

  constexpr int kThreads = 256;
  constexpr int64_t kMaxGridDim = 65535;
  const int64_t blocks_64 = (numel + kThreads - 1) / kThreads;
  const uint32_t blocks =
      static_cast<uint32_t>(std::min<int64_t>(blocks_64, kMaxGridDim));
  CheckLuSolvePivotsKernel<<<blocks, kThreads, 0, dev_ctx.stream()>>>(
      pivots.data<int>(),
      numel,
      n,
      invalid_flag_dev.data<int>(),
      invalid_meta_dev.data<int64_t>());

  DenseTensor invalid_flag_cpu;
  Copy(dev_ctx, invalid_flag_dev, CPUPlace(), false, &invalid_flag_cpu);
  dev_ctx.Wait();
  if (invalid_flag_cpu.data<int>()[0] != 0) {
    DenseTensor invalid_meta_cpu;
    Copy(dev_ctx, invalid_meta_dev, CPUPlace(), false, &invalid_meta_cpu);
    dev_ctx.Wait();
    const int64_t pos = invalid_meta_cpu.data<int64_t>()[0];
    const int piv = static_cast<int>(invalid_meta_cpu.data<int64_t>()[1]);
    const int64_t batch_idx = pos / n64;
    const int64_t elem_idx = pos % n64;
    PADDLE_THROW(common::errors::InvalidArgument(
        "The pivot values in lu_solve must be in [1, %d], but got %d "
        "at batch %d, index %d.",
        n,
        piv,
        batch_idx,
        elem_idx));
  }
}

#ifdef PADDLE_WITH_HIP
template <typename T>
void rocsolver_getrs(const solverHandle_t& handle,
                     rocblas_operation trans,
                     int n,
                     int nrhs,
                     T* a,
                     int lda,
                     int* ipiv,
                     T* b,
                     int ldb);

template <>
void rocsolver_getrs<float>(const solverHandle_t& handle,
                            rocblas_operation trans,
                            int n,
                            int nrhs,
                            float* a,
                            int lda,
                            int* ipiv,
                            float* b,
                            int ldb) {
  PADDLE_ENFORCE_GPU_SUCCESS(
      dynload::rocsolver_sgetrs(handle, trans, n, nrhs, a, lda, ipiv, b, ldb));
}

template <>
void rocsolver_getrs<double>(const solverHandle_t& handle,
                             rocblas_operation trans,
                             int n,
                             int nrhs,
                             double* a,
                             int lda,
                             int* ipiv,
                             double* b,
                             int ldb) {
  PADDLE_ENFORCE_GPU_SUCCESS(
      dynload::rocsolver_dgetrs(handle, trans, n, nrhs, a, lda, ipiv, b, ldb));
}

template <>
void rocsolver_getrs<dtype::complex<float>>(const solverHandle_t& handle,
                                            rocblas_operation trans,
                                            int n,
                                            int nrhs,
                                            dtype::complex<float>* a,
                                            int lda,
                                            int* ipiv,
                                            dtype::complex<float>* b,
                                            int ldb) {
  PADDLE_ENFORCE_GPU_SUCCESS(
      dynload::rocsolver_cgetrs(handle,
                                trans,
                                n,
                                nrhs,
                                reinterpret_cast<rocblas_float_complex*>(a),
                                lda,
                                ipiv,
                                reinterpret_cast<rocblas_float_complex*>(b),
                                ldb));
}

template <>
void rocsolver_getrs<dtype::complex<double>>(const solverHandle_t& handle,
                                             rocblas_operation trans,
                                             int n,
                                             int nrhs,
                                             dtype::complex<double>* a,
                                             int lda,
                                             int* ipiv,
                                             dtype::complex<double>* b,
                                             int ldb) {
  PADDLE_ENFORCE_GPU_SUCCESS(
      dynload::rocsolver_zgetrs(handle,
                                trans,
                                n,
                                nrhs,
                                reinterpret_cast<rocblas_double_complex*>(a),
                                lda,
                                ipiv,
                                reinterpret_cast<rocblas_double_complex*>(b),
                                ldb));
}

#else
template <typename T>
void cusolver_getrs(const solverHandle_t& handle,
                    cublasOperation_t trans,
                    int n,
                    int nrhs,
                    T* a,
                    int lda,
                    int* ipiv,
                    T* b,
                    int ldb,
                    int* info);

template <>
void cusolver_getrs<float>(const solverHandle_t& handle,
                           cublasOperation_t trans,
                           int n,
                           int nrhs,
                           float* a,
                           int lda,
                           int* ipiv,
                           float* b,
                           int ldb,
                           int* info) {
  PADDLE_ENFORCE_GPU_SUCCESS(dynload::cusolverDnSgetrs(
      handle, trans, n, nrhs, a, lda, ipiv, b, ldb, info));
}

template <>
void cusolver_getrs<double>(const solverHandle_t& handle,
                            cublasOperation_t trans,
                            int n,
                            int nrhs,
                            double* a,
                            int lda,
                            int* ipiv,
                            double* b,
                            int ldb,
                            int* info) {
  PADDLE_ENFORCE_GPU_SUCCESS(dynload::cusolverDnDgetrs(
      handle, trans, n, nrhs, a, lda, ipiv, b, ldb, info));
}

template <>
void cusolver_getrs<dtype::complex<float>>(const solverHandle_t& handle,
                                           cublasOperation_t trans,
                                           int n,
                                           int nrhs,
                                           dtype::complex<float>* a,
                                           int lda,
                                           int* ipiv,
                                           dtype::complex<float>* b,
                                           int ldb,
                                           int* info) {
  PADDLE_ENFORCE_GPU_SUCCESS(
      dynload::cusolverDnCgetrs(handle,
                                trans,
                                n,
                                nrhs,
                                reinterpret_cast<cuComplex*>(a),
                                lda,
                                ipiv,
                                reinterpret_cast<cuComplex*>(b),
                                ldb,
                                info));
}

template <>
void cusolver_getrs<dtype::complex<double>>(const solverHandle_t& handle,
                                            cublasOperation_t trans,
                                            int n,
                                            int nrhs,
                                            dtype::complex<double>* a,
                                            int lda,
                                            int* ipiv,
                                            dtype::complex<double>* b,
                                            int ldb,
                                            int* info) {
  PADDLE_ENFORCE_GPU_SUCCESS(
      dynload::cusolverDnZgetrs(handle,
                                trans,
                                n,
                                nrhs,
                                reinterpret_cast<cuDoubleComplex*>(a),
                                lda,
                                ipiv,
                                reinterpret_cast<cuDoubleComplex*>(b),
                                ldb,
                                info));
}

#endif  // PADDLE_WITH_HIP

template <typename T, typename Context>
void LuSolveKernel(const Context& dev_ctx,
                   const DenseTensor& b,
                   const DenseTensor& lu,
                   const DenseTensor& pivots,
                   const std::string& trans,
                   DenseTensor* out) {
  // Validate input dimensions before allocating or reading any buffers
  const auto dims = funcs::ValidateLuSolveDims(
      b.dims(), lu.dims(), pivots.dims(), pivots.dtype());

#ifdef PADDLE_WITH_HIP
  rocblas_operation trans_op;
  if (trans == "N") {
    trans_op = rocblas_operation_none;
  } else if (trans == "T") {
    trans_op = rocblas_operation_transpose;
  } else if (trans == "C") {
    trans_op = rocblas_operation_conjugate_transpose;
  } else {
    PADDLE_THROW(common::errors::InvalidArgument(
        "trans must be one of ['N', 'T', 'C'], but got %s", trans));
  }
#else
  cublasOperation_t trans_op;
  if (trans == "N") {
    trans_op = CUBLAS_OP_N;
  } else if (trans == "T") {
    trans_op = CUBLAS_OP_T;
  } else if (trans == "C") {
    trans_op = CUBLAS_OP_C;
  } else {
    PADDLE_THROW(common::errors::InvalidArgument(
        "trans must be one of ['N', 'T', 'C'], but got %s", trans));
  }
#endif
  const int n = dims.n;
  const int nrhs = dims.nrhs;
  const int64_t batchsize_64 = dims.batchsize;

  if (batchsize_64 > 0 && n > 0) {
    ValidateLuSolvePivotsGpu(dev_ctx, pivots, batchsize_64, n);
  }

  dev_ctx.template Alloc<T>(out);
  // Copy x to out since cusolverDn*getrs overwrites the input
  *out = Transpose2DTo6D<Context, T>(dev_ctx, b);
  DenseTensor tem_lu = Transpose2DTo6D<Context, T>(dev_ctx, lu);

  int lda = std::max(1, n);
  int ldb = std::max(1, n);

  DenseTensor info_tensor;
  info_tensor.Resize({1});
  dev_ctx.template Alloc<int>(&info_tensor);
  int* d_info = info_tensor.data<int>();

  auto out_data = out->data<T>();
  auto lu_data = reinterpret_cast<T*>(const_cast<T*>(tem_lu.data<T>()));
  auto pivots_data =
      reinterpret_cast<int*>(const_cast<int*>(pivots.data<int>()));
  const int64_t out_stride =
      static_cast<int64_t>(ldb) * static_cast<int64_t>(nrhs);
  const int64_t lu_stride = static_cast<int64_t>(lda) * static_cast<int64_t>(n);
  const int64_t pivots_stride = static_cast<int64_t>(n);
  for (int64_t i = 0; i < batchsize_64; ++i) {
    auto handle = dev_ctx.cusolver_dn_handle();
    auto* out_data_item = out_data + i * out_stride;
    auto* lu_data_item = lu_data + i * lu_stride;
    auto* pivots_data_item = pivots_data + i * pivots_stride;
#ifdef PADDLE_WITH_HIP
    rocsolver_getrs<T>(handle,
                       trans_op,
                       n,
                       nrhs,
                       lu_data_item,
                       lda,
                       pivots_data_item,
                       out_data_item,
                       ldb);
#else
    cusolver_getrs<T>(handle,
                      trans_op,
                      n,
                      nrhs,
                      lu_data_item,
                      lda,
                      pivots_data_item,
                      out_data_item,
                      ldb,
                      d_info);
#endif
  }
  *out = Transpose2DTo6D<Context, T>(dev_ctx, *out);
}

}  // namespace phi

PD_REGISTER_KERNEL(lu_solve,
                   GPU,
                   ALL_LAYOUT,
                   phi::LuSolveKernel,
                   float,
                   double,
                   phi::complex64,
                   phi::complex128) {}
