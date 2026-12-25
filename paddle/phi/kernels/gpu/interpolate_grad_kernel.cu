// Copyright (c) 2022 PaddlePaddle Authors. All Rights Reserved.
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

#include <type_traits>

#include "paddle/phi/kernels/interpolate_grad_kernel.h"

#include "paddle/common/flags.h"
#include "paddle/common/layout.h"
#include "paddle/phi/backends/gpu/gpu_context.h"
#include "paddle/phi/backends/gpu/gpu_info.h"
#include "paddle/phi/backends/gpu/gpu_launch_config.h"
#include "paddle/phi/backends/gpu/gpu_primitives.h"
#include "paddle/phi/common/amp_type_traits.h"
#include "paddle/phi/core/kernel_registry.h"
#include "paddle/phi/kernels/funcs/interpolate_function.h"
#include "paddle/phi/kernels/funcs/math_cuda_utils.h"
#include "paddle/phi/kernels/funcs/math_function.h"
#include "paddle/common/flags.h"
#include "paddle/phi/kernels/gpu/interpolate.cuh"
#include "paddle/phi/kernels/primitive/datamover_primitives.h"

#ifdef PADDLE_WITH_CUDA
#include "paddle/phi/kernels/gpu/interpolate_bilinear_compat.cuh"
#include "paddle/phi/kernels/gpu/interpolate_trilinear_compat.cuh"
#endif

COMMON_DECLARE_bool(use_accuracy_compatible_kernel);

#if defined(PADDLE_WITH_CUDA) && !defined(PADDLE_WITH_HIP)
#include "paddle/common/flags.h"
COMMON_DECLARE_bool(cudnn_deterministic);
#endif
namespace phi {

template <typename T>
__forceinline__ __device__ void PreCalculatorForLinearInterpInputIndex(
    int64_t* in_img_idx,
    int64_t* x_id,
    T* lambda1,
    T* lambda2,
    T src_x,
    const int64_t in_img_x) {
  src_x = max(src_x, T(0));
  *in_img_idx = static_cast<int64_t>(src_x);
  *x_id = (*in_img_idx < in_img_x - 1) ? 1 : 0;
  *lambda1 = static_cast<T>(src_x - *in_img_idx);
  *lambda2 = static_cast<T>(1.0) - *lambda1;
}

template <typename T, typename MT>
__global__ void KeLinearInterpBw(T* in,
                                 const size_t in_img_w,
                                 const size_t input_w,
                                 const T* out,
                                 const size_t out_img_w,
                                 const size_t output_h,
                                 const size_t output_w,
                                 const size_t num_channels,
                                 const MT ratio_w,
                                 const bool align_corners,
                                 const int align_mode,
                                 const DataLayout data_layout) {
  int64_t nthreads = output_h * output_w;
  int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  bool align_flag = (align_mode == 0 && !align_corners);

  for (; tid < nthreads; tid += stride) {
    int64_t out_id_h = tid / output_w;
    int64_t out_id_w = tid % output_w;
    int64_t in_img_size = input_w / num_channels;
    int64_t out_img_size = output_w / num_channels;

    int64_t channel_id, out_img_idx;
    if (data_layout == DataLayout::NCHW) {
      channel_id = out_id_w / out_img_size;
      out_img_idx = tid % out_img_w;
    } else {
      out_img_idx = out_id_w % (out_img_w * num_channels) / num_channels;
      channel_id = tid % num_channels;
    }

    int64_t in_img_idx, w_id;
    MT w1lambda, w2lambda;
    MT src_w = funcs::AreaPixelComputeSourceIndex<MT>(
        ratio_w, out_img_idx, !align_flag);
    PreCalculatorForLinearInterpInputIndex(
        &in_img_idx, &w_id, &w1lambda, &w2lambda, src_w, in_img_w);

    T* in_pos;
    if (data_layout == DataLayout::NCHW) {
      in_pos = &in[out_id_h * input_w + channel_id * in_img_size + in_img_idx];
    } else {
      in_pos = &in[out_id_h * input_w + in_img_idx * num_channels + channel_id];
    }
    const T* out_pos;
    if (data_layout == DataLayout::NCHW) {
      out_pos =
          &out[out_id_h * output_w + channel_id * out_img_size + out_img_idx];
    } else {
      out_pos =
          &out[out_id_h * output_w + out_img_idx * num_channels + channel_id];
    }

    if (data_layout == DataLayout::NCHW) {
      CudaAtomicAdd(&in_pos[0],
                    static_cast<T>(w2lambda * static_cast<MT>(out_pos[0])));
      CudaAtomicAdd(&in_pos[w_id],
                    static_cast<T>(w1lambda * static_cast<MT>(out_pos[0])));
    } else {
      CudaAtomicAdd(&in_pos[0],
                    static_cast<T>(w2lambda * static_cast<MT>(out_pos[0])));
      CudaAtomicAdd(&in_pos[w_id * num_channels],
                    static_cast<T>(w1lambda * static_cast<MT>(out_pos[0])));
    }
  }
}

// Each input pixel owns its four output gradients in the 2x mapping.
__global__ void KeNearestNeighborInterp2xNCHWBw(
    const float* out_grad,
    int64_t in_h,
    int64_t in_w,
    int64_t out_w,
    int64_t input_size,
    float* in_grad) {
  const int64_t start =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = start; i < input_size; i += stride) {
    const int64_t row = i / in_w;
    const int64_t nc = row / in_h;
    const int64_t h = row % in_h;
    const int64_t w = i % in_w;
    const int64_t top = (nc * (2 * in_h) + 2 * h) * out_w + 2 * w;
    const int64_t bottom = top + out_w;
    in_grad[i] =
        ((out_grad[top] + out_grad[top + 1]) + out_grad[bottom]) +
        out_grad[bottom + 1];
  }
}

template <typename T, typename MT, typename IndexType>
__global__ void KeNearestNeighborInterpNCHWBw(T* in,
                                              const size_t in_img_h,
                                              const size_t in_img_w,
                                              const T* out,
                                              const size_t out_img_h,
                                              const size_t out_img_w,
                                              const size_t nc,
                                              const MT ratio_h,
                                              const MT ratio_w,
                                              const bool align_corners) {
  IndexType out_img_idx =
      static_cast<IndexType>(threadIdx.x) +
      static_cast<IndexType>(blockIdx.x) * static_cast<IndexType>(blockDim.x);
  IndexType out_img_idy =
      static_cast<IndexType>(threadIdx.y) +
      static_cast<IndexType>(blockIdx.y) * static_cast<IndexType>(blockDim.y);
  IndexType nc_begin =
      static_cast<IndexType>(threadIdx.z) +
      static_cast<IndexType>(blockIdx.z) * static_cast<IndexType>(blockDim.z);
  IndexType x_stride =
      static_cast<IndexType>(blockDim.x) * static_cast<IndexType>(gridDim.x);
  IndexType y_stride =
      static_cast<IndexType>(blockDim.y) * static_cast<IndexType>(gridDim.y);
  IndexType nc_stride =
      static_cast<IndexType>(blockDim.z) * static_cast<IndexType>(gridDim.z);
  IndexType in_index_stride = nc_stride * in_img_h * in_img_w;
  IndexType out_index_stride = nc_stride * out_img_h * out_img_w;

  // nearest_sampling by multiple read in_addr and write to out_addr
  for (IndexType idy = out_img_idy; idy < static_cast<IndexType>(out_img_h);
       idy += y_stride) {
    IndexType in_img_idy = (align_corners)
                               ? static_cast<IndexType>(ratio_h * idy + 0.5)
                               : static_cast<IndexType>(ratio_h * idy);
    for (IndexType idx = out_img_idx; idx < static_cast<IndexType>(out_img_w);
         idx += x_stride) {
      IndexType in_img_idx = (align_corners)
                                 ? static_cast<IndexType>(ratio_w * idx + 0.5)
                                 : static_cast<IndexType>(ratio_w * idx);
      IndexType in_index =
          (nc_begin * in_img_h + in_img_idy) * in_img_w + in_img_idx;
      IndexType out_index = (nc_begin * out_img_h + idy) * out_img_w + idx;
      for (IndexType nc_id = nc_begin; nc_id < static_cast<IndexType>(nc);
           nc_id += nc_stride) {
        T* in_pos = &in[in_index];
        const T out_pos = out[out_index];
        CudaAtomicAdd(in_pos, out_pos);
        in_index += in_index_stride;
        out_index += out_index_stride;
      }
    }
  }
}

template <typename T, typename MT>
__global__ void KeNearestNeighborInterpBw(
    T* in,
    const size_t in_img_h,
    const size_t in_img_w,
    const size_t input_h,
    const size_t input_w,
    const T* out,
    const size_t out_img_h,
    const size_t out_img_w,
    const size_t output_h,
    const size_t output_w,
    const size_t num_channels,
    const MT ratio_h,
    const MT ratio_w,
    const bool align_corners,
    funcs::FastDivModForInterpolate divmods) {
  int64_t nthreads = output_h * output_w;
  int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  int64_t in_img_size = in_img_h * in_img_w;
  int64_t out_img_size = out_img_h * out_img_w;

  for (; tid < nthreads; tid += stride) {
    auto out_id_divmod = divmods.output_w_div.Divmod(tid);
    int64_t out_id_h = out_id_divmod.val[0];
    int64_t out_id_w = out_id_divmod.val[1];

    int64_t channel_id = divmods.channels_div.Divmod(tid).val[1];
    auto outimg_id_divmod = divmods.output_wc_div.Divmod(out_id_w);
    int64_t out_img_idy = outimg_id_divmod.val[0];
    int64_t out_img_idx =
        divmods.channels_div.Divmod(outimg_id_divmod.val[1]).val[0];

    int64_t in_img_idy = (align_corners)
                             ? static_cast<int>(ratio_h * out_img_idy + 0.5)
                             : static_cast<int>(ratio_h * out_img_idy);
    int64_t in_img_idx = (align_corners)
                             ? static_cast<int>(ratio_w * out_img_idx + 0.5)
                             : static_cast<int>(ratio_w * out_img_idx);

    T* in_pos = &in[out_id_h * input_w + in_img_idy * in_img_w * num_channels +
                    in_img_idx * num_channels + channel_id];

    const T out_pos = out[tid];
    CudaAtomicAdd(in_pos, out_pos);
  }
}

// Each block handles one contiguous segment of a single output row, so every
// thread shares in_img_idy / h_id / the h lambdas, and the input columns it
// touches form a narrow window [x_first, x_last + w_id] that is known from
// the segment endpoints alone: the source column is monotone in the output
// column. The window is accumulated in shared memory and added back to the
// input gradient once per block, without any block reduction.
// Across a segment the source column advances by at most
// (blockDim - 1) * ratio_w, so the window is at most
// ceil((blockDim - 1) * ratio_w) + 2 columns wide (+1 for the right
// neighbour, +1 for the closed interval). The dispatch condition
// in_w < (out_w >> 6) gives ratio_w < 1/64, i.e. at most 6 columns for
// blockDim <= 256 (a 1x1 input always has 1), well within
// kBilinearBwWindow. Wider windows (only possible if the dispatch condition
// is relaxed) add straight to global memory.
constexpr int kBilinearBwWindow = 32;

template <typename T, typename MT>
__global__ void KeBilinearInterpBwShareMemory(T* in,
                                              const int64_t in_h,
                                              const int64_t in_w,
                                              const T* __restrict__ out,
                                              const int64_t out_h,
                                              const int64_t out_w,
                                              const int64_t nc,
                                              MT ratio_h,
                                              MT ratio_w,
                                              const bool align_corners,
                                              const int align_mode) {
  __shared__ MT s_data[2][kBilinearBwWindow];
  const bool align_flag = (align_mode == 0 && !align_corners);
  const int64_t seg_begin = static_cast<int64_t>(blockIdx.x) * blockDim.x;
  const int64_t seg_last =
      min(seg_begin + static_cast<int64_t>(blockDim.x), out_w) - 1;
  const int64_t out_img_idx = seg_begin + threadIdx.x;
  const bool valid = out_img_idx < out_w;

  // Window of input columns, identical for every thread of the block.
  int64_t x_first, x_last, w_id, unused_id;
  MT w1lambda, w2lambda;
  PreCalculatorForLinearInterpInputIndex(
      &x_first,
      &unused_id,
      &w1lambda,
      &w2lambda,
      funcs::AreaPixelComputeSourceIndex<MT>(ratio_w, seg_begin, !align_flag),
      in_w);
  PreCalculatorForLinearInterpInputIndex(
      &x_last,
      &w_id,
      &w1lambda,
      &w2lambda,
      funcs::AreaPixelComputeSourceIndex<MT>(ratio_w, seg_last, !align_flag),
      in_w);
  const int64_t span = x_last + w_id - x_first + 1;
  const bool use_shared = span <= kBilinearBwWindow;

  int64_t in_img_idx = 0;
  if (valid) {
    PreCalculatorForLinearInterpInputIndex(
        &in_img_idx,
        &w_id,
        &w1lambda,
        &w2lambda,
        funcs::AreaPixelComputeSourceIndex<MT>(
            ratio_w, out_img_idx, !align_flag),
        in_w);
  }

  // Grid-stride over (plane, output row); the trip count only depends on
  // blockIdx.y, so all threads of a block reach the same barriers.
  for (int64_t row = blockIdx.y; row < nc * out_h; row += gridDim.y) {
    const int64_t plane = row / out_h;
    const int64_t out_img_idy = row % out_h;
    int64_t in_img_idy, h_id;
    MT h1lambda, h2lambda;
    PreCalculatorForLinearInterpInputIndex(
        &in_img_idy,
        &h_id,
        &h1lambda,
        &h2lambda,
        funcs::AreaPixelComputeSourceIndex<MT>(
            ratio_h, out_img_idy, !align_flag),
        in_h);
    T* in_top = in + (plane * in_h + in_img_idy) * in_w;
    T* in_bot = in_top + h_id * in_w;
    MT value = valid ? static_cast<MT>(out[row * out_w + out_img_idx])
                     : static_cast<MT>(0);

    if (!use_shared) {
      if (valid) {
        CudaAtomicAdd(&in_top[in_img_idx],
                      static_cast<T>(h2lambda * w2lambda * value));
        CudaAtomicAdd(&in_top[in_img_idx + w_id],
                      static_cast<T>(h2lambda * w1lambda * value));
        CudaAtomicAdd(&in_bot[in_img_idx],
                      static_cast<T>(h1lambda * w2lambda * value));
        CudaAtomicAdd(&in_bot[in_img_idx + w_id],
                      static_cast<T>(h1lambda * w1lambda * value));
      }
      continue;
    }

    if (threadIdx.x < kBilinearBwWindow) {
      s_data[0][threadIdx.x] = static_cast<MT>(0);
      s_data[1][threadIdx.x] = static_cast<MT>(0);
    }
    __syncthreads();
    if (valid) {
      const int64_t x = in_img_idx - x_first;
      if (h_id != 0) {
        CudaAtomicAdd(&s_data[0][x], h2lambda * w2lambda * value);
        CudaAtomicAdd(&s_data[0][x + w_id], h2lambda * w1lambda * value);
        CudaAtomicAdd(&s_data[1][x], h1lambda * w2lambda * value);
        CudaAtomicAdd(&s_data[1][x + w_id], h1lambda * w1lambda * value);
      } else {
        // The bottom row is clamped onto the top row.
        CudaAtomicAdd(&s_data[0][x], (h2lambda + h1lambda) * w2lambda * value);
        CudaAtomicAdd(&s_data[0][x + w_id],
                      (h2lambda + h1lambda) * w1lambda * value);
      }
    }
    __syncthreads();
    if (threadIdx.x < span) {
      CudaAtomicAdd(&in_top[x_first + threadIdx.x],
                    static_cast<T>(s_data[0][threadIdx.x]));
      if (h_id != 0) {
        CudaAtomicAdd(&in_bot[x_first + threadIdx.x],
                      static_cast<T>(s_data[1][threadIdx.x]));
      }
    }
    __syncthreads();  // s_data is cleared again for the next row.
  }
}

__device__ __forceinline__ int64_t GetInputIndex(const int64_t nc,
                                                 const int64_t height,
                                                 const int64_t width,
                                                 const int64_t h,
                                                 const int64_t w) {
  return (nc * height + h) * width + w;
}

template <typename T, typename MT>
__global__ void KeBilinearInterpNCHWBw(T* in,
                                       const int64_t in_h,
                                       const int64_t in_w,
                                       const int64_t out_h,
                                       const int64_t out_w,
                                       const int64_t n,
                                       const int64_t num_channels,
                                       MT ratio_h,
                                       MT ratio_w,
                                       const T* __restrict__ out,
                                       const bool align_corners,
                                       const int align_mode) {
  int64_t index = threadIdx.x + static_cast<int64_t>(blockDim.x) * blockIdx.x;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  const int64_t num_out =
      static_cast<int64_t>(n) * num_channels * out_h * out_w;
  const int64_t num_in = static_cast<int64_t>(n) * num_channels * in_h * in_w;
  MT align_type_value = (align_mode == 0 && !align_corners) ? 0.5 : 0;
  // Restricted parallelism if ratio_w is over threshold
  // to avoid atomic contention overhead.
  // This threshold 0.5f is come up with extensive quantitative analysis,
  // corresponding to 2x or larger scale factor in W axis.
  if (ratio_w < 0.5f) [[likely]] {  // NOLINT
    if (index < num_in) {
      int64_t index_tmp = index;
      const int64_t w1 = index_tmp % in_w;
      index_tmp /= in_w;
      const int64_t h1 = index_tmp % in_h;
      const int64_t nc = index_tmp / in_h;

      MT d2val_sum = 0.0f;

      // Precompute constants
      const MT inv_ratio_h = 1.0f / ratio_h;
      const MT inv_ratio_w = 1.0f / ratio_w;

      // Compute the range of output pixels (h2_min, h2_max) that could affect
      // input pixel h1. A zero ratio (size-1 input axis with align_corners)
      // maps every output to input 0; inv_ratio is inf there and converting
      // +-inf to int64 is undefined (it saturates on CUDA but not on HIP), so
      // take the whole output range directly.
      const MT h2r_min =
          (h1 - 1 + align_type_value) * inv_ratio_h - align_type_value;
      const int64_t h2_min = ratio_h == 0
                                 ? 0
                                 : max(static_cast<int64_t>(ceilf(h2r_min)),
                                       static_cast<int64_t>(0));

      const MT h2r_max =
          (h1 + 1 + align_type_value) * inv_ratio_h - align_type_value;
      const int64_t h2_max =
          ratio_h == 0 ? out_h - 1
                       : min(static_cast<int64_t>(floorf(h2r_max)), out_h - 1);

      // Compute the range of output pixels (w2_min, w2_max) that could affect
      // input pixel w1
      const MT w2r_min =
          (w1 - 1 + align_type_value) * inv_ratio_w - align_type_value;
      const int64_t w2_min = ratio_w == 0
                                 ? 0
                                 : max(static_cast<int64_t>(ceilf(w2r_min)),
                                       static_cast<int64_t>(0));

      const MT w2r_max =
          (w1 + 1 + align_type_value) * inv_ratio_w - align_type_value;
      const int64_t w2_max =
          ratio_w == 0 ? out_w - 1
                       : min(static_cast<int64_t>(floorf(w2r_max)), out_w - 1);

      for (int64_t h2 = h2_min; h2 <= h2_max; ++h2) {
        const MT src_y = ratio_h * (h2 + align_type_value) - align_type_value;
        int64_t h1_, y_id;
        MT h1lambda, h0lambda;
        PreCalculatorForLinearInterpInputIndex(
            &h1_, &y_id, &h1lambda, &h0lambda, src_y, in_h);

        if (h1 != h1_ && h1 != h1_ + y_id) [[unlikely]] {
          continue;
        }

        for (int64_t w2 = w2_min; w2 <= w2_max; ++w2) {
          int64_t w1_, x_id;
          const MT src_x = ratio_w * (w2 + align_type_value) - align_type_value;
          MT w1lambda, w0lambda;
          PreCalculatorForLinearInterpInputIndex(
              &w1_, &x_id, &w1lambda, &w0lambda, src_x, in_w);
          if (w1 != w1_ && w1 != w1_ + x_id) [[unlikely]] {
            continue;
          }

          const MT grad_output = out[nc * out_h * out_w + h2 * out_w + w2];

          MT hlambda = (h1 == h1_) ? h0lambda : static_cast<MT>(0);
          hlambda += (h1 == h1_ + y_id) ? h1lambda : static_cast<MT>(0);

          MT wlambda = (w1 == w1_) ? w0lambda : static_cast<MT>(0);
          wlambda += (w1 == w1_ + x_id) ? w1lambda : static_cast<MT>(0);

          d2val_sum += hlambda * wlambda * grad_output;
        }
      }
      in[index] = static_cast<T>(d2val_sum);
    }
  } else [[unlikely]] {  // NOLINT
    for (; index < num_out; index += stride) {
      int64_t index_tmp = index;
      int64_t w2 = index_tmp % out_w;
      index_tmp /= out_w;
      int64_t h2 = index_tmp % out_h;
      int64_t nc = index_tmp / out_h;

      int64_t h1, y_id;
      MT h1lambda, h0lambda;
      MT src_y =
          static_cast<MT>(ratio_h * (h2 + align_type_value) - align_type_value);

      PreCalculatorForLinearInterpInputIndex(
          &h1, &y_id, &h1lambda, &h0lambda, src_y, in_h);
      int64_t w1, x_id;
      MT w1lambda, w0lambda;
      MT src_x =
          static_cast<MT>(ratio_w * (w2 + align_type_value) - align_type_value);
      PreCalculatorForLinearInterpInputIndex(
          &w1, &x_id, &w1lambda, &w0lambda, src_x, in_w);

      MT d2val = static_cast<MT>(out[index]);

      CudaAtomicAdd(in + GetInputIndex(nc, in_h, in_w, h1, w1),
                    static_cast<T>(h0lambda * w0lambda * d2val));
      CudaAtomicAdd(in + GetInputIndex(nc, in_h, in_w, h1, w1 + x_id),
                    static_cast<T>(h0lambda * w1lambda * d2val));
      CudaAtomicAdd(in + GetInputIndex(nc, in_h, in_w, h1 + y_id, w1),
                    static_cast<T>(h1lambda * w0lambda * d2val));
      CudaAtomicAdd(in + GetInputIndex(nc, in_h, in_w, h1 + y_id, w1 + x_id),
                    static_cast<T>(h1lambda * w1lambda * d2val));
    }
  }
}

template <typename T, typename MT>
__global__ void KeBilinearInterpBw(T* in,
                                   const int64_t in_h,
                                   const int64_t in_w,
                                   const T* __restrict__ out,
                                   const int64_t out_h,
                                   const int64_t out_w,
                                   const int64_t n,
                                   const int64_t out_chw,
                                   const int64_t num_channels,
                                   MT ratio_h,
                                   MT ratio_w,
                                   const bool align_corners,
                                   const int align_mode,
                                   funcs::FastDivModForInterpolate divmods) {
  int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  int64_t in_chw = in_h * in_w * num_channels;
  int64_t nthreads = static_cast<int64_t>(n) * out_chw;
  bool align_flag = (align_mode == 0 && !align_corners);

  for (; tid < nthreads; tid += stride) {
    auto out_id_divmod = divmods.output_w_div.Divmod(tid);
    int64_t out_id_h = out_id_divmod.val[0];
    int64_t out_id_w = out_id_divmod.val[1];

    int64_t channel_id = divmods.channels_div.Divmod(tid).val[1];
    auto outimg_id_divmod = divmods.output_wc_div.Divmod(out_id_w);
    int64_t out_img_idy = outimg_id_divmod.val[0];
    int64_t out_img_idx =
        divmods.channels_div.Divmod(outimg_id_divmod.val[1]).val[0];

    int64_t in_img_idx, in_img_idy, w_id, h_id;
    MT w1lambda, h1lambda, w2lambda, h2lambda;
    MT src_w = funcs::AreaPixelComputeSourceIndex<MT>(
        ratio_w, out_img_idx, !align_flag);
    MT src_h = funcs::AreaPixelComputeSourceIndex<MT>(
        ratio_h, out_img_idy, !align_flag);

    PreCalculatorForLinearInterpInputIndex(
        &in_img_idx, &w_id, &w1lambda, &w2lambda, src_w, in_w);
    PreCalculatorForLinearInterpInputIndex(
        &in_img_idy, &h_id, &h1lambda, &h2lambda, src_h, in_h);

    MT value = static_cast<MT>(out[tid]);
    T* in_pos = &in[out_id_h * in_chw + in_img_idy * in_w * num_channels +
                    in_img_idx * num_channels + channel_id];
    CudaAtomicAdd(&in_pos[0], static_cast<T>(h2lambda * w2lambda * value));
    CudaAtomicAdd(&in_pos[w_id * num_channels],
                  static_cast<T>(h2lambda * w1lambda * value));
    CudaAtomicAdd(&in_pos[h_id * in_w * num_channels],
                  static_cast<T>(h1lambda * w2lambda * value));
    CudaAtomicAdd(&in_pos[h_id * in_w * num_channels + w_id * num_channels],
                  static_cast<T>(h1lambda * w1lambda * value));
  }
}

template <typename T, typename MT>
__global__ void KeBicubicInterpBw(T* in,
                                  const size_t in_img_h,
                                  const size_t in_img_w,
                                  const size_t input_h,
                                  const size_t input_w,
                                  const T* out,
                                  const size_t out_img_h,
                                  const size_t out_img_w,
                                  const size_t output_h,
                                  const size_t output_w,
                                  const size_t num_channels,
                                  const MT ratio_h,
                                  const MT ratio_w,
                                  const bool align_corners,
                                  const DataLayout data_layout) {
  int64_t nthreads = output_h * output_w;
  int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;

  for (; tid < nthreads; tid += stride) {
    int64_t out_id_h = tid / output_w;
    int64_t out_id_w = tid % output_w;
    int64_t in_img_size = input_w / num_channels;
    int64_t out_img_size = output_w / num_channels;

    int64_t channel_id, out_img_idy, out_img_idx;
    if (data_layout == DataLayout::NCHW) {
      channel_id = out_id_w / out_img_size;
      out_img_idy = (out_id_w % out_img_size) / out_img_w;
      out_img_idx = tid % out_img_w;
    } else {
      out_img_idy = out_id_w / (out_img_w * num_channels);
      out_img_idx = out_id_w % (out_img_w * num_channels) / num_channels;
      channel_id = tid % num_channels;
    }

    MT in_img_idy = funcs::AreaPixelComputeSourceIndex<MT>(
        ratio_h, out_img_idy, align_corners);
    int64_t input_y = floorf(in_img_idy);

    const MT y_t = in_img_idy - input_y;
    MT in_img_idx = funcs::AreaPixelComputeSourceIndex<MT>(
        ratio_w, out_img_idx, align_corners);
    int64_t input_x = floorf(in_img_idx);
    const MT x_t = in_img_idx - input_x;

    MT x_coeffs[4];
    MT y_coeffs[4];

    funcs::GetCubicUpsampleCoefficients<MT>(x_coeffs, x_t);
    funcs::GetCubicUpsampleCoefficients<MT>(y_coeffs, y_t);

    const T* out_pos = &out[out_id_h * output_w + out_id_w];
    T* in_pos;

    for (int64_t i = 0; i < 4; i++) {
      for (int64_t j = 0; j < 4; j++) {
        int64_t access_y = max(min(static_cast<int64_t>(input_y - 1 + j),
                                   static_cast<int64_t>(in_img_h - 1)),
                               static_cast<int64_t>(0));
        int64_t access_x = max(min(static_cast<int64_t>(input_x - 1 + i),
                                   static_cast<int64_t>(in_img_w - 1)),
                               static_cast<int64_t>(0));
        if (data_layout == DataLayout::NCHW) {
          in_pos = &in[out_id_h * input_w + channel_id * in_img_size +
                       access_y * in_img_w + access_x];
        } else {
          in_pos = &in[out_id_h * input_w + access_y * in_img_w * num_channels +
                       access_x * num_channels + channel_id];
        }
        CudaAtomicAdd(&in_pos[0],
                      static_cast<T>(static_cast<MT>(out_pos[0]) * y_coeffs[j] *
                                     x_coeffs[i]));
      }
    }
  }
}

template <typename T, typename MT>
__global__ void KeTrilinearInterpBw(T* in,
                                    const size_t in_img_d,
                                    const size_t in_img_h,
                                    const size_t in_img_w,
                                    const size_t input_h,
                                    const size_t input_w,
                                    const T* out,
                                    const size_t out_img_d,
                                    const size_t out_img_h,
                                    const size_t out_img_w,
                                    const size_t output_h,
                                    const size_t output_w,
                                    const size_t num_channels,
                                    const MT ratio_d,
                                    const MT ratio_h,
                                    const MT ratio_w,
                                    const bool align_corners,
                                    const int align_mode,
                                    const DataLayout data_layout) {
  int64_t nthreads = output_h * output_w;
  int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  bool align_flag = (align_mode == 0 && !align_corners);
  for (; tid < nthreads; tid += stride) {
    int64_t out_id_h = tid / output_w;
    int64_t out_id_w = tid % output_w;
    int64_t in_img_size = input_w / num_channels;
    int64_t out_img_size = output_w / num_channels;

    int64_t channel_id, out_img_idt, out_img_idy, out_img_idx;
    if (data_layout == DataLayout::NCHW) {
      channel_id = out_id_w / out_img_size;
      out_img_idt = (out_id_w % out_img_size) / out_img_h / out_img_w;
      out_img_idy = ((out_id_w % out_img_size) / out_img_w) % out_img_h;
      out_img_idx = tid % out_img_w;
    } else {
      out_img_idt = out_id_w / (out_img_h * out_img_w * num_channels);
      out_img_idy = out_id_w % (out_img_h * out_img_w * num_channels) /
                    (out_img_w * num_channels);
      out_img_idx = out_id_w % (out_img_w * num_channels) / num_channels;
      channel_id = tid % num_channels;
    }

    int64_t in_img_idt, in_img_idy, in_img_idx, d_id, h_id, w_id;
    MT d1lambda, d2lambda, h1lambda, h2lambda, w1lambda, w2lambda;
    MT src_d = funcs::AreaPixelComputeSourceIndex<MT>(
        ratio_d, out_img_idt, !align_flag);
    MT src_h = funcs::AreaPixelComputeSourceIndex<MT>(
        ratio_h, out_img_idy, !align_flag);
    MT src_w = funcs::AreaPixelComputeSourceIndex<MT>(
        ratio_w, out_img_idx, !align_flag);
    PreCalculatorForLinearInterpInputIndex(
        &in_img_idt, &d_id, &d1lambda, &d2lambda, src_d, in_img_d);
    PreCalculatorForLinearInterpInputIndex(
        &in_img_idy, &h_id, &h1lambda, &h2lambda, src_h, in_img_h);
    PreCalculatorForLinearInterpInputIndex(
        &in_img_idx, &w_id, &w1lambda, &w2lambda, src_w, in_img_w);

    if (data_layout == DataLayout::NCHW) {
      int64_t in_pos1_idx =
          static_cast<int64_t>(out_id_h) * input_w +
          static_cast<int64_t>(channel_id) * in_img_size +
          (static_cast<int64_t>(in_img_idt) * in_img_h + in_img_idy) *
              in_img_w +
          in_img_idx;
      T* in_pos1 = &in[in_pos1_idx];

      int64_t in_pos2_idx =
          in_pos1_idx + static_cast<int64_t>(d_id) * in_img_h * in_img_w;
      T* in_pos2 = &in[in_pos2_idx];
      const MT grad = static_cast<MT>(out[out_id_h * output_w + out_id_w]);

      // trilinear interpolation grad
      CudaAtomicAdd(&in_pos1[0],
                    static_cast<T>(d2lambda * h2lambda * w2lambda * grad));
      CudaAtomicAdd(&in_pos1[w_id],
                    static_cast<T>(d2lambda * h2lambda * w1lambda * grad));
      CudaAtomicAdd(&in_pos1[h_id * in_img_w],
                    static_cast<T>(d2lambda * h1lambda * w2lambda * grad));
      CudaAtomicAdd(&in_pos1[h_id * in_img_w + w_id],
                    static_cast<T>(d2lambda * h1lambda * w1lambda * grad));
      CudaAtomicAdd(&in_pos2[0],
                    static_cast<T>(d1lambda * h2lambda * w2lambda * grad));
      CudaAtomicAdd(&in_pos2[w_id],
                    static_cast<T>(d1lambda * h2lambda * w1lambda * grad));
      CudaAtomicAdd(&in_pos2[h_id * in_img_w],
                    static_cast<T>(d1lambda * h1lambda * w2lambda * grad));
      CudaAtomicAdd(&in_pos2[h_id * in_img_w + w_id],
                    static_cast<T>(d1lambda * h1lambda * w1lambda * grad));
    } else {
      int64_t in_pos1_idx =
          static_cast<int64_t>(out_id_h) * input_w +
          static_cast<int64_t>(in_img_idt) * in_img_h * in_img_w *
              num_channels +
          static_cast<int64_t>(in_img_idy) * in_img_w * num_channels +
          static_cast<int64_t>(in_img_idx) * num_channels + channel_id;
      T* in_pos1 = &in[in_pos1_idx];
      int64_t in_pos2_idx = in_pos1_idx + static_cast<int64_t>(d_id) *
                                              in_img_h * in_img_w *
                                              num_channels;
      T* in_pos2 = &in[in_pos2_idx];

      const MT grad = static_cast<MT>(out[out_id_h * output_w + out_id_w]);

      // trilinear interpolation grad
      CudaAtomicAdd(&in_pos1[0],
                    static_cast<T>(d2lambda * h2lambda * w2lambda * grad));
      CudaAtomicAdd(&in_pos1[w_id * num_channels],
                    static_cast<T>(d2lambda * h2lambda * w1lambda * grad));
      CudaAtomicAdd(&in_pos1[h_id * in_img_w * num_channels],
                    static_cast<T>(d2lambda * h1lambda * w2lambda * grad));
      CudaAtomicAdd(
          &in_pos1[h_id * in_img_w * num_channels + w_id * num_channels],
          static_cast<T>(d2lambda * h1lambda * w1lambda * grad));
      CudaAtomicAdd(&in_pos2[0],
                    static_cast<T>(d1lambda * h2lambda * w2lambda * grad));
      CudaAtomicAdd(&in_pos2[w_id * num_channels],
                    static_cast<T>(d1lambda * h2lambda * w1lambda * grad));
      CudaAtomicAdd(&in_pos2[h_id * in_img_w * num_channels],
                    static_cast<T>(d1lambda * h1lambda * w2lambda * grad));
      CudaAtomicAdd(
          &in_pos2[h_id * in_img_w * num_channels + w_id * num_channels],
          static_cast<T>(d1lambda * h1lambda * w1lambda * grad));
    }
  }
}

template <typename T, typename MT>
__global__ void KeNearestNeighbor3DInterpBw(T* in,
                                            const size_t in_img_d,
                                            const size_t in_img_h,
                                            const size_t in_img_w,
                                            const size_t input_h,
                                            const size_t input_w,
                                            const T* out,
                                            const size_t out_img_d,
                                            const size_t out_img_h,
                                            const size_t out_img_w,
                                            const size_t output_h,
                                            const size_t output_w,
                                            const size_t num_channels,
                                            const MT ratio_d,
                                            const MT ratio_h,
                                            const MT ratio_w,
                                            const bool align_corners,
                                            const DataLayout data_layout) {
  int64_t nthreads = output_h * output_w;
  int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (; tid < nthreads; tid += stride) {
    int64_t out_id_h = tid / output_w;
    int64_t out_id_w = tid % output_w;
    int64_t in_img_size = input_w / num_channels;
    int64_t out_img_size = output_w / num_channels;

    int64_t channel_id, out_img_idt, out_img_idy, out_img_idx;
    if (data_layout == DataLayout::NCHW) {
      channel_id = out_id_w / out_img_size;
      out_img_idt = (out_id_w % out_img_size) / out_img_h / out_img_w;
      out_img_idy = ((out_id_w % out_img_size) / out_img_w) % out_img_h;
      out_img_idx = tid % out_img_w;
    } else {
      out_img_idt = out_id_w / (out_img_h * out_img_w * num_channels);
      out_img_idy = out_id_w % (out_img_h * out_img_w * num_channels) /
                    (out_img_w * num_channels);
      out_img_idx = out_id_w % (out_img_w * num_channels) / num_channels;
      channel_id = tid % num_channels;
    }

    int64_t in_img_idt = (align_corners)
                             ? static_cast<int>(ratio_d * out_img_idt + 0.5)
                             : static_cast<int>(ratio_d * out_img_idt);
    int64_t in_img_idy = (align_corners)
                             ? static_cast<int>(ratio_h * out_img_idy + 0.5)
                             : static_cast<int>(ratio_h * out_img_idy);
    int64_t in_img_idx = (align_corners)
                             ? static_cast<int>(ratio_w * out_img_idx + 0.5)
                             : static_cast<int>(ratio_w * out_img_idx);

    int64_t in_pos_idx;

    if (data_layout == DataLayout::NCHW) {
      in_pos_idx = static_cast<int64_t>(out_id_h) * input_w +
                   static_cast<int64_t>(channel_id) * in_img_size +
                   static_cast<int64_t>(in_img_idt) * in_img_h * in_img_w +
                   static_cast<int64_t>(in_img_idy) * in_img_w +
                   static_cast<int64_t>(in_img_idx);
    } else {
      in_pos_idx = static_cast<int64_t>(out_id_h) * input_w +
                   static_cast<int64_t>(in_img_idt) * in_img_h * in_img_w *
                       num_channels +
                   static_cast<int64_t>(in_img_idy) * in_img_w * num_channels +
                   static_cast<int64_t>(in_img_idx) * num_channels +
                   static_cast<int64_t>(channel_id);
    }

    T* in_pos = &in[in_pos_idx];
    const T out_pos = out[out_id_h * output_w + out_id_w];
    CudaAtomicAdd(in_pos, out_pos);
  }
}

// Helper function to compute weights for backward pass
template <typename T, typename MT, typename InterpFilter>
__device__ __forceinline__ void ComputeWeightsBw(
    T* wt_ptr,
    const MT scale,
    int interp_size,
    const InterpFilter& interp_filter,
    MT xmin_m_center,
    int xsize) {
  MT invscale = (scale >= 1.0) ? 1.0 / scale : 1.0;
  MT total_w = 0.0;
  int j = 0;
  for (j = 0; j < xsize; j++) {
    MT w = interp_filter((j + xmin_m_center + static_cast<MT>(0.5)) * invscale);
    wt_ptr[j] = static_cast<T>(w);
    total_w += w;
  }
  for (j = 0; j < xsize; j++) {
    if (total_w != 0.0) {
      wt_ptr[j] = static_cast<T>(static_cast<MT>(wt_ptr[j]) / total_w);
    }
  }
  for (; j < interp_size; j++) {
    wt_ptr[j] = static_cast<T>(0.0);
  }
}

template <typename T, typename MT, typename InterpFilter>
__global__ void KeInterpAABwNCHW(T* in_grad,
                                 const int64_t in_img_h,
                                 const int64_t in_img_w,
                                 const T* out_grad,
                                 const int64_t out_img_h,
                                 const int64_t out_img_w,
                                 const int64_t n,
                                 const int64_t c,
                                 const MT ratio_h,
                                 const MT ratio_w,
                                 const InterpFilter& interp_filter) {
  const int64_t out_img_idx =
      static_cast<int64_t>(threadIdx.x) + blockIdx.x * blockDim.x;
  const int64_t out_img_idy =
      static_cast<int64_t>(threadIdx.y) + blockIdx.y * blockDim.y;

  if (out_img_idx >= out_img_w || out_img_idy >= out_img_h) {
    return;
  }

  MT scale_h = ratio_h;
  MT scale_w = ratio_w;

  const MT support_h = (scale_h >= 1.0) ? (interp_filter.size * 0.5) * scale_h
                                        : interp_filter.size * 0.5;
  const MT support_w = (scale_w >= 1.0) ? (interp_filter.size * 0.5) * scale_w
                                        : interp_filter.size * 0.5;

  const int interp_height = static_cast<int>(ceilf(support_h)) * 2 + 1;
  const int interp_width = static_cast<int>(ceilf(support_w)) * 2 + 1;

  // Use shared memory for weights
  extern __shared__ int smem[];
  T* wx = reinterpret_cast<T*>(smem) + interp_width * threadIdx.x;
  T* wy = reinterpret_cast<T*>(smem) + interp_width * blockDim.x +
          interp_height * threadIdx.y;

  // Compute weights and kernel spans
  int xmin, xsize, ymin, ysize;
  MT xcenter, ycenter;
  ComputeWeightsSpan<MT>(
      out_img_idx, in_img_w, scale_w, support_w, &xmin, &xsize, &xcenter);
  ComputeWeightsSpan<MT>(
      out_img_idy, in_img_h, scale_h, support_h, &ymin, &ysize, &ycenter);

  if (threadIdx.y == 0) {
    ComputeWeightsBw<T, MT>(
        wx, scale_w, interp_width, interp_filter, xmin - xcenter, xsize);
  }

  if (threadIdx.x == 0) {
    ComputeWeightsBw<T, MT>(
        wy, scale_h, interp_height, interp_filter, ymin - ycenter, ysize);
  }

  __syncthreads();

  for (int64_t i = blockIdx.z; i < n * c; i += gridDim.z) {
    const MT grad_out =
        static_cast<MT>(out_grad[i * out_img_h * out_img_w +
                                 out_img_idy * out_img_w + out_img_idx]);

    // Backward pass: distribute gradient to input pixels according to weights
    for (int y = 0; y < ysize; y++) {
      const MT wy_val = static_cast<MT>(wy[y]);
      for (int x = 0; x < xsize; x++) {
        const MT wx_val = static_cast<MT>(wx[x]);
        const MT grad = grad_out * wy_val * wx_val;
        const int64_t in_idx =
            i * in_img_h * in_img_w + (ymin + y) * in_img_w + (xmin + x);
        CudaAtomicAdd(&in_grad[in_idx], static_cast<T>(grad));
      }
    }
  }
}

template <typename T, typename MT, typename InterpFilter>
__global__ void KeInterpAABwNHWC(T* in_grad,
                                 const int64_t in_img_h,
                                 const int64_t in_img_w,
                                 const T* out_grad,
                                 const int64_t out_img_h,
                                 const int64_t out_img_w,
                                 const int64_t n,
                                 const int64_t c,
                                 const MT ratio_h,
                                 const MT ratio_w,
                                 const InterpFilter& interp_filter) {
  const int64_t out_img_idx =
      static_cast<int64_t>(threadIdx.x) + blockIdx.x * blockDim.x;
  const int64_t out_img_idy =
      static_cast<int64_t>(threadIdx.y) + blockIdx.y * blockDim.y;

  if (out_img_idx >= out_img_w || out_img_idy >= out_img_h) {
    return;
  }

  MT scale_h = ratio_h;
  MT scale_w = ratio_w;

  const MT support_h = (scale_h >= 1.0) ? (interp_filter.size * 0.5) * scale_h
                                        : interp_filter.size * 0.5;
  const MT support_w = (scale_w >= 1.0) ? (interp_filter.size * 0.5) * scale_w
                                        : interp_filter.size * 0.5;

  const int interp_height = static_cast<int>(ceilf(support_h)) * 2 + 1;
  const int interp_width = static_cast<int>(ceilf(support_w)) * 2 + 1;

  // Use shared memory for weights
  extern __shared__ int smem[];
  T* wx = reinterpret_cast<T*>(smem) + interp_width * threadIdx.x;
  T* wy = reinterpret_cast<T*>(smem) + interp_width * blockDim.x +
          interp_height * threadIdx.y;

  // Compute weights and kernel spans
  int xmin, xsize, ymin, ysize;
  MT xcenter, ycenter;
  ComputeWeightsSpan<MT>(
      out_img_idx, in_img_w, scale_w, support_w, &xmin, &xsize, &xcenter);
  ComputeWeightsSpan<MT>(
      out_img_idy, in_img_h, scale_h, support_h, &ymin, &ysize, &ycenter);

  if (threadIdx.y == 0) {
    ComputeWeightsBw<T, MT>(
        wx, scale_w, interp_width, interp_filter, xmin - xcenter, xsize);
  }

  if (threadIdx.x == 0) {
    ComputeWeightsBw<T, MT>(
        wy, scale_h, interp_height, interp_filter, ymin - ycenter, ysize);
  }

  __syncthreads();

  // Process each batch
  for (int64_t i = blockIdx.z; i < n; i += gridDim.z) {
    for (int64_t ch = 0; ch < c; ch++) {
      const MT grad_out =
          static_cast<MT>(out_grad[(i * out_img_h * out_img_w +
                                    out_img_idy * out_img_w + out_img_idx) *
                                       c +
                                   ch]);

      // Backward pass: distribute gradient to input pixels according to weights
      for (int y = 0; y < ysize; y++) {
        const MT wy_val = static_cast<MT>(wy[y]);
        for (int x = 0; x < xsize; x++) {
          const MT wx_val = static_cast<MT>(wx[x]);
          const MT grad = grad_out * wy_val * wx_val;
          const int64_t in_idx =
              (i * in_img_h * in_img_w + (ymin + y) * in_img_w + (xmin + x)) *
                  c +
              ch;
          CudaAtomicAdd(&in_grad[in_idx], static_cast<T>(grad));
        }
      }
    }
  }
}

// No shared memory version of AA interpolation backward kernel for large ratio
// values. Each thread computes weights on-the-fly without using shared memory
template <typename T, typename MT, typename InterpFilter>
__global__ void KeInterpAABwNCHWNoSharedMem(T* in_grad,
                                            const int64_t in_img_h,
                                            const int64_t in_img_w,
                                            const T* out_grad,
                                            const int64_t out_img_h,
                                            const int64_t out_img_w,
                                            const int64_t n,
                                            const int64_t c,
                                            const MT ratio_h,
                                            const MT ratio_w,
                                            const InterpFilter& interp_filter) {
  const int64_t out_img_idx =
      static_cast<int64_t>(threadIdx.x) + blockIdx.x * blockDim.x;
  const int64_t out_img_idy =
      static_cast<int64_t>(threadIdx.y) + blockIdx.y * blockDim.y;

  if (out_img_idx >= out_img_w || out_img_idy >= out_img_h) {
    return;
  }

  MT scale_h = ratio_h;
  MT scale_w = ratio_w;

  const MT support_h = (scale_h >= 1.0) ? (interp_filter.size * 0.5) * scale_h
                                        : interp_filter.size * 0.5;
  const MT support_w = (scale_w >= 1.0) ? (interp_filter.size * 0.5) * scale_w
                                        : interp_filter.size * 0.5;

  // Compute weights span
  int xmin, xsize, ymin, ysize;
  MT xcenter, ycenter;
  ComputeWeightsSpan<MT>(
      out_img_idx, in_img_w, scale_w, support_w, &xmin, &xsize, &xcenter);
  ComputeWeightsSpan<MT>(
      out_img_idy, in_img_h, scale_h, support_h, &ymin, &ysize, &ycenter);

  // Compute weight normalization factors
  MT total_wx =
      ComputeWeightSum<MT>(scale_w, interp_filter, xmin - xcenter, xsize);
  MT total_wy =
      ComputeWeightSum<MT>(scale_h, interp_filter, ymin - ycenter, ysize);

  for (int64_t i = blockIdx.z; i < n * c; i += gridDim.z) {
    const MT grad_out =
        static_cast<MT>(out_grad[i * out_img_h * out_img_w +
                                 out_img_idy * out_img_w + out_img_idx]);

    // Backward pass: distribute gradient to input pixels
    for (int y = 0; y < ysize; y++) {
      MT wy_val = ComputeSingleWeightBwNormalized<MT>(
          scale_h, interp_filter, ymin - ycenter, y, total_wy);
      for (int x = 0; x < xsize; x++) {
        MT wx_val = ComputeSingleWeightBwNormalized<MT>(
            scale_w, interp_filter, xmin - xcenter, x, total_wx);
        const MT grad = grad_out * wy_val * wx_val;
        const int64_t in_idx =
            i * in_img_h * in_img_w + (ymin + y) * in_img_w + (xmin + x);
        CudaAtomicAdd(&in_grad[in_idx], static_cast<T>(grad));
      }
    }
  }
}

template <typename T, typename MT, typename InterpFilter>
__global__ void KeInterpAABwNHWCNoSharedMem(T* in_grad,
                                            const int64_t in_img_h,
                                            const int64_t in_img_w,
                                            const T* out_grad,
                                            const int64_t out_img_h,
                                            const int64_t out_img_w,
                                            const int64_t n,
                                            const int64_t c,
                                            const MT ratio_h,
                                            const MT ratio_w,
                                            const InterpFilter& interp_filter) {
  const int64_t out_img_idx =
      static_cast<int64_t>(threadIdx.x) + blockIdx.x * blockDim.x;
  const int64_t out_img_idy =
      static_cast<int64_t>(threadIdx.y) + blockIdx.y * blockDim.y;

  if (out_img_idx >= out_img_w || out_img_idy >= out_img_h) {
    return;
  }

  MT scale_h = ratio_h;
  MT scale_w = ratio_w;

  const MT support_h = (scale_h >= 1.0) ? (interp_filter.size * 0.5) * scale_h
                                        : interp_filter.size * 0.5;
  const MT support_w = (scale_w >= 1.0) ? (interp_filter.size * 0.5) * scale_w
                                        : interp_filter.size * 0.5;

  // Compute weights span
  int xmin, xsize, ymin, ysize;
  MT xcenter, ycenter;
  ComputeWeightsSpan<MT>(
      out_img_idx, in_img_w, scale_w, support_w, &xmin, &xsize, &xcenter);
  ComputeWeightsSpan<MT>(
      out_img_idy, in_img_h, scale_h, support_h, &ymin, &ysize, &ycenter);

  // Compute weight normalization factors
  MT total_wx =
      ComputeWeightSum<MT>(scale_w, interp_filter, xmin - xcenter, xsize);
  MT total_wy =
      ComputeWeightSum<MT>(scale_h, interp_filter, ymin - ycenter, ysize);

  for (int64_t i = blockIdx.z; i < n; i += gridDim.z) {
    for (int64_t ch = 0; ch < c; ch++) {
      const MT grad_out =
          static_cast<MT>(out_grad[(i * out_img_h * out_img_w +
                                    out_img_idy * out_img_w + out_img_idx) *
                                       c +
                                   ch]);

      // Backward pass: distribute gradient to input pixels
      for (int y = 0; y < ysize; y++) {
        MT wy_val = ComputeSingleWeightBwNormalized<MT>(
            scale_h, interp_filter, ymin - ycenter, y, total_wy);
        for (int x = 0; x < xsize; x++) {
          MT wx_val = ComputeSingleWeightBwNormalized<MT>(
              scale_w, interp_filter, xmin - xcenter, x, total_wx);
          const MT grad = grad_out * wy_val * wx_val;
          const int64_t in_idx =
              (i * in_img_h * in_img_w + (ymin + y) * in_img_w + (xmin + x)) *
                  c +
              ch;
          CudaAtomicAdd(&in_grad[in_idx], static_cast<T>(grad));
        }
      }
    }
  }
}

template <typename T, typename Context>
static void Interpolate1DCUDABwd(
    const Context& dev_ctx,
    const DenseTensor& input,
    const optional<DenseTensor>& out_size,
    const optional<std::vector<const DenseTensor*>>& size_tensor,
    const optional<DenseTensor>& scale_tensor,
    const DenseTensor& output_grad,
    const std::string& data_layout_str,
    int out_w,
    const std::vector<double>& scale,
    const std::string& interp_method,
    bool align_corners,
    int align_mode,
    DenseTensor* input_grad) {
  const DataLayout data_layout = StringToDataLayout(data_layout_str);
  int64_t n, c, in_d, in_h, in_w;
  funcs::ExtractNCDWH(input.dims(), data_layout, &n, &c, &in_d, &in_h, &in_w);

  double scale_w = -1;
  if (scale_tensor) {
    auto scale_data =
        funcs::get_new_data_from_tensor<float>(scale_tensor.get_ptr());
    scale_w = scale_data[0];
    PADDLE_ENFORCE_EQ(
        scale_w > 0,
        true,
        errors::InvalidArgument(
            "The scale_w in input 'Scale' Tensor of Operator(interpolate) "
            "should be greater than 0, but received value is %d.",
            scale_w));
  } else {
    if (scale.size() > 0) {
      scale_w = scale[0];

      PADDLE_ENFORCE_EQ(
          scale_w > 0,
          true,
          errors::InvalidArgument(
              "The scale_w in Attr(scale) of Operator(interpolate) "
              "should be greater than 0, but received value is %d.",
              scale_w));
    }
  }
  if (scale_w > 0.) {
    out_w = static_cast<int>(in_w * scale_w);
  }

  if (out_size) {
    DenseTensor sizes;
    Copy(dev_ctx, *out_size, CPUPlace(), true, &sizes);

    auto size_data = sizes.data<int>();
    out_w = size_data[0];
  }
  if (size_tensor && size_tensor->size() > 0) {
    // have size tensor
    auto new_size = funcs::get_new_shape(size_tensor.get());
    out_w = new_size[0];
  }

  auto* output_grad_data = output_grad.data<T>();
  DDim dim_grad;
  if (data_layout == DataLayout::NCHW) {
    dim_grad = {n, c, in_w};
  } else {
    dim_grad = {n, in_w, c};
  }
  input_grad->Resize(dim_grad);
  auto* input_grad_data = dev_ctx.template Alloc<T>(input_grad);

  funcs::SetConstant<Context, T> zero;
  zero(dev_ctx, input_grad, static_cast<T>(0.0));

  if (in_w == out_w) {
    Copy(dev_ctx, output_grad, dev_ctx.GetPlace(), false, input_grad);
    return;
  }

  using MT = typename MPTypeTrait<T>::Type;
  MT ratio_w =
      funcs::AreaPixelComputeScale<MT>(in_w, out_w, align_corners, scale_w);
  int64_t in_cw = c * in_w;
  int64_t out_cw = c * out_w;
  auto pixelNum = n * out_cw;

  backends::gpu::GpuLaunchConfig config =
      backends::gpu::GetGpuLaunchConfig1D(dev_ctx, pixelNum);

  if ("linear" == interp_method) {
    KeLinearInterpBw<T><<<config.block_per_grid,
                          config.thread_per_block,
                          0,
                          dev_ctx.stream()>>>(input_grad_data,
                                              in_w,
                                              in_cw,
                                              output_grad_data,
                                              out_w,
                                              n,
                                              out_cw,
                                              c,
                                              ratio_w,
                                              align_corners,
                                              align_mode,
                                              data_layout);
  }
}

template <typename T, typename Context>
static void Interpolate2DCUDABwd(
    const Context& dev_ctx,
    const DenseTensor& input,
    const optional<DenseTensor>& out_size,
    const optional<std::vector<const DenseTensor*>>& size_tensor,
    const optional<DenseTensor>& scale_tensor,
    const DenseTensor& output_grad,
    const std::string& data_layout_str,
    int64_t out_h,
    int64_t out_w,
    const std::vector<double>& scale,
    const std::string& interp_method,
    bool align_corners,
    int align_mode,
    DenseTensor* input_grad) {
  const DataLayout data_layout = StringToDataLayout(data_layout_str);
  int64_t n, c, in_d, in_h, in_w;
  funcs::ExtractNCDWH(input.dims(), data_layout, &n, &c, &in_d, &in_h, &in_w);

  double scale_h = -1;
  double scale_w = -1;
  if (scale_tensor) {
    auto scale_data =
        funcs::get_new_data_from_tensor<float>(scale_tensor.get_ptr());
    if (scale_data.size() > 1) {
      scale_h = scale_data[0];
      scale_w = scale_data[1];
    } else {
      scale_h = scale_data[0];
      scale_w = scale_data[0];
    }

    PADDLE_ENFORCE_EQ(
        scale_w > 0,
        true,
        errors::InvalidArgument(
            "The scale_w in input 'Scale' Tensor of Operator(interpolate) "
            "should be greater than 0, but received value is %d.",
            scale_w));
    PADDLE_ENFORCE_EQ(
        scale_h > 0,
        true,
        errors::InvalidArgument(
            "The scale_h in input 'Scale' Tensor of Operator(interpolate) "
            "should be greater than 0, but received value is %d.",
            scale_h));
  } else {
    if (scale.size() > 1) {
      scale_w = scale[1];
      scale_h = scale[0];

      PADDLE_ENFORCE_EQ(
          scale_w > 0,
          true,
          errors::InvalidArgument(
              "The scale_w in Attr(scale) of Operator(interpolate) "
              "should be greater than 0, but received value is %d.",
              scale_w));
      PADDLE_ENFORCE_EQ(
          scale_h > 0,
          true,
          errors::InvalidArgument(
              "The scale_h in Attr(scale) of Operator(interpolate) "
              "should be greater than 0, but received value is %d.",
              scale_h));
    }
  }
  if (scale_w > 0. && scale_h > 0.) {
    out_h = static_cast<int>(in_h * scale_h);
    out_w = static_cast<int>(in_w * scale_w);
  }

  if (out_size) {
    DenseTensor sizes;
    Copy(dev_ctx, *out_size, CPUPlace(), true, &sizes);
    auto size_data = sizes.data<int>();
    out_h = size_data[0];
    out_w = size_data[1];
  }
  if (size_tensor && size_tensor->size() > 0) {
    // have size tensor
    auto new_size = funcs::get_new_shape(size_tensor.get());
    out_h = new_size[0];
    out_w = new_size[1];
  }

  auto* output_grad_data = output_grad.data<T>();
  DDim dim_grad;
  if (data_layout == DataLayout::NCHW) {
    dim_grad = {n, c, in_h, in_w};
  } else {
    dim_grad = {n, in_h, in_w, c};
  }
  input_grad->Resize(dim_grad);
  auto* input_grad_data = dev_ctx.template Alloc<T>(input_grad);
  funcs::SetConstant<Context, T> zero;
  zero(dev_ctx, input_grad, static_cast<T>(0.0));

#ifdef PADDLE_WITH_CUDA
  // Without a scale, coordinates are derived from output dimensions. This
  // includes explicit size and scale_factor + recompute_scale_factor=True,
  // which the Python API converts to output dimensions before dispatch.
  // With a scale, torch maps coordinates by 1 / scale even if the output size
  // equals the input size. Paddle may also combine a scale with an overriding
  // output size, which torch cannot express; that keeps the original kernel.
  if constexpr (std::is_same<T, float>::value ||
                std::is_same<T, phi::float16>::value ||
                std::is_same<T, phi::bfloat16>::value) {
    const bool has_scale = scale_tensor || !scale.empty();
    const bool has_size = out_size || (size_tensor && size_tensor->size() > 0);
    if (FLAGS_use_accuracy_compatible_kernel && interp_method == "bilinear" &&
        funcs::UseAccuracyCompatibleKernel(align_corners,
                                           align_mode,
                                           has_scale,
                                           has_size,
                                           in_h != out_h || in_w != out_w)) {
      funcs::bilinear_compat::LaunchBackward(output_grad_data,
                                             input_grad_data,
                                             n * c * in_h * in_w,
                                             in_h,
                                             in_w,
                                             out_h,
                                             out_w,
                                             c,
                                             data_layout != DataLayout::NCHW,
                                             align_corners,
                                             scale_h,
                                             scale_w,
                                             dev_ctx.stream());
      return;
    }
  }
#endif

  if (in_h == out_h && in_w == out_w) {
    Copy(dev_ctx, output_grad, dev_ctx.GetPlace(), false, input_grad);
    return;
  }

  using MT = typename std::conditional_t<std::is_integral<T>::value,
                                         float,
                                         typename MPTypeTrait<T>::Type>;
  MT ratio_h =
      funcs::AreaPixelComputeScale<MT>(in_h, out_h, align_corners, scale_h);
  MT ratio_w =
      funcs::AreaPixelComputeScale<MT>(in_w, out_w, align_corners, scale_w);

  int64_t in_hw = in_h * in_w;
  int64_t out_hw = out_h * out_w;
  int64_t in_chw = c * in_hw;
  int64_t out_chw = c * out_hw;
  auto pixelNum = n * out_chw;

  backends::gpu::GpuLaunchConfig config =
      backends::gpu::GetGpuLaunchConfig1D(dev_ctx, pixelNum);

  if ("nearest" == interp_method) {
    if (data_layout == DataLayout::NCHW) {
      if constexpr (std::is_same<T, float>::value) {

        // The original FP32 mapping must represent every output index exactly.
        constexpr int64_t kMaxExactFloatIndex = int64_t{1} << 24;
        if (FLAGS_cudnn_deterministic && !align_corners &&
            ratio_h == 0.5f &&
            ratio_w == 0.5f &&
            out_h <= kMaxExactFloatIndex && out_w <= kMaxExactFloatIndex &&
            out_h == 2 * static_cast<int64_t>(in_h) &&
            out_w == 2 * static_cast<int64_t>(in_w) &&
            input_grad->numel() > 0) {
          const int64_t input_size = input_grad->numel();
          const auto input_config =
              backends::gpu::GetGpuLaunchConfig1D(dev_ctx, input_size);
          KeNearestNeighborInterp2xNCHWBw<<<input_config.block_per_grid,
                                           input_config.thread_per_block,
                                           0,
                                           dev_ctx.stream()>>>(
              output_grad_data, in_h, in_w, out_w, input_size, input_grad_data);
          return;
        }
      }
      // get launch 3D config
      int64_t nc = n * c;
      backends::gpu::GpuLaunchConfig config_3d =
          backends::gpu::GetGpuLaunchConfig3D(dev_ctx, nc, out_h, out_w);
      int64_t input_size = nc * in_h * in_w;
      int64_t output_size = nc * out_h * out_w;
      int64_t nc_stride = static_cast<int64_t>(config_3d.thread_per_block.z) *
                          config_3d.block_per_grid.z;
      int64_t nc_peak = nc - 1 + nc_stride;

      if (input_size > std::numeric_limits<int>::max() ||
          output_size > std::numeric_limits<int>::max() ||
          nc_peak > std::numeric_limits<int>::max()) {
        KeNearestNeighborInterpNCHWBw<T, MT, int64_t>
            <<<config_3d.block_per_grid,
               config_3d.thread_per_block,
               0,
               dev_ctx.stream()>>>(input_grad_data,
                                   in_h,
                                   in_w,
                                   output_grad_data,
                                   out_h,
                                   out_w,
                                   nc,
                                   ratio_h,
                                   ratio_w,
                                   align_corners);
      } else {
        KeNearestNeighborInterpNCHWBw<T, MT, int>
            <<<config_3d.block_per_grid,
               config_3d.thread_per_block,
               0,
               dev_ctx.stream()>>>(input_grad_data,
                                   in_h,
                                   in_w,
                                   output_grad_data,
                                   out_h,
                                   out_w,
                                   nc,
                                   ratio_h,
                                   ratio_w,
                                   align_corners);
      }
    } else {
      int64_t cw = c * out_w;
      auto interp_divmods = funcs::FastDivModForInterpolate(c, out_chw, cw);
      KeNearestNeighborInterpBw<T><<<config.block_per_grid,
                                     config.thread_per_block,
                                     0,
                                     dev_ctx.stream()>>>(input_grad_data,
                                                         in_h,
                                                         in_w,
                                                         n,
                                                         in_chw,
                                                         output_grad_data,
                                                         out_h,
                                                         out_w,
                                                         n,
                                                         out_chw,
                                                         c,
                                                         ratio_h,
                                                         ratio_w,
                                                         align_corners,
                                                         interp_divmods);
    }
  } else if ("bilinear" == interp_method) {
    bool is_nchw = (data_layout == DataLayout::NCHW) ? true : false;
    bool optimize_flag = false;
#ifndef __HIPCC__
    optimize_flag = (in_h < (out_h >> 6) && in_w < (out_w >> 6))
                        ? true
                        : ((in_h == 1 && in_w == 1) ? true : false);
#endif
    if (optimize_flag & is_nchw) {
      // One block per segment of an output row; see the kernel comment.
      const int64_t nc = static_cast<int64_t>(n) * c;
      const int threads = static_cast<int>(std::min<int64_t>(
          256, backends::gpu::RoundToNextHighPowOfTwo(out_w, 32)));
      const dim3 grid(
          static_cast<unsigned>(backends::gpu::DivUp<int64_t>(out_w, threads)),
          static_cast<unsigned>(std::min<int64_t>(nc * out_h, 65535)));
      KeBilinearInterpBwShareMemory<T>
          <<<grid, threads, 0, dev_ctx.stream()>>>(input_grad_data,
                                                   in_h,
                                                   in_w,
                                                   output_grad_data,
                                                   out_h,
                                                   out_w,
                                                   nc,
                                                   ratio_h,
                                                   ratio_w,
                                                   align_corners,
                                                   align_mode);
    } else if (!optimize_flag & is_nchw) {
      const int64_t num_kernels = static_cast<int64_t>(n) * c * out_h * out_w;
      const int num_threads = std::min(dev_ctx.GetMaxThreadsPerBlock(), 1024);
      KeBilinearInterpNCHWBw<T>
          <<<backends::gpu::DivUp(num_kernels,
                                  static_cast<int64_t>(num_threads)),
             num_threads,
             0,
             dev_ctx.stream()>>>(input_grad_data,
                                 in_h,
                                 in_w,
                                 out_h,
                                 out_w,
                                 n,
                                 c,
                                 ratio_h,
                                 ratio_w,
                                 output_grad_data,
                                 align_corners,
                                 align_mode);
    } else {
      int64_t cw = c * out_w;
      auto interp_divmods = funcs::FastDivModForInterpolate(c, out_chw, cw);
      KeBilinearInterpBw<T><<<config.block_per_grid,
                              config.thread_per_block,
                              0,
                              dev_ctx.stream()>>>(input_grad_data,
                                                  in_h,
                                                  in_w,
                                                  output_grad_data,
                                                  out_h,
                                                  out_w,
                                                  n,
                                                  out_chw,
                                                  c,
                                                  ratio_h,
                                                  ratio_w,
                                                  align_corners,
                                                  align_mode,
                                                  interp_divmods);
    }
  } else if ("bicubic" == interp_method) {
    constexpr int thread_per_block = 512;
    KeBicubicInterpBw<T>
        <<<config.block_per_grid, thread_per_block, 0, dev_ctx.stream()>>>(
            input_grad_data,
            in_h,
            in_w,
            n,
            in_chw,
            output_grad_data,
            out_h,
            out_w,
            n,
            out_chw,
            c,
            ratio_h,
            ratio_w,
            align_corners,
            data_layout);
  }
}

template <typename T, typename Context>
static void InterpolateAA2DCUDABwd(
    const Context& dev_ctx,
    const DenseTensor& input,
    const optional<DenseTensor>& out_size,
    const optional<std::vector<const DenseTensor*>>& size_tensor,
    const optional<DenseTensor>& scale_tensor,
    const DenseTensor& output_grad,
    const std::string& data_layout_str,
    int out_h,
    int out_w,
    const std::vector<double>& scale,
    const std::string& interp_method,
    bool align_corners,
    int align_mode,
    DenseTensor* input_grad) {
  if (input_grad && input_grad->numel() == 0) {
    dev_ctx.template Alloc<T>(input_grad);
    return;
  }
  const DataLayout data_layout = StringToDataLayout(data_layout_str);
  int64_t n, c, in_d, in_h, in_w;
  funcs::ExtractNCDWH(input.dims(), data_layout, &n, &c, &in_d, &in_h, &in_w);

  double scale_h = -1;
  double scale_w = -1;
  if (size_tensor && size_tensor->size() > 0) {
    // have size tensor
    auto new_size = funcs::get_new_shape(size_tensor.get());
    out_h = new_size[0];
    out_w = new_size[1];
  } else {
    if (scale_tensor) {
      auto scale_data =
          funcs::get_new_data_from_tensor<float>(scale_tensor.get_ptr());
      if (scale_data.size() > 1) {
        scale_h = scale_data[0];
        scale_w = scale_data[1];
      } else {
        scale_h = scale_data[0];
        scale_w = scale_data[0];
      }

      PADDLE_ENFORCE_EQ(
          scale_w > 0,
          true,
          errors::InvalidArgument(
              "The scale_w in input 'Scale' Tensor of Operator(interpolate) "
              "should be greater than 0, but received value is %d.",
              scale_w));
      PADDLE_ENFORCE_EQ(
          scale_h > 0,
          true,
          errors::InvalidArgument(
              "The scale_h in input 'Scale' Tensor of Operator(interpolate) "
              "should be greater than 0, but received value is %d.",
              scale_h));
    } else {
      if (scale.size() > 1) {
        scale_w = scale[1];
        scale_h = scale[0];

        PADDLE_ENFORCE_EQ(
            scale_w > 0,
            true,
            errors::InvalidArgument(
                "The scale_w in Attr(scale) of Operator(interpolate) "
                "should be greater than 0, but received value is %d.",
                scale_w));
        PADDLE_ENFORCE_EQ(
            scale_h > 0,
            true,
            errors::InvalidArgument(
                "The scale_h in Attr(scale) of Operator(interpolate) "
                "should be greater than 0, but received value is %d.",
                scale_h));
      }
    }
    if (scale_w > 0. && scale_h > 0.) {
      out_h = static_cast<int>(in_h * scale_h);
      out_w = static_cast<int>(in_w * scale_w);
    }
    if (out_size) {
      DenseTensor sizes;
      Copy(dev_ctx, *out_size, CPUPlace(), true, &sizes);
      auto size_data = sizes.data<int>();
      out_h = size_data[0];
      out_w = size_data[1];
    }
  }

  auto* output_grad_data = output_grad.data<T>();
  DDim dim_grad;
  if (data_layout == DataLayout::NCHW) {
    dim_grad = {n, c, in_h, in_w};
  } else {
    dim_grad = {n, in_h, in_w, c};
  }
  input_grad->Resize(dim_grad);
  auto* input_grad_data = dev_ctx.template Alloc<T>(input_grad);
  funcs::SetConstant<Context, T> zero;
  zero(dev_ctx, input_grad, static_cast<T>(0.0));

  if (in_h == out_h && in_w == out_w) {
    Copy(dev_ctx, output_grad, dev_ctx.GetPlace(), false, input_grad);
    return;
  }

  using MT = typename std::conditional_t<std::is_integral<T>::value,
                                         float,
                                         typename MPTypeTrait<T>::Type>;
  MT ratio_h =
      funcs::AreaPixelComputeScale<MT>(in_h, out_h, align_corners, scale_h);
  MT ratio_w =
      funcs::AreaPixelComputeScale<MT>(in_w, out_w, align_corners, scale_w);

  int64_t nc = static_cast<int64_t>(n) * c;

  // Lambda to launch AA interpolation backward kernel
  auto launch_aa_bw_kernel = [&](auto filter) {
    int device_id = dev_ctx.GetPlace().GetDeviceId();
    auto& gpu_props = backends::gpu::GetDeviceProperties(device_id);

    // Use AAInterpLaunchConfig to compute block/grid dimensions with dynamic
    // adjustment for shared memory limits
    funcs::antialias::AAInterpLaunchConfig launch_config(
        out_h,
        out_w,
        nc,
        ratio_h,
        ratio_w,
        decltype(filter)::size,
        sizeof(T),
        gpu_props.sharedMemPerBlock,
        gpu_props.maxGridSize[2],
        static_cast<int>(gpu_props.warpSize),
        false /* no buffer needed for backward */);

    dim3 block(launch_config.block_x, launch_config.block_y);
    dim3 grid(launch_config.grid_x, launch_config.grid_y, launch_config.grid_z);

    // Check if shared memory is sufficient, otherwise use no-shared-mem kernel
    if (launch_config.IsValid(gpu_props.sharedMemPerBlock)) {
      // Use shared memory optimized kernel
      if (data_layout == DataLayout::NCHW) {
        KeInterpAABwNCHW<T>
            <<<grid, block, launch_config.shmem_size, dev_ctx.stream()>>>(
                input_grad_data,
                in_h,
                in_w,
                output_grad_data,
                out_h,
                out_w,
                n,
                c,
                ratio_h,
                ratio_w,
                filter);
      } else {
        KeInterpAABwNHWC<T>
            <<<grid, block, launch_config.shmem_size, dev_ctx.stream()>>>(
                input_grad_data,
                in_h,
                in_w,
                output_grad_data,
                out_h,
                out_w,
                n,
                c,
                ratio_h,
                ratio_w,
                filter);
      }
    } else {
      // Shared memory insufficient, use on-the-fly weight computation kernel
      // Use simpler block/grid config without shared memory constraints
      int block_x = std::min(static_cast<int>(gpu_props.warpSize), 32);
      int block_y = std::min(256 / block_x, 8);
      int grid_x = (out_w + block_x - 1) / block_x;
      int grid_y = (out_h + block_y - 1) / block_y;
      int grid_z = std::min(static_cast<int>(nc),
                            static_cast<int>(gpu_props.maxGridSize[2]));
      dim3 block_noshmem(block_x, block_y);
      dim3 grid_noshmem(grid_x, grid_y, grid_z);

      if (data_layout == DataLayout::NCHW) {
        KeInterpAABwNCHWNoSharedMem<T>
            <<<grid_noshmem, block_noshmem, 0, dev_ctx.stream()>>>(
                input_grad_data,
                in_h,
                in_w,
                output_grad_data,
                out_h,
                out_w,
                n,
                c,
                ratio_h,
                ratio_w,
                filter);
      } else {
        KeInterpAABwNHWCNoSharedMem<T>
            <<<grid_noshmem, block_noshmem, 0, dev_ctx.stream()>>>(
                input_grad_data,
                in_h,
                in_w,
                output_grad_data,
                out_h,
                out_w,
                n,
                c,
                ratio_h,
                ratio_w,
                filter);
      }
    }
  };

  if ("bilinear" == interp_method) {
    launch_aa_bw_kernel(funcs::antialias::BilinearFilterFunctor{});
  } else if ("bicubic" == interp_method) {
    launch_aa_bw_kernel(funcs::antialias::BicubicFilterFunctor{});
  }
}

template <typename T, typename Context>
static void Interpolate3DCUDABwd(
    const Context& dev_ctx,
    const DenseTensor& input,
    const optional<DenseTensor>& out_size,
    const optional<std::vector<const DenseTensor*>>& size_tensor,
    const optional<DenseTensor>& scale_tensor,
    const DenseTensor& output_grad,
    const std::string& data_layout_str,
    int out_d,
    int out_h,
    int out_w,
    const std::vector<double>& scale,
    const std::string& interp_method,
    bool align_corners,
    int align_mode,
    DenseTensor* input_grad) {
  const DataLayout data_layout = StringToDataLayout(data_layout_str);
  int64_t n, c, in_d, in_h, in_w;
  funcs::ExtractNCDWH(input.dims(), data_layout, &n, &c, &in_d, &in_h, &in_w);

  double scale_d = -1;
  double scale_h = -1;
  double scale_w = -1;
  if (scale_tensor) {
    auto scale_data =
        funcs::get_new_data_from_tensor<float>(scale_tensor.get_ptr());
    if (scale_data.size() > 2) {
      scale_d = scale_data[0];
      scale_h = scale_data[1];
      scale_w = scale_data[2];
    } else {
      scale_d = scale_data[0];
      scale_h = scale_data[0];
      scale_w = scale_data[0];
    }
    PADDLE_ENFORCE_EQ(
        scale_w > 0,
        true,
        errors::InvalidArgument(
            "The scale_w in input 'Scale' Tensor of Operator(interpolate) "
            "should be greater than 0, but received value is %d.",
            scale_w));
    PADDLE_ENFORCE_EQ(
        scale_h > 0,
        true,
        errors::InvalidArgument(
            "The scale_h in input 'Scale' Tensor of Operator(interpolate) "
            "should be greater than 0, but received value is %d.",
            scale_h));
    PADDLE_ENFORCE_EQ(
        scale_d > 0,
        true,
        errors::InvalidArgument(
            "The scale_d in input 'Scale' Tensor of Operator(interpolate) "
            "should be greater than 0, but received value is %d.",
            scale_d));
  } else {
    if (scale.size() > 2) {
      scale_d = scale[0];
      scale_h = scale[1];
      scale_w = scale[2];

      PADDLE_ENFORCE_EQ(
          scale_w > 0,
          true,
          errors::InvalidArgument(
              "The scale_w in Attr(scale) of Operator(interpolate) "
              "should be greater than 0, but received value is %d.",
              scale_w));
      PADDLE_ENFORCE_EQ(
          scale_h > 0,
          true,
          errors::InvalidArgument(
              "The scale_h in Attr(scale) of Operator(interpolate) "
              "should be greater than 0, but received value is %d.",
              scale_h));
      PADDLE_ENFORCE_EQ(
          scale_d > 0,
          true,
          errors::InvalidArgument(
              "The scale_d in Attr(scale) of Operator(interpolate) "
              "should be greater than 0, but received value is %d.",
              scale_d));
    }
  }
  if (scale_d > 0. && scale_h > 0. && scale_w > 0.) {
    out_d = static_cast<int>(in_d * scale_d);
    out_h = static_cast<int>(in_h * scale_h);
    out_w = static_cast<int>(in_w * scale_w);
  }

  if (out_size) {
    DenseTensor sizes;
    Copy(dev_ctx, *out_size, CPUPlace(), true, &sizes);
    auto size_data = sizes.data<int>();
    out_d = size_data[0];
    out_h = size_data[1];
    out_w = size_data[2];
  }
  if (size_tensor && size_tensor->size() > 0) {
    // have size tensor
    auto new_size = funcs::get_new_shape(size_tensor.get());
    out_d = new_size[0];
    out_h = new_size[1];
    out_w = new_size[2];
  }

  auto* output_grad_data = output_grad.data<T>();
  DDim dim_grad;
  if (data_layout == DataLayout::NCHW) {
    dim_grad = {n, c, in_d, in_h, in_w};
  } else {
    dim_grad = {n, in_d, in_h, in_w, c};
  }
  input_grad->Resize(dim_grad);
  auto* input_grad_data = dev_ctx.template Alloc<T>(input_grad);
  funcs::SetConstant<Context, T> zero;
  zero(dev_ctx, input_grad, static_cast<T>(0.0));

#ifdef PADDLE_WITH_CUDA
  // Same dispatch rules as the bilinear compat kernel in Interpolate2DCUDABwd.
  if constexpr (std::is_same<T, float>::value ||
                std::is_same<T, phi::float16>::value ||
                std::is_same<T, phi::bfloat16>::value) {
    const bool has_scale = scale_tensor || !scale.empty();
    const bool has_size = out_size || (size_tensor && size_tensor->size() > 0);
    if (FLAGS_use_accuracy_compatible_kernel && interp_method == "trilinear" &&
        funcs::UseAccuracyCompatibleKernel(
            align_corners,
            align_mode,
            has_scale,
            has_size,
            in_d != out_d || in_h != out_h || in_w != out_w)) {
      funcs::trilinear_compat::LaunchBackward(output_grad_data,
                                              input_grad_data,
                                              n * c * in_d * in_h * in_w,
                                              in_d,
                                              in_h,
                                              in_w,
                                              out_d,
                                              out_h,
                                              out_w,
                                              c,
                                              data_layout != DataLayout::NCHW,
                                              align_corners,
                                              scale_d,
                                              scale_h,
                                              scale_w,
                                              dev_ctx.stream());
      return;
    }
  }
#endif

  if (in_d == out_d && in_h == out_h && in_w == out_w) {
    Copy(dev_ctx, output_grad, dev_ctx.GetPlace(), false, input_grad);
    return;
  }

  using MT = typename std::conditional_t<std::is_integral<T>::value,
                                         float,
                                         typename MPTypeTrait<T>::Type>;
  MT ratio_d =
      funcs::AreaPixelComputeScale<MT>(in_d, out_d, align_corners, scale_d);
  MT ratio_h =
      funcs::AreaPixelComputeScale<MT>(in_h, out_h, align_corners, scale_h);
  MT ratio_w =
      funcs::AreaPixelComputeScale<MT>(in_w, out_w, align_corners, scale_w);

  int64_t in_dhw = in_d * in_h * in_w;
  int64_t out_dhw = out_d * out_h * out_w;
  int64_t in_cdhw = c * in_dhw;
  int64_t out_cdhw = c * out_dhw;

  auto pixelNum = n * out_cdhw;

  backends::gpu::GpuLaunchConfig config =
      backends::gpu::GetGpuLaunchConfig1D(dev_ctx, pixelNum);

  if ("trilinear" == interp_method) {
    KeTrilinearInterpBw<T><<<config.block_per_grid,
                             config.thread_per_block,
                             0,
                             dev_ctx.stream()>>>(input_grad_data,
                                                 in_d,
                                                 in_h,
                                                 in_w,
                                                 n,
                                                 in_cdhw,
                                                 output_grad_data,
                                                 out_d,
                                                 out_h,
                                                 out_w,
                                                 n,
                                                 out_cdhw,
                                                 c,
                                                 ratio_d,
                                                 ratio_h,
                                                 ratio_w,
                                                 align_corners,
                                                 align_mode,
                                                 data_layout);
  } else if ("nearest" == interp_method) {
    KeNearestNeighbor3DInterpBw<T><<<config.block_per_grid,
                                     config.thread_per_block,
                                     0,
                                     dev_ctx.stream()>>>(input_grad_data,
                                                         in_d,
                                                         in_h,
                                                         in_w,
                                                         n,
                                                         in_cdhw,
                                                         output_grad_data,
                                                         out_d,
                                                         out_h,
                                                         out_w,
                                                         n,
                                                         out_cdhw,
                                                         c,
                                                         ratio_d,
                                                         ratio_h,
                                                         ratio_w,
                                                         align_corners,
                                                         data_layout);
  }
}

template <typename T, typename Context>
void InterpolateGradKernel(
    const Context& dev_ctx,
    const DenseTensor& x,
    const optional<DenseTensor>& out_size,
    const optional<std::vector<const DenseTensor*>>& size_tensor,
    const optional<DenseTensor>& scale_tensor,
    const DenseTensor& out_grad,
    const std::string& data_layout,
    int out_d,
    int out_h,
    int out_w,
    const std::vector<double>& scale,
    const std::string& interp_method,
    bool align_corners,
    int align_mode,
    DenseTensor* x_grad) {
  if (x_grad && x_grad->numel() == 0) {
    dev_ctx.template Alloc<T>(x_grad);
    return;
  }
  auto output_grad_dims = out_grad.dims();
  if (output_grad_dims.size() == 3) {  // 1D interpolation grad
    Interpolate1DCUDABwd<T, Context>(dev_ctx,
                                     x,
                                     out_size,
                                     size_tensor,
                                     scale_tensor,
                                     out_grad,
                                     data_layout,
                                     out_w,
                                     scale,
                                     interp_method,
                                     align_corners,
                                     align_mode,
                                     x_grad);
  } else if (output_grad_dims.size() == 4) {  // 2D interpolation grad
    Interpolate2DCUDABwd<T, Context>(dev_ctx,
                                     x,
                                     out_size,
                                     size_tensor,
                                     scale_tensor,
                                     out_grad,
                                     data_layout,
                                     out_h,
                                     out_w,
                                     scale,
                                     interp_method,
                                     align_corners,
                                     align_mode,
                                     x_grad);

  } else if (output_grad_dims.size() == 5) {  // 3D interpolation grad
    Interpolate3DCUDABwd<T, Context>(dev_ctx,
                                     x,
                                     out_size,
                                     size_tensor,
                                     scale_tensor,
                                     out_grad,
                                     data_layout,
                                     out_d,
                                     out_h,
                                     out_w,
                                     scale,
                                     interp_method,
                                     align_corners,
                                     align_mode,
                                     x_grad);
  }
}

template <typename T, typename Context>
void BilinearInterpGradKernel(
    const Context& dev_ctx,
    const DenseTensor& x,
    const optional<DenseTensor>& out_size,
    const optional<std::vector<const DenseTensor*>>& size_tensor,
    const optional<DenseTensor>& scale_tensor,
    const DenseTensor& out_grad,
    const std::string& data_layout,
    int out_d,
    int out_h,
    int out_w,
    const std::vector<double>& scale,
    const std::string& interp_method,
    bool align_corners,
    int align_mode,
    DenseTensor* x_grad) {
  InterpolateGradKernel<T, Context>(dev_ctx,
                                    x,
                                    out_size,
                                    size_tensor,
                                    scale_tensor,
                                    out_grad,
                                    data_layout,
                                    out_d,
                                    out_h,
                                    out_w,
                                    scale,
                                    interp_method,
                                    align_corners,
                                    align_mode,
                                    x_grad);
}

template <typename T, typename Context>
void LegacyBilinearInterpGradKernel(
    const Context& dev_ctx,
    const DenseTensor& x,
    const optional<DenseTensor>& out_size,
    const optional<std::vector<const DenseTensor*>>& size_tensor,
    const optional<DenseTensor>& scale_tensor,
    const DenseTensor& out_grad,
    const std::string& data_layout,
    int out_d,
    int out_h,
    int out_w,
    float scale,
    const std::string& interp_method,
    bool align_corners,
    int align_mode,
    DenseTensor* x_grad) {
  const auto& dim_x = x.dims();
  std::vector<double> scale_vec;
  if (scale > 0) {
    for (int i = 0; i < dim_x.size() - 2; i++) {
      scale_vec.push_back(scale);
    }
  }
  InterpolateGradKernel<T, Context>(dev_ctx,
                                    x,
                                    out_size,
                                    size_tensor,
                                    scale_tensor,
                                    out_grad,
                                    data_layout,
                                    out_d,
                                    out_h,
                                    out_w,
                                    scale_vec,
                                    interp_method,
                                    align_corners,
                                    align_mode,
                                    x_grad);
}

template <typename T, typename Context>
void NearestInterpGradKernel(
    const Context& dev_ctx,
    const DenseTensor& x,
    const optional<DenseTensor>& out_size,
    const optional<std::vector<const DenseTensor*>>& size_tensor,
    const optional<DenseTensor>& scale_tensor,
    const DenseTensor& out_grad,
    const std::string& data_layout,
    int out_d,
    int out_h,
    int out_w,
    const std::vector<double>& scale,
    const std::string& interp_method,
    bool align_corners,
    int align_mode,
    DenseTensor* x_grad) {
  InterpolateGradKernel<T, Context>(dev_ctx,
                                    x,
                                    out_size,
                                    size_tensor,
                                    scale_tensor,
                                    out_grad,
                                    data_layout,
                                    out_d,
                                    out_h,
                                    out_w,
                                    scale,
                                    interp_method,
                                    align_corners,
                                    align_mode,
                                    x_grad);
}

template <typename T, typename Context>
void LegacyNearestInterpGradKernel(
    const Context& dev_ctx,
    const DenseTensor& x,
    const optional<DenseTensor>& out_size,
    const optional<std::vector<const DenseTensor*>>& size_tensor,
    const optional<DenseTensor>& scale_tensor,
    const DenseTensor& out_grad,
    const std::string& data_layout,
    int out_d,
    int out_h,
    int out_w,
    float scale,
    const std::string& interp_method,
    bool align_corners,
    int align_mode,
    DenseTensor* x_grad) {
  const auto& dim_x = x.dims();
  std::vector<double> scale_vec;
  if (scale > 0) {
    for (int i = 0; i < dim_x.size() - 2; i++) {
      scale_vec.push_back(scale);
    }
  }
  InterpolateGradKernel<T, Context>(dev_ctx,
                                    x,
                                    out_size,
                                    size_tensor,
                                    scale_tensor,
                                    out_grad,
                                    data_layout,
                                    out_d,
                                    out_h,
                                    out_w,
                                    scale_vec,
                                    interp_method,
                                    align_corners,
                                    align_mode,
                                    x_grad);
}

template <typename T, typename Context>
void TrilinearInterpGradKernel(
    const Context& dev_ctx,
    const DenseTensor& x,
    const optional<DenseTensor>& out_size,
    const optional<std::vector<const DenseTensor*>>& size_tensor,
    const optional<DenseTensor>& scale_tensor,
    const DenseTensor& out_grad,
    const std::string& data_layout,
    int out_d,
    int out_h,
    int out_w,
    const std::vector<double>& scale,
    const std::string& interp_method,
    bool align_corners,
    int align_mode,
    DenseTensor* x_grad) {
  InterpolateGradKernel<T, Context>(dev_ctx,
                                    x,
                                    out_size,
                                    size_tensor,
                                    scale_tensor,
                                    out_grad,
                                    data_layout,
                                    out_d,
                                    out_h,
                                    out_w,
                                    scale,
                                    interp_method,
                                    align_corners,
                                    align_mode,
                                    x_grad);
}

template <typename T, typename Context>
void LinearInterpGradKernel(
    const Context& dev_ctx,
    const DenseTensor& x,
    const optional<DenseTensor>& out_size,
    const optional<std::vector<const DenseTensor*>>& size_tensor,
    const optional<DenseTensor>& scale_tensor,
    const DenseTensor& out_grad,
    const std::string& data_layout,
    int out_d,
    int out_h,
    int out_w,
    const std::vector<double>& scale,
    const std::string& interp_method,
    bool align_corners,
    int align_mode,
    DenseTensor* x_grad) {
  InterpolateGradKernel<T, Context>(dev_ctx,
                                    x,
                                    out_size,
                                    size_tensor,
                                    scale_tensor,
                                    out_grad,
                                    data_layout,
                                    out_d,
                                    out_h,
                                    out_w,
                                    scale,
                                    interp_method,
                                    align_corners,
                                    align_mode,
                                    x_grad);
}

template <typename T, typename Context>
void BicubicInterpGradKernel(
    const Context& dev_ctx,
    const DenseTensor& x,
    const optional<DenseTensor>& out_size,
    const optional<std::vector<const DenseTensor*>>& size_tensor,
    const optional<DenseTensor>& scale_tensor,
    const DenseTensor& out_grad,
    const std::string& data_layout,
    int out_d,
    int out_h,
    int out_w,
    const std::vector<double>& scale,
    const std::string& interp_method,
    bool align_corners,
    int align_mode,
    DenseTensor* x_grad) {
  InterpolateGradKernel<T, Context>(dev_ctx,
                                    x,
                                    out_size,
                                    size_tensor,
                                    scale_tensor,
                                    out_grad,
                                    data_layout,
                                    out_d,
                                    out_h,
                                    out_w,
                                    scale,
                                    interp_method,
                                    align_corners,
                                    align_mode,
                                    x_grad);
}

template <typename T, typename Context>
void InterpAntialiasGradKernel(
    const Context& dev_ctx,
    const DenseTensor& x,
    const optional<DenseTensor>& out_size,
    const optional<std::vector<const DenseTensor*>>& size_tensor,
    const optional<DenseTensor>& scale_tensor,
    const DenseTensor& out_grad,
    const std::string& data_layout,
    int out_d,
    int out_h,
    int out_w,
    const std::vector<double>& scale,
    const std::string& interp_method,
    bool align_corners,
    int align_mode,
    DenseTensor* x_grad) {
  InterpolateAA2DCUDABwd<T, Context>(dev_ctx,
                                     x,
                                     out_size,
                                     size_tensor,
                                     scale_tensor,
                                     out_grad,
                                     data_layout,
                                     out_h,
                                     out_w,
                                     scale,
                                     interp_method,
                                     align_corners,
                                     align_mode,
                                     x_grad);
}

}  // namespace phi

PD_REGISTER_KERNEL(interp_antialias_grad,
                   GPU,
                   ALL_LAYOUT,
                   phi::InterpAntialiasGradKernel,
                   float,
                   double,
                   phi::float16,
                   phi::bfloat16) {
  kernel->InputAt(1).SetBackend(phi::Backend::CPU);
  kernel->InputAt(2).SetBackend(phi::Backend::ALL_BACKEND);
  kernel->InputAt(3).SetBackend(phi::Backend::ALL_BACKEND);
}

PD_REGISTER_KERNEL(bilinear_interp_grad,
                   GPU,
                   ALL_LAYOUT,
                   phi::BilinearInterpGradKernel,
                   float,
                   double,
                   phi::float16,
                   phi::bfloat16) {
  kernel->InputAt(1).SetBackend(phi::Backend::CPU);
  kernel->InputAt(2).SetBackend(phi::Backend::ALL_BACKEND);
  kernel->InputAt(3).SetBackend(phi::Backend::ALL_BACKEND);
}
PD_REGISTER_KERNEL(legacy_bilinear_interp_grad,
                   GPU,
                   ALL_LAYOUT,
                   phi::LegacyBilinearInterpGradKernel,
                   float,
                   double,
                   phi::float16,
                   phi::bfloat16) {
  kernel->InputAt(1).SetBackend(phi::Backend::CPU);
  kernel->InputAt(2).SetBackend(phi::Backend::ALL_BACKEND);
  kernel->InputAt(3).SetBackend(phi::Backend::ALL_BACKEND);
}
PD_REGISTER_KERNEL(nearest_interp_grad,
                   GPU,
                   ALL_LAYOUT,
                   phi::NearestInterpGradKernel,
                   float,
                   double,
                   phi::float16,
                   phi::bfloat16) {
  kernel->InputAt(1).SetBackend(phi::Backend::CPU);
  kernel->InputAt(2).SetBackend(phi::Backend::ALL_BACKEND);
  kernel->InputAt(3).SetBackend(phi::Backend::ALL_BACKEND);
}
PD_REGISTER_KERNEL(legacy_nearest_interp_grad,
                   GPU,
                   ALL_LAYOUT,
                   phi::LegacyNearestInterpGradKernel,
                   float,
                   double,
                   phi::float16,
                   phi::bfloat16) {
  kernel->InputAt(1).SetBackend(phi::Backend::CPU);
  kernel->InputAt(2).SetBackend(phi::Backend::ALL_BACKEND);
  kernel->InputAt(3).SetBackend(phi::Backend::ALL_BACKEND);
}
PD_REGISTER_KERNEL(trilinear_interp_grad,
                   GPU,
                   ALL_LAYOUT,
                   phi::TrilinearInterpGradKernel,
                   float,
                   double,
                   phi::float16,
                   phi::bfloat16) {
  kernel->InputAt(1).SetBackend(phi::Backend::CPU);
  kernel->InputAt(2).SetBackend(phi::Backend::ALL_BACKEND);
  kernel->InputAt(3).SetBackend(phi::Backend::ALL_BACKEND);
}
PD_REGISTER_KERNEL(linear_interp_grad,
                   GPU,
                   ALL_LAYOUT,
                   phi::LinearInterpGradKernel,
                   float,
                   double,
                   phi::float16,
                   phi::bfloat16) {
  kernel->InputAt(1).SetBackend(phi::Backend::CPU);
  kernel->InputAt(2).SetBackend(phi::Backend::ALL_BACKEND);
  kernel->InputAt(3).SetBackend(phi::Backend::ALL_BACKEND);
}
PD_REGISTER_KERNEL(bicubic_interp_grad,
                   GPU,
                   ALL_LAYOUT,
                   phi::BicubicInterpGradKernel,
                   float,
                   double,
                   phi::float16,
                   phi::bfloat16) {
  kernel->InputAt(1).SetBackend(phi::Backend::CPU);
  kernel->InputAt(2).SetBackend(phi::Backend::ALL_BACKEND);
  kernel->InputAt(3).SetBackend(phi::Backend::ALL_BACKEND);
}
