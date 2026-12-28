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

#include "paddle/phi/kernels/roi_align_grad_kernel.h"

#include "paddle/phi/backends/gpu/cuda/cuda_graph_with_memory_pool.h"
#include "paddle/phi/backends/gpu/gpu_context.h"
#include "paddle/phi/backends/gpu/gpu_launch_config.h"
#include "paddle/phi/backends/gpu/gpu_primitives.h"
#include "paddle/phi/common/memory_utils.h"
#include "paddle/phi/common/place.h"
#include "paddle/phi/core/kernel_registry.h"
#include "paddle/phi/kernels/empty_kernel.h"
#include "paddle/phi/kernels/full_kernel.h"
#include "paddle/phi/kernels/funcs/math_function.h"
#include "paddle/phi/kernels/funcs/roi_align_utils.h"

namespace phi {

static constexpr int kNumCUDAThreads = 512;
static constexpr int kNumMaximumNumBlocks = 4096;
static constexpr int kROISize = 4;

static inline uint32_t NumBlocks(const int64_t N) {
  return static_cast<uint32_t>(
      std::min((N + kNumCUDAThreads - 1) / kNumCUDAThreads,
               static_cast<int64_t>(kNumMaximumNumBlocks)));
}

template <class T, typename IndexType>
__device__ void BilinearInterpolateGradient(const IndexType height,
                                            const IndexType width,
                                            T y,
                                            T x,
                                            T* w1,
                                            T* w2,
                                            T* w3,
                                            T* w4,
                                            IndexType* x_low,
                                            IndexType* x_high,
                                            IndexType* y_low,
                                            IndexType* y_high) {
  if (y < -1.0 || y > height || x < -1.0 || x > width) {
    return;
  }

  y = y <= 0 ? 0 : y;
  x = x <= 0 ? 0 : x;
  *y_low = static_cast<IndexType>(y);
  *x_low = static_cast<IndexType>(x);
  if (*y_low >= height - 1) {
    *y_high = *y_low = height - 1;
    y = static_cast<T>(*y_low);
  } else {
    *y_high = *y_low + 1;
  }
  if (*x_low >= width - 1) {
    *x_high = *x_low = width - 1;
    x = static_cast<T>(*x_low);
  } else {
    *x_high = *x_low + 1;
  }
  T ly = y - *y_low, lx = x - *x_low;
  T hy = 1. - ly, hx = 1. - lx;
  *w1 = hy * hx, *w2 = hy * lx, *w3 = ly * hx, *w4 = ly * lx;

  return;
}

template <typename T, typename IndexType>
__global__ void GPURoiAlignBackward(const IndexType nthreads,
                                    const T* input_rois,
                                    const T* out_grad,
                                    const IndexType num_rois,
                                    const float spatial_scale,
                                    const IndexType channels,
                                    const IndexType height,
                                    const IndexType width,
                                    const int pooled_height,
                                    const int pooled_width,
                                    const int sampling_ratio,
                                    int* roi_batch_id_data,
                                    T* input_grad,
                                    const bool continuous_coordinate) {
  CUDA_KERNEL_LOOP_TYPE(i, nthreads, IndexType) {
    IndexType pw = i % pooled_width;
    IndexType ph = (i / pooled_width) % pooled_height;
    IndexType c = (i / pooled_width / pooled_height) % channels;
    IndexType n = i / pooled_width / pooled_height / channels;
    const T* offset_input_rois = input_rois + n * kROISize;
    int roi_batch_ind = roi_batch_id_data[n];

    T roi_offset = continuous_coordinate ? T(0.5) : 0;
    T roi_xmin = offset_input_rois[0] * spatial_scale - roi_offset;
    T roi_ymin = offset_input_rois[1] * spatial_scale - roi_offset;
    T roi_xmax = offset_input_rois[2] * spatial_scale - roi_offset;
    T roi_ymax = offset_input_rois[3] * spatial_scale - roi_offset;

    T roi_width = roi_xmax - roi_xmin;
    T roi_height = roi_ymax - roi_ymin;
    if (!continuous_coordinate) {
      roi_width = max(roi_width, static_cast<T>(1.));
      roi_height = max(roi_height, static_cast<T>(1.));
    }
    T bin_size_h = static_cast<T>(roi_height) / static_cast<T>(pooled_height);
    T bin_size_w = static_cast<T>(roi_width) / static_cast<T>(pooled_width);

    T* offset_input_grad =
        input_grad + (roi_batch_ind * channels + c) * height * width;

    const T* offset_out_grad =
        out_grad + (n * channels + c) * pooled_height * pooled_width;
    const T out_grad_this_bin = offset_out_grad[ph * pooled_width + pw];

    int roi_bin_grid_h = (sampling_ratio > 0)
                             ? sampling_ratio
                             : ceil(roi_height / pooled_height);
    int roi_bin_grid_w =
        (sampling_ratio > 0) ? sampling_ratio : ceil(roi_width / pooled_width);

    const T count = roi_bin_grid_h * roi_bin_grid_w;
    for (int iy = 0; iy < roi_bin_grid_h; iy++) {
      const T y = roi_ymin + ph * bin_size_h +
                  static_cast<T>(iy + .5f) * bin_size_h /
                      static_cast<T>(roi_bin_grid_h);
      for (int ix = 0; ix < roi_bin_grid_w; ix++) {
        const T x = roi_xmin + pw * bin_size_w +
                    static_cast<T>(ix + .5f) * bin_size_w /
                        static_cast<T>(roi_bin_grid_w);
        T w1 = 0, w2 = 0, w3 = 0, w4 = 0;
        IndexType x_low = -1, x_high = -1, y_low = -1, y_high = -1;
        BilinearInterpolateGradient(height,
                                    width,
                                    y,
                                    x,
                                    &w1,
                                    &w2,
                                    &w3,
                                    &w4,
                                    &x_low,
                                    &x_high,
                                    &y_low,
                                    &y_high);
        T diff1 = out_grad_this_bin * w1 / count;
        T diff2 = out_grad_this_bin * w2 / count;
        T diff3 = out_grad_this_bin * w3 / count;
        T diff4 = out_grad_this_bin * w4 / count;
        if (x_low >= 0 && x_high >= 0 && y_low >= 0 && y_high >= 0) {
          CudaAtomicAdd(offset_input_grad + y_low * width + x_low, diff1);
          CudaAtomicAdd(offset_input_grad + y_low * width + x_high, diff2);
          CudaAtomicAdd(offset_input_grad + y_high * width + x_low, diff3);
          CudaAtomicAdd(offset_input_grad + y_high * width + x_high, diff4);
        }
      }
    }
  }
}

template <typename T, typename Context>
void RoiAlignGradKernel(const Context& dev_ctx,
                        const DenseTensor& x,
                        const DenseTensor& boxes,
                        const optional<DenseTensor>& boxes_num,
                        const DenseTensor& out_grad,
                        int pooled_height,
                        int pooled_width,
                        float spatial_scale,
                        int sampling_ratio,
                        bool aligned,
                        DenseTensor* dx) {
  if (x.numel() == 0 || boxes.numel() == 0) {
    dev_ctx.template Alloc<T>(dx);
    Full<T>(dev_ctx, dx->dims(), 0.0, dx);
    return;
  }

  int64_t rois_num = boxes.dims()[0];
  int64_t batch_size = x.dims()[0];

  int64_t channels = x.dims()[1];
  int64_t height = x.dims()[2];
  int64_t width = x.dims()[3];

  if (!dx) {
    return;
  }

  // if (dx->numel() == 0) {
  //   dev_ctx.template Alloc<T>(dx);

  //   return;
  // }
  DenseTensor box_batch_id_list;
  box_batch_id_list.Resize({rois_num});
  int* box_batch_size = dev_ctx.template HostAlloc<int>(&box_batch_id_list);

  auto cplace = CPUPlace();
  auto gplace = dev_ctx.GetPlace();
  if (boxes_num) {
    int64_t boxes_batch_size = boxes_num->numel();
    PADDLE_ENFORCE_EQ(
        boxes_batch_size,
        batch_size,
        common::errors::InvalidArgument(
            "The boxes_batch_size and imgs "
            "batch_size must be the same. But received boxes_batch_size = %d, "
            "batch_size = %d",
            boxes_batch_size,
            batch_size));
    if (boxes_num->dtype() == DataType::INT64) {
      std::vector<int64_t> boxes_num_list(boxes_batch_size);
      memory_utils::Copy(cplace,
                         boxes_num_list.data(),
                         gplace,
                         boxes_num->data<int64_t>(),
                         sizeof(int64_t) * boxes_batch_size,
                         0);
      funcs::FillRoIBatchIdFromBoxesNum(boxes_num_list.data(),
                                        boxes_batch_size,
                                        rois_num,
                                        box_batch_size);
    } else if (boxes_num->dtype() == DataType::INT32) {
      std::vector<int> boxes_num_list(boxes_batch_size);
      memory_utils::Copy(cplace,
                         boxes_num_list.data(),
                         gplace,
                         boxes_num->data<int>(),
                         sizeof(int) * boxes_batch_size,
                         0);
      funcs::FillRoIBatchIdFromBoxesNum(boxes_num_list.data(),
                                        boxes_batch_size,
                                        rois_num,
                                        box_batch_size);
    } else {
      PADDLE_THROW(common::errors::InvalidArgument(
          "The data type of boxes_num in RoIAlign must be int32 or int64, "
          "but received %s.",
          DataTypeToString(boxes_num->dtype())));
    }
  } else {
    auto boxes_lod = boxes.lod().back();
    int64_t boxes_batch_size = boxes_lod.size() - 1;
    for (int64_t n = 0; n < boxes_batch_size; ++n) {
      for (size_t i = boxes_lod[n]; i < boxes_lod[n + 1]; ++i) {
        box_batch_size[i] = n;
      }
    }
  }
  auto roi_ptr =
      memory_utils::Alloc(dev_ctx.GetPlace(),
                          box_batch_id_list.numel() * sizeof(int),
                          Stream(reinterpret_cast<StreamId>(dev_ctx.stream())));
  int* roi_id_data = reinterpret_cast<int*>(roi_ptr->ptr());
  int64_t bytes = box_batch_id_list.numel() * sizeof(int);
  const int* stable_box_batch_size =
      backends::gpu::RestoreHostMemIfCapturingCUDAGraph(
          box_batch_size, static_cast<size_t>(bytes / sizeof(int)));
  memory_utils::Copy(gplace,
                     roi_id_data,
                     cplace,
                     stable_box_batch_size,
                     bytes,
                     dev_ctx.stream());
  dev_ctx.template Alloc<T>(dx);

  funcs::SetConstant<Context, T> set_zero;
  set_zero(dev_ctx, dx, static_cast<T>(0));

  int64_t output_grad_size = out_grad.numel();
  uint32_t blocks = NumBlocks(output_grad_size);
  uint32_t threads = kNumCUDAThreads;

  if (output_grad_size > 0) {
    if (output_grad_size > std::numeric_limits<int>::max() ||
        boxes.numel() > std::numeric_limits<int>::max() ||
        dx->numel() > std::numeric_limits<int>::max()) {
      GPURoiAlignBackward<T, int64_t>
          <<<blocks, threads, 0, dev_ctx.stream()>>>(output_grad_size,
                                                     boxes.data<T>(),
                                                     out_grad.data<T>(),
                                                     rois_num,
                                                     spatial_scale,
                                                     channels,
                                                     height,
                                                     width,
                                                     pooled_height,
                                                     pooled_width,
                                                     sampling_ratio,
                                                     roi_id_data,
                                                     dx->data<T>(),
                                                     aligned);
    } else {
      GPURoiAlignBackward<T, int32_t>
          <<<blocks, threads, 0, dev_ctx.stream()>>>(output_grad_size,
                                                     boxes.data<T>(),
                                                     out_grad.data<T>(),
                                                     rois_num,
                                                     spatial_scale,
                                                     channels,
                                                     height,
                                                     width,
                                                     pooled_height,
                                                     pooled_width,
                                                     sampling_ratio,
                                                     roi_id_data,
                                                     dx->data<T>(),
                                                     aligned);
    }
  }
}

}  // namespace phi

PD_REGISTER_KERNEL(
    roi_align_grad, GPU, ALL_LAYOUT, phi::RoiAlignGradKernel, float, double) {}
