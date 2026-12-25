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
#include "paddle/phi/backends/gpu/gpu_info.h"
#include "paddle/phi/kernels/roi_align_deterministic_tmp.h"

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

#if defined(PADDLE_WITH_CUDA) && !defined(PADDLE_WITH_HIP)
#include <cub/cub.cuh>

#include "paddle/common/flags.h"
#include "paddle/phi/kernels/funcs/radix_sort.h"

COMMON_DECLARE_bool(cudnn_deterministic);
#endif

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


#if defined(PADDLE_WITH_CUDA) && !defined(PADDLE_WITH_HIP)

template <typename T>
struct RoiAlignSampling {
  T xmin, ymin, bin_h, bin_w;
  int grid_h, grid_w;
};

template <typename T>
__device__ RoiAlignSampling<T> GetRoiAlignSampling(
    const T* offset_input_rois,
    float spatial_scale,
    int pooled_height,
    int pooled_width,
    int sampling_ratio,
    bool continuous_coordinate) {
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
    int roi_bin_grid_h = (sampling_ratio > 0)
                             ? sampling_ratio
                             : ceil(roi_height / pooled_height);
    int roi_bin_grid_w =
        (sampling_ratio > 0) ? sampling_ratio : ceil(roi_width / pooled_width);
  return {roi_xmin, roi_ymin, bin_size_h, bin_size_w,
          roi_bin_grid_h, roi_bin_grid_w};
}

template <typename T>
__global__ void CountRoiAlignContributions(
    const T* boxes, int64_t rois, float scale, int ph, int pw,
    int sampling_ratio, bool aligned, int64_t* counts) {
  CUDA_KERNEL_LOOP_TYPE(r, rois, int64_t) {
    auto s = GetRoiAlignSampling(
        boxes + r * kROISize, scale, ph, pw, sampling_ratio, aligned);
    counts[r] = s.grid_h > 0 && s.grid_w > 0
                    ? int64_t{4} * ph * pw * s.grid_h * s.grid_w
                    : 0;
  }
}

template <typename T>
__global__ void EmitRoiAlignContributions(
    const T* boxes, const int* batch_ids, const int64_t* ends,
    int64_t rois, int64_t height, int64_t width, float scale,
    int pooled_height, int pooled_width, int sampling_ratio, bool aligned,
    int64_t invalid_key, int64_t* keys, int64_t* positions,
    int64_t* source_bins, T* weights) {
  const int64_t bins = static_cast<int64_t>(pooled_height) * pooled_width;
  CUDA_KERNEL_LOOP_TYPE(i, rois * bins, int64_t) {
    const int64_t r = i / bins;
    const int64_t start = r == 0 ? 0 : ends[r - 1];
    if (ends[r] == start) {
      continue;
    }

    auto s = GetRoiAlignSampling(boxes + r * kROISize, scale,
                                pooled_height, pooled_width,
                                sampling_ratio, aligned);
    const int64_t ph = (i % bins) / pooled_width;
    const int64_t pw = i % pooled_width;
    const T roi_ymin = s.ymin, roi_xmin = s.xmin;
    const T bin_size_h = s.bin_h, bin_size_w = s.bin_w;
    const int roi_bin_grid_h = s.grid_h, roi_bin_grid_w = s.grid_w;
    int64_t slot = start +
        (i % bins) * int64_t{4} * roi_bin_grid_h * roi_bin_grid_w;
    const int64_t batch_offset =
        static_cast<int64_t>(batch_ids[r]) * height * width;

    for (int iy = 0; iy < roi_bin_grid_h; ++iy) {
      for (int ix = 0; ix < roi_bin_grid_w; ++ix) {
      const T y = roi_ymin + ph * bin_size_h +
                  static_cast<T>(iy + .5f) * bin_size_h /
                      static_cast<T>(roi_bin_grid_h);
        const T x = roi_xmin + pw * bin_size_w +
                    static_cast<T>(ix + .5f) * bin_size_w /
                        static_cast<T>(roi_bin_grid_w);
        T w1 = 0, w2 = 0, w3 = 0, w4 = 0;
        int64_t x_low = -1, x_high = -1, y_low = -1, y_high = -1;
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
        const bool valid =
            x_low >= 0 && x_high >= 0 && y_low >= 0 && y_high >= 0;
        const int64_t pixels[] = {
            y_low * width + x_low, y_low * width + x_high,
            y_high * width + x_low, y_high * width + x_high};
        const T corner_weights[] = {w1, w2, w3, w4};
        for (int corner = 0; corner < 4; ++corner, ++slot) {
          keys[slot] = valid ? batch_offset + pixels[corner] : invalid_key;
          positions[slot] = slot;
          source_bins[slot] = i;
          weights[slot] = corner_weights[corner];
        }
      }
    }
  }
}

__global__ void WriteRoiAlignPixelRanges(
    const int64_t* sorted_keys, int64_t items, int64_t pixels,
    int64_t* starts, int64_t* ends) {
  CUDA_KERNEL_LOOP_TYPE(i, items, int64_t) {
    const int64_t key = sorted_keys[i];
    if (key >= pixels) {
      continue;
    }
    if (i == 0 || sorted_keys[i - 1] != key) {
      starts[key] = i;
    }
    if (i + 1 == items || sorted_keys[i + 1] != key) {
      ends[key] = i + 1;
    }
  }
}

template <typename T>
__global__ void SumRoiAlignPixelGradients(
    const T* out_grad, const int64_t* sorted_positions,
    const int64_t* starts, const int64_t* ends, const int64_t* source_bins,
    const int64_t* counts, const T* weights, int64_t input_size,
    int64_t channels, int64_t hw, int64_t bins, T* dx) {
  CUDA_KERNEL_LOOP_TYPE(i, input_size, int64_t) {
    const int64_t nc = i / hw;
    const int64_t pixel = (nc / channels) * hw + i % hw;
    const int64_t end = ends[pixel];
    if (end == 0) {
      continue;
    }
    T sum = static_cast<T>(0);
    for (int64_t j = starts[pixel]; j < end; ++j) {
      const int64_t slot = sorted_positions[j];
      const int64_t source = source_bins[slot];
      const int64_t roi = source / bins;
      const int64_t channel = nc % channels;
      const int64_t bin = source % bins;
      const T count = static_cast<T>(counts[roi] / (4 * bins));
      sum += out_grad[(roi * channels + channel) * bins + bin] *
             weights[slot] / count;
    }
    dx[i] = sum;
  }
}

template <typename T, typename Context>
void LaunchDeterministicRoiAlignBackward(
    const Context& dev_ctx, const DenseTensor& boxes,
    const DenseTensor& out_grad, const int* batch_ids, int64_t channels,
    int64_t height, int64_t width, int ph, int pw, float scale,
    int sampling_ratio, bool aligned, DenseTensor* dx) {
  const auto stream = dev_ctx.stream();
  cudaStreamCaptureStatus capture_status;
  PADDLE_ENFORCE_GPU_SUCCESS(cudaStreamIsCapturing(stream, &capture_status));
  PADDLE_ENFORCE_EQ(
      capture_status,
      cudaStreamCaptureStatusNone,
      common::errors::Unimplemented(
          "Deterministic RoiAlign backward does not support CUDA Graph capture."));

  const int64_t rois = boxes.dims()[0];
  PADDLE_ENFORCE_LE(
      rois, std::numeric_limits<int>::max(),
      common::errors::InvalidArgument("Too many RoIs for the CUDA prefix sum."));
  auto alloc_i64 = [&](DenseTensor* tensor, int64_t size) {
    tensor->Resize({size});
    return dev_ctx.template Alloc<int64_t>(tensor);
  };

  DenseTensor counts_t, offsets_t, scan_t;
  auto* counts = alloc_i64(&counts_t, rois);
  auto* offsets = alloc_i64(&offsets_t, rois);
  CountRoiAlignContributions<T>
      <<<NumBlocks(rois), kNumCUDAThreads, 0, stream>>>(
          boxes.data<T>(), rois, scale, ph, pw, sampling_ratio, aligned, counts);

  size_t scan_bytes = 0;
  const int scan_size = static_cast<int>(rois);
  PADDLE_ENFORCE_GPU_SUCCESS(cub::DeviceScan::InclusiveSum(
      nullptr, scan_bytes, counts, offsets, scan_size, stream));
  scan_t.Resize({static_cast<int64_t>(scan_bytes)});
  auto* scan_buffer = dev_ctx.template Alloc<uint8_t>(&scan_t);
  PADDLE_ENFORCE_GPU_SUCCESS(cub::DeviceScan::InclusiveSum(
      scan_buffer, scan_bytes, counts, offsets, scan_size, stream));

  int64_t items = 0;
  memory_utils::Copy(CPUPlace(), &items, dev_ctx.GetPlace(),
                     offsets + rois - 1, sizeof(items), stream);
  dev_ctx.Wait();
  if (items == 0) {
    return;
  }
  PADDLE_ENFORCE_GT(
      items, 0, common::errors::InvalidArgument("Invalid RoIAlign contribution count."));
  PADDLE_ENFORCE_LE(
      items, std::numeric_limits<int>::max(),
      common::errors::InvalidArgument("Too many RoIAlign contributions for CUDA sort."));

  DenseTensor keys_t, sorted_keys_t, positions_t, sorted_positions_t;
  DenseTensor source_bins_t, weights_t, starts_t, ends_t;
  {
    const int64_t total_device_bytes =
        static_cast<int64_t>(
            phi::backends::gpu::GetDeviceProperties(
                dev_ctx.GetPlace().GetDeviceId())
                .totalGlobalMem);
    const std::string reason = CheckRoiAlignDeterministicItems(
        items, sizeof(T), rois, total_device_bytes);
    if (!reason.empty()) {
      PADDLE_THROW(phi::errors::ResourceExhausted("%s", reason.c_str()));
    }
  }
  auto* keys = alloc_i64(&keys_t, items);
  auto* sorted_keys = alloc_i64(&sorted_keys_t, items);
  auto* positions = alloc_i64(&positions_t, items);
  auto* sorted_positions = alloc_i64(&sorted_positions_t, items);
  auto* source_bins = alloc_i64(&source_bins_t, items);
  weights_t.Resize({items});
  auto* weights = dev_ctx.template Alloc<T>(&weights_t);

  const int64_t bins = static_cast<int64_t>(ph) * pw;
  const int64_t hw = height * width;
  const int64_t pixels = dx->numel() / channels;
  EmitRoiAlignContributions<T>
      <<<NumBlocks(rois * bins), kNumCUDAThreads, 0, stream>>>(
          boxes.data<T>(), batch_ids, offsets, rois, height, width, scale,
          ph, pw, sampling_ratio, aligned, pixels, keys, positions,
          source_bins, weights);

  funcs::RadixSortPairs<int64_t, int64_t>(
      dev_ctx, keys, sorted_keys, positions, sorted_positions, items);

  auto* starts = alloc_i64(&starts_t, pixels);
  auto* ends = alloc_i64(&ends_t, pixels);
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaMemsetAsync(ends, 0, pixels * sizeof(int64_t), stream));
  WriteRoiAlignPixelRanges<<<NumBlocks(items), kNumCUDAThreads, 0, stream>>>(
      sorted_keys, items, pixels, starts, ends);
  SumRoiAlignPixelGradients<T>
      <<<NumBlocks(dx->numel()), kNumCUDAThreads, 0, stream>>>(
          out_grad.data<T>(), sorted_positions, starts, ends, source_bins,
          counts, weights, dx->numel(), channels, hw, bins, dx->data<T>());
}
#endif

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
    if (boxes_num->dtype() == DataType::INT64) {
      std::vector<int64_t> boxes_num_list(boxes_batch_size);
      memory_utils::Copy(cplace,
                         boxes_num_list.data(),
                         gplace,
                         boxes_num->data<int64_t>(),
                         sizeof(int64_t) * boxes_batch_size,
                         0);
      int64_t start = 0;
      for (int64_t n = 0; n < boxes_batch_size; ++n) {
        for (int64_t i = start; i < start + boxes_num_list[n]; ++i) {
          box_batch_size[i] = n;
        }
        start += boxes_num_list[n];
      }
    } else if (boxes_num->dtype() == DataType::INT32) {
      std::vector<int> boxes_num_list(boxes_batch_size);
      memory_utils::Copy(cplace,
                         boxes_num_list.data(),
                         gplace,
                         boxes_num->data<int>(),
                         sizeof(int) * boxes_batch_size,
                         0);
      int64_t start = 0;
      for (int64_t n = 0; n < boxes_batch_size; ++n) {
        for (size_t i = start; i < start + boxes_num_list[n]; ++i) {
          box_batch_size[i] = n;
        }
        start += boxes_num_list[n];
      }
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

#if defined(PADDLE_WITH_CUDA) && !defined(PADDLE_WITH_HIP)
  if (FLAGS_cudnn_deterministic && output_grad_size > 0) {
    LaunchDeterministicRoiAlignBackward<T>(
        dev_ctx, boxes, out_grad, roi_id_data, channels, height, width,
        pooled_height, pooled_width, spatial_scale, sampling_ratio, aligned, dx);
    return;
  }
#endif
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
