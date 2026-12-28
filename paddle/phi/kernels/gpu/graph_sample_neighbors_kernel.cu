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

#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/transform.h>

#ifdef PADDLE_WITH_HIP
#include <hip/hip_runtime.h>
#include <hiprand_kernel.h>
#else
#include <cuda_runtime.h>
#include <curand_kernel.h>
#endif

#include "paddle/common/hostdevice.h"
#include "paddle/phi/backends/gpu/gpu_context.h"
#include "paddle/phi/common/memory_utils.h"
#include "paddle/phi/core/enforce.h"
#include "paddle/phi/core/kernel_registry.h"
#include "paddle/phi/kernels/graph_sample_neighbors_kernel.h"

namespace phi {

template <typename T>
__global__ void ValidateGraphSampleNeighborsInputsKernel(
    const T* col_ptr,
    const T* input_nodes,
    int64_t n,
    int64_t len_col_ptr,
    int64_t row_size,
    int64_t eids_size,
    int64_t perm_buffer_size,
    bool return_eids,
    bool flag_perm_buffer,
    int* err_code) {
  int64_t i =
      static_cast<int64_t>(threadIdx.x) +
      static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x);
  if (i >= n) return;
  int64_t node = static_cast<int64_t>(input_nodes[i]);
  if (node < 0 || node >= len_col_ptr - 1) {
    atomicMax(err_code, 1);
    return;
  }
  int64_t begin = static_cast<int64_t>(col_ptr[node]);
  int64_t end = static_cast<int64_t>(col_ptr[node + 1]);
  if (begin < 0 || begin > end || end > row_size ||
      (return_eids && end > eids_size) ||
      (flag_perm_buffer && end > perm_buffer_size)) {
    atomicMax(err_code, 2);
  }
}

template <typename T>
__global__ void ValidatePermBufferValuesKernel(const T* col_ptr,
                                               const T* input_nodes,
                                               const T* perm_buffer,
                                               int64_t num_nodes,
                                               int64_t row_size,
                                               int64_t eids_size,
                                               bool return_eids,
                                               int* err_code) {
  for (int64_t i = static_cast<int64_t>(blockIdx.x); i < num_nodes;
       i += static_cast<int64_t>(gridDim.x)) {
    int64_t node = static_cast<int64_t>(input_nodes[i]);
    int64_t begin = static_cast<int64_t>(col_ptr[node]);
    int64_t end = static_cast<int64_t>(col_ptr[node + 1]);
    for (int64_t p = begin + static_cast<int64_t>(threadIdx.x); p < end;
         p += static_cast<int64_t>(blockDim.x)) {
      int64_t perm_val = static_cast<int64_t>(perm_buffer[p]);
      if (perm_val < 0 || perm_val >= row_size ||
          (return_eids && perm_val >= eids_size)) {
        atomicMax(err_code, 3);
        return;
      }
    }
  }
}

__device__ __forceinline__ int AtomicExchElement(int* addr, int val) {
  return atomicExch(addr, val);
}

__device__ __forceinline__ int64_t AtomicExchElement(int64_t* addr,
                                                     int64_t val) {
  static_assert(sizeof(int64_t) == sizeof(unsigned long long int),  // NOLINT
                "int64_t and unsigned long long int must have the same size.");
  return static_cast<int64_t>(
      atomicExch(reinterpret_cast<unsigned long long int*>(addr),  // NOLINT
                 static_cast<unsigned long long int>(val)));       // NOLINT
}

template <typename T>
struct DegreeFunctor {
  const T* col_ptr;
  int64_t len_col_ptr;
  HOSTDEVICE explicit inline DegreeFunctor(const T* x, int64_t len_col_ptr) {
    this->col_ptr = x;
    this->len_col_ptr = len_col_ptr;
  }
  HOSTDEVICE inline int operator()(T i) const {
    return (i < 0 || i >= len_col_ptr - 1) ? 0 : col_ptr[i + 1] - col_ptr[i];
  }
};

struct MaxFunctor {
  int cap;
  HOSTDEVICE explicit inline MaxFunctor(int cap) { this->cap = cap; }
  HOSTDEVICE inline int operator()(int x) const {
    if (x > cap) {
      return cap;
    }
    return x >= 0 ? x : 0;
  }
};

template <typename T, int CTA_SIZE, int BLOCK_CTAS, int TILE_SIZE>
__global__ void SampleKernel(const uint64_t rand_seed,
                             int k,
                             const int64_t num_nodes,
                             const int64_t len_col_ptr,
                             const T* nodes,
                             const T* row,
                             const T* col_ptr,
                             const T* eids,
                             T* output,
                             T* output_eids,
                             int* output_ptr,
                             bool return_eids) {
  assert(blockDim.x == CTA_SIZE);

  int64_t out_row = static_cast<int64_t>(blockIdx.x) * TILE_SIZE +
                    static_cast<int64_t>(threadIdx.y);
  const int64_t last_row =
      min(static_cast<int64_t>(blockIdx.x + 1) * TILE_SIZE, num_nodes);
#ifdef PADDLE_WITH_HIP
  hiprandState rng;
  hiprand_init(rand_seed * gridDim.x + blockIdx.x,
               threadIdx.y * CTA_SIZE + threadIdx.x,
               0,
               &rng);
#else
  curandStatePhilox4_32_10_t rng;
  curand_init(rand_seed * gridDim.x + blockIdx.x,
              threadIdx.y * CTA_SIZE + threadIdx.x,
              0,
              &rng);
#endif

  while (out_row < last_row) {
    T node = nodes[out_row];
    if (node < 0 || node >= len_col_ptr - 1 || k == 0) {
      out_row += BLOCK_CTAS;
      continue;
    }
    T in_row_start = col_ptr[node];
    int deg = col_ptr[node + 1] - in_row_start;
    int out_row_start = output_ptr[out_row];

    if (k < 0 || deg <= k) {
      for (int idx = threadIdx.x; idx < deg; idx += CTA_SIZE) {
        output[out_row_start + idx] = row[in_row_start + idx];
        if (return_eids) {
          output_eids[out_row_start + idx] = eids[in_row_start + idx];
        }
      }
    } else {
      for (int idx = threadIdx.x; idx < k; idx += CTA_SIZE) {
        output[out_row_start + idx] = idx;
      }
#ifdef PADDLE_WITH_CUDA
      __syncthreads();
#endif

      for (int idx = k + threadIdx.x; idx < deg; idx += CTA_SIZE) {
#ifdef PADDLE_WITH_HIP
        const int num = hiprand(&rng) % (idx + 1);
#else
        const int num = curand(&rng) % (idx + 1);
#endif
        if (num < k) {
          atomicMax(reinterpret_cast<unsigned int*>(  // NOLINT
                        output + out_row_start + num),
                    static_cast<unsigned int>(idx));  // NOLINT
        }
      }
#ifdef PADDLE_WITH_CUDA
      __syncthreads();
#endif

      for (int idx = threadIdx.x; idx < k; idx += CTA_SIZE) {
        T perm_idx = output[out_row_start + idx] + in_row_start;
        output[out_row_start + idx] = row[perm_idx];
        if (return_eids) {
          output_eids[out_row_start + idx] = eids[perm_idx];
        }
      }
    }

    out_row += BLOCK_CTAS;
  }
}

template <typename T, typename Context>
int GetTotalSampleNum(const thrust::device_ptr<const T> input,
                      const T* col_ptr,
                      int64_t len_col_ptr,
                      thrust::device_ptr<int> output_count,
                      int sample_size,
                      int bs) {
  thrust::transform(
      input, input + bs, output_count, DegreeFunctor<T>(col_ptr, len_col_ptr));
  if (sample_size >= 0) {
    thrust::transform(
        output_count, output_count + bs, output_count, MaxFunctor(sample_size));
  }
  int total_sample_num = thrust::reduce(output_count, output_count + bs);
  return total_sample_num;
}

template <typename T, typename Context>
void SampleNeighbors(const Context& dev_ctx,
                     const T* row,
                     const T* col_ptr,
                     const T* eids,
                     const thrust::device_ptr<const T> input,
                     thrust::device_ptr<T> output,
                     thrust::device_ptr<int> output_count,
                     thrust::device_ptr<T> output_eids,
                     int sample_size,
                     int bs,
                     int total_sample_num,
                     int64_t len_col_ptr,
                     bool return_eids) {
  if (bs <= 0) {
    return;
  }
  thrust::device_vector<int> output_ptr;
  output_ptr.resize(bs);
  thrust::exclusive_scan(
      output_count, output_count + bs, output_ptr.begin(), 0);

  constexpr int CTA_SIZE = 128;
  constexpr int BLOCK_CTAS = 128 / CTA_SIZE;
  constexpr int TILE_SIZE = BLOCK_CTAS;
  const dim3 block(CTA_SIZE, BLOCK_CTAS);
  const dim3 grid((bs + TILE_SIZE - 1) / TILE_SIZE);
  SampleKernel<T, CTA_SIZE, BLOCK_CTAS, TILE_SIZE>
      <<<grid, block, 0, dev_ctx.stream()>>>(
          0,
          sample_size,
          bs,
          len_col_ptr,
          thrust::raw_pointer_cast(input),
          row,
          col_ptr,
          eids,
          thrust::raw_pointer_cast(output),
          thrust::raw_pointer_cast(output_eids),
          thrust::raw_pointer_cast(output_ptr.data()),
          return_eids);
}

template <typename T>
__global__ void FisherYatesSampleKernel(const uint64_t rand_seed,
                                        int k,
                                        const int64_t num_rows,
                                        const int64_t len_col_ptr,
                                        const T* in_rows,
                                        T* src,
                                        const T* dst_count) {
#ifdef PADDLE_WITH_HIP
  hiprandState rng;
  hiprand_init(
      rand_seed * gridDim.x + blockIdx.x, threadIdx.y + threadIdx.x, 0, &rng);
#else
  curandStatePhilox4_32_10_t rng;
  curand_init(
      rand_seed * gridDim.x + blockIdx.x, threadIdx.y + threadIdx.x, 0, &rng);
#endif

  CUDA_KERNEL_LOOP(out_row, num_rows) {
    const T row = in_rows[out_row];
    if (row < 0 || row >= len_col_ptr - 1) {
      continue;
    }
    const T in_row_start = dst_count[row];
    const int deg = dst_count[row + 1] - in_row_start;
    int split;
    if (k > 0 && k < deg) {
      if (deg < 2 * k) {
        split = k;
      } else {
        split = deg - k;
      }
      for (int idx = split; idx <= deg - 1; idx++) {
#ifdef PADDLE_WITH_HIP
        const int num = hiprand(&rng) % (idx + 1);
#else
        const int num = curand(&rng) % (idx + 1);
#endif
        src[in_row_start + idx] =
            AtomicExchElement(src + in_row_start + num,
                              src[in_row_start + idx]);
      }
    }
  }
}

template <typename T, int CTA_SIZE, int BLOCK_CTAS, int TILE_SIZE>
__global__ void GatherEdge(int k,
                           int64_t num_rows,
                           const T* in_rows,
                           const T* src,
                           const T* dst_count,
                           const T* eids,
                           T* outputs,
                           T* output_eids,
                           int* output_ptr,
                           T* perm_data,
                           bool return_eids) {
  assert(blockDim.x == CTA_SIZE);

  int64_t out_row = static_cast<int64_t>(blockIdx.x) * TILE_SIZE +
                    static_cast<int64_t>(threadIdx.y);
  const int64_t last_row =
      min(static_cast<int64_t>(blockIdx.x + 1) * TILE_SIZE, num_rows);

  while (out_row < last_row) {
    if (k == 0) {
      out_row += BLOCK_CTAS;
      continue;
    }
    const T row = in_rows[out_row];
    const T in_row_start = dst_count[row];
    const int deg = dst_count[row + 1] - in_row_start;
    const T out_row_start = output_ptr[out_row];

    if (k < 0 || deg <= k) {
      for (int idx = threadIdx.x; idx < deg; idx += CTA_SIZE) {
        outputs[out_row_start + idx] = src[in_row_start + idx];
        if (return_eids) {
          output_eids[out_row_start + idx] = eids[in_row_start + idx];
        }
      }
    } else {
      int split = k;
      int begin, end;
      if (deg < 2 * k) {
        begin = 0;
        end = k;
      } else {
        begin = deg - k;
        end = deg;
      }

      for (int idx = begin + threadIdx.x; idx < end; idx += CTA_SIZE) {
        outputs[out_row_start + idx - begin] =
            src[perm_data[in_row_start + idx]];
        if (return_eids) {
          output_eids[out_row_start + idx - begin] =
              eids[perm_data[in_row_start + idx]];
        }
      }
    }
    out_row += BLOCK_CTAS;
  }
}

template <typename T, typename Context>
void FisherYatesSampleNeighbors(const Context& dev_ctx,
                                const T* row,
                                const T* col_ptr,
                                const T* eids,
                                T* perm_data,
                                const thrust::device_ptr<const T> input,
                                thrust::device_ptr<T> output,
                                thrust::device_ptr<int> output_count,
                                thrust::device_ptr<T> output_eids,
                                int sample_size,
                                int bs,
                                int total_sample_num,
                                int64_t len_col_ptr,
                                bool return_eids) {
  if (bs <= 0) {
    return;
  }
  thrust::device_vector<int> output_ptr;
  output_ptr.resize(bs);
  thrust::exclusive_scan(
      output_count, output_count + bs, output_ptr.begin(), 0);

  constexpr int CTA_SIZE = 128;
  constexpr int BLOCK_CTAS = 128 / CTA_SIZE;
  constexpr int TILE_SIZE = BLOCK_CTAS;
  const dim3 block(CTA_SIZE, BLOCK_CTAS);
  const dim3 grid((bs + TILE_SIZE - 1) / TILE_SIZE);

  FisherYatesSampleKernel<T>
      <<<grid, block, 0, dev_ctx.stream()>>>(0,
                                             sample_size,
                                             bs,
                                             len_col_ptr,
                                             thrust::raw_pointer_cast(input),
                                             perm_data,
                                             col_ptr);

  GatherEdge<T, CTA_SIZE, BLOCK_CTAS, TILE_SIZE>
      <<<grid, block, 0, dev_ctx.stream()>>>(
          sample_size,
          bs,
          thrust::raw_pointer_cast(input),
          row,
          col_ptr,
          eids,
          thrust::raw_pointer_cast(output),
          thrust::raw_pointer_cast(output_eids),
          thrust::raw_pointer_cast(output_ptr.data()),
          perm_data,
          return_eids);
}

template <typename T, typename Context>
void GraphSampleNeighborsKernel(const Context& dev_ctx,
                                const DenseTensor& row,
                                const DenseTensor& col_ptr,
                                const DenseTensor& x,
                                const optional<DenseTensor>& eids,
                                const optional<DenseTensor>& perm_buffer,
                                int sample_size,
                                bool return_eids,
                                bool flag_perm_buffer,
                                DenseTensor* out,
                                DenseTensor* out_count,
                                DenseTensor* out_eids) {
  auto* row_data = row.data<T>();
  auto* col_ptr_data = col_ptr.data<T>();
  auto* x_data = x.data<T>();
  if (return_eids) {
    PADDLE_ENFORCE_NOT_NULL(
        eids.get_ptr(),
        common::errors::InvalidArgument(
            "Input(eids) should not be nullptr when return_eids is true."));
  }
  if (flag_perm_buffer) {
    PADDLE_ENFORCE_NOT_NULL(
        perm_buffer.get_ptr(),
        common::errors::InvalidArgument(
            "Input(perm_buffer) should not be nullptr when "
            "flag_perm_buffer is true."));
  }
  int64_t bs = x.dims()[0];

  if (bs == 0) {
    out_count->Resize({0});
    dev_ctx.template Alloc<int>(out_count);
    out->Resize({0});
    dev_ctx.template Alloc<T>(out);
    if (return_eids) {
      out_eids->Resize({0});
      dev_ctx.template Alloc<T>(out_eids);
    }
    return;
  }

  int64_t len_col_ptr = col_ptr.numel();
  {
    const int64_t row_size = row.numel();
    const int64_t eids_size = return_eids ? eids.get_ptr()->numel() : 0;
    const int64_t perm_buffer_size =
        flag_perm_buffer ? perm_buffer.get_ptr()->numel() : 0;
    auto err_buf = memory_utils::Alloc(
        dev_ctx.GetPlace(),
        sizeof(int),
        Stream(reinterpret_cast<StreamId>(dev_ctx.stream())));
    int* err_dev_ptr = reinterpret_cast<int*>(err_buf->ptr());
    int err_code = 0;
    int validate_grid = static_cast<int>((bs + 127) / 128);
#ifdef PADDLE_WITH_HIP
    PADDLE_ENFORCE_GPU_SUCCESS(
        hipMemsetAsync(err_dev_ptr, 0, sizeof(int), dev_ctx.stream()));
    ValidateGraphSampleNeighborsInputsKernel<T>
        <<<validate_grid, 128, 0, dev_ctx.stream()>>>(col_ptr_data,
                                                      x_data,
                                                      bs,
                                                      len_col_ptr,
                                                      row_size,
                                                      eids_size,
                                                      perm_buffer_size,
                                                      return_eids,
                                                      flag_perm_buffer,
                                                      err_dev_ptr);
    PADDLE_ENFORCE_GPU_SUCCESS(hipGetLastError());
    PADDLE_ENFORCE_GPU_SUCCESS(hipMemcpyAsync(&err_code,
                                              err_dev_ptr,
                                              sizeof(int),
                                              hipMemcpyDeviceToHost,
                                              dev_ctx.stream()));
    PADDLE_ENFORCE_GPU_SUCCESS(hipStreamSynchronize(dev_ctx.stream()));
#else
    PADDLE_ENFORCE_GPU_SUCCESS(
        cudaMemsetAsync(err_dev_ptr, 0, sizeof(int), dev_ctx.stream()));
    ValidateGraphSampleNeighborsInputsKernel<T>
        <<<validate_grid, 128, 0, dev_ctx.stream()>>>(col_ptr_data,
                                                      x_data,
                                                      bs,
                                                      len_col_ptr,
                                                      row_size,
                                                      eids_size,
                                                      perm_buffer_size,
                                                      return_eids,
                                                      flag_perm_buffer,
                                                      err_dev_ptr);
    PADDLE_ENFORCE_GPU_SUCCESS(cudaGetLastError());
    PADDLE_ENFORCE_GPU_SUCCESS(cudaMemcpyAsync(&err_code,
                                               err_dev_ptr,
                                               sizeof(int),
                                               cudaMemcpyDeviceToHost,
                                               dev_ctx.stream()));
    PADDLE_ENFORCE_GPU_SUCCESS(cudaStreamSynchronize(dev_ctx.stream()));
#endif
    PADDLE_ENFORCE_NE(
        err_code,
        1,
        common::errors::InvalidArgument(
            "Each element of Input(input_nodes) must be in [0, %d).",
            len_col_ptr > 0 ? len_col_ptr - 1 : 0));
    PADDLE_ENFORCE_EQ(
        err_code,
        0,
        common::errors::InvalidArgument(
            "Inconsistent CSC metadata in graph_sample_neighbors: "
            "colptr offsets must satisfy 0 <= colptr[node] <= "
            "colptr[node + 1] <= row.numel() (and <= eids.numel() when "
            "return_eids is true, <= perm_buffer.numel() when "
            "flag_perm_buffer is true)."));

    if (flag_perm_buffer) {
      const T* perm_data_check = perm_buffer.get_ptr()->data<T>();
      int perm_grid = static_cast<int>(bs < 65535 ? bs : 65535);
#ifdef PADDLE_WITH_HIP
      PADDLE_ENFORCE_GPU_SUCCESS(
          hipMemsetAsync(err_dev_ptr, 0, sizeof(int), dev_ctx.stream()));
      ValidatePermBufferValuesKernel<T>
          <<<perm_grid, 128, 0, dev_ctx.stream()>>>(col_ptr_data,
                                                    x_data,
                                                    perm_data_check,
                                                    bs,
                                                    row_size,
                                                    eids_size,
                                                    return_eids,
                                                    err_dev_ptr);
      PADDLE_ENFORCE_GPU_SUCCESS(hipGetLastError());
      PADDLE_ENFORCE_GPU_SUCCESS(hipMemcpyAsync(&err_code,
                                                err_dev_ptr,
                                                sizeof(int),
                                                hipMemcpyDeviceToHost,
                                                dev_ctx.stream()));
      PADDLE_ENFORCE_GPU_SUCCESS(hipStreamSynchronize(dev_ctx.stream()));
#else
      PADDLE_ENFORCE_GPU_SUCCESS(
          cudaMemsetAsync(err_dev_ptr, 0, sizeof(int), dev_ctx.stream()));
      ValidatePermBufferValuesKernel<T>
          <<<perm_grid, 128, 0, dev_ctx.stream()>>>(col_ptr_data,
                                                    x_data,
                                                    perm_data_check,
                                                    bs,
                                                    row_size,
                                                    eids_size,
                                                    return_eids,
                                                    err_dev_ptr);
      PADDLE_ENFORCE_GPU_SUCCESS(cudaGetLastError());
      PADDLE_ENFORCE_GPU_SUCCESS(cudaMemcpyAsync(&err_code,
                                                 err_dev_ptr,
                                                 sizeof(int),
                                                 cudaMemcpyDeviceToHost,
                                                 dev_ctx.stream()));
      PADDLE_ENFORCE_GPU_SUCCESS(cudaStreamSynchronize(dev_ctx.stream()));
#endif
      PADDLE_ENFORCE_EQ(
          err_code,
          0,
          common::errors::InvalidArgument(
              "Each element of Input(perm_buffer) for queried nodes must be "
              "in [0, %d)%s.",
              row_size,
              return_eids ? " and < eids.numel()" : ""));
    }
  }

  const thrust::device_ptr<const T> input(x_data);

  out_count->Resize({bs});
  int* out_count_data = dev_ctx.template Alloc<int>(out_count);
  thrust::device_ptr<int> output_count(out_count_data);

  int total_sample_size = GetTotalSampleNum<T, Context>(
      input, col_ptr_data, len_col_ptr, output_count, sample_size, bs);

  out->Resize({total_sample_size});
  T* out_data = dev_ctx.template Alloc<T>(out);
  thrust::device_ptr<T> output(out_data);

  if (return_eids) {
    auto* eids_data = eids.get_ptr()->data<T>();
    out_eids->Resize({total_sample_size});
    T* out_eids_data = dev_ctx.template Alloc<T>(out_eids);
    thrust::device_ptr<T> output_eids(out_eids_data);
    if (!flag_perm_buffer) {
      SampleNeighbors<T, Context>(dev_ctx,
                                  row_data,
                                  col_ptr_data,
                                  eids_data,
                                  input,
                                  output,
                                  output_count,
                                  output_eids,
                                  sample_size,
                                  bs,
                                  total_sample_size,
                                  len_col_ptr,
                                  return_eids);
    } else {
      DenseTensor perm_buffer_out(perm_buffer->type());
      const auto* p_perm_buffer = perm_buffer.get_ptr();
      perm_buffer_out.ShareDataWith(*p_perm_buffer);
      T* perm_buffer_out_data = perm_buffer_out.template data<T>();
      FisherYatesSampleNeighbors<T, Context>(dev_ctx,
                                             row_data,
                                             col_ptr_data,
                                             eids_data,
                                             perm_buffer_out_data,
                                             input,
                                             output,
                                             output_count,
                                             output_eids,
                                             sample_size,
                                             bs,
                                             total_sample_size,
                                             len_col_ptr,
                                             return_eids);
    }
  } else {
    // How to set null value for output_eids(thrust::device_ptr<T>)?
    // We use `output` to fill the position of unused output_eids.
    if (!flag_perm_buffer) {
      SampleNeighbors<T, Context>(dev_ctx,
                                  row_data,
                                  col_ptr_data,
                                  nullptr,
                                  input,
                                  output,
                                  output_count,
                                  output,
                                  sample_size,
                                  bs,
                                  total_sample_size,
                                  len_col_ptr,
                                  return_eids);
    } else {
      DenseTensor perm_buffer_out(perm_buffer->type());
      const auto* p_perm_buffer = perm_buffer.get_ptr();
      perm_buffer_out.ShareDataWith(*p_perm_buffer);
      T* perm_buffer_out_data = perm_buffer_out.template data<T>();
      FisherYatesSampleNeighbors<T, Context>(dev_ctx,
                                             row_data,
                                             col_ptr_data,
                                             nullptr,
                                             perm_buffer_out_data,
                                             input,
                                             output,
                                             output_count,
                                             output,
                                             sample_size,
                                             bs,
                                             total_sample_size,
                                             len_col_ptr,
                                             return_eids);
    }
  }
}

}  // namespace phi

PD_REGISTER_KERNEL(graph_sample_neighbors,
                   GPU,
                   ALL_LAYOUT,
                   phi::GraphSampleNeighborsKernel,
                   int,
                   int64_t) {
  kernel->OutputAt(1).SetDataType(phi::DataType::INT32);
}
