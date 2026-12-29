/* Copyright (c) 2022 PaddlePaddle Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License. */

#pragma once

#include <limits>
#include <utility>
#include <vector>

#ifdef __NVCC__
#include <curand_kernel.h>
#endif
#ifdef __HIPCC__
#include <hiprand_kernel.h>
#endif

#include "paddle/common/hostdevice.h"
#include "paddle/phi/backends/gpu/gpu_context.h"
#include "paddle/phi/backends/gpu/gpu_info.h"
#include "paddle/phi/common/amp_type_traits.h"
#include "paddle/phi/core/dense_tensor.h"
#include "paddle/phi/core/enforce.h"
#include "paddle/phi/core/generator.h"

#if defined(__NVCC__) || defined(__HIPCC__)
#include "paddle/phi/kernels/funcs/dense_tensor_iterator.h"
#include "paddle/phi/kernels/funcs/index_impl.cu.h"
#include "paddle/phi/kernels/funcs/rng_launch_config.h"
#include "paddle/phi/kernels/primitive/kernel_primitives.h"
#endif

#if !defined(_WIN32)
#define UNLIKELY(condition) __builtin_expect(static_cast<bool>(condition), 0)
#else
// there is no equivalent intrinsics in msvc.
#define UNLIKELY(condition) (condition)
#endif

namespace phi {
namespace funcs {

/********************* Transformation Function **********************/
template <typename T>
struct exponential_transform {
  explicit exponential_transform(T lambda) : lambda_(lambda) {}

  HOSTDEVICE inline T operator()(T val) const {
#if defined(__NVCC__) || defined(__HIPCC__)
    T log = -std::numeric_limits<T>::epsilon() / 2;
    if (val < static_cast<T>(1.) - std::numeric_limits<T>::epsilon() / 2) {
      if (std::is_same<T, double>::value) {
        log = logf(val);
      } else {
        log = __logf(val);
      }
    }
    return static_cast<T>(-1.0) / lambda_ * log;
#else
    return static_cast<T>(-1.0) / lambda_ * std::log(static_cast<T>(1.0) - val);
#endif
  }

 private:
  T lambda_;
};

// uniform_real_transform<T, DstT>:
//   T    - the arithmetic type used for intermediate computation (e.g. float)
//   DstT - the final output type written to memory (e.g. float16/bfloat16)
//
template <typename T, typename DstT = T>
struct uniform_real_transform {
  explicit uniform_real_transform(T min, T max)
      : range_(max - min),
        min_(min),
        min_dst_(static_cast<DstT>(min)),
        max_dst_(static_cast<DstT>(max)) {}

  HOSTDEVICE inline DstT operator()(T val) const {
    DstT result = static_cast<DstT>(val * range_ + min_);
    // Also catch the case where float-precision arithmetic rounds up to max
    // after casting to a lower-precision DstT (e.g. float16/bfloat16).
    return (result == max_dst_) ? min_dst_ : result;
  }

 private:
  T range_;
  T min_;
  DstT min_dst_;
  DstT max_dst_;
};

template <typename T, typename R>
struct uniform_int_transform {
  explicit uniform_int_transform(int min, int max) {
    range_ = static_cast<uint32_t>(max - min);
    min_ = min;
  }

  HOSTDEVICE inline T operator()(R rand) const {
    return static_cast<T>(static_cast<int>(rand % range_) + min_);
  }

 private:
  uint32_t range_;
  int min_;
};

template <typename T, typename R>
struct uniform_int_from_to_distribution {
  explicit uniform_int_from_to_distribution(uint64_t range, int64_t base)
      : range_(range), base_(base) {}

  HOSTDEVICE inline T operator()(R rand) const {
    return static_cast<T>(static_cast<int64_t>(rand % range_) + base_);
  }

 private:
  uint64_t range_;
  int64_t base_;
};

template <typename T>
struct normal_transform {
  explicit normal_transform(T mean, T std) : mean_(mean), std_(std) {}

  HOSTDEVICE inline T operator()(T val) const { return val * std_ + mean_; }

 private:
  T mean_;
  T std_;
};

#if defined(__NVCC__) || defined(__HIPCC__)

/*********************** Distribution Function *************************/

template <typename T>
struct normal_distribution;

#if defined(__NVCC__)
template <typename T>
struct uniform_distribution {
  __device__ inline T operator()(curandStatePhilox4_32_10_t *state) const {
    return static_cast<T>(curand_uniform(state));
  }
  static constexpr int kReturnsCount = 1;
};

template <>
struct uniform_distribution<float> {
  __device__ inline float4 operator()(curandStatePhilox4_32_10_t *state) const {
    return curand_uniform4(state);
  }
  static constexpr int kReturnsCount = 4;
};

template <>
struct uniform_distribution<double> {
  __device__ inline double2 operator()(
      curandStatePhilox4_32_10_t *state) const {
    return curand_uniform2_double(state);
  }
  static constexpr int kReturnsCount = 2;
};

template <>
struct uniform_distribution<uint32_t> {
  __device__ inline uint4 operator()(curandStatePhilox4_32_10_t *state) const {
    return curand4(state);
  }
  static constexpr int kReturnsCount = 4;
};

template <>
struct uniform_distribution<uint64_t> {
  __device__ inline ulonglong2 operator()(
      curandStatePhilox4_32_10_t *state) const {
    ulonglong2 result;
    uint4 rand = curand4(state);
    result.x = (uint64_t)rand.x << 32 | rand.y;
    result.y = (uint64_t)rand.z << 32 | rand.w;
    return result;
  }
  static constexpr int kReturnsCount = 2;
};

template <>
struct normal_distribution<float> {
  __device__ inline float4 operator()(curandStatePhilox4_32_10_t *state) const {
    return curand_normal4(state);
  }
  static constexpr int kReturnsCount = 4;
};

template <>
struct normal_distribution<double> {
  __device__ inline double2 operator()(
      curandStatePhilox4_32_10_t *state) const {
    return curand_normal2_double(state);
  }
  static constexpr int kReturnsCount = 2;
};

#else
template <typename T>
struct uniform_distribution {
  __device__ inline T operator()(hiprandStatePhilox4_32_10_t *state) const {
    return hiprand_uniform(state);
  }
  static constexpr int kReturnsCount = 1;
};

template <>
struct uniform_distribution<float> {
  __device__ inline float4 operator()(
      hiprandStatePhilox4_32_10_t *state) const {
    return hiprand_uniform4(state);
  }
  static constexpr int kReturnsCount = 4;
};

template <>
struct uniform_distribution<double> {
  __device__ inline double2 operator()(
      hiprandStatePhilox4_32_10_t *state) const {
    return hiprand_uniform2_double(state);
  }
  static constexpr int kReturnsCount = 2;
};

template <>
struct uniform_distribution<uint32_t> {
  __device__ inline uint4 operator()(hiprandStatePhilox4_32_10_t *state) const {
    return hiprand4(state);
  }
  static constexpr int kReturnsCount = 4;
};

template <>
struct uniform_distribution<uint64_t> {
  __device__ inline ulonglong2 operator()(
      hiprandStatePhilox4_32_10_t *state) const {
    ulonglong2 result;
    uint4 rand = hiprand4(state);
    result.x = (uint64_t)rand.x << 32 | rand.y;
    result.y = (uint64_t)rand.z << 32 | rand.w;
    return result;
  }
  static constexpr int kReturnsCount = 2;
};

template <>
struct normal_distribution<float> {
  __device__ inline float4 operator()(
      hiprandStatePhilox4_32_10_t *state) const {
    return hiprand_normal4(state);
  }
  static constexpr int kReturnsCount = 4;
};

template <>
struct normal_distribution<double> {
  __device__ inline double2 operator()(
      hiprandStatePhilox4_32_10_t *state) const {
    return hiprand_normal2_double(state);
  }
  static constexpr int kReturnsCount = 2;
};
#endif

/******** Launch GPU function of distribution and transformation *********/
template <typename T, typename DistOp, typename TransformOp>
__global__ void DistributionKernel(size_t size,
                                   uint64_t seed,
                                   uint64_t offset,
                                   DistOp dist,
                                   TransformOp trans,
                                   T *out_data,
                                   size_t stride) {
  size_t idx = static_cast<size_t>(BLOCK_ID_X) * BLOCK_NUM_X;
  static constexpr int kCount = DistOp::kReturnsCount;
#if defined(__NVCC__)
  curandStatePhilox4_32_10_t state;
  curand_init(seed, idx + THREAD_ID_X, offset, &state);
  using SType = curandStatePhilox4_32_10_t;
#else
  hiprandStatePhilox4_32_10_t state;
  hiprand_init(seed, idx + THREAD_ID_X, offset, &state);
  using SType = hiprandStatePhilox4_32_10_t;
#endif
  size_t total_thread = GRID_NUM_X * BLOCK_NUM_X;
  using MT = typename MPTypeTrait<T>::Type;
  MT args[kCount];
  T result[kCount];
  for (size_t i = idx; i < size; i += total_thread * kCount) {
    kps::ElementwiseRandom<SType, MT, kCount, DistOp>(&args[0], dist, &state);
    kps::ElementwiseUnary<MT, T, kCount, 1, TransformOp>(
        &result[0], &args[0], trans);
    kps::WriteData<T, T, kCount, 1, true>(
        out_data + i, &result[0], size - i, 1, stride, 1);
    __syncthreads();
  }
}

template <typename T, typename DistOp, typename TransformOp>
void deterministic_distribution_and_transform(const GPUContext &dev_ctx,
                                              T *out_data,
                                              int64_t size,
                                              DistOp dist,
                                              TransformOp trans,
                                              int seed = 0) {
  if (size <= 0) return;
  constexpr int kCount = DistOp::kReturnsCount;
  auto cfg = funcs::GetDeterministicRNGConfig(size, kCount);
  size_t total_thread = cfg.block_size * cfg.grid_size;
  uint64_t actual_seed = 0;
  uint64_t offset = 0;
  if (seed == 0) {
    auto seed_offset = dev_ctx.GetGenerator()->IncrementOffset(cfg.increment);
    actual_seed = seed_offset.first;
    offset = seed_offset.second;
  } else {
    actual_seed = static_cast<uint64_t>(static_cast<uint32_t>(seed));
  }
  DistributionKernel<T, DistOp, TransformOp>
      <<<cfg.grid_size, cfg.block_size, 0, dev_ctx.stream()>>>(
          static_cast<size_t>(size),
          actual_seed,
          offset,
          dist,
          trans,
          out_data,
          total_thread);
}

template <typename T, typename DistOp, typename TransformOp>
void distribution_and_transform(const GPUContext &dev_ctx,
                                DenseTensor *out,
                                DistOp dist,
                                TransformOp trans) {
  T *out_data = dev_ctx.template Alloc<T>(out);
  int64_t size = out->numel();
  if (size == 0) return;
  auto gen_cuda = dev_ctx.GetGenerator();

  if (funcs::IsDeterministicRNG()) {
    deterministic_distribution_and_transform<T, DistOp, TransformOp>(
        dev_ctx, out_data, size, dist, trans);
    return;
  }

  constexpr int kCount = DistOp::kReturnsCount;
  constexpr int64_t kBlockSize = 256;
  int64_t device_id = dev_ctx.GetPlace().GetDeviceId();
  const auto &prop = phi::backends::gpu::GetDeviceProperties(device_id);
  const int64_t max_grid_size =
      (prop.maxThreadsPerMultiProcessor / kBlockSize) *
      prop.multiProcessorCount;

  auto calc_grid = [&](int64_t n) -> int64_t {
    int64_t expect_grid = (n + kBlockSize - 1) / kBlockSize;
    return expect_grid > max_grid_size ? max_grid_size : expect_grid;
  };
  // Mirrors torch's calc_execution_policy: the philox increment is
  // ceil(n / (threads * unroll)) rounds, each reserving 4 counter slots
  // (max_generator_offsets_per_curand_call).
  auto calc_increment = [&](int64_t n) -> uint64_t {
    int64_t grid = calc_grid(n);
    return ((static_cast<uint64_t>(n) - 1) /
                (static_cast<uint64_t>(kBlockSize) * grid * kCount) +
            1) *
           4;
  };
  auto launch_chunk = [&](T *data, int64_t n) {
    int64_t grid = calc_grid(n);
    auto seed_offset = gen_cuda->IncrementOffset(calc_increment(n));
    DistributionKernel<T, DistOp, TransformOp>
        <<<grid, kBlockSize, 0, dev_ctx.stream()>>>(
            n,
            seed_offset.first,
            seed_offset.second,
            dist,
            trans,
            data,
            static_cast<size_t>(kBlockSize) * grid);
  };

  // torch's distribution_nullary_kernel requires a 32-bit indexable
  // TensorIterator: numel <= INT32_MAX and the max byte offset
  // 1 + (numel - 1) * sizeof(T) <= INT32_MAX. The freshly allocated output
  // is dense, so this cheap check is equivalent to building the iterator.
  constexpr int64_t kInt32Max = std::numeric_limits<int32_t>::max();
  if (size <= kInt32Max &&
      1 + (size - 1) * static_cast<int64_t>(sizeof(T)) <= kInt32Max) {
    launch_chunk(out_data, size);
    return;
  }

  // Bit-exact port of torch's big-tensor path (DistributionTemplates.h):
  // the top-level call reserves a full-size philox increment *before*
  // noticing 32-bit indexing is impossible, so that increment is consumed
  // but never used by any kernel.
  gen_cuda->IncrementOffset(calc_increment(size));

  // This helper (and DistributionKernel) has always written the output
  // linearly; make the long-standing contiguity precondition explicit now
  // that the big-tensor path derives chunk offsets from tensor strides.
  PADDLE_ENFORCE_EQ(out->meta().is_contiguous(),
                    true,
                    common::errors::InvalidArgument(
                        "distribution_and_transform requires a contiguous "
                        "output tensor when numel exceeds the 32-bit "
                        "indexing range."));

  // with_32bit_indexing() (the DenseTensorIterator port of torch's
  // TensorIterator::with_32bit_indexing) halves the largest-extent dim until
  // every chunk is 32-bit indexable and yields chunks in ascending memory
  // order; each chunk then reserves its own philox increment and launches
  // independently.
  DenseTensorIteratorConfig config;
  config.add_output(*out);
  DenseTensorIterator iter = config.build();
  for (auto &sub_iter : iter.with_32bit_indexing()) {
    launch_chunk(static_cast<T *>(sub_iter.data_ptr(0)), sub_iter.numel());
  }
}

#endif

}  // namespace funcs
}  // namespace phi
