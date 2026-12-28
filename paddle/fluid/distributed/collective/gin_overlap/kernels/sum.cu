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

// sum.cu: the sum kernels declared in sum.h. It has three entry points:
//   - intra-node sum: SumKernel<false, true, true>, 512 threads, through
//     LaunchIntraNodeSum; the sources are the ranks of the node.
//   - opt-in intra-node NVLS multimem sum: IntraNodeMultimemSumKernel, 1024
//     threads, through LaunchIntraNodeMultimemSum (enabled via
//     PADDLE_GIN_INTRA_NVLS=1); uses NVSwitch hardware multicast tree
//     add-reduce (multimem.ld_reduce.global.add.v4.f32) directly over the send
//     window. Because hardware tree reduction uses a different floating-point
//     summation order than SumKernel's ring order, it is not guaranteed to be
//     bitwise identical to LaunchIntraNodeSum (keep PADDLE_GIN_INTRA_NVLS
//     fixed when aligning loss/grad bitwise or reproducing exact runs).
//   - final sum: SumKernel<true, false, false>, 256 threads, through
//     LaunchFinalSum; the sources are the nodes (dense bucket,
//     self_index = node index) or the ranks of the expert group (expert
//     bucket, self_index = rank in the group).
//
// Constraints (for SumKernel)
//   - Summation order: ring order, starting at self_index + 1 and going once
//     around, from sum = 0.
//   - kScale = true: each term is __fadd_rn(sum, __fmul_rn(value, scale)).
//     kScale = false: each term is sum += value.
//   - The float4 path and the scalar path give the same bits: the float4 path
//     loads up to 8 sources first and then adds them in source order, one
//     component at a time.
#include "paddle/fluid/distributed/collective/gin_overlap/kernels/sum.h"

#include <cstdint>

namespace paddle {
namespace distributed {
namespace {

constexpr int kSourcesPerBatch = 8;

template <bool kScale>
__device__ __forceinline__ void Accumulate(float* sum,
                                           float value,
                                           float scale) {
  if constexpr (kScale) {
    *sum = __fadd_rn(*sum, __fmul_rn(value, scale));
  } else {
    *sum += value;
  }
}

template <bool kScale>
__device__ __forceinline__ void Accumulate4(float4* sum,
                                            const float4& value,
                                            float scale) {
  Accumulate<kScale>(&sum->x, value.x, scale);
  Accumulate<kScale>(&sum->y, value.y, scale);
  Accumulate<kScale>(&sum->z, value.z, scale);
  Accumulate<kScale>(&sum->w, value.w, scale);
}

// Row of recv that holds `source`.
template <bool kSkipSelf>
__device__ __forceinline__ size_t RecvRow(int source, int self_index) {
  if constexpr (kSkipSelf) {
    return static_cast<size_t>(source - (source > self_index));
  } else {
    return static_cast<size_t>(source);
  }
}

// Whether the float4 path applies: numel and every stride that is read are
// multiples of 4, and self_values and recv are 16-byte aligned.
// size_bits / address_bits are the OR of those sizes / addresses, so their low
// bits are 0 only when they are 0 in every one.
template <bool kMultiShard>
__device__ __forceinline__ bool CanUseFloat4(const float* self_values,
                                             const float* recv,
                                             const SumLayout& layout) {
  size_t size_bits = layout.numel | layout.recv_row_stride;
  if constexpr (kMultiShard) {
    size_bits |= layout.self_shard_stride | layout.recv_shard_stride;
  }
  const uintptr_t address_bits = reinterpret_cast<uintptr_t>(self_values) |
                                 reinterpret_cast<uintptr_t>(recv);
  return (size_bits & 3) == 0 && (address_bits & 15) == 0;
}

template <bool kScale, bool kSkipSelf, bool kMultiShard>
__global__ void SumKernel(float* self_values,
                          const float* __restrict__ recv,
                          SumLayout layout,
                          float scale) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const size_t first_index =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int num_sources = layout.num_sources;
  const int self_index = layout.self_index;
  const size_t num_shards =
      kMultiShard ? static_cast<size_t>(layout.num_shards) : 1;

  if (CanUseFloat4<kMultiShard>(self_values, recv, layout)) {
    // in float4 units
    const size_t numel4 = layout.numel / 4;
    const size_t self_shard_stride4 = layout.self_shard_stride / 4;
    const size_t recv_row_stride4 = layout.recv_row_stride / 4;
    const size_t recv_shard_stride4 = layout.recv_shard_stride / 4;
    float4* self_values4 = reinterpret_cast<float4*>(self_values);
    const float4* recv4 = reinterpret_cast<const float4*>(recv);
    const size_t total_numel4 = num_shards * numel4;
    for (size_t index = first_index; index < total_numel4;
         index += grid_stride) {
      size_t shard = 0;
      size_t element = index;
      if constexpr (kMultiShard) {
        shard = index / numel4;
        element = index - shard * numel4;
      }
      float4* self_element =
          self_values4 + shard * self_shard_stride4 + element;
      const float4* recv_element = recv4 + shard * recv_shard_stride4 + element;
      float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int batch_start = 0; batch_start < num_sources;
           batch_start += kSourcesPerBatch) {
        float4 batch_values[kSourcesPerBatch];
#pragma unroll
        for (int batch_offset = 0; batch_offset < kSourcesPerBatch;
             ++batch_offset) {
          const int ring_step = batch_start + batch_offset;
          if (ring_step < num_sources) {
            const int source = (self_index + 1 + ring_step) % num_sources;
            batch_values[batch_offset] =
                *((source == self_index)
                      ? self_element
                      : recv_element + RecvRow<kSkipSelf>(source, self_index) *
                                           recv_row_stride4);
          }
        }
#pragma unroll
        for (int batch_offset = 0; batch_offset < kSourcesPerBatch;
             ++batch_offset) {
          if (batch_start + batch_offset < num_sources)
            Accumulate4<kScale>(&sum, batch_values[batch_offset], scale);
        }
      }
      *self_element = sum;
    }
    return;
  }

  const size_t numel = layout.numel;
  const size_t total_numel = num_shards * numel;
  for (size_t index = first_index; index < total_numel; index += grid_stride) {
    size_t shard = 0;
    size_t element = index;
    if constexpr (kMultiShard) {
      shard = index / numel;
      element = index - shard * numel;
    }
    float* self_element =
        self_values + shard * layout.self_shard_stride + element;
    const float* recv_element =
        recv + shard * layout.recv_shard_stride + element;
    float sum = 0.f;
    for (int ring_step = 0; ring_step < num_sources; ++ring_step) {
      const int source = (self_index + 1 + ring_step) % num_sources;
      const float value =
          (source == self_index)
              ? *self_element
              : recv_element[RecvRow<kSkipSelf>(source, self_index) *
                             layout.recv_row_stride];
      Accumulate<kScale>(&sum, value, scale);
    }
    *self_element = sum;
  }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && \
    (__CUDACC_VER_MAJOR__ > 12 ||                     \
     (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 1))
#define GIN_OVERLAP_MULTIMEM_PTX_SUPPORTED 1
#else
#define GIN_OVERLAP_MULTIMEM_PTX_SUPPORTED 0
#endif

#if GIN_OVERLAP_MULTIMEM_PTX_SUPPORTED
__device__ __forceinline__ float4 MultimemLdReduceV4F32(const float4* addr) {
  float4 v;
  asm volatile("multimem.ld_reduce.global.add.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(__cvta_generic_to_global(addr)));
  return v;
}
#endif

// Warp-tiled NVLS multimem intra-node reduction. Each warp covers 32 * kUnroll
// float4 elements per tile, keeping kUnroll in-flight 128-bit hardware
// multicast load-reduces per thread to hide NVSwitch latency at small CTA
// counts. Each rank reduces and writes only its own column (node, rank_in_node)
// so intra-node columns are mutually disjoint.
// Note: unlike SumKernel's deterministic ring summation order, hardware
// multimem.ld_reduce performs a tree add-reduce in NVSwitch, so results are
// not guaranteed bitwise identical to LaunchIntraNodeSum (opt-in via
// PADDLE_GIN_INTRA_NVLS=1; fix the switch for bitwise precision comparisons).
template <int kUnroll>
__global__ void IntraNodeMultimemSumKernel(float* grad,
                                           const float* mm_grad,
                                           size_t numel,
                                           int ranks_per_node,
                                           int num_nodes,
                                           int rank_in_node) {
#if GIN_OVERLAP_MULTIMEM_PTX_SUPPORTED
  const int warp_in_cta = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int warps_per_cta = static_cast<int>(blockDim.x >> 5);
  const size_t global_warp =
      static_cast<size_t>(blockIdx.x) * warps_per_cta + warp_in_cta;
  const size_t total_warps = static_cast<size_t>(gridDim.x) * warps_per_cta;

  const size_t numel4 = numel >> 2;
  constexpr size_t kTileVecs = static_cast<size_t>(32) * kUnroll;
  const size_t tiles_per_shard = (numel4 + kTileVecs - 1) / kTileVecs;
  const size_t total_tiles = static_cast<size_t>(num_nodes) * tiles_per_shard;

  float4* grad4 = reinterpret_cast<float4*>(grad);
  const float4* mm_grad4 = reinterpret_cast<const float4*>(mm_grad);

  for (size_t t = global_warp; t < total_tiles; t += total_warps) {
    const size_t node = t / tiles_per_shard;
    const size_t tile_idx = t - node * tiles_per_shard;
    const size_t shard_offset4 = (node * static_cast<size_t>(ranks_per_node) +
                                  static_cast<size_t>(rank_in_node)) *
                                 numel4;
    const float4* src_shard = mm_grad4 + shard_offset4;
    float4* dst_shard = grad4 + shard_offset4;
    const size_t base = tile_idx * kTileVecs;

    if (base + kTileVecs <= numel4) {
      float4 v[kUnroll];
#pragma unroll
      for (int u = 0; u < kUnroll; ++u) {
        v[u] = MultimemLdReduceV4F32(src_shard + base +
                                     static_cast<size_t>(u) * 32 + lane);
      }
#pragma unroll
      for (int u = 0; u < kUnroll; ++u) {
        dst_shard[base + static_cast<size_t>(u) * 32 + lane] = v[u];
      }
    } else {
#pragma unroll
      for (int u = 0; u < kUnroll; ++u) {
        const size_t e = base + static_cast<size_t>(u) * 32 + lane;
        if (e < numel4) {
          dst_shard[e] = MultimemLdReduceV4F32(src_shard + e);
        }
      }
    }
  }
#else
  __trap();
#endif
}

}  // namespace

template <bool kScale, bool kSkipSelf, bool kMultiShard>
cudaError_t LaunchSum(float* self_values,
                      const float* recv,
                      const SumLayout& layout,
                      float scale,
                      int num_blocks,
                      cudaStream_t stream,
                      int num_threads) {
  if (layout.num_sources < 1 || layout.self_index < 0 ||
      layout.self_index >= layout.num_sources || layout.num_shards < 1 ||
      (!kMultiShard && layout.num_shards != 1)) {
    return cudaErrorInvalidValue;
  }
  SumKernel<kScale, kSkipSelf, kMultiShard>
      <<<num_blocks, num_threads, 0, stream>>>(
          self_values, recv, layout, scale);
  return cudaGetLastError();
}

template cudaError_t LaunchSum<false, true, true>(
    float*, const float*, const SumLayout&, float, int, cudaStream_t, int);
template cudaError_t LaunchSum<true, false, false>(
    float*, const float*, const SumLayout&, float, int, cudaStream_t, int);

cudaError_t LaunchIntraNodeSum(float* grad,
                               const float* intra_recv,
                               size_t numel,
                               int ranks_per_node,
                               int num_nodes,
                               int rank_in_node,
                               int num_blocks,
                               cudaStream_t stream,
                               int num_threads) {
  SumLayout layout;
  layout.num_sources = ranks_per_node;
  layout.self_index = rank_in_node;
  layout.num_shards = num_nodes;
  layout.numel = numel;
  layout.self_shard_stride = static_cast<size_t>(ranks_per_node) * numel;
  layout.recv_row_stride = static_cast<size_t>(num_nodes) * numel;
  layout.recv_shard_stride = numel;
  float* self_values = grad + static_cast<size_t>(rank_in_node) * numel;
  return LaunchSum<false, true, true>(
      self_values, intra_recv, layout, 1.f, num_blocks, stream, num_threads);
}

cudaError_t LaunchIntraNodeMultimemSum(float* grad,
                                       const float* mm_grad,
                                       size_t numel,
                                       int ranks_per_node,
                                       int num_nodes,
                                       int rank_in_node,
                                       int num_blocks,
                                       cudaStream_t stream,
                                       int num_threads) {
  if (grad == nullptr || mm_grad == nullptr || ranks_per_node < 1 ||
      num_nodes < 1 || rank_in_node < 0 || rank_in_node >= ranks_per_node ||
      num_blocks < 1 || num_threads < 32 || num_threads > 1024 ||
      (num_threads & 31) != 0 || (numel & 3) != 0 ||
      (reinterpret_cast<uintptr_t>(grad) & 15) != 0 ||
      (reinterpret_cast<uintptr_t>(mm_grad) & 15) != 0) {
    return cudaErrorInvalidValue;
  }
  if (numel == 0) {
    return cudaSuccess;
  }
#if !defined(__CUDACC_VER_MAJOR__) || __CUDACC_VER_MAJOR__ < 12 || \
    (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ < 1)
  return cudaErrorNotSupported;
#else
  constexpr int kUnroll = 4;
  IntraNodeMultimemSumKernel<kUnroll><<<num_blocks, num_threads, 0, stream>>>(
      grad, mm_grad, numel, ranks_per_node, num_nodes, rank_in_node);
  return cudaGetLastError();
#endif
}

cudaError_t LaunchFinalSum(float* shard,
                           const float* recv,
                           size_t numel,
                           int num_sources,
                           int self_index,
                           float scale,
                           int num_blocks,
                           cudaStream_t stream,
                           int num_threads) {
  SumLayout layout;
  layout.num_sources = num_sources;
  layout.self_index = self_index;
  layout.num_shards = 1;
  layout.numel = numel;
  layout.self_shard_stride = 0;
  layout.recv_row_stride = numel;
  layout.recv_shard_stride = 0;
  return LaunchSum<true, false, false>(
      shard, recv, layout, scale, num_blocks, stream, num_threads);
}

}  // namespace distributed
}  // namespace paddle
