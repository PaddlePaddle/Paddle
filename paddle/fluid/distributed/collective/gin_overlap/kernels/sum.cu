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

// sum.cu: sum kernels declared in sum.h.
//   - intra-node sum: SumKernel<..., false, true, true>, 512 threads, through
//     LaunchIntraNodeSum; the sources are the ranks of the node.
//   - final sum: SumKernel<..., true, false, false>, 256 threads, through
//     LaunchFinalSum; the sources are the nodes (dense bucket,
//     self_index = node index) or the ranks of the expert group (expert
//     bucket, self_index = rank in the group).
//   - 2D-mesh sums: MeshIntraSumKernel (LaunchMeshIntraSum) and
//     OutOfPlaceSumKernel (LaunchMeshRowSum, LaunchMeshFinalSum).
//
// Constraints
//   - Summation order: ring order, starting at self_index + 1 and going once
//     around, from sum = 0 (ending at self_index).
//   - kScale = true: each term is __fadd_rn(sum, __fmul_rn(value, scale)).
//     kScale = false: each term is sum += value.
//   - The 256-bit (Float8), 128-bit (float4), and scalar paths produce the
//     exact same bits: each vector lane accumulates the sources independently
//     in the same ring order and with the same rounding.
#include "paddle/fluid/distributed/collective/gin_overlap/kernels/sum.h"

#include <cstddef>
#include <cstdint>
#include <limits>

namespace paddle {
namespace distributed {
namespace {

constexpr int kSourcesPerBatch4 = 8;
constexpr int kSourcesPerBatch8 = 4;

// 256-bit aligned vector of 8 floats. Emits native 256-bit global loads/stores
// on architectures that support them and pairs of 128-bit accesses otherwise.
struct alignas(32) Float8 {
  float4 a;
  float4 b;
};

// Precomputed 32-bit unsigned divmod (Granlund-Montgomery): replaces 64-bit
// device division with __umulhi + shifts when total work fits in uint32_t.
struct FastDivMod32 {
  uint32_t divisor;
  uint32_t multiplier;
  uint32_t shift1;
  uint32_t shift2;

  __host__ static FastDivMod32 Create(uint32_t d) {
    FastDivMod32 fd{d, 0, 0, 0};
    if (d <= 1) {
      return fd;
    }
    uint32_t log2_ceil = 0;
    uint32_t v = d - 1;
    while (v > 0) {
      v >>= 1;
      ++log2_ceil;
    }
    if ((d & (d - 1)) == 0) {
      fd.shift1 = 1;
      fd.shift2 = log2_ceil - 1;
      return fd;
    }
    const uint64_t pow2_l = uint64_t{1} << log2_ceil;
    const uint64_t m = ((uint64_t{1} << 32) * (pow2_l - d)) / d + 1;
    fd.multiplier = static_cast<uint32_t>(m);
    fd.shift1 = 1;
    fd.shift2 = log2_ceil - 1;
    return fd;
  }

  __device__ __forceinline__ void DivMod(uint32_t n,
                                         uint32_t* q,
                                         uint32_t* r) const {
    const uint32_t t = __umulhi(n, multiplier);
    const uint32_t quot = (t + ((n - t) >> shift1)) >> shift2;
    *q = quot;
    *r = n - quot * divisor;
  }
};

struct RowOffsets7 {
  size_t off[7];
};

template <bool kSkipSelf>
__device__ __forceinline__ RowOffsets7 MakeRowOffsets7(int self_index,
                                                       size_t recv_row_stride) {
  RowOffsets7 res;
  const int row_mod = kSkipSelf ? 7 : 8;
  int row = kSkipSelf ? (self_index == 7 ? 0 : self_index)
                      : (self_index + 1 == 8 ? 0 : self_index + 1);
#pragma unroll
  for (int k = 0; k < 7; ++k) {
    res.off[k] = static_cast<size_t>(row) * recv_row_stride;
    if (++row == row_mod) row = 0;
  }
  return res;
}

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

template <bool kScale>
__device__ __forceinline__ void Accumulate8(Float8* sum,
                                            const Float8& value,
                                            float scale) {
  Accumulate4<kScale>(&sum->a, value.a, scale);
  Accumulate4<kScale>(&sum->b, value.b, scale);
}

// Ring-order sum of one float4 element without inner-loop modulo or self
// branch. In ring order starting at (self_index + 1) % num_sources, the first
// num_sources - 1 sources are always recv rows and the final source is always
// self_element.
template <bool kScale, bool kSkipSelf, int kFixedSources>
__device__ __forceinline__ float4 RingSumFloat4(const float4* self_element,
                                                const float4* recv_element,
                                                size_t recv_row_stride4,
                                                int num_sources,
                                                int self_index,
                                                float scale,
                                                const RowOffsets7& row_off) {
  float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
  if constexpr (kFixedSources == 1) {
    const float4 v0 = *self_element;
    Accumulate4<kScale>(&sum, v0, scale);
    return sum;
  } else if constexpr (kFixedSources == 8) {
    const float4 v0 = *(recv_element + row_off.off[0]);
    const float4 v1 = *(recv_element + row_off.off[1]);
    const float4 v2 = *(recv_element + row_off.off[2]);
    const float4 v3 = *(recv_element + row_off.off[3]);
    const float4 v4 = *(recv_element + row_off.off[4]);
    const float4 v5 = *(recv_element + row_off.off[5]);
    const float4 v6 = *(recv_element + row_off.off[6]);
    const float4 v7 = *self_element;
    Accumulate4<kScale>(&sum, v0, scale);
    Accumulate4<kScale>(&sum, v1, scale);
    Accumulate4<kScale>(&sum, v2, scale);
    Accumulate4<kScale>(&sum, v3, scale);
    Accumulate4<kScale>(&sum, v4, scale);
    Accumulate4<kScale>(&sum, v5, scale);
    Accumulate4<kScale>(&sum, v6, scale);
    Accumulate4<kScale>(&sum, v7, scale);
    return sum;
  } else {
    const int num_recv = num_sources - 1;
    if (num_recv == 0) {
      const float4 self_val = *self_element;
      Accumulate4<kScale>(&sum, self_val, scale);
      return sum;
    }
    const int row_mod = kSkipSelf ? num_recv : num_sources;
    int row = kSkipSelf ? (self_index == num_recv ? 0 : self_index)
                        : (self_index + 1 == num_sources ? 0 : self_index + 1);
    const float4* ptr =
        recv_element + static_cast<size_t>(row) * recv_row_stride4;

    int step = 0;
    for (; step + kSourcesPerBatch4 <= num_recv; step += kSourcesPerBatch4) {
      float4 batch_values[kSourcesPerBatch4];
#pragma unroll
      for (int i = 0; i < kSourcesPerBatch4; ++i) {
        batch_values[i] = *ptr;
        if (++row == row_mod) {
          row = 0;
          ptr = recv_element;
        } else {
          ptr += recv_row_stride4;
        }
      }
#pragma unroll
      for (int i = 0; i < kSourcesPerBatch4; ++i) {
        Accumulate4<kScale>(&sum, batch_values[i], scale);
      }
    }
    const int rem = num_recv - step;
    float4 tail_values[kSourcesPerBatch4 - 1];
#pragma unroll
    for (int i = 0; i < kSourcesPerBatch4 - 1; ++i) {
      if (i < rem) {
        tail_values[i] = *ptr;
        if (++row == row_mod) {
          row = 0;
          ptr = recv_element;
        } else {
          ptr += recv_row_stride4;
        }
      }
    }
    const float4 self_val = *self_element;
#pragma unroll
    for (int i = 0; i < kSourcesPerBatch4 - 1; ++i) {
      if (i < rem) {
        Accumulate4<kScale>(&sum, tail_values[i], scale);
      }
    }
    Accumulate4<kScale>(&sum, self_val, scale);
    return sum;
  }
}

template <bool kScale, bool kSkipSelf, int kFixedSources>
__device__ __forceinline__ Float8 RingSumFloat8(const Float8* self_element,
                                                const Float8* recv_element,
                                                size_t recv_row_stride8,
                                                int num_sources,
                                                int self_index,
                                                float scale,
                                                const RowOffsets7& row_off) {
  Float8 sum;
  sum.a = make_float4(0.f, 0.f, 0.f, 0.f);
  sum.b = make_float4(0.f, 0.f, 0.f, 0.f);
  if constexpr (kFixedSources == 1) {
    const Float8 v0 = *self_element;
    Accumulate8<kScale>(&sum, v0, scale);
    return sum;
  } else if constexpr (kFixedSources == 8) {
    const Float8 v0 = *(recv_element + row_off.off[0]);
    const Float8 v1 = *(recv_element + row_off.off[1]);
    const Float8 v2 = *(recv_element + row_off.off[2]);
    const Float8 v3 = *(recv_element + row_off.off[3]);
    Accumulate8<kScale>(&sum, v0, scale);
    Accumulate8<kScale>(&sum, v1, scale);
    Accumulate8<kScale>(&sum, v2, scale);
    Accumulate8<kScale>(&sum, v3, scale);
    const Float8 v4 = *(recv_element + row_off.off[4]);
    const Float8 v5 = *(recv_element + row_off.off[5]);
    const Float8 v6 = *(recv_element + row_off.off[6]);
    const Float8 v7 = *self_element;
    Accumulate8<kScale>(&sum, v4, scale);
    Accumulate8<kScale>(&sum, v5, scale);
    Accumulate8<kScale>(&sum, v6, scale);
    Accumulate8<kScale>(&sum, v7, scale);
    return sum;
  } else {
    const int num_recv = num_sources - 1;
    if (num_recv == 0) {
      const Float8 self_val = *self_element;
      Accumulate8<kScale>(&sum, self_val, scale);
      return sum;
    }
    const int row_mod = kSkipSelf ? num_recv : num_sources;
    int row = kSkipSelf ? (self_index == num_recv ? 0 : self_index)
                        : (self_index + 1 == num_sources ? 0 : self_index + 1);
    const Float8* ptr =
        recv_element + static_cast<size_t>(row) * recv_row_stride8;

    int step = 0;
    for (; step + kSourcesPerBatch8 <= num_recv; step += kSourcesPerBatch8) {
      Float8 batch_values[kSourcesPerBatch8];
#pragma unroll
      for (int i = 0; i < kSourcesPerBatch8; ++i) {
        batch_values[i] = *ptr;
        if (++row == row_mod) {
          row = 0;
          ptr = recv_element;
        } else {
          ptr += recv_row_stride8;
        }
      }
#pragma unroll
      for (int i = 0; i < kSourcesPerBatch8; ++i) {
        Accumulate8<kScale>(&sum, batch_values[i], scale);
      }
    }
    const int rem = num_recv - step;
    Float8 tail_values[kSourcesPerBatch8 - 1];
#pragma unroll
    for (int i = 0; i < kSourcesPerBatch8 - 1; ++i) {
      if (i < rem) {
        tail_values[i] = *ptr;
        if (++row == row_mod) {
          row = 0;
          ptr = recv_element;
        } else {
          ptr += recv_row_stride8;
        }
      }
    }
    const Float8 self_val = *self_element;
#pragma unroll
    for (int i = 0; i < kSourcesPerBatch8 - 1; ++i) {
      if (i < rem) {
        Accumulate8<kScale>(&sum, tail_values[i], scale);
      }
    }
    Accumulate8<kScale>(&sum, self_val, scale);
    return sum;
  }
}

template <bool kScale, bool kSkipSelf, int kFixedSources>
__device__ __forceinline__ float RingSumScalar(const float* self_element,
                                               const float* recv_element,
                                               size_t recv_row_stride,
                                               int num_sources,
                                               int self_index,
                                               float scale,
                                               const RowOffsets7& row_off) {
  float sum = 0.f;
  if constexpr (kFixedSources == 1) {
    Accumulate<kScale>(&sum, *self_element, scale);
    return sum;
  } else if constexpr (kFixedSources == 8) {
    const float v0 = *(recv_element + row_off.off[0]);
    const float v1 = *(recv_element + row_off.off[1]);
    const float v2 = *(recv_element + row_off.off[2]);
    const float v3 = *(recv_element + row_off.off[3]);
    const float v4 = *(recv_element + row_off.off[4]);
    const float v5 = *(recv_element + row_off.off[5]);
    const float v6 = *(recv_element + row_off.off[6]);
    const float v7 = *self_element;
    Accumulate<kScale>(&sum, v0, scale);
    Accumulate<kScale>(&sum, v1, scale);
    Accumulate<kScale>(&sum, v2, scale);
    Accumulate<kScale>(&sum, v3, scale);
    Accumulate<kScale>(&sum, v4, scale);
    Accumulate<kScale>(&sum, v5, scale);
    Accumulate<kScale>(&sum, v6, scale);
    Accumulate<kScale>(&sum, v7, scale);
    return sum;
  } else {
    const int num_recv = num_sources - 1;
    if (num_recv > 0) {
      const int row_mod = kSkipSelf ? num_recv : num_sources;
      int row = kSkipSelf
                    ? (self_index == num_recv ? 0 : self_index)
                    : (self_index + 1 == num_sources ? 0 : self_index + 1);
      const float* ptr =
          recv_element + static_cast<size_t>(row) * recv_row_stride;
      for (int step = 0; step < num_recv; ++step) {
        Accumulate<kScale>(&sum, *ptr, scale);
        if (++row == row_mod) {
          row = 0;
          ptr = recv_element;
        } else {
          ptr += recv_row_stride;
        }
      }
    }
    Accumulate<kScale>(&sum, *self_element, scale);
    return sum;
  }
}

template <typename VecT, bool kScale, bool kSkipSelf, int kFixedSources>
__device__ __forceinline__ VecT RingSumVec(const VecT* self_element,
                                           const VecT* recv_element,
                                           size_t recv_row_stride_v,
                                           int num_sources,
                                           int self_index,
                                           float scale,
                                           const RowOffsets7& row_off) {
  constexpr size_t kVecWidth = sizeof(VecT) / sizeof(float);
  if constexpr (kVecWidth == 8) {
    return RingSumFloat8<kScale, kSkipSelf, kFixedSources>(self_element,
                                                           recv_element,
                                                           recv_row_stride_v,
                                                           num_sources,
                                                           self_index,
                                                           scale,
                                                           row_off);
  } else if constexpr (kVecWidth == 4) {
    return RingSumFloat4<kScale, kSkipSelf, kFixedSources>(self_element,
                                                           recv_element,
                                                           recv_row_stride_v,
                                                           num_sources,
                                                           self_index,
                                                           scale,
                                                           row_off);
  } else {
    return RingSumScalar<kScale, kSkipSelf, kFixedSources>(self_element,
                                                           recv_element,
                                                           recv_row_stride_v,
                                                           num_sources,
                                                           self_index,
                                                           scale,
                                                           row_off);
  }
}

inline int ComputeEffectiveBlocks(size_t work_units,
                                  int num_blocks,
                                  int num_threads) {
  if (work_units == 0) return 0;
  const size_t threads = static_cast<size_t>(num_threads);
  const size_t needed = (work_units - 1) / threads + 1;
  const size_t cap = static_cast<size_t>(num_blocks);
  return static_cast<int>(needed < cap ? needed : cap);
}

// Whether the 256-bit Float8 path should be used: requires 8-float size/stride
// alignment, 32-byte pointer alignment, and enough Float8 work units to keep
// the requested grid populated (avoiding block under-utilization on tiny
// workloads).
inline bool ShouldUseFloat8(size_t size_bits,
                            uintptr_t addr_bits,
                            size_t total_vec8,
                            int num_blocks,
                            int num_threads) {
  const size_t grid_threads =
      static_cast<size_t>(num_blocks) * static_cast<size_t>(num_threads);
  return (size_bits & 7) == 0 && (addr_bits & 31) == 0 &&
         total_vec8 >= grid_threads;
}

template <typename VecT, bool kScale, bool kSkip, bool kMulti, int kFixed>
__global__ void SumKernel(float* self_values_raw,
                          const float* __restrict__ recv_raw,
                          SumLayout layout,
                          float scale,
                          FastDivMod32 numel_div,
                          bool use_fast_div) {
  constexpr size_t kVecWidth = sizeof(VecT) / sizeof(float);
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const size_t first_index =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int num_sources = kFixed > 0 ? kFixed : layout.num_sources;
  const int self_index = layout.self_index;
  const size_t num_shards = kMulti ? static_cast<size_t>(layout.num_shards) : 1;
  const size_t numel_v = layout.numel / kVecWidth;
  const size_t total_v = num_shards * numel_v;
  if (first_index >= total_v) return;

  const size_t self_shard_stride_v = layout.self_shard_stride / kVecWidth;
  const size_t recv_row_stride_v = layout.recv_row_stride / kVecWidth;
  const size_t recv_shard_stride_v = layout.recv_shard_stride / kVecWidth;
  VecT* self_values = reinterpret_cast<VecT*>(self_values_raw);
  const VecT* recv = reinterpret_cast<const VecT*>(recv_raw);

  RowOffsets7 row_off = {};
  if constexpr (kFixed == 8) {
    row_off = MakeRowOffsets7<kSkip>(self_index, recv_row_stride_v);
  }

  auto reduce_at = [&](size_t shard, size_t element) {
    VecT* self_element = self_values + shard * self_shard_stride_v + element;
    const VecT* recv_element = recv + shard * recv_shard_stride_v + element;
    *self_element = RingSumVec<VecT, kScale, kSkip, kFixed>(self_element,
                                                            recv_element,
                                                            recv_row_stride_v,
                                                            num_sources,
                                                            self_index,
                                                            scale,
                                                            row_off);
  };

  if constexpr (!kMulti) {
    (void)numel_div;
    (void)use_fast_div;
    for (size_t index = first_index; index < total_v; index += grid_stride) {
      reduce_at(0, index);
    }
  } else {
    if (use_fast_div) {
      for (size_t index = first_index; index < total_v; index += grid_stride) {
        uint32_t shard32 = 0;
        uint32_t elem32 = 0;
        numel_div.DivMod(static_cast<uint32_t>(index), &shard32, &elem32);
        reduce_at(static_cast<size_t>(shard32), static_cast<size_t>(elem32));
      }
    } else {
      for (size_t index = first_index; index < total_v; index += grid_stride) {
        const size_t shard = index / numel_v;
        const size_t element = index - shard * numel_v;
        reduce_at(shard, element);
      }
    }
  }
}

template <typename VecT, int kFixedSources>
__global__ void MeshIntraSumKernel(float* __restrict__ row_send_raw,
                                   const float* __restrict__ grad_raw,
                                   const float* __restrict__ intra_recv_raw,
                                   size_t numel,
                                   int ranks_per_node,
                                   int mesh_rows,
                                   int mesh_cols,
                                   int rank_in_node,
                                   FastDivMod32 numel_div,
                                   FastDivMod32 rows_div,
                                   bool use_fast_div) {
  constexpr size_t kVecWidth = sizeof(VecT) / sizeof(float);
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const size_t first_index =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int rpn = kFixedSources > 0 ? kFixedSources : ranks_per_node;
  const size_t mesh_rows_sz = static_cast<size_t>(mesh_rows);
  const size_t mesh_cols_sz = static_cast<size_t>(mesh_cols);
  const size_t num_nodes = mesh_rows_sz * mesh_cols_sz;
  const size_t numel_v = numel / kVecWidth;
  const size_t total_v = num_nodes * numel_v;
  if (first_index >= total_v) return;

  const size_t recv_row_stride_v = total_v;
  VecT* row_send = reinterpret_cast<VecT*>(row_send_raw);
  const VecT* grad = reinterpret_cast<const VecT*>(grad_raw);
  const VecT* recv = reinterpret_cast<const VecT*>(intra_recv_raw);

  RowOffsets7 row_off = {};
  if constexpr (kFixedSources == 8) {
    row_off = MakeRowOffsets7<true>(rank_in_node, recv_row_stride_v);
  }

  auto reduce_at =
      [&](size_t out_s, size_t out_col, size_t out_row, size_t element) {
        const size_t in_s = out_row * mesh_cols_sz + out_col;
        const VecT* self_element = grad +
                                   (in_s * static_cast<size_t>(rpn) +
                                    static_cast<size_t>(rank_in_node)) *
                                       numel_v +
                                   element;
        const VecT* recv_element = recv + in_s * numel_v + element;
        row_send[out_s * numel_v + element] =
            RingSumVec<VecT, false, true, kFixedSources>(self_element,
                                                         recv_element,
                                                         recv_row_stride_v,
                                                         rpn,
                                                         rank_in_node,
                                                         1.f,
                                                         row_off);
      };

  if (use_fast_div) {
    for (size_t index = first_index; index < total_v; index += grid_stride) {
      uint32_t out_s32 = 0;
      uint32_t elem32 = 0;
      uint32_t col32 = 0;
      uint32_t row32 = 0;
      numel_div.DivMod(static_cast<uint32_t>(index), &out_s32, &elem32);
      rows_div.DivMod(out_s32, &col32, &row32);
      reduce_at(static_cast<size_t>(out_s32),
                static_cast<size_t>(col32),
                static_cast<size_t>(row32),
                static_cast<size_t>(elem32));
    }
  } else {
    for (size_t index = first_index; index < total_v; index += grid_stride) {
      const size_t out_s = index / numel_v;
      const size_t element = index - out_s * numel_v;
      const size_t out_col = out_s / mesh_rows_sz;
      const size_t out_row = out_s - out_col * mesh_rows_sz;
      reduce_at(out_s, out_col, out_row, element);
    }
  }
}

template <typename VecT, bool kScale>
__global__ void OutOfPlaceSumKernel(float* __restrict__ dst_raw,
                                    const float* __restrict__ self_values_raw,
                                    const float* __restrict__ recv_raw,
                                    size_t numel,
                                    int num_sources,
                                    int self_index,
                                    float scale) {
  constexpr size_t kVecWidth = sizeof(VecT) / sizeof(float);
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const size_t first_index =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t numel_v = numel / kVecWidth;
  VecT* dst = reinterpret_cast<VecT*>(dst_raw);
  const VecT* self_values = reinterpret_cast<const VecT*>(self_values_raw);
  const VecT* recv = reinterpret_cast<const VecT*>(recv_raw);
  const RowOffsets7 unused_off = {};

  for (size_t index = first_index; index < numel_v; index += grid_stride) {
    dst[index] = RingSumVec<VecT, kScale, true, 0>(self_values + index,
                                                   recv + index,
                                                   numel_v,
                                                   num_sources,
                                                   self_index,
                                                   scale,
                                                   unused_off);
  }
}

template <bool kScale>
cudaError_t LaunchOutOfPlaceSum(float* dst,
                                const float* self_values,
                                const float* recv,
                                size_t numel,
                                int num_sources,
                                int self_index,
                                float scale,
                                int num_blocks,
                                cudaStream_t stream,
                                int num_threads) {
  if (num_sources < 1 || self_index < 0 || self_index >= num_sources) {
    return cudaErrorInvalidValue;
  }
  if (num_blocks < 1 || num_threads < 1) {
    return cudaErrorInvalidConfiguration;
  }
  if (numel == 0) return cudaSuccess;

  const uintptr_t addr_bits =
      reinterpret_cast<uintptr_t>(dst) |
      reinterpret_cast<uintptr_t>(self_values) |
      (num_sources > 1 ? reinterpret_cast<uintptr_t>(recv) : 0);

  auto launch = [&](auto vec_tag) -> cudaError_t {
    using VecT = decltype(vec_tag);
    constexpr size_t kVecWidth = sizeof(VecT) / sizeof(float);
    const size_t numel_v = numel / kVecWidth;
    const int effective_blocks =
        ComputeEffectiveBlocks(numel_v, num_blocks, num_threads);
    if (effective_blocks == 0) return cudaSuccess;
    OutOfPlaceSumKernel<VecT, kScale>
        <<<effective_blocks, num_threads, 0, stream>>>(
            dst, self_values, recv, numel, num_sources, self_index, scale);
    return cudaGetLastError();
  };

  if (ShouldUseFloat8(numel, addr_bits, numel / 8, num_blocks, num_threads)) {
    return launch(Float8{});
  }
  if ((numel & 3) == 0 && (addr_bits & 15) == 0) {
    return launch(float4{});
  }
  return launch(float{});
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
  if (num_blocks < 1 || num_threads < 1) {
    return cudaErrorInvalidConfiguration;
  }
  if (layout.numel == 0) return cudaSuccess;

  size_t size_bits = layout.numel | layout.recv_row_stride;
  if constexpr (kMultiShard) {
    size_bits |= layout.self_shard_stride | layout.recv_shard_stride;
  }
  const uintptr_t addr_bits = reinterpret_cast<uintptr_t>(self_values) |
                              reinterpret_cast<uintptr_t>(recv);
  const size_t num_shards =
      kMultiShard ? static_cast<size_t>(layout.num_shards) : 1;

  auto launch = [&](auto vec_tag) -> cudaError_t {
    using VecT = decltype(vec_tag);
    constexpr size_t kVecWidth = sizeof(VecT) / sizeof(float);
    const size_t numel_v = layout.numel / kVecWidth;
    const size_t total_v = num_shards * numel_v;
    const int effective_blocks =
        ComputeEffectiveBlocks(total_v, num_blocks, num_threads);
    if (effective_blocks == 0) return cudaSuccess;
    const bool use_fast_div =
        kMultiShard && (total_v <= std::numeric_limits<uint32_t>::max());
    const FastDivMod32 numel_div =
        use_fast_div ? FastDivMod32::Create(static_cast<uint32_t>(numel_v))
                     : FastDivMod32::Create(1);
    if constexpr (kMultiShard && !kScale && kSkipSelf) {
      if (layout.num_sources == 8) {
        SumKernel<VecT, kScale, kSkipSelf, kMultiShard, 8>
            <<<effective_blocks, num_threads, 0, stream>>>(
                self_values, recv, layout, scale, numel_div, use_fast_div);
        return cudaGetLastError();
      }
    }
    SumKernel<VecT, kScale, kSkipSelf, kMultiShard, 0>
        <<<effective_blocks, num_threads, 0, stream>>>(
            self_values, recv, layout, scale, numel_div, use_fast_div);
    return cudaGetLastError();
  };

  if (ShouldUseFloat8(size_bits,
                      addr_bits,
                      num_shards * (layout.numel / 8),
                      num_blocks,
                      num_threads)) {
    return launch(Float8{});
  }
  if ((size_bits & 3) == 0 && (addr_bits & 15) == 0) {
    return launch(float4{});
  }
  return launch(float{});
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

cudaError_t LaunchMeshIntraSum(float* row_send,
                               const float* grad,
                               const float* intra_recv,
                               size_t numel,
                               int ranks_per_node,
                               int mesh_rows,
                               int mesh_cols,
                               int rank_in_node,
                               int num_blocks,
                               cudaStream_t stream,
                               int num_threads) {
  if (ranks_per_node < 1 || rank_in_node < 0 ||
      rank_in_node >= ranks_per_node || mesh_rows < 1 || mesh_cols < 1) {
    return cudaErrorInvalidValue;
  }
  if (num_blocks < 1 || num_threads < 1) {
    return cudaErrorInvalidConfiguration;
  }
  if (numel == 0) return cudaSuccess;

  const uintptr_t addr_bits =
      reinterpret_cast<uintptr_t>(row_send) |
      reinterpret_cast<uintptr_t>(grad) |
      (ranks_per_node > 1 ? reinterpret_cast<uintptr_t>(intra_recv) : 0);
  const size_t num_nodes =
      static_cast<size_t>(mesh_rows) * static_cast<size_t>(mesh_cols);

  auto launch = [&](auto vec_tag) -> cudaError_t {
    using VecT = decltype(vec_tag);
    constexpr size_t kVecWidth = sizeof(VecT) / sizeof(float);
    const size_t numel_v = numel / kVecWidth;
    const size_t total_v = num_nodes * numel_v;
    const int effective_blocks =
        ComputeEffectiveBlocks(total_v, num_blocks, num_threads);
    if (effective_blocks == 0) return cudaSuccess;
    const bool use_fast_div = (total_v <= std::numeric_limits<uint32_t>::max());
    const FastDivMod32 numel_div =
        use_fast_div ? FastDivMod32::Create(static_cast<uint32_t>(numel_v))
                     : FastDivMod32::Create(1);
    const FastDivMod32 rows_div =
        FastDivMod32::Create(static_cast<uint32_t>(mesh_rows));
    if (ranks_per_node == 8) {
      MeshIntraSumKernel<VecT, 8>
          <<<effective_blocks, num_threads, 0, stream>>>(row_send,
                                                         grad,
                                                         intra_recv,
                                                         numel,
                                                         ranks_per_node,
                                                         mesh_rows,
                                                         mesh_cols,
                                                         rank_in_node,
                                                         numel_div,
                                                         rows_div,
                                                         use_fast_div);
    } else if (ranks_per_node == 1) {
      MeshIntraSumKernel<VecT, 1>
          <<<effective_blocks, num_threads, 0, stream>>>(row_send,
                                                         grad,
                                                         intra_recv,
                                                         numel,
                                                         ranks_per_node,
                                                         mesh_rows,
                                                         mesh_cols,
                                                         rank_in_node,
                                                         numel_div,
                                                         rows_div,
                                                         use_fast_div);
    } else {
      MeshIntraSumKernel<VecT, 0>
          <<<effective_blocks, num_threads, 0, stream>>>(row_send,
                                                         grad,
                                                         intra_recv,
                                                         numel,
                                                         ranks_per_node,
                                                         mesh_rows,
                                                         mesh_cols,
                                                         rank_in_node,
                                                         numel_div,
                                                         rows_div,
                                                         use_fast_div);
    }
    return cudaGetLastError();
  };

  if (ShouldUseFloat8(
          numel, addr_bits, num_nodes * (numel / 8), num_blocks, num_threads)) {
    return launch(Float8{});
  }
  if ((numel & 3) == 0 && (addr_bits & 15) == 0) {
    return launch(float4{});
  }
  return launch(float{});
}

cudaError_t LaunchMeshRowSum(float* dst,
                             const float* self_values,
                             const float* recv,
                             size_t numel,
                             int num_sources,
                             int self_index,
                             int num_blocks,
                             cudaStream_t stream,
                             int num_threads) {
  return LaunchOutOfPlaceSum<false>(dst,
                                    self_values,
                                    recv,
                                    numel,
                                    num_sources,
                                    self_index,
                                    1.f,
                                    num_blocks,
                                    stream,
                                    num_threads);
}

cudaError_t LaunchMeshFinalSum(float* dst,
                               const float* self_values,
                               const float* recv,
                               size_t numel,
                               int num_sources,
                               int self_index,
                               float scale,
                               int num_blocks,
                               cudaStream_t stream,
                               int num_threads) {
  return LaunchOutOfPlaceSum<true>(dst,
                                   self_values,
                                   recv,
                                   numel,
                                   num_sources,
                                   self_index,
                                   scale,
                                   num_blocks,
                                   stream,
                                   num_threads);
}

}  // namespace distributed
}  // namespace paddle
