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

// sum.cu: unified sum kernel for the launch functions declared in sum.h:
//   - intra-node sum (in-place): LaunchIntraNodeSum -> <false, true, true,
//     false>, 512 threads.
//   - final sum (in-place, scaled): LaunchFinalSum -> <true, false, false,
//     false>, 256 threads.
//   - 2D-mesh intra-node sum (out-of-place + [R][C] -> [C][R] transpose):
//     LaunchMeshIntraSum -> <false, true, true, true>, 512 threads.
//   - 2D-mesh row / final sum (out-of-place, skip-self):
//     LaunchMeshSum<false> -> <false, true, false, false>, 256 threads.
//     LaunchMeshSum<true>  -> <true, true, false, false>, 256 threads.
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
#include <type_traits>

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

// Precomputes the 7 recv row offsets in ring order for the 8-source kSkipSelf
// specialization (LaunchIntraNodeSum / LaunchMeshIntraSum with 8 ranks/node).
__device__ __forceinline__ RowOffsets7 MakeRowOffsets7(int self_index,
                                                       size_t recv_row_stride) {
  RowOffsets7 res;
  int row = self_index == 7 ? 0 : self_index;
#pragma unroll
  for (int k = 0; k < 7; ++k) {
    res.off[k] = static_cast<size_t>(row) * recv_row_stride;
    if (++row == 7) row = 0;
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

template <typename VecT>
__device__ __forceinline__ VecT ZeroVec() {
  if constexpr (std::is_same_v<VecT, Float8>) {
    return Float8{make_float4(0.f, 0.f, 0.f, 0.f),
                  make_float4(0.f, 0.f, 0.f, 0.f)};
  } else if constexpr (std::is_same_v<VecT, float4>) {
    return make_float4(0.f, 0.f, 0.f, 0.f);
  } else {
    return 0.f;
  }
}

template <bool kScale>
__device__ __forceinline__ void AccumulateVec(float* sum,
                                              float value,
                                              float scale) {
  Accumulate<kScale>(sum, value, scale);
}

template <bool kScale>
__device__ __forceinline__ void AccumulateVec(float4* sum,
                                              const float4& value,
                                              float scale) {
  Accumulate4<kScale>(sum, value, scale);
}

template <bool kScale>
__device__ __forceinline__ void AccumulateVec(Float8* sum,
                                              const Float8& value,
                                              float scale) {
  Accumulate8<kScale>(sum, value, scale);
}

// Specialized 8-source ring-order sum (LaunchIntraNodeSum / LaunchMeshIntraSum
// with 8 ranks per node). Float8 splits loads into two 4-source groups to
// bound register pressure while keeping exact ring summation order.
template <typename VecT, bool kScale>
__device__ __forceinline__ VecT RingSumFixed8(const VecT* self_element,
                                              const VecT* recv_element,
                                              float scale,
                                              const RowOffsets7& row_off) {
  VecT sum = ZeroVec<VecT>();
  if constexpr (std::is_same_v<VecT, Float8>) {
    const VecT v0 = *(recv_element + row_off.off[0]);
    const VecT v1 = *(recv_element + row_off.off[1]);
    const VecT v2 = *(recv_element + row_off.off[2]);
    const VecT v3 = *(recv_element + row_off.off[3]);
    AccumulateVec<kScale>(&sum, v0, scale);
    AccumulateVec<kScale>(&sum, v1, scale);
    AccumulateVec<kScale>(&sum, v2, scale);
    AccumulateVec<kScale>(&sum, v3, scale);
    const VecT v4 = *(recv_element + row_off.off[4]);
    const VecT v5 = *(recv_element + row_off.off[5]);
    const VecT v6 = *(recv_element + row_off.off[6]);
    const VecT v7 = *self_element;
    AccumulateVec<kScale>(&sum, v4, scale);
    AccumulateVec<kScale>(&sum, v5, scale);
    AccumulateVec<kScale>(&sum, v6, scale);
    AccumulateVec<kScale>(&sum, v7, scale);
  } else {
    const VecT v0 = *(recv_element + row_off.off[0]);
    const VecT v1 = *(recv_element + row_off.off[1]);
    const VecT v2 = *(recv_element + row_off.off[2]);
    const VecT v3 = *(recv_element + row_off.off[3]);
    const VecT v4 = *(recv_element + row_off.off[4]);
    const VecT v5 = *(recv_element + row_off.off[5]);
    const VecT v6 = *(recv_element + row_off.off[6]);
    const VecT v7 = *self_element;
    AccumulateVec<kScale>(&sum, v0, scale);
    AccumulateVec<kScale>(&sum, v1, scale);
    AccumulateVec<kScale>(&sum, v2, scale);
    AccumulateVec<kScale>(&sum, v3, scale);
    AccumulateVec<kScale>(&sum, v4, scale);
    AccumulateVec<kScale>(&sum, v5, scale);
    AccumulateVec<kScale>(&sum, v6, scale);
    AccumulateVec<kScale>(&sum, v7, scale);
  }
  return sum;
}

// Ring-order sum of one vectorized element without inner-loop modulo or self
// branch. In ring order starting at (self_index + 1) % num_sources, the first
// num_sources - 1 sources are always recv rows and the final source is always
// self_element.
template <typename VecT, bool kScale, bool kSkipSelf, int kSourcesPerBatch>
__device__ __forceinline__ VecT RingSumBatched(const VecT* self_element,
                                               const VecT* recv_element,
                                               size_t recv_row_stride_v,
                                               int num_sources,
                                               int self_index,
                                               float scale) {
  VecT sum = ZeroVec<VecT>();
  const int num_recv = num_sources - 1;
  if (num_recv == 0) {
    const VecT self_val = *self_element;
    AccumulateVec<kScale>(&sum, self_val, scale);
    return sum;
  }
  const int row_mod = kSkipSelf ? num_recv : num_sources;
  int row = kSkipSelf ? (self_index == num_recv ? 0 : self_index)
                      : (self_index + 1 == num_sources ? 0 : self_index + 1);
  const VecT* ptr = recv_element + static_cast<size_t>(row) * recv_row_stride_v;

  int step = 0;
  for (; step + kSourcesPerBatch <= num_recv; step += kSourcesPerBatch) {
    VecT batch_values[kSourcesPerBatch];
#pragma unroll
    for (int i = 0; i < kSourcesPerBatch; ++i) {
      batch_values[i] = *ptr;
      if (++row == row_mod) {
        row = 0;
        ptr = recv_element;
      } else {
        ptr += recv_row_stride_v;
      }
    }
#pragma unroll
    for (int i = 0; i < kSourcesPerBatch; ++i) {
      AccumulateVec<kScale>(&sum, batch_values[i], scale);
    }
  }
  const int rem = num_recv - step;
  VecT tail_values[kSourcesPerBatch - 1];
#pragma unroll
  for (int i = 0; i < kSourcesPerBatch - 1; ++i) {
    if (i < rem) {
      tail_values[i] = *ptr;
      if (++row == row_mod) {
        row = 0;
        ptr = recv_element;
      } else {
        ptr += recv_row_stride_v;
      }
    }
  }
  const VecT self_val = *self_element;
#pragma unroll
  for (int i = 0; i < kSourcesPerBatch - 1; ++i) {
    if (i < rem) {
      AccumulateVec<kScale>(&sum, tail_values[i], scale);
    }
  }
  AccumulateVec<kScale>(&sum, self_val, scale);
  return sum;
}

template <bool kScale, bool kSkipSelf>
__device__ __forceinline__ float RingSumScalar(const float* self_element,
                                               const float* recv_element,
                                               size_t recv_row_stride,
                                               int num_sources,
                                               int self_index,
                                               float scale) {
  float sum = 0.f;
  const int num_recv = num_sources - 1;
  if (num_recv > 0) {
    const int row_mod = kSkipSelf ? num_recv : num_sources;
    int row = kSkipSelf ? (self_index == num_recv ? 0 : self_index)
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

template <typename VecT, bool kScale, bool kSkipSelf, int kFixedSources>
__device__ __forceinline__ VecT RingSumVec(const VecT* self_element,
                                           const VecT* recv_element,
                                           size_t recv_row_stride_v,
                                           int num_sources,
                                           int self_index,
                                           float scale,
                                           const RowOffsets7& row_off) {
  if constexpr (kFixedSources == 8) {
    return RingSumFixed8<VecT, kScale>(
        self_element, recv_element, scale, row_off);
  } else if constexpr (std::is_same_v<VecT, Float8>) {
    return RingSumBatched<Float8, kScale, kSkipSelf, kSourcesPerBatch8>(
        self_element,
        recv_element,
        recv_row_stride_v,
        num_sources,
        self_index,
        scale);
  } else if constexpr (std::is_same_v<VecT, float4>) {
    return RingSumBatched<float4, kScale, kSkipSelf, kSourcesPerBatch4>(
        self_element,
        recv_element,
        recv_row_stride_v,
        num_sources,
        self_index,
        scale);
  } else {
    return RingSumScalar<kScale, kSkipSelf>(self_element,
                                            recv_element,
                                            recv_row_stride_v,
                                            num_sources,
                                            self_index,
                                            scale);
  }
}

inline int ClampedGridBlocks(size_t work_units,
                             int num_blocks,
                             int num_threads) {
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

// dst_raw and self_values_raw intentionally omit __restrict__ because in-place
// launches pass dst_raw == self_values_raw.
template <typename VecT,
          bool kScale,
          bool kSkip,
          bool kMulti,
          int kFixed,
          bool kMeshTranspose = false>
__global__ void SumKernel(float* dst_raw,
                          const float* self_values_raw,
                          const float* __restrict__ recv_raw,
                          SumLayout layout,
                          size_t dst_shard_stride,
                          FastDivMod32 mesh_rows_div,
                          int mesh_cols,
                          float scale,
                          FastDivMod32 numel_div,
                          bool use_fast_div) {
  static_assert(!kMeshTranspose || kMulti,
                "kMeshTranspose == true requires kMulti == true");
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

  const size_t dst_shard_stride_v = dst_shard_stride / kVecWidth;
  const size_t self_shard_stride_v = layout.self_shard_stride / kVecWidth;
  const size_t recv_row_stride_v = layout.recv_row_stride / kVecWidth;
  const size_t recv_shard_stride_v = layout.recv_shard_stride / kVecWidth;
  VecT* dst = reinterpret_cast<VecT*>(dst_raw);
  const VecT* self_values = reinterpret_cast<const VecT*>(self_values_raw);
  const VecT* recv = reinterpret_cast<const VecT*>(recv_raw);

  RowOffsets7 row_off = {};
  if constexpr (kFixed == 8) {
    static_assert(kSkip, "kFixed == 8 specialization requires kSkip == true");
    row_off = MakeRowOffsets7(self_index, recv_row_stride_v);
  }

  auto reduce_at = [&](size_t out_shard, size_t element) {
    size_t in_shard = out_shard;
    if constexpr (kMeshTranspose) {
      uint32_t out_col = 0;
      uint32_t out_row = 0;
      mesh_rows_div.DivMod(
          static_cast<uint32_t>(out_shard), &out_col, &out_row);
      in_shard = static_cast<size_t>(out_row) * static_cast<size_t>(mesh_cols) +
                 static_cast<size_t>(out_col);
    } else {
      (void)mesh_rows_div;
      (void)mesh_cols;
    }
    const VecT* self_element =
        self_values + in_shard * self_shard_stride_v + element;
    const VecT* recv_element =
        num_sources > 1 ? (recv + in_shard * recv_shard_stride_v + element)
                        : nullptr;
    dst[out_shard * dst_shard_stride_v + element] =
        RingSumVec<VecT, kScale, kSkip, kFixed>(self_element,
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

template <bool kScale, bool kSkipSelf, bool kMultiShard, bool kMeshTranspose>
cudaError_t LaunchSumImpl(float* dst,
                          const float* self_values,
                          const float* recv,
                          const SumLayout& layout,
                          size_t dst_shard_stride,
                          int mesh_rows,
                          int mesh_cols,
                          float scale,
                          int num_blocks,
                          cudaStream_t stream,
                          int num_threads) {
  if (layout.num_sources < 1 || layout.self_index < 0 ||
      layout.self_index >= layout.num_sources || layout.num_shards < 1 ||
      (!kMultiShard && layout.num_shards != 1)) {
    return cudaErrorInvalidValue;
  }
  if constexpr (kMeshTranspose) {
    if (mesh_rows < 1 || mesh_cols < 1 ||
        static_cast<size_t>(mesh_rows) * static_cast<size_t>(mesh_cols) !=
            static_cast<size_t>(layout.num_shards)) {
      return cudaErrorInvalidValue;
    }
  }
  if (num_blocks < 1 || num_threads < 1) {
    return cudaErrorInvalidConfiguration;
  }
  if (layout.numel == 0) return cudaSuccess;

  size_t size_bits = layout.numel;
  if (layout.num_sources > 1) {
    size_bits |= layout.recv_row_stride;
  }
  if constexpr (kMultiShard) {
    size_bits |= layout.self_shard_stride | dst_shard_stride;
    if (layout.num_sources > 1) {
      size_bits |= layout.recv_shard_stride;
    }
  }
  const uintptr_t addr_bits =
      reinterpret_cast<uintptr_t>(dst) |
      reinterpret_cast<uintptr_t>(self_values) |
      (layout.num_sources > 1 ? reinterpret_cast<uintptr_t>(recv) : 0);
  const size_t num_shards =
      kMultiShard ? static_cast<size_t>(layout.num_shards) : 1;
  const FastDivMod32 mesh_rows_div =
      kMeshTranspose ? FastDivMod32::Create(static_cast<uint32_t>(mesh_rows))
                     : FastDivMod32::Create(1);

  auto launch = [&](auto vec_tag) -> cudaError_t {
    using VecT = decltype(vec_tag);
    constexpr size_t kVecWidth = sizeof(VecT) / sizeof(float);
    const size_t numel_v = layout.numel / kVecWidth;
    const size_t total_v = num_shards * numel_v;
    const int effective_blocks =
        ClampedGridBlocks(total_v, num_blocks, num_threads);
    const bool use_fast_div =
        kMultiShard && (total_v <= std::numeric_limits<uint32_t>::max());
    const FastDivMod32 numel_div =
        use_fast_div ? FastDivMod32::Create(static_cast<uint32_t>(numel_v))
                     : FastDivMod32::Create(1);
    if constexpr (kMultiShard && !kScale && kSkipSelf) {
      if (layout.num_sources == 8) {
        SumKernel<VecT, kScale, kSkipSelf, kMultiShard, 8, kMeshTranspose>
            <<<effective_blocks, num_threads, 0, stream>>>(dst,
                                                           self_values,
                                                           recv,
                                                           layout,
                                                           dst_shard_stride,
                                                           mesh_rows_div,
                                                           mesh_cols,
                                                           scale,
                                                           numel_div,
                                                           use_fast_div);
        return cudaGetLastError();
      }
    }
    SumKernel<VecT, kScale, kSkipSelf, kMultiShard, 0, kMeshTranspose>
        <<<effective_blocks, num_threads, 0, stream>>>(dst,
                                                       self_values,
                                                       recv,
                                                       layout,
                                                       dst_shard_stride,
                                                       mesh_rows_div,
                                                       mesh_cols,
                                                       scale,
                                                       numel_div,
                                                       use_fast_div);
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

SumLayout MakeIntraNodeLayout(size_t numel,
                              int ranks_per_node,
                              int num_nodes,
                              int rank_in_node) {
  SumLayout layout;
  layout.num_sources = ranks_per_node;
  layout.self_index = rank_in_node;
  layout.num_shards = num_nodes;
  layout.numel = numel;
  layout.self_shard_stride = static_cast<size_t>(ranks_per_node) * numel;
  layout.recv_row_stride = static_cast<size_t>(num_nodes) * numel;
  layout.recv_shard_stride = numel;
  return layout;
}

SumLayout MakeSingleShardLayout(size_t numel, int num_sources, int self_index) {
  SumLayout layout;
  layout.num_sources = num_sources;
  layout.self_index = self_index;
  layout.num_shards = 1;
  layout.numel = numel;
  layout.self_shard_stride = 0;
  layout.recv_row_stride = numel;
  layout.recv_shard_stride = 0;
  return layout;
}

template <bool kMeshTranspose>
cudaError_t LaunchIntraNodeSumImpl(float* dst,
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
      rank_in_node >= ranks_per_node || mesh_rows < 1 || mesh_cols < 1 ||
      mesh_rows > std::numeric_limits<int>::max() / mesh_cols) {
    return cudaErrorInvalidValue;
  }
  const int num_nodes = mesh_rows * mesh_cols;
  const SumLayout layout =
      MakeIntraNodeLayout(numel, ranks_per_node, num_nodes, rank_in_node);
  const float* self_values =
      grad != nullptr ? grad + static_cast<size_t>(rank_in_node) * numel
                      : nullptr;
  const size_t dst_shard_stride =
      kMeshTranspose ? numel : layout.self_shard_stride;
  return LaunchSumImpl<false, true, true, kMeshTranspose>(
      dst,
      self_values,
      intra_recv,
      layout,
      dst_shard_stride,
      kMeshTranspose ? mesh_rows : 0,
      kMeshTranspose ? mesh_cols : 0,
      1.f,
      num_blocks,
      stream,
      num_threads);
}

template <bool kScale, bool kSkipSelf>
cudaError_t LaunchSingleShardSum(float* dst,
                                 const float* self_values,
                                 const float* recv,
                                 size_t numel,
                                 int num_sources,
                                 int self_index,
                                 float scale,
                                 int num_blocks,
                                 cudaStream_t stream,
                                 int num_threads) {
  const SumLayout layout =
      MakeSingleShardLayout(numel, num_sources, self_index);
  return LaunchSumImpl<kScale, kSkipSelf, false, false>(dst,
                                                        self_values,
                                                        recv,
                                                        layout,
                                                        0,
                                                        0,
                                                        0,
                                                        scale,
                                                        num_blocks,
                                                        stream,
                                                        num_threads);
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
  return LaunchSumImpl<kScale, kSkipSelf, kMultiShard, false>(
      self_values,
      self_values,
      recv,
      layout,
      layout.self_shard_stride,
      0,
      0,
      scale,
      num_blocks,
      stream,
      num_threads);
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
  if (ranks_per_node < 1 || rank_in_node < 0 ||
      rank_in_node >= ranks_per_node) {
    return cudaErrorInvalidValue;
  }
  float* dst = grad != nullptr
                   ? grad + static_cast<size_t>(rank_in_node) * numel
                   : nullptr;
  return LaunchIntraNodeSumImpl<false>(dst,
                                       grad,
                                       intra_recv,
                                       numel,
                                       ranks_per_node,
                                       /*mesh_rows=*/1,
                                       /*mesh_cols=*/num_nodes,
                                       rank_in_node,
                                       num_blocks,
                                       stream,
                                       num_threads);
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
  return LaunchSingleShardSum<true, false>(shard,
                                           shard,
                                           recv,
                                           numel,
                                           num_sources,
                                           self_index,
                                           scale,
                                           num_blocks,
                                           stream,
                                           num_threads);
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
  return LaunchIntraNodeSumImpl<true>(row_send,
                                      grad,
                                      intra_recv,
                                      numel,
                                      ranks_per_node,
                                      mesh_rows,
                                      mesh_cols,
                                      rank_in_node,
                                      num_blocks,
                                      stream,
                                      num_threads);
}

template <bool kScale>
cudaError_t LaunchMeshSum(float* dst,
                          const float* self_values,
                          const float* recv,
                          size_t numel,
                          int num_sources,
                          int self_index,
                          float scale,
                          int num_blocks,
                          cudaStream_t stream,
                          int num_threads) {
  return LaunchSingleShardSum<kScale, true>(dst,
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

template cudaError_t LaunchMeshSum<false>(float*,
                                          const float*,
                                          const float*,
                                          size_t,
                                          int,
                                          int,
                                          float,
                                          int,
                                          cudaStream_t,
                                          int);
template cudaError_t LaunchMeshSum<true>(float*,
                                         const float*,
                                         const float*,
                                         size_t,
                                         int,
                                         int,
                                         float,
                                         int,
                                         cudaStream_t,
                                         int);

}  // namespace distributed
}  // namespace paddle
