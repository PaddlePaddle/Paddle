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

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "paddle/phi/backends/context_pool.h"
#ifdef PADDLE_WITH_CUDA
#include "paddle/phi/backends/gpu/cuda/cuda_graph.h"
#endif
#include "paddle/phi/backends/gpu/gpu_context.h"
#include "paddle/phi/backends/gpu/gpu_info.h"
#include "paddle/phi/core/cuda_stream.h"
#include "paddle/phi/core/dense_tensor.h"
#include "paddle/phi/core/tensor_utils.h"

#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
namespace {

__global__ void DelayedFillKernel(float* dst,
                                  int n,
                                  float val,
                                  uint64_t spin_cycles) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    uint64_t start = clock64();
    while (clock64() - start < spin_cycles) {
    }
  }
  __syncthreads();
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    dst[idx] = val;
  }
}

__global__ void CopyPlusOneKernel(const float* src, float* dst, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    dst[idx] = src[idx] + 1.0f;
  }
}

void LaunchDelayedFill(
    float* dst, int n, float val, uint64_t spin_cycles, gpuStream_t stream) {
#ifdef PADDLE_WITH_HIP
  hipLaunchKernelGGL(
      DelayedFillKernel, dim3(1), dim3(n), 0, stream, dst, n, val, spin_cycles);
#else
  DelayedFillKernel<<<1, n, 0, stream>>>(dst, n, val, spin_cycles);
#endif
}

void LaunchCopyPlusOne(const float* src,
                       float* dst,
                       int n,
                       gpuStream_t stream) {
#ifdef PADDLE_WITH_HIP
  hipLaunchKernelGGL(
      CopyPlusOneKernel, dim3(1), dim3(n), 0, stream, src, dst, n);
#else
  CopyPlusOneKernel<<<1, n, 0, stream>>>(src, dst, n);
#endif
}

bool IsStreamBusy(gpuStream_t stream) {
#ifdef PADDLE_WITH_HIP
  return hipStreamQuery(stream) == hipErrorNotReady;
#else
  return cudaStreamQuery(stream) == cudaErrorNotReady;
#endif
}

}  // namespace

TEST(TensorUtilsBlockingCopy, NonBlockingStreamSync) {
  phi::GPUPlace gpu0(0);
  auto* ctx = static_cast<phi::GPUContext*>(
      phi::DeviceContextPool::Instance().Get(gpu0));
  phi::CUDAStream* main_stream = ctx->cuda_stream();
  ASSERT_NE(main_stream, nullptr);

  constexpr int kNumel = 256;
  constexpr uint64_t kSpinCycles = 50000000ULL;

  phi::CUDAStream nb_stream(
      gpu0, /*priority=*/0, phi::CUDAStream::StreamFlag::kStreamNonBlocking);
  ctx->SetCUDAStream(&nb_stream, /*clear=*/false);

  // 1. Producer on non-blocking stream -> blocking D2H copy must wait.
  phi::DenseTensor d_src;
  d_src.Resize({kNumel});
  float* d_src_ptr = ctx->Alloc<float>(&d_src);
  phi::backends::gpu::GpuMemsetAsync(
      d_src_ptr, 0, kNumel * sizeof(float), nb_stream.raw_stream());
  LaunchDelayedFill(
      d_src_ptr, kNumel, 42.5f, kSpinCycles, nb_stream.raw_stream());

  phi::DenseTensor h_dst;
  phi::Copy(*ctx, d_src, phi::CPUPlace(), /*blocking=*/true, &h_dst);
  ASSERT_EQ(h_dst.numel(), kNumel);
  for (int i = 0; i < kNumel; ++i) {
    ASSERT_FLOAT_EQ(h_dst.data<float>()[i], 42.5f);
  }

  // 2. Small blocking H2D write -> non-blocking stream consumer must observe.
  phi::DenseTensor h_src;
  h_src.Resize({kNumel});
  float* h_src_ptr = h_src.mutable_data<float>(phi::CPUPlace());
  for (int i = 0; i < kNumel; ++i) {
    h_src_ptr[i] = 7.25f;
  }
  phi::DenseTensor d_buf;
  d_buf.Resize({kNumel});
  float* d_buf_ptr = ctx->Alloc<float>(&d_buf);
  phi::backends::gpu::GpuMemsetAsync(
      d_buf_ptr, 0, kNumel * sizeof(float), nb_stream.raw_stream());
  phi::Copy(*ctx, h_src, gpu0, /*blocking=*/true, &d_buf);

  phi::DenseTensor d_out;
  d_out.Resize({kNumel});
  float* d_out_ptr = ctx->Alloc<float>(&d_out);
  LaunchCopyPlusOne(d_buf_ptr, d_out_ptr, kNumel, nb_stream.raw_stream());
  phi::DenseTensor h_out;
  phi::Copy(*ctx, d_out, phi::CPUPlace(), /*blocking=*/true, &h_out);
  for (int i = 0; i < kNumel; ++i) {
    ASSERT_FLOAT_EQ(h_out.data<float>()[i], 8.25f);
  }

  // 3. Non-blocking producer -> same-GPU D2D -> non-blocking consumer.
  // Same-GPU D2D enqueues directly on nb_stream without blocking CPU.
  phi::DenseTensor d_mid;
  d_mid.Resize({kNumel});
  float* d_mid_ptr = ctx->Alloc<float>(&d_mid);
  LaunchDelayedFill(
      d_src_ptr, kNumel, 13.5f, kSpinCycles * 2, nb_stream.raw_stream());
  phi::Copy(*ctx, d_src, gpu0, /*blocking=*/true, &d_mid);
  EXPECT_TRUE(IsStreamBusy(nb_stream.raw_stream()));
  LaunchCopyPlusOne(d_mid_ptr, d_out_ptr, kNumel, nb_stream.raw_stream());
  phi::Copy(*ctx, d_out, phi::CPUPlace(), /*blocking=*/true, &h_out);
  for (int i = 0; i < kNumel; ++i) {
    ASSERT_FLOAT_EQ(h_out.data<float>()[i], 14.5f);
  }

  // 4. Cross-stream src free safety on non-blocking same-GPU D2D:
  // src is allocated on main_stream and freed immediately after phi::Copy
  // returns on nb_stream; RecordStream must prevent main_stream from reusing
  // and clobbering src's memory while nb_stream's async D2D is still queued.
  constexpr int kCrossNumel = 512;
  ctx->SetCUDAStream(main_stream, /*clear=*/false);
  phi::DenseTensor d_cross_src;
  d_cross_src.Resize({kCrossNumel});
  float* d_cross_src_ptr = ctx->Alloc<float>(&d_cross_src);
  LaunchDelayedFill(
      d_cross_src_ptr, kCrossNumel, 33.25f, 0, main_stream->raw_stream());
  phi::backends::gpu::GpuStreamSync(main_stream->raw_stream());

  ctx->SetCUDAStream(&nb_stream, /*clear=*/false);
  LaunchDelayedFill(
      d_src_ptr, kNumel, 1.0f, kSpinCycles * 2, nb_stream.raw_stream());
  phi::DenseTensor d_cross_dst;
  phi::Copy(*ctx, d_cross_src, gpu0, /*blocking=*/true, &d_cross_dst);
  const bool nb_busy_after_d2d = IsStreamBusy(nb_stream.raw_stream());
  EXPECT_TRUE(nb_busy_after_d2d);

  // Free main_stream's tensor immediately while nb_stream D2D is still pending,
  // then allocate the same size on main_stream and overwrite it.
  d_cross_src.clear();
  ctx->SetCUDAStream(main_stream, /*clear=*/false);
  phi::DenseTensor d_clobber;
  d_clobber.Resize({kCrossNumel});
  float* d_clobber_ptr = ctx->Alloc<float>(&d_clobber);
  if (nb_busy_after_d2d && IsStreamBusy(nb_stream.raw_stream())) {
    EXPECT_NE(d_clobber_ptr, d_cross_src_ptr);
  }
  LaunchDelayedFill(
      d_clobber_ptr, kCrossNumel, -999.0f, 0, main_stream->raw_stream());
  phi::backends::gpu::GpuStreamSync(main_stream->raw_stream());

  ctx->SetCUDAStream(&nb_stream, /*clear=*/false);
  phi::DenseTensor h_cross_out;
  phi::Copy(
      *ctx, d_cross_dst, phi::CPUPlace(), /*blocking=*/true, &h_cross_out);
  ASSERT_EQ(h_cross_out.numel(), kCrossNumel);
  for (int i = 0; i < kCrossNumel; ++i) {
    ASSERT_FLOAT_EQ(h_cross_out.data<float>()[i], 33.25f);
  }

  // 5. Default blocking stream must NOT be CPU-synchronized by the helpers or
  // same-GPU D2D blocking copy.
  ctx->SetCUDAStream(main_stream, /*clear=*/false);
  unsigned int main_flags = 0;
#ifdef PADDLE_WITH_HIP
  ASSERT_EQ(hipStreamGetFlags(main_stream->raw_stream(), &main_flags),
            hipSuccess);
  const bool main_is_blocking = (main_flags & hipStreamNonBlocking) == 0;
#else
  ASSERT_EQ(cudaStreamGetFlags(main_stream->raw_stream(), &main_flags),
            cudaSuccess);
  const bool main_is_blocking = (main_flags & cudaStreamNonBlocking) == 0;
#endif
  if (main_is_blocking) {
    LaunchDelayedFill(
        d_src_ptr, kNumel, 21.5f, kSpinCycles * 2, main_stream->raw_stream());
    phi::SyncCurrentGPUStreamBeforeBlockingCopy(gpu0);
    phi::SyncLegacyGPUStreamAfterBlockingDeviceWrite(gpu0);
    EXPECT_TRUE(IsStreamBusy(main_stream->raw_stream()));
    phi::Copy(*ctx, d_src, gpu0, /*blocking=*/true, &d_mid);
#ifndef PADDLE_WITH_HIP
    // Per CUDA API Synchronization Behavior, cudaMemcpy(D2D) does not perform
    // host-side synchronization, so main_stream remains busy on CUDA.
    EXPECT_TRUE(IsStreamBusy(main_stream->raw_stream()));
#endif
    phi::backends::gpu::GpuStreamSync(main_stream->raw_stream());
  }

  // 6. Direct helper APIs, CUDAStream::is_non_blocking() lazy cache, pinned
  // blocking D2H, & streamless GPUContext safety.
  EXPECT_FALSE(phi::SyncCurrentGPUStreamBeforeBlockingCopy(phi::CPUPlace()));
  EXPECT_FALSE(phi::SyncCurrentGPUStreamBeforeBlockingCopy(phi::GPUPlace(999)));
  phi::SyncLegacyGPUStreamAfterBlockingDeviceWrite(phi::CPUPlace());

  // 6a. Blocking GPU -> GPUPinned copy on non-blocking stream.
  {
    ctx->SetCUDAStream(&nb_stream, /*clear=*/false);
    LaunchDelayedFill(
        d_src_ptr, kNumel, 19.75f, kSpinCycles, nb_stream.raw_stream());
    phi::DenseTensor pinned_dst;
    phi::Copy(
        *ctx, d_src, phi::GPUPinnedPlace(), /*blocking=*/true, &pinned_dst);
    ASSERT_EQ(pinned_dst.numel(), kNumel);
    for (int i = 0; i < kNumel; ++i) {
      ASSERT_FLOAT_EQ(pinned_dst.data<float>()[i], 19.75f);
    }
    ctx->SetCUDAStream(main_stream, /*clear=*/false);
  }

  EXPECT_TRUE(nb_stream.is_non_blocking());
  phi::CUDAStream blk_stream(
      gpu0, /*priority=*/0, phi::CUDAStream::StreamFlag::kDefaultFlag);
  EXPECT_FALSE(blk_stream.is_non_blocking());

  phi::CUDAStream ext_nb(gpu0, nb_stream.raw_stream());
  phi::CUDAStream ext_blk(gpu0, blk_stream.raw_stream());
  phi::CUDAStream ext_null(gpu0, static_cast<gpuStream_t>(nullptr));
  phi::CUDAStream ext_zero_stream(gpu0, phi::Stream(0));
  EXPECT_TRUE(ext_nb.is_non_blocking());
  EXPECT_FALSE(ext_blk.is_non_blocking());
  EXPECT_FALSE(ext_null.is_non_blocking());
  EXPECT_FALSE(ext_zero_stream.is_non_blocking());

  // Copy construction and assignment preserve cached non-blocking state.
  phi::CUDAStream copied_nb(ext_nb);
  EXPECT_TRUE(copied_nb.is_non_blocking());
  copied_nb = ext_blk;
  EXPECT_FALSE(copied_nb.is_non_blocking());

  phi::CUDAStream mut_stream(
      gpu0,
      phi::Stream(reinterpret_cast<phi::StreamId>(blk_stream.raw_stream())));
  EXPECT_FALSE(mut_stream.is_non_blocking());
  mut_stream.set_raw_stream(blk_stream.raw_stream());  // same-stream no-op
  EXPECT_FALSE(mut_stream.is_non_blocking());
  mut_stream.set_raw_stream(nb_stream.raw_stream());
  EXPECT_TRUE(mut_stream.is_non_blocking());
  mut_stream.set_raw_stream(blk_stream.raw_stream());
  EXPECT_FALSE(mut_stream.is_non_blocking());
  mut_stream.set_raw_stream(nullptr);
  EXPECT_FALSE(mut_stream.is_non_blocking());

  // Restoring a destroyed stream handle via set_raw_stream must not crash
  // (lazy flag query defers driver access until is_non_blocking() is needed).
  {
    gpuStream_t doomed = nullptr;
#ifdef PADDLE_WITH_HIP
    ASSERT_EQ(hipStreamCreate(&doomed), hipSuccess);
    ASSERT_EQ(hipStreamDestroy(doomed), hipSuccess);
#else
    ASSERT_EQ(cudaStreamCreate(&doomed), cudaSuccess);
    ASSERT_EQ(cudaStreamDestroy(doomed), cudaSuccess);
#endif
    phi::CUDAStream restore_target(gpu0, static_cast<gpuStream_t>(nullptr));
    restore_target.set_raw_stream(doomed);
    restore_target.set_raw_stream(nullptr);
  }

  // Replacing an owned stream via set_raw_stream(nullptr) destroys the owned
  // stream cleanly and resets non-blocking state to blocking.
  {
    phi::CUDAStream owned_tmp(
        gpu0, /*priority=*/0, phi::CUDAStream::StreamFlag::kStreamNonBlocking);
    EXPECT_TRUE(owned_tmp.is_non_blocking());
    owned_tmp.set_raw_stream(nullptr);
    EXPECT_FALSE(owned_tmp.is_non_blocking());
  }

  ctx->SetCUDAStream(&blk_stream, /*clear=*/false);
  EXPECT_FALSE(phi::SyncCurrentGPUStreamBeforeBlockingCopy(gpu0));
  ctx->SetCUDAStream(&nb_stream, /*clear=*/false);
  EXPECT_TRUE(phi::SyncCurrentGPUStreamBeforeBlockingCopy(gpu0));
  phi::SyncLegacyGPUStreamAfterBlockingDeviceWrite(gpu0);

  // Exercise lazy kUnknown -> kNonBlocking / kBlocking resolution through
  // phi::SyncCurrentGPUStreamBeforeBlockingCopy (inside tensor_utils.cc).
  phi::CUDAStream lazy_ext_nb(gpu0, nb_stream.raw_stream());
  ctx->SetCUDAStream(&lazy_ext_nb, /*clear=*/false);
  EXPECT_TRUE(phi::SyncCurrentGPUStreamBeforeBlockingCopy(gpu0));
  phi::CUDAStream lazy_ext_blk(gpu0, blk_stream.raw_stream());
  ctx->SetCUDAStream(&lazy_ext_blk, /*clear=*/false);
  EXPECT_FALSE(phi::SyncCurrentGPUStreamBeforeBlockingCopy(gpu0));
  ctx->SetCUDAStream(main_stream, /*clear=*/false);

  EXPECT_NE(ctx->cuda_stream_or_null(), nullptr);
  phi::GPUContext streamless_ctx(gpu0, /*init=*/false);
  EXPECT_EQ(streamless_ctx.cuda_stream_or_null(), nullptr);
  phi::GPUContext moved_src(gpu0, /*init=*/false);
  phi::GPUContext moved_dst(std::move(moved_src));
  EXPECT_EQ(moved_src.cuda_stream_or_null(), nullptr);
  EXPECT_EQ(moved_dst.cuda_stream_or_null(), nullptr);

  streamless_ctx.SetHostAllocator(&ctx->GetHostAllocator());
  phi::DenseTensor h_uninit;
  EXPECT_NO_THROW(phi::Copy(
      streamless_ctx, d_mid, phi::CPUPlace(), /*blocking=*/true, &h_uninit));
  ASSERT_EQ(h_uninit.numel(), kNumel);
  EXPECT_FLOAT_EQ(h_uninit.data<float>()[0], main_is_blocking ? 21.5f : 13.5f);

  // Exercise GPUContext::SetStream on an initially streamless GPUContext
  // (constructs CUDAStream(place, Stream) and exercises set_raw_stream on
  // same-stream no-op, stream switch, and nullptr).
  streamless_ctx.SetStream(nb_stream.raw_stream());
  ASSERT_NE(streamless_ctx.cuda_stream_or_null(), nullptr);
  EXPECT_TRUE(streamless_ctx.cuda_stream_or_null()->is_non_blocking());
  streamless_ctx.SetStream(blk_stream.raw_stream());
  EXPECT_FALSE(streamless_ctx.cuda_stream_or_null()->is_non_blocking());
  streamless_ctx.SetStream(nullptr);
  EXPECT_FALSE(streamless_ctx.cuda_stream_or_null()->is_non_blocking());

#ifdef PADDLE_WITH_CUDA
  // 7. CUDA Graph capture must skip host stream sync and return false.
  {
    ctx->SetCUDAStream(&nb_stream, /*clear=*/false);
    phi::backends::gpu::CUDAGraph::BeginCapture(
        gpu0, nb_stream.raw_stream(), cudaStreamCaptureModeRelaxed);
    EXPECT_FALSE(phi::SyncCurrentGPUStreamBeforeBlockingCopy(gpu0));
    auto captured = phi::backends::gpu::CUDAGraph::EndCapture();
    EXPECT_NE(captured, nullptr);
    ctx->SetCUDAStream(main_stream, /*clear=*/false);
  }
#endif

  // 8. Cross-GPU blocking D2D with non-blocking streams on both devices.
  int device_count = 0;
#ifdef PADDLE_WITH_HIP
  ASSERT_EQ(hipGetDeviceCount(&device_count), hipSuccess);
#else
  ASSERT_EQ(cudaGetDeviceCount(&device_count), cudaSuccess);
#endif
  if (device_count >= 2) {
    phi::backends::gpu::GPUDeviceGuard dev_restore(0);
    phi::GPUPlace gpu1(1);
    auto* ctx1 = static_cast<phi::GPUContext*>(
        phi::DeviceContextPool::Instance().Get(gpu1));
    ASSERT_NE(ctx1, nullptr);
    phi::CUDAStream* main_stream1 = ctx1->cuda_stream();
    phi::CUDAStream nb_stream1(
        gpu1, /*priority=*/0, phi::CUDAStream::StreamFlag::kStreamNonBlocking);

    struct StreamRestoreGuard {
      phi::GPUContext* c0;
      phi::CUDAStream* s0;
      phi::GPUContext* c1;
      phi::CUDAStream* s1;
      ~StreamRestoreGuard() {
        if (c1 && s1) c1->SetCUDAStream(s1, /*clear=*/false);
        if (c0 && s0) c0->SetCUDAStream(s0, /*clear=*/false);
      }
    } restore_streams{ctx, main_stream, ctx1, main_stream1};

    ctx->SetCUDAStream(&nb_stream, /*clear=*/false);
    ctx1->SetCUDAStream(&nb_stream1, /*clear=*/false);

    // 8a. Cross-GPU blocking D2D gpu0 -> gpu1 (ctx1 on dst device).
    {
      phi::backends::gpu::GPUDeviceGuard g0(0);
      LaunchDelayedFill(
          d_src_ptr, kNumel, 55.5f, kSpinCycles, nb_stream.raw_stream());
    }
    phi::DenseTensor d_gpu1;
    phi::Copy(*ctx1, d_src, gpu1, /*blocking=*/true, &d_gpu1);

    phi::DenseTensor d_gpu1_out;
    d_gpu1_out.Resize({kNumel});
    {
      phi::backends::gpu::GPUDeviceGuard g1(1);
      float* d_gpu1_out_ptr = ctx1->Alloc<float>(&d_gpu1_out);
      LaunchCopyPlusOne(d_gpu1.data<float>(),
                        d_gpu1_out_ptr,
                        kNumel,
                        nb_stream1.raw_stream());
    }
    phi::DenseTensor h_gpu1_out;
    phi::Copy(
        *ctx1, d_gpu1_out, phi::CPUPlace(), /*blocking=*/true, &h_gpu1_out);
    ASSERT_EQ(h_gpu1_out.numel(), kNumel);
    for (int i = 0; i < kNumel; ++i) {
      ASSERT_FLOAT_EQ(h_gpu1_out.data<float>()[i], 56.5f);
    }

    // 8b. Reverse cross-GPU blocking D2D gpu1 -> gpu0 (ctx on dst device).
    {
      phi::backends::gpu::GPUDeviceGuard g1(1);
      LaunchDelayedFill(d_gpu1_out.data<float>(),
                        kNumel,
                        77.25f,
                        kSpinCycles,
                        nb_stream1.raw_stream());
    }
    phi::DenseTensor d_gpu0_back;
    phi::Copy(*ctx, d_gpu1_out, gpu0, /*blocking=*/true, &d_gpu0_back);
    {
      phi::backends::gpu::GPUDeviceGuard g0(0);
      LaunchCopyPlusOne(
          d_gpu0_back.data<float>(), d_out_ptr, kNumel, nb_stream.raw_stream());
    }
    phi::DenseTensor h_gpu0_out;
    phi::Copy(*ctx, d_out, phi::CPUPlace(), /*blocking=*/true, &h_gpu0_out);
    ASSERT_EQ(h_gpu0_out.numel(), kNumel);
    for (int i = 0; i < kNumel; ++i) {
      ASSERT_FLOAT_EQ(h_gpu0_out.data<float>()[i], 78.25f);
    }
  }
}
#endif  // defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
