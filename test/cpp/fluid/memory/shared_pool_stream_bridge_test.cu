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

#include "paddle/phi/core/memory/allocation/shared_pool_stream_bridge.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

#include "gtest/gtest.h"
#include "paddle/phi/backends/context_pool.h"
#include "paddle/phi/backends/gpu/gpu_context.h"
#include "paddle/phi/common/place.h"
#include "paddle/phi/core/cuda_stream.h"
#include "paddle/phi/core/memory/allocation/allocator_facade.h"
#include "paddle/phi/core/memory/allocation/cuda_virtual_mem_allocator.h"
#include "paddle/phi/core/memory/allocation/cuda_virtual_mem_allocator_v2.h"
#include "paddle/phi/core/memory/allocation/stream_safe_cuda_allocator.h"
#include "paddle/phi/core/memory/allocation/virtual_memory_auto_growth_best_fit_allocator.h"
#include "paddle/phi/core/memory/allocation/vmm_allocator_v2_types.h"
#include "paddle/phi/core/memory/allocation/vmm_auto_growth_best_fit_allocator_v2.h"
#include "paddle/phi/core/memory/allocation/vmm_auto_growth_best_fit_multi_pool_allocator_v2.h"
#include "paddle/phi/core/memory/mem_visitor.h"
#include "paddle/phi/core/memory/stats.h"

namespace paddle::memory::allocation {
namespace {

__global__ void FillAndVerifyKernel(uint64_t* buf,
                                    size_t n,
                                    uint64_t tag,
                                    uint64_t spin_cycles,
                                    int* err_flag) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    for (size_t i = 0; i < n; ++i) buf[i] = tag + i;
    uint64_t t0 = clock64();
    while (clock64() - t0 < spin_cycles) {
    }
    for (size_t i = 0; i < n; ++i)
      if (buf[i] != tag + i) atomicAdd(err_flag, 1);
  }
}

std::shared_ptr<Allocator> MakeVmmPool(int kind, const phi::GPUPlace& place) {
  if (kind == 0) {
    return std::make_shared<VirtualMemoryAutoGrowthBestFitAllocator>(
        std::make_shared<CUDAVirtualMemAllocator>(place), 256, place);
  }
  constexpr size_t sh = 2ULL << 20, lh = 64ULL << 20;
  auto sp = std::make_shared<VMMAutoGrowthBestFitAllocatorV2>(
      std::make_shared<CUDAVirtualMemAllocatorV2>(place, sh, PoolType::kSmall),
      256,
      place,
      PoolType::kSmall);
  auto lp = std::make_shared<VMMAutoGrowthBestFitAllocatorV2>(
      std::make_shared<CUDAVirtualMemAllocatorV2>(place, lh, PoolType::kLarge),
      256,
      place,
      PoolType::kLarge);
  return std::make_shared<VMMAutoGrowthBestFitMultiPoolAllocatorV2>(
      sp, lp, sh, place);
}

class SharedPoolBackendTest : public ::testing::TestWithParam<int> {};

TEST_P(SharedPoolBackendTest, CrossStreamCanaryAndThreeStreamPacking) {
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  phi::GPUPlace place(0);
  cudaStream_t s[3]{};
  for (auto& st : s)
    ASSERT_EQ(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking),
              cudaSuccess);
  int* d_err = nullptr;
  ASSERT_EQ(cudaMalloc(&d_err, sizeof(int)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_err, 0, sizeof(int)), cudaSuccess);

  auto pool = MakeVmmPool(GetParam(), place);
  auto bridge = SharedPoolStreamBridge::Create(pool, place, s[0]);
  auto p0 = bridge->primary_port();
  auto p1 = bridge->AttachStream(s[1]);
  auto p2 = bridge->AttachStream(s[2]);

  // 3 streams sharing one 64 MiB block pack low-to-high with 0 false waits.
  { auto seed = p0->Allocate(64ULL << 20); }
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  const auto st0 = bridge->CollectStats();
  constexpr size_t kSlice = 16ULL << 20;
  auto launch = [&](const std::shared_ptr<Allocator>& p,
                    cudaStream_t st,
                    size_t sz,
                    uint64_t tag,
                    uint64_t spin) {
    auto a = p->Allocate(sz);
    FillAndVerifyKernel<<<1, 1, 0, st>>>(
        static_cast<uint64_t*>(a->ptr()), 64, tag, spin, d_err);
  };
  for (int i = 0; i < 6; ++i) {
    launch(p0, s[0], kSlice, 1000 + i, 500000ULL);
    launch(p1, s[1], kSlice, 2000 + i, 500000ULL);
    launch(p2, s[2], kSlice, 3000 + i, 500000ULL);
  }
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(bridge->CollectStats().cross_stream_waits, st0.cross_stream_waits);

  // Tight full-block reuse synchronizes safely (0 UAF) and exercises Compact.
  const auto st1 = bridge->CollectStats();
  for (int i = 0; i < 4; ++i) {
    launch(p0, s[0], 64ULL << 20, 4000 + i, 2000000ULL);
    launch(p1, s[1], 64ULL << 20, 5000 + i, 2000000ULL);
  }
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_GT(bridge->CollectStats().cross_stream_waits, st1.cross_stream_waits);
  p0->Compact(place);
  int h_err = -1;
  ASSERT_EQ(cudaMemcpy(&h_err, d_err, sizeof(int), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(h_err, 0);
  cudaFree(d_err);
  for (auto st : s) cudaStreamDestroy(st);
}

INSTANTIATE_TEST_CASE_P(VmmBackends,
                        SharedPoolBackendTest,
                        ::testing::Values(0, 1));

TEST(SharedPoolStreamBridgeTest, LifecycleRingCapAndCaptureGuard) {
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  phi::GPUPlace place(0);
  cudaStream_t s0 = nullptr, s1 = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking), cudaSuccess);
  ASSERT_EQ(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking), cudaSuccess);

  auto pool = MakeVmmPool(0, place);
  auto bridge = SharedPoolStreamBridge::Create(pool, place, s0);
  EXPECT_EQ(bridge->attached_stream_count(), 1U);
  EXPECT_TRUE(bridge->HasStream(s0));
  EXPECT_FALSE(bridge->DetachStream(s0));
  auto p0 = bridge->primary_port();
  auto* p0_raw = dynamic_cast<SharedPoolStreamBridge::Port*>(p0.get());
  ASSERT_NE(p0_raw, nullptr);
  EXPECT_EQ(p0_raw->GetUnderLyingAllocator(), pool);
  EXPECT_EQ(p0_raw->bridge(), bridge);
  // Port self-pinning survives dropping handle while an allocation is live.
  auto p1 = bridge->AttachStream(s1);
  EXPECT_EQ(bridge->attached_stream_count(), 2U);
  auto pinned = p1->Allocate(4096);
  p1.reset();
  pinned.reset();
  p1 = bridge->AttachStream(s1);
  bridge->DrainAllStreams();
  EXPECT_EQ(bridge->CollectStats().dirty_interval_count, 0U);
  // Ring cap (>1024 frees) tail-coalescing + GC sweep + Release.
  int* d_err = nullptr;
  ASSERT_EQ(cudaMalloc(&d_err, sizeof(int)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_err, 0, sizeof(int)), cudaSuccess);
  std::vector<AllocationPtr> bufs;
  bufs.reserve(1150);
  for (int i = 0; i < 1150; ++i) bufs.push_back(p0->Allocate(4096));
  FillAndVerifyKernel<<<1, 1, 0, s0>>>(
      static_cast<uint64_t*>(bufs[0]->ptr()), 16, 77, 1000000ULL, d_err);
  bufs.clear();
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for (int i = 0; i < 40; ++i) (void)p1->Allocate(4096);
  p0->Release(place);
  // CUDA Graph capture guard: allocate/detach throw; free defers until drain.
  auto cap_buf = p1->Allocate(4096);
  void* cap_ptr = cap_buf->ptr();
  ASSERT_EQ(cudaStreamBeginCapture(s1, cudaStreamCaptureModeRelaxed),
            cudaSuccess);
  EXPECT_ANY_THROW(p1->Allocate(4096));
  EXPECT_ANY_THROW(bridge->DetachStream(s1));
  cap_buf.reset();  // Deferred (not exposed to peer while capturing).
  EXPECT_EQ(p0->Release(place), 0U);
  auto peer_during_cap = p0->Allocate(4096);
  EXPECT_NE(peer_during_cap->ptr(), cap_ptr);
  peer_during_cap.reset();
  cudaGraph_t graph = nullptr;
  ASSERT_EQ(cudaStreamEndCapture(s1, &graph), cudaSuccess);
  if (graph != nullptr) cudaGraphDestroy(graph);
  bridge->DrainAllStreams();  // Flushes deferred capture-time free.

  EXPECT_TRUE(bridge->DetachStream(s1));
  EXPECT_EQ(bridge->attached_stream_count(), 1U);
  p0->Release(place);  // Single-stream clean passthrough (no sync).
  EXPECT_ANY_THROW(p1->Allocate(4096));

  // SetPrimaryStream validation and capture-safe DetachStream paths.
  bridge->SetPrimaryStream(s0);  // Same-stream no-op.
  bridge->SetPrimaryStream(s1);  // Single-stream rebind.
  bridge->SetPrimaryStream(s0);
  (void)bridge->AttachStream(s1);
  EXPECT_ANY_THROW(bridge->SetPrimaryStream(s1));
  bool synced = true;
  ASSERT_EQ(cudaStreamBeginCapture(s1, cudaStreamCaptureModeRelaxed),
            cudaSuccess);
  EXPECT_TRUE(bridge->DetachStream(s1, /*allow_during_capture=*/true, &synced));
  EXPECT_FALSE(synced);
  cudaGraph_t cap_graph = nullptr;
  ASSERT_EQ(cudaStreamEndCapture(s1, &cap_graph), cudaSuccess);
  if (cap_graph != nullptr) cudaGraphDestroy(cap_graph);

  {
    auto late_bridge = SharedPoolStreamBridge::Create(pool, place, nullptr);
    (void)late_bridge->AttachStream(s1);
    EXPECT_ANY_THROW(late_bridge->SetPrimaryStream(s1));
    late_bridge->SetPrimaryStream(s0);
    EXPECT_TRUE(late_bridge->DetachStream(s1));
  }

  // BlockV2::ClearRemapStream and VMM V2 OOM DrainBridgeAndReclaim paths.
  auto blk = BlockV2::MakeMappedBlock(
      BlockType::kFree, nullptr, 4096, PoolType::kLarge);
  blk.ClearRemapStream(nullptr, false);
  blk.SetRemapSafety(s0, nullptr);
  blk.AppendRemapSafety(s1, nullptr);
  blk.ClearRemapStream(s1, /*synchronized=*/false);
  EXPECT_TRUE(blk.HasUnknownRemapSafety());
  blk.ClearRemapStream(s0, /*synchronized=*/true);

  {
    class FailingVmmV2Pool : public VMMAutoGrowthBestFitMultiPoolAllocatorV2 {
     public:
      using VMMAutoGrowthBestFitMultiPoolAllocatorV2::
          VMMAutoGrowthBestFitMultiPoolAllocatorV2;
      int fail_remaining{0};

     protected:
      phi::Allocation* AllocateImpl(size_t size) override {
        if (fail_remaining > 0) {
          --fail_remaining;
          throw BadAlloc("deterministic OOM", __FILE__, __LINE__);
        }
        return VMMAutoGrowthBestFitMultiPoolAllocatorV2::AllocateImpl(size);
      }
    };
    constexpr size_t kH = 2ULL << 20;
    auto sp = std::make_shared<VMMAutoGrowthBestFitAllocatorV2>(
        std::make_shared<CUDAVirtualMemAllocatorV2>(
            place, kH, PoolType::kSmall),
        256,
        place,
        PoolType::kSmall);
    auto lp = std::make_shared<VMMAutoGrowthBestFitAllocatorV2>(
        std::make_shared<CUDAVirtualMemAllocatorV2>(
            place, kH, PoolType::kLarge),
        256,
        place,
        PoolType::kLarge);
    auto oom_vmm = std::make_shared<FailingVmmV2Pool>(sp, lp, kH, place);
    oom_vmm->ClearRemapStream(nullptr, true);
    auto oom_bridge = SharedPoolStreamBridge::Create(oom_vmm, place, s0);
    auto ss0 = std::make_shared<StreamSafeCUDAAllocator>(
        oom_bridge->primary_port(), place, s0, false);
    auto ss1 = std::make_shared<StreamSafeCUDAAllocator>(
        oom_bridge->AttachStream(s1), place, s1, false);
    {
      auto tmp = ss1->Allocate(1ULL << 20);
      ASSERT_NE(tmp->ptr(), nullptr);
    }
    oom_vmm->fail_remaining =
        2;  // Recovers on post-DrainBridgeAndReclaim retry.
    {
      auto recovered = ss0->Allocate(1ULL << 20);
      ASSERT_NE(recovered->ptr(), nullptr);
    }
    oom_vmm->fail_remaining =
        10;  // Exercises catch(BadAlloc) + Release fallback.
    EXPECT_THROW((void)ss0->Allocate(1ULL << 20), BadAlloc);
    oom_vmm->fail_remaining = 0;
    EXPECT_TRUE(oom_bridge->DetachStream(s1));
  }

  cudaFree(d_err);
  cudaStreamDestroy(s1);
  cudaStreamDestroy(s0);
}

phi::GPUContext* EnsureGPUContext(const phi::GPUPlace& place) {
  if (!phi::DeviceContextPool::IsInitialized())
    phi::DeviceContextPool::Init({phi::CPUPlace(), place});
  return static_cast<phi::GPUContext*>(
      phi::DeviceContextPool::Instance().Get(place));
}

phi::CUDAStream MakeStream(const phi::GPUPlace& place) {
  return phi::CUDAStream(
      place, 0, phi::CUDAStream::StreamFlag::kStreamNonBlocking);
}

TEST(AllocatorFacadeSharedPoolTest, AttachBeforeDefaultContextInit) {
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  phi::GPUPlace place(0);
  auto& facade = AllocatorFacade::Instance();
  auto bridge = facade.GetSharedPoolBridge(place);
  if (bridge == nullptr) return;
  gpuStream_t raw_early = nullptr;
  {
    auto s_early = MakeStream(place);
    raw_early = s_early.raw_stream();
    ASSERT_TRUE(facade.AttachSharedPoolStream(place, raw_early));
    auto* ctx = EnsureGPUContext(place);
    EXPECT_TRUE(facade.IsSharedPoolStream(place, ctx->stream()));
    EXPECT_TRUE(facade.IsSharedPoolStream(place, raw_early));
    EXPECT_EQ(bridge->CollectStats().attached_streams, 2UL);
  }
  EXPECT_FALSE(facade.IsSharedPoolStream(place, raw_early));
  EXPECT_EQ(bridge->CollectStats().attached_streams, 1UL);
}

TEST(AllocatorFacadeSharedPoolTest, AttachReuseCrossStreamAndRelease) {
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  phi::GPUPlace place(0);
  auto* ctx = EnsureGPUContext(place);
  auto& facade = AllocatorFacade::Instance();
  auto bridge = facade.GetSharedPoolBridge(place);
  if (bridge == nullptr) return;
  phi::CUDAStream* def_stream = ctx->cuda_stream_or_null();
  ASSERT_NE(def_stream, nullptr);
  EXPECT_TRUE(facade.IsSharedPoolStream(place, ctx->stream()));
  EXPECT_TRUE(facade.AttachSharedPoolStream(place, ctx->stream()));

  int* d_err = nullptr;
  ASSERT_EQ(cudaMalloc(&d_err, sizeof(int)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_err, 0, sizeof(int)), cudaSuccess);
  constexpr size_t kBytes = 8ULL << 20;
  gpuStream_t raw_s2 = nullptr;
  {
    auto s2 = MakeStream(place);
    raw_s2 = s2.raw_stream();
    EXPECT_FALSE(facade.IsSharedPoolStream(place, raw_s2));

    paddle::memory::AllBlocksInfoVisitor before_vis, after_vis;
    facade.Accept(place, &before_vis);
    ASSERT_TRUE(facade.AttachSharedPoolStream(place, raw_s2));
    EXPECT_TRUE(facade.AttachSharedPoolStream(place, raw_s2));
    EXPECT_EQ(bridge->CollectStats().attached_streams, 2UL);
    facade.Accept(place, &after_vis);
    EXPECT_EQ(after_vis.GetAllBlocksInfo().size(),
              before_vis.GetAllBlocksInfo().size());

    auto a1 = facade.AllocShared(place, kBytes, phi::Stream(def_stream->id()));
    FillAndVerifyKernel<<<1, 1, 0, ctx->stream()>>>(
        static_cast<uint64_t*>(a1->ptr()), 2048, 0x1100ULL, 1200000ULL, d_err);
    ctx->SetCUDAStream(&s2, /*clear=*/false);
    a1.reset();
    auto a2 = facade.AllocShared(place, kBytes, phi::Stream(s2.id()));
    FillAndVerifyKernel<<<1, 1, 0, raw_s2>>>(
        static_cast<uint64_t*>(a2->ptr()), 2048, 0x2200ULL, 1200000ULL, d_err);
    ctx->SetCUDAStream(def_stream, /*clear=*/false);
    a2.reset();
    facade.Release(place);
  }
  EXPECT_FALSE(facade.IsSharedPoolStream(place, raw_s2));
  EXPECT_EQ(bridge->CollectStats().attached_streams, 1UL);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  int h_err = -1;
  ASSERT_EQ(cudaMemcpy(&h_err, d_err, sizeof(int), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(h_err, 0);
  ASSERT_EQ(cudaFree(d_err), cudaSuccess);
  EXPECT_EQ(paddle::memory::DeviceMemoryStatCurrentValue("Allocated", 0), 0);
}

TEST(AllocatorFacadeSharedPoolTest,
     DedicatedStreamRejectsAttachAndDestroyAutoDetaches) {
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  phi::GPUPlace place(0);
  auto* ctx = EnsureGPUContext(place);
  phi::CUDAStream* def_stream = ctx->cuda_stream_or_null();
  auto& facade = AllocatorFacade::Instance();
  auto bridge = facade.GetSharedPoolBridge(place);
  if (bridge == nullptr) return;

  // Destroyed dedicated stream whose CUstream_st* handle is recycled:
  // (1) allocating on a new dedicated stream clears the destroyed latch and
  //     still rejects attach;
  // (2) attaching before allocating retires the dead dedicated slot cleanly.
  {
    auto dedicated = MakeStream(place);
    {
      auto a =
          facade.AllocShared(place, 1ULL << 20, phi::Stream(dedicated.id()));
      ASSERT_NE(a->ptr(), nullptr);
    }
    EXPECT_THROW(facade.AttachSharedPoolStream(place, dedicated.raw_stream()),
                 common::enforce::EnforceNotMet);
  }
  {
    auto dedicated2 = MakeStream(place);
    {
      auto a =
          facade.AllocShared(place, 1ULL << 20, phi::Stream(dedicated2.id()));
      ASSERT_NE(a->ptr(), nullptr);
    }
    EXPECT_THROW(facade.AttachSharedPoolStream(place, dedicated2.raw_stream()),
                 common::enforce::EnforceNotMet);
  }
  {
    auto reused = MakeStream(place);
    ASSERT_TRUE(facade.AttachSharedPoolStream(place, reused.raw_stream()));
    auto a = facade.AllocShared(place, 1ULL << 20, phi::Stream(reused.id()));
    ASSERT_NE(a->ptr(), nullptr);
  }

  // Direct ~CUDAStream(), deferred GPUContext stream destroy, and
  // set_raw_stream() all auto-detach and clear VMM V2 remap state.
  gpuStream_t raw1 = nullptr;
  {
    auto s1 = MakeStream(place);
    raw1 = s1.raw_stream();
    ASSERT_TRUE(facade.AttachSharedPoolStream(place, raw1));
    ctx->SetCUDAStream(&s1, /*clear=*/false);
    (void)ctx->eigen_device();
    ASSERT_NE(facade.AllocShared(place, 4ULL << 20, phi::Stream(s1.id())),
              nullptr);
    ctx->SetCUDAStream(def_stream, /*clear=*/false);
  }
  EXPECT_FALSE(facade.IsSharedPoolStream(place, raw1));
  EXPECT_NO_THROW(facade.Compact(place));

  cudaStream_t ext = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&ext, cudaStreamNonBlocking),
            cudaSuccess);
  {
    auto s2 = MakeStream(place);
    gpuStream_t old_raw = s2.raw_stream();
    ASSERT_TRUE(facade.AttachSharedPoolStream(place, old_raw));
    s2.set_raw_stream(ext);
    EXPECT_FALSE(facade.IsSharedPoolStream(place, old_raw));
  }
  EXPECT_EQ(bridge->CollectStats().attached_streams, 1UL);
}

TEST(AllocatorFacadeSharedPoolTest,
     PostDestroyCrossStreamSafetyAndConcurrency) {
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  phi::GPUPlace place(0);
  auto* ctx = EnsureGPUContext(place);
  phi::CUDAStream* def_stream = ctx->cuda_stream_or_null();
  auto& facade = AllocatorFacade::Instance();
  if (facade.GetSharedPoolBridge(place) == nullptr) return;

  int* d_err = nullptr;
  ASSERT_EQ(cudaMalloc(&d_err, sizeof(int)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_err, 0, sizeof(int)), cudaSuccess);
  {
    auto s3 = MakeStream(place);
    ASSERT_TRUE(facade.AttachSharedPoolStream(place, s3.raw_stream()));
    std::shared_ptr<phi::Allocation> x;
    {
      auto s2 = MakeStream(place);
      ASSERT_TRUE(facade.AttachSharedPoolStream(place, s2.raw_stream()));
      x = facade.AllocShared(place, 4ULL << 20, phi::Stream(s2.id()));
      FillAndVerifyKernel<<<1, 1, 0, s3.raw_stream()>>>(
          static_cast<uint64_t*>(x->ptr()), 1024, 0x3300ULL, 1500000ULL, d_err);
    }
    ctx->SetCUDAStream(&s3, /*clear=*/false);
    x.reset();
    ctx->SetCUDAStream(def_stream, /*clear=*/false);
    auto y =
        facade.AllocShared(place, 4ULL << 20, phi::Stream(def_stream->id()));
    FillAndVerifyKernel<<<1, 1, 0, ctx->stream()>>>(
        static_cast<uint64_t*>(y->ptr()), 1024, 0x4400ULL, 100000ULL, d_err);
    y.reset();
  }
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  int h_err = -1;
  ASSERT_EQ(cudaMemcpy(&h_err, d_err, sizeof(int), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(h_err, 0);
  ASSERT_EQ(cudaFree(d_err), cudaSuccess);

  std::thread worker([&]() {
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    for (int i = 0; i < 16; ++i) {
      auto s = MakeStream(place);
      ASSERT_TRUE(facade.AttachSharedPoolStream(place, s.raw_stream()));
      auto a = facade.AllocShared(place, 2ULL << 20, phi::Stream(s.id()));
      ASSERT_NE(a->ptr(), nullptr);
      a.reset();
    }
  });
  for (int i = 0; i < 16; ++i) {
    paddle::memory::AllBlocksInfoVisitor vis;
    facade.Accept(place, &vis);
    if (i % 4 == 0) facade.Release(place);
  }
  worker.join();
  EXPECT_EQ(paddle::memory::DeviceMemoryStatCurrentValue("Allocated", 0), 0);
}

}  // namespace
}  // namespace paddle::memory::allocation
