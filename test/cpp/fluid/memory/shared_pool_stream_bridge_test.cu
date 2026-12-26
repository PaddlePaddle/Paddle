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
#include <vector>

#include "gtest/gtest.h"
#include "paddle/phi/common/place.h"
#include "paddle/phi/core/memory/allocation/auto_growth_best_fit_allocator.h"
#include "paddle/phi/core/memory/allocation/cuda_allocator.h"
#include "paddle/phi/core/memory/allocation/cuda_virtual_mem_allocator.h"
#include "paddle/phi/core/memory/allocation/cuda_virtual_mem_allocator_v2.h"
#include "paddle/phi/core/memory/allocation/virtual_memory_auto_growth_best_fit_allocator.h"
#include "paddle/phi/core/memory/allocation/vmm_auto_growth_best_fit_allocator_v2.h"
#include "paddle/phi/core/memory/allocation/vmm_auto_growth_best_fit_multi_pool_allocator_v2.h"

namespace paddle {
namespace memory {
namespace allocation {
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
    for (size_t i = 0; i < n; ++i) {
      if (buf[i] != tag + i) atomicAdd(err_flag, 1);
    }
  }
}

std::shared_ptr<Allocator> MakePool(int kind, const phi::GPUPlace& place) {
  if (kind == 0) {
    auto raw = std::make_shared<CUDAVirtualMemAllocator>(place);
    return std::make_shared<VirtualMemoryAutoGrowthBestFitAllocator>(
        raw, 256, place);
  }
  if (kind == 1) {
    const size_t sh = 2ULL << 20, lh = 64ULL << 20;
    auto sr = std::make_shared<CUDAVirtualMemAllocatorV2>(
        place, sh, PoolType::kSmall);
    auto lr = std::make_shared<CUDAVirtualMemAllocatorV2>(
        place, lh, PoolType::kLarge);
    auto sp = std::make_shared<VMMAutoGrowthBestFitAllocatorV2>(
        sr, 256, place, PoolType::kSmall);
    auto lp = std::make_shared<VMMAutoGrowthBestFitAllocatorV2>(
        lr, 256, place, PoolType::kLarge);
    return std::make_shared<VMMAutoGrowthBestFitMultiPoolAllocatorV2>(
        sp, lp, sh, place);
  }
  auto raw = std::make_shared<CUDAAllocator>(place);
  return std::make_shared<AutoGrowthBestFitAllocator>(
      raw, 256, 64ULL << 20, /*allow_free_idle_chunk=*/true);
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

  auto pool = MakePool(GetParam(), place);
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
  if (GetParam() != 2) p0->Compact(place);

  int h_err = -1;
  ASSERT_EQ(cudaMemcpy(&h_err, d_err, sizeof(int), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(h_err, 0);
  cudaFree(d_err);
  for (auto st : s) cudaStreamDestroy(st);
}

INSTANTIATE_TEST_CASE_P(AllBackends,
                        SharedPoolBackendTest,
                        ::testing::Values(0, 1, 2));

TEST(SharedPoolStreamBridgeTest, LifecycleRingCapAndCaptureGuard) {
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  phi::GPUPlace place(0);
  cudaStream_t s0 = nullptr, s1 = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking), cudaSuccess);
  ASSERT_EQ(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking), cudaSuccess);

  auto pool = MakePool(2, place);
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

  // CUDA Graph capture fail-fast guard while multiple streams are attached.
  ASSERT_EQ(cudaStreamBeginCapture(s1, cudaStreamCaptureModeRelaxed),
            cudaSuccess);
  EXPECT_ANY_THROW(p1->Allocate(4096));
  EXPECT_ANY_THROW(bridge->DetachStream(s1));
  cudaGraph_t graph = nullptr;
  ASSERT_EQ(cudaStreamEndCapture(s1, &graph), cudaSuccess);
  if (graph != nullptr) cudaGraphDestroy(graph);

  EXPECT_TRUE(bridge->DetachStream(s1));
  EXPECT_EQ(bridge->attached_stream_count(), 1U);
  EXPECT_ANY_THROW(p1->Allocate(4096));
  cudaFree(d_err);
  cudaStreamDestroy(s1);
  cudaStreamDestroy(s0);
}

}  // namespace
}  // namespace allocation
}  // namespace memory
}  // namespace paddle
