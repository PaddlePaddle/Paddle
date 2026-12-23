/* Copyright (c) 2023 PaddlePaddle Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License. */

#include <gtest/gtest.h>

#include <atomic>
#include <memory>
#include <thread>
#include <vector>

#include "paddle/phi/api/include/context_pool.h"
#include "paddle/phi/backends/context_pool.h"
#include "paddle/phi/backends/gpu/gpu_context.h"
#include "paddle/phi/core/cuda_stream.h"
#ifdef PADDLE_WITH_CUDA
#include "paddle/phi/backends/dynload/cublas.h"
#endif

TEST(CUDAStream, GPU) {
  phi::GPUPlace gpu0(0);
  phi::CUDAStream* stream = paddle::GetCurrentCUDAStream(gpu0);
  EXPECT_TRUE(stream != nullptr);
  gpuStream_t raw_stream = stream->raw_stream();
  EXPECT_TRUE(raw_stream != nullptr);
}

#ifdef PADDLE_WITH_CUDA
TEST(CUDAStream, PerStreamHandlesAndConcurrentRelease) {
  phi::GPUPlace gpu0(0);
  auto* ctx = static_cast<phi::GPUContext*>(
      phi::DeviceContextPool::Instance().Get(gpu0));
  phi::CUDAStream* main_stream = ctx->cuda_stream();
  ASSERT_NE(main_stream, nullptr);
  cublasHandle_t main_blas = ctx->cublas_handle();
  ASSERT_NE(main_blas, nullptr);
  auto [main_lt_ws, main_lt_sz] = ctx->cublaslt_workspace(1ULL << 20);
  EXPECT_NE(main_lt_ws, nullptr);
  EXPECT_GE(main_lt_sz, 1ULL << 20);
  {
    phi::CUDAStream side_stream(gpu0);
    ctx->SetCUDAStream(&side_stream, /*clear=*/false);
    cublasHandle_t side_blas = ctx->cublas_handle();
    EXPECT_NE(side_blas, nullptr);
    EXPECT_NE(side_blas, main_blas);
    auto [side_lt_ws, side_lt_sz] = ctx->cublaslt_workspace(1ULL << 20);
    EXPECT_NE(side_lt_ws, nullptr);
    EXPECT_NE(side_lt_ws, main_lt_ws);
    EXPECT_GE(side_lt_sz, 1ULL << 20);
    ctx->SetCUDAStream(main_stream, /*clear=*/false);
  }
  EXPECT_EQ(ctx->cublas_handle(), main_blas);

  constexpr int kVecLen = 256;
  float* d_x = nullptr;
  float* d_y = nullptr;
  ASSERT_EQ(cudaMalloc(&d_x, kVecLen * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_y, kVecLen * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_x, 0, kVecLen * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_y, 0, kVecLen * sizeof(float)), cudaSuccess);
  std::atomic<bool> stop{false};
  std::atomic<int> reader_iters{0};
  std::thread reader([&]() {
    const float alpha = 1.0f;
    while (!stop.load(std::memory_order_acquire)) {
      ctx->CublasCall([&](phi::blasHandle_t h) {
        ASSERT_NE(h, nullptr);
        EXPECT_EQ(phi::dynload::cublasSaxpy(h, kVecLen, &alpha, d_x, 1, d_y, 1),
                  CUBLAS_STATUS_SUCCESS);
      });
      auto [ws, sz] = ctx->cublaslt_workspace(256ULL << 10);
      EXPECT_NE(ws, nullptr);
      EXPECT_GE(sz, 256ULL << 10);
      reader_iters.fetch_add(1, std::memory_order_relaxed);
    }
  });
  std::vector<std::unique_ptr<phi::CUDAStream>> retired;
  for (int i = 0; i < 16; ++i) {
    auto tmp = std::make_unique<phi::CUDAStream>(gpu0);
    ctx->SetCUDAStream(tmp.get(), /*clear=*/false);
    EXPECT_NE(ctx->cublas_handle(), nullptr);
    ctx->ReleaseStreamResources(tmp->raw_stream());
    ctx->SetCUDAStream(main_stream, /*clear=*/false);
    retired.push_back(std::move(tmp));
  }
  stop.store(true, std::memory_order_release);
  reader.join();
  EXPECT_GT(reader_iters.load(std::memory_order_relaxed), 0);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  retired.clear();
  ASSERT_EQ(cudaFree(d_x), cudaSuccess);
  ASSERT_EQ(cudaFree(d_y), cudaSuccess);
}
#endif  // PADDLE_WITH_CUDA
