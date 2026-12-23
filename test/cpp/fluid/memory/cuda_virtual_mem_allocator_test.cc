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

#ifdef PADDLE_WITH_CUDA
#include <cuda.h>
#include <cuda_runtime.h>
#endif

#include <cstdint>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#include "gtest/gtest.h"
#include "paddle/phi/core/memory/allocation/allocator.h"
#include "paddle/phi/core/memory/allocation/cuda_virtual_mem_allocator.h"
#include "paddle/phi/core/memory/allocation/virtual_memory_auto_growth_best_fit_allocator.h"
#include "paddle/phi/core/memory/mem_utils.h"
#include "paddle/phi/core/platform/cuda_device_guard.h"
#include "paddle/phi/core/platform/device/gpu/gpu_info.h"

namespace paddle {
namespace memory {
namespace allocation {

#ifdef PADDLE_WITH_CUDA

namespace {

bool IsVMMSupported(int device_id) {
  CUdevice dev;
  int supported = 0;
  if (phi::dynload::cuDeviceGet(&dev, device_id) != CUDA_SUCCESS) {
    return false;
  }
  if (phi::dynload::cuDeviceGetAttribute(
          &supported,
          CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED,
          dev) != CUDA_SUCCESS) {
    return false;
  }
  return supported > 0;
}

class DummyLargeAllocator : public Allocator {
 public:
  bool IsAllocThreadSafe() const override { return true; }

 protected:
  phi::Allocation* AllocateImpl(size_t size) override {
    return new Allocation(nullptr, size, phi::GPUPlace(0));
  }
  void FreeImpl(phi::Allocation* allocation) override { delete allocation; }
};

}  // namespace

TEST(CUDAVirtualMemAllocator, ReservationSizeAndMapAt) {
  if (!IsVMMSupported(0)) {
    return;
  }

  auto allocator = std::make_shared<CUDAVirtualMemAllocator>(phi::GPUPlace(0));
  const size_t requested_reservation = 16ULL << 20;
  allocator->EnsureInitialized(requested_reservation);
  // Idempotent when called without an override after initialization.
  allocator->EnsureInitialized();

  const CUdeviceptr base = allocator->virtual_mem_base();
  const size_t gran = allocator->granularity();
  const size_t reservation_size = allocator->virtual_mem_size();
  ASSERT_NE(base, static_cast<CUdeviceptr>(0));
  ASSERT_GT(gran, 0u);
  ASSERT_GE(reservation_size, 2 * gran);
  EXPECT_GE(reservation_size, requested_reservation);
  EXPECT_EQ(reservation_size % gran, 0u);

  // Calling EnsureInitialized with a non-zero override after initialization
  // must fail.
  EXPECT_THROW(allocator->EnsureInitialized(2 * gran),
               common::enforce::EnforceNotMet);

  // Invalid ranges / unaligned arguments must be rejected.
  EXPECT_THROW(allocator->MapAt(base, 0), common::enforce::EnforceNotMet);
  EXPECT_THROW(allocator->MapAt(base - gran, gran),
               common::enforce::EnforceNotMet);
  EXPECT_THROW(allocator->MapAt(base + reservation_size, gran),
               common::enforce::EnforceNotMet);
  EXPECT_THROW(allocator->MapAt(base + 1024, gran),
               common::enforce::EnforceNotMet);
  EXPECT_THROW(allocator->MapAt(base + gran, gran / 2),
               common::enforce::EnforceNotMet);

  // Map one chunk at the low end and one chunk at the high end.
  phi::Allocation* low = allocator->MapAt(base, gran);
  ASSERT_NE(low, nullptr);
  EXPECT_EQ(reinterpret_cast<CUdeviceptr>(low->ptr()), base);
  EXPECT_EQ(low->size(), gran);
  EXPECT_NE(CUDAVirtualMemAllocator::GetHandleFromBasePtr(low->ptr()), 0u);

  const CUdeviceptr high_va = base + reservation_size - gran;
  phi::Allocation* high = allocator->MapAt(high_va, gran);
  ASSERT_NE(high, nullptr);
  EXPECT_EQ(reinterpret_cast<CUdeviceptr>(high->ptr()), high_va);
  EXPECT_EQ(high->size(), gran);
  EXPECT_NE(CUDAVirtualMemAllocator::GetHandleFromBasePtr(high->ptr()), 0u);

  // Verify shared mem_utils helpers work on MapAt backings.
  BlockPart part = MakeBlockPart(low->ptr(), low->size(), 0);
  EXPECT_EQ(part.chunk->base, reinterpret_cast<VmmDevicePtr>(low->ptr()));
  EXPECT_EQ(part.chunk->size, gran);
  EXPECT_NE(part.chunk->handle, 0u);
  EXPECT_TRUE(NeedSplit(4096, 256, 512));
  EXPECT_FALSE(NeedSplit(512, 256, 512));

  // Verify both mapped ranges are accessible on the GPU.
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  ASSERT_EQ(cudaMemset(low->ptr(), 0x11, 256), cudaSuccess);
  ASSERT_EQ(cudaMemset(high->ptr(), 0x22, 256), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  std::vector<uint8_t> low_host(256, 0);
  std::vector<uint8_t> high_host(256, 0);
  ASSERT_EQ(
      cudaMemcpy(low_host.data(), low->ptr(), 256, cudaMemcpyDeviceToHost),
      cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(high_host.data(), high->ptr(), 256, cudaMemcpyDeviceToHost),
      cudaSuccess);
  EXPECT_EQ(low_host[0], 0x11);
  EXPECT_EQ(high_host[0], 0x22);

  void* low_ptr = low->ptr();
  void* high_ptr = high->ptr();
  allocator->UnmapAt(low);
  allocator->UnmapAt(high);
  EXPECT_EQ(CUDAVirtualMemAllocator::GetHandleFromBasePtr(low_ptr), 0u);
  EXPECT_EQ(CUDAVirtualMemAllocator::GetHandleFromBasePtr(high_ptr), 0u);

  // Verify the standard linear Allocate() path also shares MapPhysicalUnlocked.
  auto default_allocator =
      std::make_shared<CUDAVirtualMemAllocator>(phi::GPUPlace(0));
  auto bump = default_allocator->Allocate(gran);
  ASSERT_NE(bump, nullptr);
  EXPECT_NE(CUDAVirtualMemAllocator::GetHandleFromBasePtr(bump->ptr()), 0u);
  void* bump_ptr = bump->ptr();
  bump.reset();
  EXPECT_EQ(CUDAVirtualMemAllocator::GetHandleFromBasePtr(bump_ptr), 0u);
}

TEST(CUDAVirtualMemAllocator, MapAtOutOfMemory) {
  if (!IsVMMSupported(0)) {
    return;
  }

  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  size_t avail = 0;
  size_t total = 0;
  ASSERT_EQ(cudaMemGetInfo(&avail, &total), cudaSuccess);

  auto allocator = std::make_shared<CUDAVirtualMemAllocator>(phi::GPUPlace(0));
  const size_t oversized = total + (256ULL << 20);
  allocator->EnsureInitialized(oversized);

  EXPECT_THROW(allocator->MapAt(allocator->virtual_mem_base(),
                                allocator->virtual_mem_size()),
               BadAlloc);
}

TEST(CUDAVirtualMemAllocator, EnsureInitializedPreservesCurrentDevice) {
  int device_count = 0;
  ASSERT_EQ(cudaGetDeviceCount(&device_count), cudaSuccess);
  if (device_count < 2 || !IsVMMSupported(0) || !IsVMMSupported(1)) {
    return;
  }

  // Ensure both GPU 0 and GPU 1 have active primary contexts.
  ASSERT_EQ(cudaSetDevice(1), cudaSuccess);
  ASSERT_EQ(cudaFree(nullptr), cudaSuccess);
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  ASSERT_EQ(cudaFree(nullptr), cudaSuccess);

  // Run each direction on a fresh thread so thread-local first-restore state
  // in ~CUDADeviceGuard() is always exercised deterministically.
  auto verify_direction = [](int caller_dev, int target_dev) {
    std::thread worker([caller_dev, target_dev]() {
      ASSERT_EQ(cudaSetDevice(caller_dev), cudaSuccess);
      int cur_dev = -1;

      {
        platform::CUDADeviceGuard guard(target_dev);
        ASSERT_EQ(cudaGetDevice(&cur_dev), cudaSuccess);
        EXPECT_EQ(cur_dev, target_dev);
      }
      ASSERT_EQ(cudaGetDevice(&cur_dev), cudaSuccess);
      EXPECT_EQ(cur_dev, caller_dev);

      auto allocator =
          std::make_shared<CUDAVirtualMemAllocator>(phi::GPUPlace(target_dev));
      allocator->EnsureInitialized(16ULL << 20);
      ASSERT_EQ(cudaGetDevice(&cur_dev), cudaSuccess);
      EXPECT_EQ(cur_dev, caller_dev);

      phi::Allocation* chunk = allocator->MapAt(allocator->virtual_mem_base(),
                                                allocator->granularity());
      ASSERT_NE(chunk, nullptr);
      ASSERT_EQ(cudaGetDevice(&cur_dev), cudaSuccess);
      EXPECT_EQ(cur_dev, caller_dev);

      allocator->UnmapAt(chunk);
      ASSERT_EQ(cudaGetDevice(&cur_dev), cudaSuccess);
      EXPECT_EQ(cur_dev, caller_dev);
    });
    worker.join();
  };

  // Direction A: active GPU 0 -> target GPU 1 (verifies prev_id_ == 0 restore).
  verify_direction(0, 1);
  // Direction B: active GPU 1 -> target GPU 0 (verifies non-zero restore).
  verify_direction(1, 0);
}

TEST(VirtualMemoryAutoGrowthBestFitMultiScalePoolAllocator,
     CompactSkipsNonBestFitLargePool) {
  auto dummy_large = std::make_shared<DummyLargeAllocator>();
  auto pool =
      std::make_shared<VirtualMemoryAutoGrowthBestFitMultiScalePoolAllocator>(
          nullptr, dummy_large, platform::GpuMinChunkSize(), phi::GPUPlace(0));
  EXPECT_EQ(pool->Compact(phi::GPUPlace(0)), 0u);
}

#endif  // PADDLE_WITH_CUDA

}  // namespace allocation
}  // namespace memory
}  // namespace paddle
