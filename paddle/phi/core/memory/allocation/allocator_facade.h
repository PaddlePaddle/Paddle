// Copyright (c) 2018 PaddlePaddle Authors. All Rights Reserved.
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

#pragma once
#include <memory>

#include "paddle/phi/core/memory/allocation/allocator.h"
#ifdef PADDLE_WITH_CUDA
#include "paddle/phi/core/platform/device/gpu/gpu_info.h"
#endif
#ifdef PADDLE_WITH_XPU
#include "paddle/phi/core/platform/device/xpu/xpu_info.h"
#endif
#include "paddle/phi/common/place.h"
#include "paddle/phi/core/stream.h"

#ifdef PADDLE_WITH_CUSTOM_DEVICE
#include "paddle/phi/backends/device_manager.h"
#include "paddle/phi/core/memory/allocation/custom_allocator.h"
#endif

namespace paddle {
namespace memory {
class AllocatorVisitor;
namespace allocation {

// Allocator Facade is the interface exposed to other modules.
// All the configuration or dirty code under development should
// be hidden behind this facade.
//
// NOTE(yy): This class is a singleton class.
// NOTE(yy): To create a stable ABI and make compilation faster. Here we use
// a Pimpl trick;
class AllocatorFacadePrivate;
#if defined(PADDLE_WITH_CUDA)
class SharedPoolStreamBridge;
#endif
class AllocatorFacade {
 public:
  using Allocation = phi::Allocation;
  AllocatorFacade(const AllocatorFacade& o) = delete;
  const AllocatorFacade& operator=(const AllocatorFacade& o) = delete;
  ~AllocatorFacade();

  PADDLE_API static AllocatorFacade& Instance();

  AllocatorFacadePrivate* GetPrivate() const;

  PADDLE_API const std::shared_ptr<Allocator>& GetAllocator(const Place& place);

  PADDLE_API const std::shared_ptr<Allocator>& GetAutoGrowthAllocator(
      const Place& place);

  void* GetBasePtr(const std::shared_ptr<Allocation>& allocation);

  PADDLE_API const std::shared_ptr<Allocator>& GetZeroAllocator(
      const Place& place);

  // Allocate a shared allocation.
  std::shared_ptr<Allocation> AllocShared(const Place& place, size_t size);
  // Allocate a unique allocation.
  PADDLE_API AllocationPtr Alloc(const Place& place, size_t size);
  // Release unused memory pool.
  uint64_t Release(const Place& place);
  // Compact memory of free blocks held by the VmmAllocator.
  size_t Compact(const Place& place);

  /**
   * @brief Accepts an AllocatorVisitor and iterates over all nested Allocator
   * instances associated with a specific memory location (Place), executing the
   * visitor's corresponding Visit method for each one.
   *
   * This method facilitates the traversal of the Allocator hierarchy for the
   * given memory Place, allowing the visitor to collect statistics or perform
   * operations on all constituent allocators.
   *
   * @param place The memory location
   * @param visitor A pointer to the AllocatorVisitor whose Visit methods will
   * be executed against the nested allocators found at the specified Place.
   */
  void Accept(const Place& place, AllocatorVisitor* visitor);

  std::shared_ptr<Allocation> AllocShared(const Place& place,
                                          size_t size,
                                          const phi::Stream& stream);

  AllocationPtr Alloc(const Place& place,
                      size_t size,
                      const phi::Stream& stream);

  bool InSameStream(const std::shared_ptr<Allocation>& allocation,
                    const phi::Stream& stream);

  PADDLE_API bool IsStreamSafeCUDAAllocatorUsed();
  PADDLE_API bool IsCUDAMallocAsyncAllocatorUsed();

#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
  // TODO(zhiqiu): change gpuStream_t to phi::Stream if needed.
  uint64_t Release(const GPUPlace& place, gpuStream_t stream);
  bool RecordStream(std::shared_ptr<Allocation> allocation, gpuStream_t stream);
  void EraseStream(std::shared_ptr<Allocation> allocation, gpuStream_t stream);

  PADDLE_API const std::shared_ptr<Allocator>& GetAllocator(const Place& place,
                                                            gpuStream_t stream);
  gpuStream_t GetStream(const std::shared_ptr<Allocation>& allocation) const;
  void SetDefaultStream(const GPUPlace& place, gpuStream_t stream);
#if defined(PADDLE_WITH_CUDA)
  // Opt-in secondary CUDA stream sharing of the place's VMM memory pool.
  PADDLE_API bool AttachSharedPoolStream(const GPUPlace& place,
                                         gpuStream_t stream);
  PADDLE_API bool IsSharedPoolStream(const GPUPlace& place,
                                     gpuStream_t stream) const;
  PADDLE_API std::shared_ptr<SharedPoolStreamBridge> GetSharedPoolBridge(
      const GPUPlace& place) const;
  // Detaches a shared-pool stream before cudaStreamDestroy.
  PADDLE_API static void OnStreamDestroy(const GPUPlace& place,
                                         gpuStream_t stream) noexcept;
#endif
#elif defined(PADDLE_WITH_XPU)
  PADDLE_API const std::shared_ptr<Allocator>& GetAllocator(const Place& place,
                                                            XPUStream stream);
  bool RecordStream(std::shared_ptr<Allocation> allocation, XPUStream stream);
  void SetDefaultStream(const XPUPlace& place, XPUStream stream);
  void EraseStream(std::shared_ptr<Allocation> allocation, XPUStream stream);
#endif

#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP) || \
    defined(PADDLE_WITH_CUSTOM_DEVICE)
  void PrepareMemoryPoolForCUDAGraph(int64_t id);
  void RemoveMemoryPoolOfCUDAGraph(int64_t id);
#endif
#if defined(PADDLE_WITH_XPU)
  void RemoveMemoryPoolOfXPUGraph(int64_t id);
  void PrepareMemoryPoolForXPUGraph(int64_t id);
#endif

#ifdef PADDLE_WITH_CUSTOM_DEVICE
  uint64_t Release(const CustomPlace& place, phi::stream::stream_t stream);
  bool RecordStream(std::shared_ptr<Allocation> allocation,
                    phi::stream::stream_t stream);
  void EraseStream(std::shared_ptr<Allocation> allocation,
                   phi::stream::stream_t stream);
  PADDLE_API const std::shared_ptr<Allocator>& GetAllocator(
      const Place& place, phi::stream::stream_t stream);
  phi::stream::stream_t GetStream(
      const std::shared_ptr<Allocation>& allocation) const;
  void SetDefaultStream(const CustomPlace& place, phi::stream::stream_t stream);
#endif
  // TODO(yy): Allocate a Copy-On-Write allocation?
 private:
  AllocatorFacade();
  AllocatorFacadePrivate* m_;
#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP) || \
    defined(PADDLE_WITH_CUSTOM_DEVICE) || defined(PADDLE_WITH_XPU)
  std::unordered_map<int64_t, std::unique_ptr<AllocatorFacadePrivate>>
      cuda_graph_map_;
  std::unordered_map<int64_t, int64_t> cuda_graph_ref_cnt_;
#endif
};

}  // namespace allocation
}  // namespace memory
}  // namespace paddle
