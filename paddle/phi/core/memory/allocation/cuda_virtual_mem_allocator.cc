// Copyright (c) 2021 PaddlePaddle Authors. All Rights Reserved.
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

#include <string>

#include "glog/logging.h"

#include "paddle/phi/core/enforce.h"
#include "paddle/phi/core/memory/allocation/cuda_virtual_mem_allocator.h"
#include "paddle/phi/core/memory/stats.h"

#ifdef PADDLE_WITH_CUDA
#include "paddle/phi/backends/dynload/cuda_driver.h"
#include "paddle/phi/core/platform/cuda_device_guard.h"
#include "paddle/phi/core/platform/device/gpu/gpu_info.h"

namespace paddle::memory::allocation {

constexpr size_t kVirtualAddressSpaceSizeMultiplier = 2;

std::mutex CUDAVirtualMemAllocator::base_ptr_handle_mu_;
std::unordered_map<void*, CUmemGenericAllocationHandle>
    CUDAVirtualMemAllocator::base_ptr_handle_map_;

CUDAVirtualMemAllocator::CUDAVirtualMemAllocator(const GPUPlace& place)
    : place_(place), virtual_mem_base_(0), prop_{} {
  CUmemAllocationProp prop = {};

  // Setup the properties common for all the chunks
  // The allocations will be device pinned memory.
  // This property structure describes the physical location where the memory
  // will be allocated via cuMemCreate along with additional properties In this
  // case, the allocation will be pinned device memory local to a given device.
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = place.device;  // NOLINT
#if defined(_WIN32)
  prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE;
#else
  prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
#endif
  prop_ = prop;

  // Prepare the access descriptor array indicating where and how the backings
  // should be visible.
  access_desc_.clear();
  {
    CUmemAccessDesc self = {};
    self.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    self.location.id = place.device;
    self.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    access_desc_.push_back(self);
  }
}

void CUDAVirtualMemAllocator::EnsureInitialized(size_t reservation_size) {
  bool did_init = false;
  std::call_once(init_flag_, [this, reservation_size, &did_init] {
    did_init = true;
    platform::SetDeviceId(place_.device);
    paddle::platform::CUDADeviceGuard guard(place_.device);

    // Get the minimum granularity.
    size_t granularity = 0;
    PADDLE_ENFORCE_GPU_SUCCESS(phi::dynload::cuMemGetAllocationGranularity(
        &granularity, &prop_, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    granularity_ = granularity;

    // total size & VA size
    size_t actual_avail, actual_total;
    PADDLE_ENFORCE_GPU_SUCCESS(cudaMemGetInfo(&actual_avail, &actual_total));
    VLOG(1) << "VMM InitOnce dev " << place_.device << " actual_avail: "
            << static_cast<double>(actual_avail) / (1 << 20) << " MB, "
            << "actual_total: " << static_cast<double>(actual_total) / (1 << 20)
            << " MB";

    virtual_mem_size_ =
        reservation_size > 0
            ? AlignedSize(reservation_size, granularity_)
            : AlignedSize(actual_total * kVirtualAddressSpaceSizeMultiplier,
                          granularity_);

    // Reserve the required contiguous virtual address space for the allocations
    // Reserving a larger VA range does not allocate physical memory up front.
    // It leaves room for VMM pool fragmentation before physical memory is
    // exhausted.
    PADDLE_ENFORCE_GPU_SUCCESS(phi::dynload::cuMemAddressReserve(
        &virtual_mem_base_, virtual_mem_size_, 0, 0, 0));

    virtual_mem_alloced_offset_ = 0;
  });
  PADDLE_ENFORCE_EQ(
      did_init || reservation_size == 0,
      true,
      common::errors::PreconditionNotMet(
          "EnsureInitialized(reservation_size) with a non-zero override must "
          "be called before the VA reservation is initialized."));
}

bool CUDAVirtualMemAllocator::IsAllocThreadSafe() const { return false; }

void CUDAVirtualMemAllocator::FreeImpl(phi::Allocation* allocation) {
  std::lock_guard<std::mutex> guard(mu_);
  FreeImplUnlocked(allocation);
}

void CUDAVirtualMemAllocator::FreeImplUnlocked(phi::Allocation* allocation) {
  PADDLE_ENFORCE_EQ(
      allocation->place(),
      place_,
      common::errors::PermissionDenied(
          "GPU memory is freed in incorrect device. This may be a bug"));

  auto iter = virtual_2_physical_map_.find(
      reinterpret_cast<CUdeviceptr>(allocation->ptr()));
  if (iter == virtual_2_physical_map_.end()) {
    PADDLE_THROW(common::errors::InvalidArgument(
        "Can not find virtual memory address at %s", allocation->ptr()));
  }

  int prev_id;
  cudaGetDevice(&prev_id);
  if (prev_id != place_.device) {
    cudaSetDevice(place_.device);
  }

  auto result = phi::dynload::cuMemUnmap(iter->first, iter->second.second);
  if (result != CUDA_ERROR_DEINITIALIZED) {
    PADDLE_ENFORCE_GPU_SUCCESS(result);
  }

  if (result != CUDA_ERROR_DEINITIALIZED) {
    PADDLE_ENFORCE_GPU_SUCCESS(platform::RecordedGpuMemRelease(
        iter->second.first, iter->second.second, place_.device));
  }

  if (prev_id != place_.device) {
    cudaSetDevice(prev_id);
  }

  UnregisterHandle(allocation->ptr());
  virtual_2_physical_map_.erase(iter);

  delete allocation;
}

phi::Allocation* CUDAVirtualMemAllocator::AllocateImpl(size_t size) {
  EnsureInitialized();
  std::lock_guard<std::mutex> lock(mu_);
  size = AlignedSize(size, granularity_);

  CUdeviceptr ptr = virtual_mem_base_ + virtual_mem_alloced_offset_;

  if (ptr + size > virtual_mem_base_ + virtual_mem_size_) {
    PADDLE_THROW_BAD_ALLOC(common::errors::ResourceExhausted(
        "\n\nOut of memory error on GPU Virtual Memory %d. "
        "Cannot allocate %s memory on GPU Virtual Memory %d, %s memory has "
        "been allocated and "
        "available memory is only %s.\n\n"
        "Please decrease the batch size of your model.\n\n",
        place_.device,
        string::HumanReadableSize(size),
        place_.device,
        string::HumanReadableSize(virtual_mem_alloced_offset_),
        string::HumanReadableSize(virtual_mem_size_ -
                                  virtual_mem_alloced_offset_)));
  }

  auto* allocation = MapPhysicalUnlocked(ptr, size);
  virtual_mem_alloced_offset_ += size;
  VLOG(10) << "AllocateImpl chunk handle: "
           << static_cast<int64_t>(virtual_2_physical_map_.at(ptr).first)
           << ", size=" << size
           << ", device=" << static_cast<int>(place_.device);
  return allocation;
}

phi::Allocation* CUDAVirtualMemAllocator::MapPhysicalUnlocked(
    CUdeviceptr va, size_t aligned_size) {
  CUmemGenericAllocationHandle handle;
  paddle::platform::CUDADeviceGuard dev_guard(place_.device);

  // Create physical memory backing allocation.
  auto result = platform::RecordedGpuMemCreate(
      &handle, aligned_size, &prop_, 0, place_.device);
  if (result != CUDA_SUCCESS) {
    if (result == CUDA_ERROR_OUT_OF_MEMORY) {
      size_t actual_avail, actual_total;
      PADDLE_ENFORCE_GPU_SUCCESS(cudaMemGetInfo(&actual_avail, &actual_total));
      size_t actual_allocated = actual_total - actual_avail;
      size_t actual_allocated_memory =
          paddle::memory::DeviceMemoryStatCurrentValue("Allocated",
                                                       place_.device);

      PADDLE_THROW_BAD_ALLOC(common::errors::ResourceExhausted(
          "\n\nOut of memory error on GPU %d. "
          "Cannot allocate %s memory on GPU %d, %s memory has been "
          "allocated(actual using allocated memory %s) and "
          "available memory is only %s.\n\n"
          "Please check whether there is any other process using GPU %d.\n"
          "1. If yes, please stop them, or start PaddlePaddle on another GPU.\n"
          "2. If no, please decrease the batch size of your model.\n\n",
          place_.device,
          string::HumanReadableSize(aligned_size),
          place_.device,
          string::HumanReadableSize(actual_allocated),
          string::HumanReadableSize(actual_allocated_memory),
          string::HumanReadableSize(actual_avail),
          place_.device));
    }
    PADDLE_ENFORCE_GPU_SUCCESS(result);
  }

  // Assign the chunk to the VA range; the backing stays live until unmapped.
  result = phi::dynload::cuMemMap(va, aligned_size, 0, handle, 0);
  if (result != CUDA_SUCCESS) {
    platform::RecordedGpuMemRelease(handle, aligned_size, place_.device);
    PADDLE_ENFORCE_GPU_SUCCESS(result);
  }

  // Apply the access descriptors to the whole VA range.
  result = phi::dynload::cuMemSetAccess(
      va, aligned_size, access_desc_.data(), access_desc_.size());
  if (result != CUDA_SUCCESS) {
    phi::dynload::cuMemUnmap(va, aligned_size);
    platform::RecordedGpuMemRelease(handle, aligned_size, place_.device);
    PADDLE_ENFORCE_GPU_SUCCESS(result);
  }

  virtual_2_physical_map_.emplace(va, std::make_pair(handle, aligned_size));
  RegisterHandle(reinterpret_cast<void*>(va), handle);

  return new Allocation(
      reinterpret_cast<void*>(va), aligned_size, Place(place_));  // NOLINT
}

phi::Allocation* CUDAVirtualMemAllocator::MapAt(CUdeviceptr va, size_t size) {
  EnsureInitialized();
  std::lock_guard<std::mutex> guard(mu_);
  PADDLE_ENFORCE_EQ(
      size > 0 && va >= virtual_mem_base_ && size <= virtual_mem_size_ &&
          (va - virtual_mem_base_) <= virtual_mem_size_ - size,
      true,
      common::errors::InvalidArgument("MapAt range is outside the VA "
                                      "reservation."));
  const size_t offset = static_cast<size_t>(va - virtual_mem_base_);
  PADDLE_ENFORCE_EQ(
      offset % granularity_ == 0 && size % granularity_ == 0,
      true,
      common::errors::InvalidArgument(
          "MapAt requires a granularity-aligned range, got va offset %zu, "
          "size %zu, granularity %zu.",
          offset,
          size,
          granularity_));
  auto* allocation = MapPhysicalUnlocked(va, size);
  VLOG(10) << "MapAt va=" << va << ", size=" << size;
  return allocation;
}

void CUDAVirtualMemAllocator::UnmapAt(phi::Allocation* backing) {
  std::lock_guard<std::mutex> guard(mu_);
  FreeImplUnlocked(backing);
}

CUmemGenericAllocationHandle CUDAVirtualMemAllocator::GetHandleFromBasePtr(
    void* base_ptr) {
  std::lock_guard<std::mutex> guard(base_ptr_handle_mu_);
  auto it = base_ptr_handle_map_.find(base_ptr);
  if (it == base_ptr_handle_map_.end()) {
    return 0;
  }
  return it->second;
}

void CUDAVirtualMemAllocator::RegisterHandle(
    void* base_ptr, CUmemGenericAllocationHandle handle) {
  std::lock_guard<std::mutex> guard(base_ptr_handle_mu_);
  base_ptr_handle_map_.emplace(base_ptr, handle);
}

void CUDAVirtualMemAllocator::UnregisterHandle(void* base_ptr) {
  std::lock_guard<std::mutex> guard(base_ptr_handle_mu_);
  base_ptr_handle_map_.erase(base_ptr);
}

}  // namespace paddle::memory::allocation

#endif
