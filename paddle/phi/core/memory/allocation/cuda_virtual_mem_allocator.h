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

#pragma once

#ifdef PADDLE_WITH_CUDA
#include <cuda_runtime.h>

#include "paddle/phi/backends/dynload/cuda_driver.h"
#include "paddle/phi/core/memory/allocation/vmm_ipc_allocation.h"
#include "paddle/phi/core/platform/cuda_device_guard.h"
#endif

#include <mutex>  // NOLINT
#include <unordered_map>
#include <vector>

#include "paddle/phi/common/place.h"
#include "paddle/phi/core/memory/allocation/allocator.h"

#ifdef PADDLE_WITH_CUDA

namespace paddle {
namespace memory {
namespace allocation {

// Allocate memory using NVIDIA's virtual memory management technology
class CUDAVirtualMemAllocator : public Allocator {
 public:
  explicit CUDAVirtualMemAllocator(const GPUPlace& place);

  bool IsAllocThreadSafe() const override;

  static CUmemGenericAllocationHandle GetHandleFromBasePtr(void* base_ptr);

  // Force lazy VA reservation so the accessors below return valid values.
  // Idempotent; safe to call from any client thread before first alloc.
  void EnsureInitialized() { InitOnce(); }

  // Override the VA reservation size (bytes). Must be called before the
  // reservation is made (first allocation / EnsureInitialized). 0 keeps the
  // default (physical total * kVirtualAddressSpaceSizeMultiplier). The
  // dual-end allocator reserves exactly its physical budget so that the
  // unmapped VA between its two ends equals the remaining physical memory.
  void SetReservationSize(size_t bytes);

  // Accessors used by the dual-end (evictable) allocator that shares this
  // same VA reservation. They require EnsureInitialized() to have run.
  CUdeviceptr virtual_mem_base() const { return virtual_mem_base_; }
  size_t virtual_mem_size() const { return virtual_mem_size_; }
  size_t granularity() const { return granularity_; }

  // Map fresh physical backing at `[va, va + size)` inside the reservation.
  // `va` and `size` must be granularity-aligned and the range must currently
  // be unmapped; the bump cursor is not touched. Returns a raw Allocation*
  // owned by the caller (the dual-end allocator). There is no free-time unmap:
  // the backing lives until the reservation is torn down.
  phi::Allocation* MapAt(CUdeviceptr va, size_t size);

  // Unmap and release a backing returned by MapAt() and delete it. The caller
  // must ensure no GPU work still uses the range (cuMemUnmap does not
  // synchronize).
  void UnmapAt(phi::Allocation* backing);

  // Minimum mapping granularity, queried without reserving VA, so a caller
  // can size the reservation before EnsureInitialized().
  size_t QueryGranularity();

 protected:
  void FreeImpl(phi::Allocation* allocation) override;
  phi::Allocation* AllocateImpl(size_t size) override;

 private:
  void FreeImplUnlocked(phi::Allocation* allocation);
  // Create + map + set-access at an already-validated, granularity-aligned VA.
  // Caller must hold mu_ and pass an aligned size. Does not touch cursors.
  phi::Allocation* MapPhysicalUnlocked(CUdeviceptr va, size_t aligned_size);
  GPUPlace place_;
  std::once_flag init_flag_;

  CUdeviceptr virtual_mem_base_;
  size_t virtual_mem_size_;
  size_t virtual_mem_alloced_offset_;
  size_t granularity_;
  size_t reservation_size_override_{0};
  // Guards the VA cursor and virtual_2_physical_map_. IsAllocThreadSafe()
  // stays false, so the allocators above this one keep serializing
  // AllocateImpl / FreeImpl as before; the lock is needed because MapAt() /
  // UnmapAt() touch the same state and are called from the dual-end pool,
  // which declares itself thread-safe and does not hold that outer lock.
  std::mutex mu_;

  CUmemAllocationProp prop_;
  std::vector<CUmemAccessDesc> access_desc_;

  std::map<CUdeviceptr, std::pair<CUmemGenericAllocationHandle, size_t>>
      virtual_2_physical_map_;
  static std::mutex base_ptr_handle_mu_;
  static std::unordered_map<void*, CUmemGenericAllocationHandle>
      base_ptr_handle_map_;

  void InitOnce();
  static void RegisterHandle(void* base_ptr, CUmemGenericAllocationHandle h);
  static void UnregisterHandle(void* base_ptr);
};

}  // namespace allocation
}  // namespace memory
}  // namespace paddle

#endif
