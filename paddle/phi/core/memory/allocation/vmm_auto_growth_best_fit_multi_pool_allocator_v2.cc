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

#include "paddle/phi/core/memory/allocation/vmm_auto_growth_best_fit_multi_pool_allocator_v2.h"

#if defined(PADDLE_WITH_CUDA)

#include "paddle/phi/core/enforce.h"
#include "paddle/phi/core/memory/allocation/dual_end_virtual_memory_auto_growth_best_fit_allocator.h"
#include "paddle/phi/core/memory/allocation/memory_history_recorder.h"
#include "paddle/phi/core/platform/cuda_device_guard.h"

namespace paddle {
namespace memory {
namespace allocation {

namespace {

class VMMAutoGrowthBestFitMultiPoolAllocationV2
    : public Allocation,
      public VMMRemapEventAllocation {
 public:
  VMMAutoGrowthBestFitMultiPoolAllocationV2(AllocationPtr underlying_allocation,
                                            Allocator* allocator,
                                            PoolType pool_type)
      : Allocation(
            underlying_allocation->ptr(),
            static_cast<Allocation*>(underlying_allocation.get())->base_ptr(),
            underlying_allocation->size(),
            underlying_allocation->place()),
        underlying_allocation_(std::move(underlying_allocation)),
        allocator_(allocator),
        pool_type_(pool_type),
        remap_allocation_(dynamic_cast<VMMRemapEventAllocation*>(
            underlying_allocation_.get())) {}

  AllocationPtr TakeUnderlyingAllocation() {
    return std::move(underlying_allocation_);
  }

  Allocator* allocator() const { return allocator_; }
  PoolType pool_type() const { return pool_type_; }
  bool SetVMMRemapEvent(gpuStream_t stream,
                        std::shared_ptr<CUDAEventGuard> event) override {
    if (remap_allocation_ == nullptr) {
      return false;
    }
    return remap_allocation_->SetVMMRemapEvent(stream, std::move(event));
  }

 private:
  AllocationPtr underlying_allocation_;
  Allocator* allocator_;
  PoolType pool_type_;
  VMMRemapEventAllocation* remap_allocation_{nullptr};
};

}  // namespace

VMMAutoGrowthBestFitMultiPoolAllocatorV2::
    VMMAutoGrowthBestFitMultiPoolAllocatorV2(
        const std::shared_ptr<VMMAutoGrowthBestFitAllocatorV2>& small_allocator,
        const std::shared_ptr<VMMAutoGrowthBestFitAllocatorV2>& large_allocator,
        size_t small_allocation_threshold,
        const GPUPlace& place)
    : small_allocator_(small_allocator),
      large_allocator_(large_allocator),
      large_pool_allocator_(large_allocator),
      small_allocation_threshold_(small_allocation_threshold),
      place_(place) {}

VMMAutoGrowthBestFitMultiPoolAllocatorV2::
    VMMAutoGrowthBestFitMultiPoolAllocatorV2(
        const std::shared_ptr<VMMAutoGrowthBestFitAllocatorV2>& small_allocator,
        const std::shared_ptr<Allocator>& large_pool_allocator,
        size_t small_allocation_threshold,
        const GPUPlace& place)
    : small_allocator_(small_allocator),
      large_allocator_(
          std::dynamic_pointer_cast<VMMAutoGrowthBestFitAllocatorV2>(
              large_pool_allocator)),
      large_pool_allocator_(large_pool_allocator),
      small_allocation_threshold_(small_allocation_threshold),
      place_(place) {}

phi::Allocation* VMMAutoGrowthBestFitMultiPoolAllocatorV2::AllocateImpl(
    size_t size) {
  const auto route = RouteAllocation(size);
  PADDLE_ENFORCE_NOT_NULL(
      route.allocator,
      common::errors::NotFound("No VMM pool allocator found for pool %d.",
                               static_cast<int>(route.pool_type)));
  auto allocation = route.allocator->Allocate(size);
  auto* wrapped_allocation =
      new VMMAutoGrowthBestFitMultiPoolAllocationV2(  // NOLINT
          std::move(allocation),
          route.allocator,
          route.pool_type);
  if (MemHistoryEnabled()) {
    // Migrated from the VMM V1 MultiScalePoolAllocator hook: this is the
    // top-level pool decorator, so it is the single choke point where every
    // user allocation is observed once (the underlying per-pool allocators are
    // not instrumented). Record the actual block size (rounded up to the pool
    // alignment, 256B on GPU), not the request: kFreeRequested /
    // kFreeCompleted report the same, so using `size` here would make a pair
    // disagree (alloc=1 vs free=256).
    RecordMemHistory(MemHistoryAction::kAlloc,
                     place_.GetDeviceId(),
                     reinterpret_cast<uintptr_t>(wrapped_allocation->ptr()),
                     wrapped_allocation->size(),
                     wrapped_allocation->id(),
                     0);
  }
  return wrapped_allocation;
}

size_t VMMAutoGrowthBestFitMultiPoolAllocatorV2::CompactImpl(
    const Place& place) {
  return RemapForAllocation(place, 0);
}

size_t VMMAutoGrowthBestFitMultiPoolAllocatorV2::RemapForAllocation(
    const Place& place,
    size_t requested_size,
    const VMMGrowOOMInfo* grow_oom,
    VMMRemapAttemptResult* attempt_result) {
  if (attempt_result != nullptr) {
    *attempt_result = VMMRemapAttemptResult{};
  }
  if (requested_size > 0) {
    const auto route = RouteAllocation(requested_size);
    if (route.pool_type == PoolType::kSmall) {
      if (small_allocation_threshold_ <= small_allocator_->handle_size()) {
        // A free whole handle already fits any small request; partial handles
        // cannot be remapped. Skip the scan and leave release to the caller.
        return 0;
      }
      return small_allocator_->RemapForAllocation(
          place, requested_size, grow_oom, attempt_result);
    }
    if (!large_allocator_) {
      // Custom large pool (e.g. dual-end pool) does not support V2 remap.
      return 0;
    }
    return large_allocator_->RemapForAllocation(
        place, requested_size, grow_oom, attempt_result);
  }
  // Unbounded maintenance always compacts the large pool (when it supports V2
  // remap) and includes the small pool when its routing threshold exceeds its
  // handle size.
  size_t remapped_bytes =
      large_allocator_ ? large_allocator_->RemapForAllocation(
                             place, requested_size, grow_oom, attempt_result)
                       : 0;
  if (small_allocation_threshold_ > small_allocator_->handle_size()) {
    VMMRemapAttemptResult small_result;
    remapped_bytes += small_allocator_->RemapForAllocation(
        place, requested_size, grow_oom, &small_result);
    if (attempt_result != nullptr) {
      // Zero-size maintenance returns kNoMovableMemory or kAttempted from
      // each pool; required_bytes stays zero because there is no request.
      if (small_result.status == VMMRemapAttemptStatus::kAttempted) {
        attempt_result->status = VMMRemapAttemptStatus::kAttempted;
      }
      attempt_result->movable_bytes += small_result.movable_bytes;
    }
  }
  return remapped_bytes;
}

void VMMAutoGrowthBestFitMultiPoolAllocatorV2::FreeImpl(
    phi::Allocation* allocation) {
  auto* wrapped_allocation =
      static_cast<VMMAutoGrowthBestFitMultiPoolAllocationV2*>(allocation);
  auto* allocator = wrapped_allocation->allocator();
  PADDLE_ENFORCE_NOT_NULL(
      allocator,
      common::errors::NotFound(
          "No VMM pool allocator found for pool %d.",
          static_cast<int>(wrapped_allocation->pool_type())));
  if (MemHistoryEnabled()) {
    // Paired with the kAlloc hook above: recorded here (the actual free
    // completion) rather than at StreamSafeCUDAAllocator, which only emits the
    // earlier kFreeRequested event.
    RecordMemHistory(MemHistoryAction::kFreeCompleted,
                     place_.GetDeviceId(),
                     reinterpret_cast<uintptr_t>(wrapped_allocation->ptr()),
                     wrapped_allocation->size(),
                     wrapped_allocation->id(),
                     0);
  }
  auto underlying_allocation = wrapped_allocation->TakeUnderlyingAllocation();
  allocator->Free(underlying_allocation.release());
  delete wrapped_allocation;
}

void VMMAutoGrowthBestFitMultiPoolAllocatorV2::GetFreeBlockStats(
    size_t* total_free, size_t* max_free, size_t alloc_size) {
  auto get_large_stats = [this](size_t* t, size_t* m) {
    if (large_allocator_) {
      large_allocator_->GetFreeBlockStats(t, m);
    } else if (auto* dual = dynamic_cast<
                   DualEndVirtualMemoryAutoGrowthBestFitAllocator*>(
                   large_pool_allocator_.get())) {
      dual->GetFreeBlockStats(t, m);
    } else {
      *t = 0;
      *m = 0;
    }
  };
  if (alloc_size > 0) {
    // Route-aware query: return stats only for the target pool.
    const auto route = RouteAllocation(alloc_size);
    if (route.pool_type == PoolType::kSmall) {
      small_allocator_->GetFreeBlockStats(total_free, max_free);
    } else {
      get_large_stats(total_free, max_free);
    }
    return;
  }
  // Legacy aggregate path (alloc_size == 0).
  size_t s_total = 0, s_max = 0, l_total = 0, l_max = 0;
  small_allocator_->GetFreeBlockStats(&s_total, &s_max);
  get_large_stats(&l_total, &l_max);
  *total_free = s_total + l_total;
  *max_free = std::max(s_max, l_max);
}

bool VMMAutoGrowthBestFitMultiPoolAllocatorV2::SetBlockRemapEvent(
    void* ptr, gpuStream_t stream, std::shared_ptr<CUDAEventGuard> event) {
  if (small_allocator_->SetBlockRemapEvent(ptr, stream, event)) {
    return true;
  }
  if (!large_allocator_) {
    return false;
  }
  return large_allocator_->SetBlockRemapEvent(ptr, stream, event);
}

bool VMMAutoGrowthBestFitMultiPoolAllocatorV2::PrepareBackingRelease() {
  const bool small_ready = small_allocator_->PrepareBackingRelease();
  const bool large_ready =
      large_allocator_ ? large_allocator_->PrepareBackingRelease() : false;
  return small_ready || large_ready;
}

uint64_t
VMMAutoGrowthBestFitMultiPoolAllocatorV2::ReleaseAfterDeviceSynchronize(
    const Place& place) {
  return small_allocator_->ReleaseAfterDeviceSynchronize(place) +
         (large_allocator_
              ? large_allocator_->ReleaseAfterDeviceSynchronize(place)
              : 0);
}

uint64_t VMMAutoGrowthBestFitMultiPoolAllocatorV2::ReleaseImpl(
    const Place& place) {
  if (!PrepareBackingRelease()) {
    return 0;
  }
  platform::CUDADeviceGuard device_guard(place_.device);
  PADDLE_ENFORCE_GPU_SUCCESS(cudaDeviceSynchronize());
  return ReleaseAfterDeviceSynchronize(place);
}

VMMAutoGrowthBestFitMultiPoolAllocatorV2::AllocationRoute
VMMAutoGrowthBestFitMultiPoolAllocatorV2::RouteAllocation(size_t size) const {
  const size_t routed_size = AlignedSize(size, small_allocator_->alignment());
  if (routed_size < small_allocation_threshold_) {
    return {PoolType::kSmall, small_allocator_.get()};
  }
  return {PoolType::kLarge, large_pool_allocator_.get()};
}

}  // namespace allocation
}  // namespace memory
}  // namespace paddle

#endif
