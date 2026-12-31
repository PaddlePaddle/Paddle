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

#include <atomic>
#include <list>
#include <map>
#include <set>

#include "paddle/phi/common/place.h"
#include "paddle/phi/core/memory/allocation/allocator.h"
#include "paddle/phi/core/memory/allocation/spin_lock.h"
#include "paddle/phi/core/memory/mem_visitor.h"

#ifdef PADDLE_WITH_CUDA
#include <cuda_runtime.h>
#else
#include <hip/hip_runtime.h>
#endif

namespace paddle {
namespace memory {
namespace allocation {

class StreamSafeCUDAAllocator;
class VMMAutoGrowthBestFitMultiPoolAllocatorV2;
class VMMRemapEventAllocation;

class PADDLE_API StreamSafeCUDAAllocation : public Allocation {
 public:
  StreamSafeCUDAAllocation(DecoratedAllocationPtr underlying_allocation,
                           gpuStream_t owning_stream,
                           StreamSafeCUDAAllocator *allocator);

  bool RecordStream(gpuStream_t stream);
  void EraseStream(gpuStream_t stream);
  bool CanBeFreed();
  bool SetVMMV2RemapEvent();
  gpuStream_t GetOwningStream() const;
  void *ptr() const noexcept override { return underlying_allocation_->ptr(); }
  size_t size() const noexcept override {
    return underlying_allocation_->size();
  }
  const Place &place() const noexcept override {
    return underlying_allocation_->place();
  }

 private:
  thread_local static std::once_flag once_flag_;
  void RecordGraphCapturingStreams();
  void RecordStreamWithNoGraphCapturing(gpuStream_t stream);
  DecoratedAllocationPtr underlying_allocation_;
  VMMRemapEventAllocation *vmm_v2_remap_allocation_{nullptr};
  std::set<gpuStream_t> graph_capturing_stream_set_;
  std::map<gpuStream_t, gpuEvent_t> outstanding_event_map_;
  gpuStream_t owning_stream_;
  SpinLock outstanding_event_map_lock_;
  std::atomic<bool> has_cross_stream_events_{false};
  // To compatible with CUDA Graph, hold the allocator shared_ptr so that
  // Allocator will not deconstruct before Allocation
  std::shared_ptr<Allocator> allocator_;
};

class PADDLE_API StreamSafeCUDAAllocator
    : public Allocator,
      public std::enable_shared_from_this<StreamSafeCUDAAllocator> {
 public:
  StreamSafeCUDAAllocator(std::shared_ptr<Allocator> underlying_allocator,
                          GPUPlace place,
                          gpuStream_t default_stream,
                          bool in_cuda_graph_capturing = false);
  ~StreamSafeCUDAAllocator();

  std::shared_ptr<Allocator> &GetUnderLyingAllocator() {
    return underlying_allocator_;
  }
  VMMAutoGrowthBestFitMultiPoolAllocatorV2 *GetVMMV2Allocator() const {
    return vmm_v2_allocator_;
  }
  std::vector<StreamSafeCUDAAllocator *> &GetAllocatorByPlace() {
    return allocator_map_[place_];
  }
  std::vector<StreamSafeCUDAAllocator *> CopyAllocatorsByPlace() const;
  bool IsAllocThreadSafe() const override;
  gpuStream_t GetDefaultStream() const;
  void SetDefaultStream(gpuStream_t stream);
  void MarkStreamDetached() noexcept {
    stream_detached_.store(true, std::memory_order_release);
  }
  bool IsStreamDetached() const noexcept {
    return stream_detached_.load(std::memory_order_acquire);
  }
  void MarkStreamDestroyed() noexcept {
    stream_destroyed_.store(true, std::memory_order_release);
  }
  bool IsStreamDestroyed() const noexcept {
    return stream_destroyed_.load(std::memory_order_acquire);
  }
  // Enable/disable automatic RecordStream(current_stream) using the freeing
  // thread's active stream on cross-stream frees. Callers should disable before
  // static/interpreter teardown.
  void SetAutoRecordCrossStreamFree(bool enabled);
  bool AutoRecordCrossStreamFree() const noexcept {
    return auto_record_cross_stream_free_.load(std::memory_order_acquire);
  }
  size_t ReclaimCompletedPending();
  size_t PendingUnfreedCount() const noexcept {
    return unfreed_count_.load(std::memory_order_acquire);
  }
  void Accept(AllocatorVisitor *visitor) override { visitor->Visit(this); }

 protected:
  phi::Allocation *AllocateImpl(size_t size) override;
  void FreeImpl(phi::Allocation *allocation) override;
  uint64_t ReleaseImpl(const Place &place) override;
  size_t CompactImpl(const Place &place) override;

 private:
  struct PendingAllocationStats {
    size_t count{0};
    size_t bytes{0};
  };

  void ProcessUnfreedAllocations();
  PendingAllocationStats GetPendingAllocationStats();

  static std::map<Place, std::vector<StreamSafeCUDAAllocator *>> allocator_map_;
  static SpinLock allocator_map_lock_;

  std::shared_ptr<Allocator> underlying_allocator_;
  VMMAutoGrowthBestFitMultiPoolAllocatorV2 *vmm_v2_allocator_{nullptr};
  // True iff the underlying stack is VMM V1 (MultiScalePoolAllocator), the only
  // one emitting kAlloc / kFreeCompleted. Resolved once at construction.
  bool underlying_records_mem_history_{false};
  GPUPlace place_;
  gpuStream_t default_stream_;
  std::list<StreamSafeCUDAAllocation *> unfreed_allocations_;
  std::atomic<size_t> unfreed_count_{0};
  SpinLock unfreed_allocation_lock_;

  bool in_cuda_graph_capturing_;
  std::atomic<bool> auto_record_cross_stream_free_{false};
  std::atomic<bool> stream_detached_{false};
  std::atomic<bool> stream_destroyed_{false};
};

}  // namespace allocation
}  // namespace memory
}  // namespace paddle
