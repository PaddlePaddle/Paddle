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

#include <atomic>              // NOLINT
#include <chrono>              // NOLINT
#include <condition_variable>  // NOLINT
#include <memory>
#include <mutex>  // NOLINT
#include <utility>

#include "paddle/phi/core/enforce.h"
#include "paddle/phi/core/memory/allocation/allocator.h"
#include "paddle/phi/core/memory/mem_visitor.h"

namespace paddle {
namespace memory {
namespace allocation {

PADDLE_API void RegisterOOMCallback(
    std::function<size_t(Place, size_t)> callback);

// Temporarily disables RetryAllocator's OOM offload/sleep-retry loop on the
// current thread. Intended for speculative allocations (e.g. cuDNN workspace
// fallback) where the caller immediately catches BadAlloc and retries a
// smaller plan instead of stalling for FLAGS_gpu_allocator_retry_time ms.
class PADDLE_API ScopedDisableAllocationRetry {
 public:
  ScopedDisableAllocationRetry();
  ~ScopedDisableAllocationRetry();

  ScopedDisableAllocationRetry(const ScopedDisableAllocationRetry&) = delete;
  ScopedDisableAllocationRetry& operator=(const ScopedDisableAllocationRetry&) =
      delete;

  static bool IsDisabled();

 private:
  bool prev_;
};

class PADDLE_API RetryAllocator : public Allocator {
 public:
  RetryAllocator(std::shared_ptr<Allocator> allocator,
                 Place place,
                 size_t retry_ms)
      : underlying_allocator_(std::move(allocator)),
        place_(place),
        retry_time_(retry_ms) {
    PADDLE_ENFORCE_NOT_NULL(
        underlying_allocator_,
        common::errors::InvalidArgument(
            "Underlying allocator of RetryAllocator is NULL"));
    PADDLE_ENFORCE_EQ(
        underlying_allocator_->IsAllocThreadSafe(),
        true,
        common::errors::PreconditionNotMet(
            "Underlying allocator of RetryAllocator is not thread-safe"));
  }
  std::shared_ptr<Allocator>& GetUnderLyingAllocator() {
    return underlying_allocator_;
  }
  void Accept(AllocatorVisitor* visitor) override { visitor->Visit(this); }

  bool IsAllocThreadSafe() const override { return true; }

 protected:
  void FreeImpl(phi::Allocation* allocation) override;
  phi::Allocation* AllocateImpl(size_t size) override;
  uint64_t ReleaseImpl(const Place& place) override {
    return underlying_allocator_->Release(place);
  }
  size_t CompactImpl(const Place& place) override {
    return underlying_allocator_->Compact(place);
  }

 private:
  std::shared_ptr<Allocator> underlying_allocator_;
  Place place_;
  std::chrono::milliseconds retry_time_;
  std::mutex mutex_;
  std::condition_variable cv_;

  std::atomic<size_t> waited_allocate_size_{0};
};

}  // namespace allocation
}  // namespace memory
}  // namespace paddle
