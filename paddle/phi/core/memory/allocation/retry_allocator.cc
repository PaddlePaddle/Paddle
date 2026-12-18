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

#include "paddle/phi/core/memory/allocation/retry_allocator.h"
#include "paddle/common/flags.h"

#include "glog/logging.h"
#include "paddle/phi/core/memory/allocation/vmm_placement_tag.h"

COMMON_DECLARE_int64(offload_retry_times);

namespace paddle::memory::allocation {

static std::function<size_t(Place, size_t)> g_oom_callback;
static thread_local bool g_disable_allocation_retry = false;

void RegisterOOMCallback(std::function<size_t(Place, size_t)> callback) {
  g_oom_callback = std::move(callback);
}

ScopedDisableAllocationRetry::ScopedDisableAllocationRetry()
    : prev_(g_disable_allocation_retry) {
  g_disable_allocation_retry = true;
}

ScopedDisableAllocationRetry::~ScopedDisableAllocationRetry() {
  g_disable_allocation_retry = prev_;
}

bool ScopedDisableAllocationRetry::IsDisabled() {
  return g_disable_allocation_retry;
}

class WaitedAllocateSizeGuard {
 public:
  WaitedAllocateSizeGuard(std::atomic<size_t>* waited_size,
                          size_t requested_size)
      : waited_size_(waited_size), requested_size_(requested_size) {
    waited_size_->fetch_add(requested_size_, std::memory_order_relaxed);
  }

  ~WaitedAllocateSizeGuard() {
    waited_size_->fetch_sub(requested_size_, std::memory_order_relaxed);
  }

 private:
  std::atomic<size_t>* waited_size_;
  size_t requested_size_;
};

void RetryAllocator::FreeImpl(phi::Allocation* allocation) {
  // Delete underlying allocation first.
  size_t size = allocation->size();
  underlying_allocator_->Free(allocation);
  if (UNLIKELY(waited_allocate_size_)) {
    VLOG(10) << "Free " << size
             << " bytes and notify all waited threads, "
                "where waited_allocate_size_ = "
             << waited_allocate_size_;
    cv_.notify_all();
  }
}

phi::Allocation* RetryAllocator::AllocateImpl(size_t size) {
  auto alloc_func = [&, this]() {
    return underlying_allocator_->Allocate(size).release();
  };
  if (UNLIKELY(ScopedDisableAllocationRetry::IsDisabled())) {
    return alloc_func();
  }
  // In fact, we can unify the code of allocation success and failure
  // But it would add lock even when allocation success at the first time
  try {
    if (FLAGS_offload_retry_times <= 0 || g_oom_callback == nullptr) {
      return alloc_func();
    } else {
      bool has_offloaded = true;
      for (int64_t i = 0; i < FLAGS_offload_retry_times && has_offloaded; ++i) {
        try {
          return alloc_func();
        } catch (BadAlloc&) {
          VLOG(10) << "Allocation " << size << " on " << place_
                   << " failed, try to run OOM callback " << i;
          has_offloaded = (g_oom_callback(place_, size) > 0);
        }
      }
      return alloc_func();
    }
  } catch (BadAlloc&) {
    // An evictable request (a marked reproducible op output, dual-end VMM
    // pool) fails only after the pool has already evicted every evictable
    // block it could, and its caller has a fallback (allocate stable /
    // recompute). Waiting for other threads to free memory would just stall
    // it for retry_time_.
    if (tls_prefer_evictable) throw;
    {
      WaitedAllocateSizeGuard guard(&waited_allocate_size_, size);
      VLOG(10) << "Allocation failed when allocating " << size
               << " bytes, waited_allocate_size_ = " << waited_allocate_size_;
      // We can just write allocation retry inside the predicate function of
      // wait_until. But it needs to acquire the lock when executing predicate
      // function. For better performance, we use loop here
      auto end_time = std::chrono::high_resolution_clock::now() + retry_time_;
      auto wait_until = [&, this] {
        std::unique_lock<std::mutex> lock(mutex_);
        return cv_.wait_until(lock, end_time);
      };

      size_t retry_time = 0;
      while (wait_until() != std::cv_status::timeout) {
        try {
          return alloc_func();
        } catch (BadAlloc&) {
          // do nothing when it is not timeout
          ++retry_time;
          VLOG(10) << "Allocation failed when retrying " << retry_time
                   << " times when allocating " << size
                   << " bytes. Wait still.";
        } catch (...) {
          throw;
        }
      }
    }
    VLOG(10) << "Allocation failed because of timeout when allocating " << size
             << " bytes.";
    return alloc_func();  // If timeout, try last allocation request.
  } catch (...) {
    throw;
  }
}

}  // namespace paddle::memory::allocation
