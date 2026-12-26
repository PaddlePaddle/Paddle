/* Copyright (c) 2022 PaddlePaddle Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License. */

#pragma once

#include <atomic>

#include "paddle/phi/backends/gpu/gpu_info.h"
#include "paddle/phi/common/place.h"
#include "paddle/phi/core/stream.h"

#ifdef PADDLE_WITH_CUDA
#include <cuda_runtime.h>
using gpuStream_t = cudaStream_t;
#endif

#ifdef PADDLE_WITH_HIP
#include <hip/hip_runtime.h>
using gpuStream_t = hipStream_t;
#endif

#include "paddle/phi/core/enforce.h"

#include "paddle/common/flags.h"

COMMON_DECLARE_bool(use_default_stream);

namespace phi {

// Currently, CudaStream is used in python-side API only
class CUDAStream {
 public:
  enum class StreamFlag : uint8_t {
    kDefaultFlag = 0x0,
    kStreamNonBlocking = 0x1,
  };

 public:
  PADDLE_API CUDAStream(const Place& place, const Stream& stream)
      : place_(place),
        stream_(stream),
        non_blocking_state_(stream.id() == 0 ? NonBlockingState::kBlocking
                                             : NonBlockingState::kUnknown) {}
  PADDLE_API explicit CUDAStream(const Place& place,
                                 gpuStream_t external_raw_stream);

  PADDLE_API CUDAStream(
      const Place& place,
      const int priority = 0,
      const StreamFlag& flag = FLAGS_use_default_stream
                                   ? StreamFlag::kStreamNonBlocking
                                   : StreamFlag::kDefaultFlag);

  gpuStream_t raw_stream() const { return reinterpret_cast<gpuStream_t>(id()); }

  bool is_non_blocking() const noexcept {
    auto state = static_cast<NonBlockingState>(
        non_blocking_state_.value.load(std::memory_order_relaxed));
    if (UNLIKELY(state == NonBlockingState::kUnknown)) {
      state = QueryStreamNonBlockingState(raw_stream());
      if (LIKELY(state != NonBlockingState::kUnknown)) {
        non_blocking_state_.value.store(static_cast<uint8_t>(state),
                                        std::memory_order_relaxed);
      }
    }
    return state == NonBlockingState::kNonBlocking;
  }

  // Must not be called concurrently with readers of raw_stream() or
  // is_non_blocking().
  void set_raw_stream(gpuStream_t stream) {
    if (stream == raw_stream()) {
      return;
    }
    if (owned_ && stream_.id() != 0) {
      backends::gpu::GPUDeviceGuard guard(place_.device);
#ifdef PADDLE_WITH_HIP
      PADDLE_ENFORCE_GPU_SUCCESS(hipStreamDestroy(raw_stream()));
#else
      PADDLE_ENFORCE_GPU_SUCCESS(cudaStreamDestroy(raw_stream()));
#endif
    }
    stream_ = Stream(reinterpret_cast<StreamId>(stream));
    non_blocking_state_.value.store(
        static_cast<uint8_t>(stream == nullptr ? NonBlockingState::kBlocking
                                               : NonBlockingState::kUnknown),
        std::memory_order_relaxed);
  }

  StreamId id() const { return stream_.id(); }

  Place place() const { return place_; }

  PADDLE_API bool Query() const;

  PADDLE_API void Synchronize() const;

  void WaitEvent(gpuEvent_t ev) const {
#ifdef PADDLE_WITH_HIP
    PADDLE_ENFORCE_GPU_SUCCESS(hipStreamWaitEvent(raw_stream(), ev, 0));
#else
    PADDLE_ENFORCE_GPU_SUCCESS(cudaStreamWaitEvent(raw_stream(), ev, 0));
#endif
  }

  PADDLE_API ~CUDAStream();

 private:
  enum class NonBlockingState : uint8_t {
    kUnknown = 0,
    kBlocking = 1,
    kNonBlocking = 2,
  };

  struct AtomicNonBlockingState {
    std::atomic<uint8_t> value{
        static_cast<uint8_t>(NonBlockingState::kUnknown)};
    AtomicNonBlockingState() = default;
    explicit AtomicNonBlockingState(NonBlockingState s) noexcept
        : value(static_cast<uint8_t>(s)) {}
    AtomicNonBlockingState(const AtomicNonBlockingState& other) noexcept
        : value(other.value.load(std::memory_order_relaxed)) {}
    AtomicNonBlockingState& operator=(
        const AtomicNonBlockingState& other) noexcept {
      value.store(other.value.load(std::memory_order_relaxed),
                  std::memory_order_relaxed);
      return *this;
    }
  };

  PADDLE_API static NonBlockingState QueryStreamNonBlockingState(
      gpuStream_t stream) noexcept;

  Place place_;
  Stream stream_;
  bool owned_{false};  // whether the stream is created and owned by self
  mutable AtomicNonBlockingState non_blocking_state_;
};

}  // namespace phi
