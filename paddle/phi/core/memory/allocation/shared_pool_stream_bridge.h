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

#pragma once

#if defined(PADDLE_WITH_CUDA)

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <vector>

#include "paddle/phi/common/place.h"
#include "paddle/phi/core/memory/allocation/allocator.h"
#include "paddle/phi/core/platform/device/gpu/gpu_types.h"

namespace paddle::memory::allocation {

// Coordinates N CUDA streams sharing one underlying GPU memory pool without
// duplicating physical reservations. Normal freed blocks return immediately to
// the underlying pool and cross-stream reuse is synchronized lazily via
// address-range dirty intervals backed by a fixed per-stream CUDA event ring.
//
// Preconditions & capture protocol:
// - Stream affinity: allocations from a Port must only be accessed on that
//   Port's stream (cross-stream access must be guarded by an upper layer via
//   StreamSafeCUDAAllocation::RecordStream(gpuStream_t) or by enabling
//   StreamSafeCUDAAllocator::SetAutoRecordCrossStreamFree(true)).
// - Capture frees: on the multi-stream path (`attached_stream_count() > 1`),
//   frees issued while a stream is capturing are deferred in
//   `deferred_capture_frees_` and returned to the underlying pool on
//   DrainAllStreams(), Release(), Compact(), or bridge destruction (single-
//   stream mode is a direct passthrough guarded by upper/lower layers).
// - Destruction: callers that continue reusing `underlying` after destroying
//   the bridge must call DrainAllStreams() first.
// - AllocatorFacade integration: wired for VMM-backed GPU pools; single-stream
//   default paths remain direct passthrough until secondary streams attach.
class PADDLE_API SharedPoolStreamBridge
    : public std::enable_shared_from_this<SharedPoolStreamBridge> {
 private:
  struct PrivateTag {};

 public:
  class Port;

  struct Stats {
    size_t attached_streams{0};
    size_t dirty_interval_count{0};
    uint64_t cross_stream_waits{0};
  };

  class PADDLE_API Port : public Allocator,
                          public std::enable_shared_from_this<Port> {
   public:
    struct StreamState;
    Port(PrivateTag,
         std::shared_ptr<SharedPoolStreamBridge> bridge,
         std::shared_ptr<StreamState> state);
    bool IsAllocThreadSafe() const override { return true; }
    void Accept(AllocatorVisitor* v) override {
      bridge_->underlying_->Accept(v);
    }
    const std::shared_ptr<Allocator>& GetUnderLyingAllocator() const {
      return bridge_->underlying_;
    }
    const std::shared_ptr<SharedPoolStreamBridge>& bridge() const {
      return bridge_;
    }

   protected:
    phi::Allocation* AllocateImpl(size_t size) override;
    void FreeImpl(phi::Allocation* allocation) override;
    uint64_t ReleaseImpl(const Place& place) override;
    size_t CompactImpl(const Place& place) override;

   private:
    friend class SharedPoolStreamBridge;
    void PinLiveAlloc();
    std::shared_ptr<Port> UnpinLiveAlloc();

    std::shared_ptr<SharedPoolStreamBridge> bridge_;
    std::shared_ptr<StreamState> state_;
    std::atomic<size_t> live_allocs_{0};
    std::mutex pin_mu_;
    std::shared_ptr<Port> self_pin_;
  };

  static std::shared_ptr<SharedPoolStreamBridge> Create(
      std::shared_ptr<Allocator> underlying,
      const GPUPlace& place,
      gpuStream_t primary_stream);

  SharedPoolStreamBridge(PrivateTag,
                         std::shared_ptr<Allocator> underlying,
                         const GPUPlace& place);
  ~SharedPoolStreamBridge();
  SharedPoolStreamBridge(const SharedPoolStreamBridge&) = delete;
  SharedPoolStreamBridge& operator=(const SharedPoolStreamBridge&) = delete;

  std::shared_ptr<Allocator> primary_port();
  void SetPrimaryStream(gpuStream_t stream);
  std::shared_ptr<Allocator> AttachStream(gpuStream_t stream);
  // Detaches `stream` from the shared pool. When `allow_during_capture` is
  // false, enforces `stream` is not capturing and synchronizes `stream`. When
  // `allow_during_capture` is true (teardown/rollback path), skips
  // synchronization if `stream` is capturing and reports via `*synchronized`
  // whether synchronization succeeded. Callers must not enqueue further GPU
  // work referencing allocations from this port on `stream` after DetachStream
  // returns; post-detach frees return directly to the underlying pool without
  // accessing the (possibly destroyed) stream.
  bool DetachStream(gpuStream_t stream,
                    bool allow_during_capture = false,
                    bool* synchronized = nullptr);
  bool HasStream(gpuStream_t stream) const {
    std::shared_lock<std::shared_mutex> g(attach_mu_);
    return stream_states_.count(stream) > 0;
  }
  size_t attached_stream_count() const {
    std::shared_lock<std::shared_mutex> g(attach_mu_);
    return stream_states_.size();
  }
  bool DrainAllStreams() {
    std::unique_lock<std::shared_mutex> g(attach_mu_);
    return DrainAllStreamsLocked();
  }
  Stats CollectStats() const;

 private:
  static constexpr size_t kMinGcThreshold = 256;

  struct DirtyInterval {
    uintptr_t end{0};
    uint64_t owner_uid{0};
    Port::StreamState* owner_state{nullptr};
    uint64_t seq{0};
  };
  using IntervalMap = std::map<uintptr_t, DirtyInterval>;

  // Lock order (acyclic): attach_mu_ -> underlying_->spinlock_
  // -> state_mu_ (try_lock inside FindCleanOffsetCallback).
  std::shared_ptr<Port> GetOrCreatePortLocked(
      const std::shared_ptr<Port::StreamState>& state);
  // Caller must hold attach_mu_ (exclusively); acquires state_mu_ internally.
  void SyncAgainstOtherStreamsLocked(gpuStream_t stream,
                                     const Port::StreamState* skip,
                                     const char* op);
  phi::Allocation* AllocateForPort(Port* port, size_t size);
  void FreeForPort(Port* port, phi::Allocation* allocation);
  bool DrainAllStreamsLocked();
  static bool FindCleanOffsetCallback(void* ctx,
                                      void* ptr,
                                      size_t block_size,
                                      size_t alloc_size,
                                      size_t alignment,
                                      size_t* offset_out);
  uint64_t RecordEventLocked(Port::StreamState* st);
  bool AdvanceStreamWatermarkLocked(Port::StreamState* st);
  void InsertDirtyItLocked(uintptr_t start, const DirtyInterval& iv);
  IntervalMap::iterator EraseDirtyItLocked(IntervalMap::iterator it);
  void CutIntervalsLocked(uintptr_t start, uintptr_t end);
  void ConsumeOverlapsAndWaitLocked(uintptr_t start,
                                    uintptr_t end,
                                    Port::StreamState* consumer);
  void EraseDirtyIntervalsLocked(uint64_t owner_uid_filter);

  std::shared_ptr<Allocator> underlying_;
  GPUPlace place_;
  mutable std::shared_mutex attach_mu_;
  uint64_t next_stream_uid_{1};
  std::shared_ptr<Port::StreamState> primary_state_;
  std::unordered_map<gpuStream_t, std::shared_ptr<Port::StreamState>>
      stream_states_;
  mutable std::mutex state_mu_;
  size_t gc_next_threshold_{kMinGcThreshold};
  IntervalMap dirty_intervals_;
  std::atomic<size_t> total_dirty_intervals_{0};
  std::atomic<int64_t> peer_poll_countdown_{0};
  std::vector<phi::Allocation*> deferred_capture_frees_;
  Stats stats_{};
};

}  // namespace paddle::memory::allocation

#endif
