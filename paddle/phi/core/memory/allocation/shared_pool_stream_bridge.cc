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

#include "paddle/phi/core/memory/allocation/shared_pool_stream_bridge.h"

#if defined(PADDLE_WITH_CUDA)

#include <algorithm>
#include <array>
#include <iterator>
#include <limits>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "paddle/common/macros.h"
#include "paddle/phi/backends/gpu/cuda/cuda_graph.h"
#include "paddle/phi/core/enforce.h"
#include "paddle/phi/core/memory/allocation/free_block_preference.h"
#include "paddle/phi/core/platform/cuda_device_guard.h"

namespace paddle {
namespace memory {
namespace allocation {

namespace {

constexpr size_t kMinGcThreshold = 256;
constexpr size_t kDefaultMaxProbes = 32;
constexpr size_t kMaxEventsPerStream = 1024;
constexpr int64_t kPeerPollFast = 4;
constexpr int64_t kPeerPollSlow = 32;
constexpr uint32_t kCoalesceReprobeInterval = 64;

bool IsStreamCapturing(int device, gpuStream_t stream) {
  platform::CUDADeviceGuard dev_guard(device);
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  cudaError_t err = cudaStreamIsCapturing(stream, &status);
  if (LIKELY(err == cudaSuccess)) {
    return status != cudaStreamCaptureStatusNone ||
           UNLIKELY(phi::backends::gpu::CUDAGraph::IsThisThreadCapturing());
  }
  if (err == cudaErrorStreamCaptureImplicit ||
      err == cudaErrorStreamCaptureUnsupported) {
    return true;
  }
  PADDLE_ENFORCE_GPU_SUCCESS(err);
  return false;
}

void EnforceNotCapturing(int device, gpuStream_t stream, const char* op) {
  PADDLE_ENFORCE_EQ(
      IsStreamCapturing(device, stream),
      false,
      common::errors::Unimplemented(
          "%s unsupported during graph capture (%p).", op, stream));
}

uintptr_t AlignUpAddr(uintptr_t v, size_t align) {
  const uintptr_t rem = (align > 1) ? (v % align) : 0;
  if (rem == 0) return v;
  const uintptr_t add = align - rem;
  return (v <= std::numeric_limits<uintptr_t>::max() - add)
             ? (v + add)
             : std::numeric_limits<uintptr_t>::max();
}

template <typename MapT>
typename MapT::iterator FindFirstOverlap(MapT* m, uintptr_t start) {
  auto it = m->lower_bound(start);
  if (it != m->begin() && std::prev(it)->second.end > start) --it;
  return it;
}

}  // namespace

struct SharedPoolStreamBridge::Port::StreamState {
  uint64_t uid{0};
  gpuStream_t stream{nullptr};
  bool is_primary{false};
  bool detached{false};
  std::weak_ptr<Port> cached_port;
  std::atomic<size_t> dirty_interval_count{0};
  // Fixed per-stream event ring (protected by state_mu_); in-flight seq in
  // (completed_seq, next_seq) lives at `events[seq % kMaxEventsPerStream]`.
  std::array<cudaEvent_t, kMaxEventsPerStream> events{};
  uint64_t next_seq{1};
  uint64_t completed_seq{0};
  uint32_t coalesce_reprobe_countdown{0};

  ~StreamState() { DestroyAllEvents(); }
  void DestroyAllEvents() {
    for (cudaEvent_t& ev : events) {
      if (ev == nullptr) continue;
      cudaError_t err = cudaEventDestroy(ev);
      if (err != cudaSuccess && err != cudaErrorCudartUnloading)
        VLOG(4) << "cudaEventDestroy error " << static_cast<int>(err);
      ev = nullptr;
    }
    completed_seq = next_seq - 1;
  }
};

SharedPoolStreamBridge::Port::Port(
    std::shared_ptr<SharedPoolStreamBridge> bridge,
    std::shared_ptr<StreamState> state)
    : bridge_(std::move(bridge)), state_(std::move(state)) {}

void SharedPoolStreamBridge::Port::PinLiveAlloc() {
  size_t cur = live_allocs_.load(std::memory_order_relaxed);
  while (cur > 0 && !live_allocs_.compare_exchange_weak(
                        cur, cur + 1, std::memory_order_acq_rel)) {
  }
  if (cur > 0) return;
  std::lock_guard<std::mutex> guard(pin_mu_);
  if (live_allocs_.fetch_add(1, std::memory_order_acq_rel) == 0) {
    self_pin_ = shared_from_this();
  }
}

std::shared_ptr<SharedPoolStreamBridge::Port>
SharedPoolStreamBridge::Port::UnpinLiveAlloc() {
  size_t cur = live_allocs_.load(std::memory_order_relaxed);
  while (cur > 1 && !live_allocs_.compare_exchange_weak(
                        cur, cur - 1, std::memory_order_acq_rel)) {
  }
  if (cur > 1) return nullptr;
  std::lock_guard<std::mutex> guard(pin_mu_);
  return (live_allocs_.fetch_sub(1, std::memory_order_acq_rel) == 1)
             ? std::move(self_pin_)
             : nullptr;
}

phi::Allocation* SharedPoolStreamBridge::Port::AllocateImpl(size_t size) {
  phi::Allocation* alloc = bridge_->AllocateForPort(this, size);
  if (alloc != nullptr) PinLiveAlloc();
  return alloc;
}

void SharedPoolStreamBridge::Port::FreeImpl(phi::Allocation* allocation) {
  // UnpinGuard drops the final self-pin after FreeForPort returns with no
  // locks held; no members of `this` are touched afterward.
  struct UnpinGuard {
    Port* p;
    ~UnpinGuard() { (void)p->UnpinLiveAlloc(); }
  } unpin_guard{this};
  bridge_->FreeForPort(this, allocation);
}

uint64_t SharedPoolStreamBridge::Port::ReleaseImpl(const Place& place) {
  std::unique_lock<std::shared_mutex> guard(bridge_->attach_mu_);
  return bridge_->DrainAllStreamsLocked() ? bridge_->underlying_->Release(place)
                                          : 0;
}

size_t SharedPoolStreamBridge::Port::CompactImpl(const Place& place) {
  std::unique_lock<std::shared_mutex> guard(bridge_->attach_mu_);
  return bridge_->DrainAllStreamsLocked() ? bridge_->underlying_->Compact(place)
                                          : 0;
}

std::shared_ptr<SharedPoolStreamBridge> SharedPoolStreamBridge::Create(
    std::shared_ptr<Allocator> underlying,
    const GPUPlace& place,
    gpuStream_t primary_stream) {
  PADDLE_ENFORCE_NOT_NULL(
      underlying, common::errors::InvalidArgument("Underlying pool is null."));
  PADDLE_ENFORCE_EQ(underlying->IsAllocThreadSafe(),
                    true,
                    common::errors::PreconditionNotMet(
                        "Underlying pool must be thread-safe."));
  std::shared_ptr<SharedPoolStreamBridge> bridge(
      new SharedPoolStreamBridge(std::move(underlying), place));
  auto st = std::make_shared<Port::StreamState>();
  st->uid = bridge->next_stream_uid_++;
  st->stream = primary_stream;
  st->is_primary = true;
  bridge->primary_state_ = st;
  bridge->stream_states_[primary_stream] = std::move(st);
  bridge->active_port_count_ = 1;
  return bridge;
}

SharedPoolStreamBridge::SharedPoolStreamBridge(
    std::shared_ptr<Allocator> underlying, const GPUPlace& place)
    : underlying_(std::move(underlying)), place_(place) {}

SharedPoolStreamBridge::~SharedPoolStreamBridge() {
  std::lock_guard<std::mutex> guard(state_mu_);
  EraseDirtyIntervalsLocked(0);
  for (auto& kv : stream_states_) {
    if (kv.second) kv.second->DestroyAllEvents();
  }
  stream_states_.clear();
  primary_state_.reset();
}

std::shared_ptr<SharedPoolStreamBridge::Port>
SharedPoolStreamBridge::GetOrCreatePortLocked(
    const std::shared_ptr<Port::StreamState>& state) {
  if (auto existing = state->cached_port.lock()) return existing;
  std::shared_ptr<Port> port(new Port(shared_from_this(), state));
  state->cached_port = port;
  return port;
}

std::shared_ptr<Allocator> SharedPoolStreamBridge::primary_port() {
  std::unique_lock<std::shared_mutex> guard(attach_mu_);
  return GetOrCreatePortLocked(primary_state_);
}

std::shared_ptr<Allocator> SharedPoolStreamBridge::AttachStream(
    gpuStream_t stream) {
  std::unique_lock<std::shared_mutex> guard(attach_mu_);
  if (auto it = stream_states_.find(stream); it != stream_states_.end()) {
    return GetOrCreatePortLocked(it->second);
  }
  EnforceNotCapturing(place_.device, stream, "AttachStream");
  for (const auto& kv : stream_states_) {
    EnforceNotCapturing(place_.device, kv.first, "AttachStream");
  }
  {
    platform::CUDADeviceGuard dev_guard(place_.device);
    std::lock_guard<std::mutex> state_guard(state_mu_);
    for (const auto& kv : stream_states_) {
      Port::StreamState* existing = kv.second.get();
      if (existing == nullptr || existing->detached) continue;
      const uint64_t seq = RecordEventLocked(existing);
      PADDLE_ENFORCE_GPU_SUCCESS(cudaStreamWaitEvent(
          stream, existing->events[seq % kMaxEventsPerStream], 0));
    }
  }
  auto state = std::make_shared<Port::StreamState>();
  state->uid = next_stream_uid_++;
  state->stream = stream;
  stream_states_[stream] = state;
  ++active_port_count_;
  return GetOrCreatePortLocked(state);
}

bool SharedPoolStreamBridge::DetachStream(gpuStream_t stream) {
  std::unique_lock<std::shared_mutex> guard(attach_mu_);
  auto it = stream_states_.find(stream);
  if (it == stream_states_.end() || it->second->is_primary) return false;
  EnforceNotCapturing(place_.device, stream, "DetachStream");
  {
    platform::CUDADeviceGuard dev_guard(place_.device);
    PADDLE_ENFORCE_GPU_SUCCESS(cudaStreamSynchronize(stream));
  }
  std::lock_guard<std::mutex> state_guard(state_mu_);
  auto state = it->second;
  EraseDirtyIntervalsLocked(state->uid);
  state->detached = true;
  state->cached_port.reset();
  state->DestroyAllEvents();
  stream_states_.erase(it);
  if (--active_port_count_ <= 1) EraseDirtyIntervalsLocked(0);
  return true;
}

bool SharedPoolStreamBridge::DrainAllStreamsLocked() {
  for (const auto& kv : stream_states_) {
    if (IsStreamCapturing(place_.device, kv.first)) return false;
  }
  {
    platform::CUDADeviceGuard dev_guard(place_.device);
    for (const auto& kv : stream_states_)
      PADDLE_ENFORCE_GPU_SUCCESS(cudaStreamSynchronize(kv.first));
  }
  std::lock_guard<std::mutex> state_guard(state_mu_);
  EraseDirtyIntervalsLocked(0);
  for (const auto& kv : stream_states_) {
    if (kv.second) kv.second->completed_seq = kv.second->next_seq - 1;
  }
  return true;
}

SharedPoolStreamBridge::Stats SharedPoolStreamBridge::CollectStats() const {
  std::shared_lock<std::shared_mutex> attach_guard(attach_mu_);
  std::lock_guard<std::mutex> state_guard(state_mu_);
  Stats out = stats_;
  out.attached_streams = active_port_count_;
  out.dirty_interval_count = dirty_intervals_.size();
  return out;
}

phi::Allocation* SharedPoolStreamBridge::AllocateForPort(Port* port,
                                                         size_t size) {
  std::shared_lock<std::shared_mutex> attach_guard(attach_mu_);
  Port::StreamState* st = port->state_.get();
  PADDLE_ENFORCE_EQ(
      st->detached,
      false,
      common::errors::PreconditionNotMet("Port %p is detached.", st->stream));
  if (LIKELY(active_port_count_ <= 1)) {
    return underlying_->Allocate(size).release();
  }
  EnforceNotCapturing(place_.device, st->stream, "Allocate");

  const bool has_peer_dirty =
      total_dirty_intervals_.load(std::memory_order_acquire) >
      st->dirty_interval_count.load(std::memory_order_relaxed);
  if (has_peer_dirty &&
      peer_poll_countdown_.fetch_sub(1, std::memory_order_relaxed) <= 1) {
    platform::CUDADeviceGuard dev_guard(place_.device);
    std::lock_guard<std::mutex> state_guard(state_mu_);
    bool progressed = false;
    for (const auto& kv : stream_states_) {
      Port::StreamState* peer = kv.second.get();
      if (peer != nullptr && peer->uid != st->uid &&
          peer->dirty_interval_count.load(std::memory_order_relaxed) > 0 &&
          AdvanceStreamWatermarkLocked(peer)) {
        progressed = true;
      }
    }
    peer_poll_countdown_.store(progressed ? kPeerPollFast : kPeerPollSlow,
                               std::memory_order_relaxed);
  }

  AllocationPtr raw_alloc;
  if (has_peer_dirty) {
    std::pair<SharedPoolStreamBridge*, uint64_t> pctx{this, st->uid};
    ScopedFreeBlockPreference pref_guard(
        {&SharedPoolStreamBridge::FindCleanOffsetCallback,
         &pctx,
         kDefaultMaxProbes,
         false});
    raw_alloc = underlying_->Allocate(size);
  } else {
    raw_alloc = underlying_->Allocate(size);
  }

  if (raw_alloc && raw_alloc->ptr() && raw_alloc->size() > 0) {
    const uintptr_t start = reinterpret_cast<uintptr_t>(raw_alloc->ptr());
    std::lock_guard<std::mutex> state_guard(state_mu_);
    ++stats_.total_allocs;
    if (!dirty_intervals_.empty())
      ConsumeOverlapsAndWaitLocked(start, start + raw_alloc->size(), st);
  }
  return raw_alloc.release();
}

void SharedPoolStreamBridge::FreeForPort(Port* port,
                                         phi::Allocation* allocation) {
  std::shared_lock<std::shared_mutex> attach_guard(attach_mu_);
  struct FreeGuard {
    Allocator* u;
    phi::Allocation* a;
    ~FreeGuard() {
      if (a != nullptr) u->Free(a);
    }
  } free_guard{underlying_.get(), allocation};
  if (!allocation || !allocation->ptr() || allocation->size() == 0) return;
  Port::StreamState* st = port->state_.get();
  if (UNLIKELY(st->detached) || LIKELY(active_port_count_ <= 1)) return;
  if (UNLIKELY(IsStreamCapturing(place_.device, st->stream))) {
    LOG(WARNING) << "FreeForPort during graph capture on stream " << st->stream;
    return;
  }
  const uintptr_t start = reinterpret_cast<uintptr_t>(allocation->ptr());
  const uintptr_t end = start + allocation->size();
  platform::CUDADeviceGuard dev_guard(place_.device);
  std::lock_guard<std::mutex> state_guard(state_mu_);
  ++stats_.total_frees;
  const uint64_t seq = RecordEventLocked(st);

  CutIntervalsLocked(start, end);
  uintptr_t ms = start, me = end;
  auto del_it = [&](IntervalMap::iterator it) {
    it->second.owner_state->dirty_interval_count.fetch_sub(
        1, std::memory_order_relaxed);
    total_dirty_intervals_.fetch_sub(1, std::memory_order_release);
    return dirty_intervals_.erase(it);
  };
  auto next_it = dirty_intervals_.lower_bound(ms);
  if (next_it != dirty_intervals_.begin()) {
    auto prev_it = std::prev(next_it);
    if (prev_it->second.end == ms && prev_it->second.owner_uid == st->uid &&
        prev_it->second.seq == seq) {
      ms = prev_it->first;
      del_it(prev_it);
    }
  }
  if (next_it != dirty_intervals_.end() && next_it->first == me &&
      next_it->second.owner_uid == st->uid && next_it->second.seq == seq) {
    me = next_it->second.end;
    del_it(next_it);
  }
  if (dirty_intervals_.emplace(ms, DirtyInterval{me, st->uid, st, seq})
          .second) {
    st->dirty_interval_count.fetch_add(1, std::memory_order_relaxed);
    total_dirty_intervals_.fetch_add(1, std::memory_order_release);
  }

  if (dirty_intervals_.size() >= gc_next_threshold_) {
    for (const auto& kv : stream_states_) {
      if (kv.second &&
          kv.second->dirty_interval_count.load(std::memory_order_relaxed) > 0)
        AdvanceStreamWatermarkLocked(kv.second.get());
    }
    for (auto it = dirty_intervals_.begin(); it != dirty_intervals_.end();) {
      it = (it->second.seq <= it->second.owner_state->completed_seq)
               ? del_it(it)
               : std::next(it);
    }
    gc_next_threshold_ = std::max(kMinGcThreshold, dirty_intervals_.size() * 2);
  }
}

size_t SharedPoolStreamBridge::FindCleanOffsetCallback(void* ctx,
                                                       void* ptr,
                                                       size_t block_size,
                                                       size_t alloc_size,
                                                       size_t alignment) {
  if (ptr == nullptr || alloc_size == 0) return 0;
  if (block_size < alloc_size) return kFreeBlockNoCleanOffset;
  auto* pctx = static_cast<std::pair<SharedPoolStreamBridge*, uint64_t>*>(ctx);
  auto* self = pctx->first;
  std::unique_lock<std::mutex> guard(self->state_mu_, std::try_to_lock);
  if (!guard.owns_lock()) return kFreeBlockOffsetUnavailable;
  if (self->dirty_intervals_.empty()) return 0;

  // Caller guarantees `ptr` is aligned to `alignment`.
  const uintptr_t start = reinterpret_cast<uintptr_t>(ptr);
  const uintptr_t limit = start + block_size;
  uintptr_t cand = start;
  for (auto it = FindFirstOverlap(&self->dirty_intervals_, start);
       it != self->dirty_intervals_.end() && it->first < limit;
       ++it) {
    const DirtyInterval& iv = it->second;
    if (iv.owner_uid == pctx->second ||
        iv.seq <= iv.owner_state->completed_seq) {
      continue;
    }
    if (it->first >= cand && it->first - cand >= alloc_size) {
      return static_cast<size_t>(cand - start);
    }
    if (iv.end > cand) {
      cand = AlignUpAddr(iv.end, alignment);
      if (cand > limit || limit - cand < alloc_size)
        return kFreeBlockNoCleanOffset;
    }
  }
  return (cand <= limit && limit - cand >= alloc_size)
             ? static_cast<size_t>(cand - start)
             : kFreeBlockNoCleanOffset;
}

uint64_t SharedPoolStreamBridge::RecordEventLocked(Port::StreamState* st) {
  uint64_t inflight = (st->next_seq - 1) - st->completed_seq;
  if (inflight >= kMaxEventsPerStream) {
    if (st->coalesce_reprobe_countdown == 0) {
      AdvanceStreamWatermarkLocked(st);
      inflight = (st->next_seq - 1) - st->completed_seq;
      if (inflight >= kMaxEventsPerStream)
        st->coalesce_reprobe_countdown = kCoalesceReprobeInterval;
    } else {
      --st->coalesce_reprobe_countdown;
    }
  }
  if (inflight < kMaxEventsPerStream) {
    const uint64_t seq = st->next_seq;
    cudaEvent_t& ev = st->events[seq % kMaxEventsPerStream];
    if (ev == nullptr) {
      PADDLE_ENFORCE_GPU_SUCCESS(
          cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
    }
    PADDLE_ENFORCE_GPU_SUCCESS(cudaEventRecord(ev, st->stream));
    ++st->next_seq;
    return seq;
  }
  // Ring full: coalesce onto newest slot of SAME stream (zero host sync).
  const uint64_t tail_seq = st->next_seq - 1;
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaEventRecord(st->events[tail_seq % kMaxEventsPerStream], st->stream));
  return tail_seq;
}

bool SharedPoolStreamBridge::AdvanceStreamWatermarkLocked(
    Port::StreamState* st) {
  if (st == nullptr || st->detached) return false;
  const uint64_t latest = st->next_seq - 1;
  if (latest <= st->completed_seq) return false;
  const uint64_t lo = st->completed_seq + 1;

  auto query_seq = [&](uint64_t seq) -> bool {
    cudaError_t err = cudaEventQuery(st->events[seq % kMaxEventsPerStream]);
    if (err == cudaSuccess) {
      st->completed_seq = seq;
      return true;
    }
    if (err != cudaErrorNotReady) PADDLE_ENFORCE_GPU_SUCCESS(err);
    return false;
  };
  if (query_seq(latest)) return true;
  if (latest > lo && query_seq(latest - 1)) return true;
  uint64_t offset = (latest - lo) / 2;
  while (true) {
    if (query_seq(lo + offset)) return true;
    if (offset == 0) return false;
    offset /= 2;
  }
}

void SharedPoolStreamBridge::CutIntervalsLocked(uintptr_t start,
                                                uintptr_t end) {
  auto add_iv = [&](uintptr_t s, const DirtyInterval& iv) {
    if (dirty_intervals_.emplace(s, iv).second) {
      iv.owner_state->dirty_interval_count.fetch_add(1,
                                                     std::memory_order_relaxed);
      total_dirty_intervals_.fetch_add(1, std::memory_order_release);
    }
  };
  for (auto it = FindFirstOverlap(&dirty_intervals_, start);
       it != dirty_intervals_.end() && it->first < end;) {
    const uintptr_t s = it->first;
    DirtyInterval ex = it->second;
    ex.owner_state->dirty_interval_count.fetch_sub(1,
                                                   std::memory_order_relaxed);
    total_dirty_intervals_.fetch_sub(1, std::memory_order_release);
    it = dirty_intervals_.erase(it);
    if (s < start) add_iv(s, {start, ex.owner_uid, ex.owner_state, ex.seq});
    if (ex.end > end) add_iv(end, ex);
  }
}

void SharedPoolStreamBridge::ConsumeOverlapsAndWaitLocked(
    uintptr_t start, uintptr_t end, Port::StreamState* consumer) {
  auto first_it = FindFirstOverlap(&dirty_intervals_, start);
  if (first_it == dirty_intervals_.end() || first_it->first >= end) return;

  struct PendingWait {
    Port::StreamState* owner;
    uint64_t seq;
    bool completed;
  };
  std::vector<PendingWait> waits;
  for (auto it = first_it; it != dirty_intervals_.end() && it->first < end;
       ++it) {
    const DirtyInterval& iv = it->second;
    if (iv.owner_uid == consumer->uid ||
        iv.seq <= iv.owner_state->completed_seq) {
      continue;
    }
    auto f =
        std::find_if(waits.begin(), waits.end(), [&](const PendingWait& w) {
          return w.owner->uid == iv.owner_uid;
        });
    if (f == waits.end()) {
      waits.push_back({iv.owner_state, iv.seq, false});
    } else if (iv.seq > f->seq) {
      f->seq = iv.seq;
    }
  }

  uint64_t issued = 0;
  if (!waits.empty()) {
    platform::CUDADeviceGuard dev_guard(place_.device);
    for (auto& w : waits) {
      cudaEvent_t ev = w.owner->events[w.seq % kMaxEventsPerStream];
      cudaError_t q = cudaEventQuery(ev);
      if (q == cudaSuccess) {
        w.completed = true;
        continue;
      }
      if (q != cudaErrorNotReady) PADDLE_ENFORCE_GPU_SUCCESS(q);
      PADDLE_ENFORCE_GPU_SUCCESS(cudaStreamWaitEvent(consumer->stream, ev, 0));
      ++issued;
    }
  }

  CutIntervalsLocked(start, end);
  for (const auto& w : waits) {
    if (w.completed && w.seq > w.owner->completed_seq) {
      w.owner->completed_seq = w.seq;
    }
  }
  stats_.cross_stream_waits += issued;
}

void SharedPoolStreamBridge::EraseDirtyIntervalsLocked(
    uint64_t owner_uid_filter) {
  if (owner_uid_filter == 0) {
    dirty_intervals_.clear();
    for (auto& kv : stream_states_) {
      if (kv.second)
        kv.second->dirty_interval_count.store(0, std::memory_order_relaxed);
    }
    total_dirty_intervals_.store(0, std::memory_order_release);
    gc_next_threshold_ = kMinGcThreshold;
    return;
  }
  for (auto it = dirty_intervals_.begin(); it != dirty_intervals_.end();) {
    if (it->second.owner_uid == owner_uid_filter) {
      it->second.owner_state->dirty_interval_count.fetch_sub(
          1, std::memory_order_relaxed);
      total_dirty_intervals_.fetch_sub(1, std::memory_order_release);
      it = dirty_intervals_.erase(it);
    } else {
      ++it;
    }
  }
}

}  // namespace allocation
}  // namespace memory
}  // namespace paddle

#endif
