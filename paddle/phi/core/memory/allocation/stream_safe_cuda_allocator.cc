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

#include "paddle/phi/core/memory/allocation/stream_safe_cuda_allocator.h"

#include <algorithm>
#include <chrono>
#include <memory>
#include <thread>
#include <vector>

#include "glog/logging.h"

#include "paddle/common/flags.h"
#include "paddle/phi/api/profiler/event_tracing.h"
#include "paddle/phi/backends/gpu/gpu_info.h"
#include "paddle/phi/core/cuda_stream.h"
#include "paddle/phi/core/memory/allocation/memory_history_recorder.h"
#include "paddle/phi/core/memory/allocation/retry_allocator.h"
#include "paddle/phi/core/memory/allocation/stat_allocator.h"
#include "paddle/phi/core/memory/allocation/vmm_allocator_v2_types.h"
#include "paddle/phi/core/memory/mem_utils.h"
#include "paddle/phi/core/memory/stats.h"
#include "paddle/phi/core/platform/device/gpu/gpu_info.h"
#include "paddle/utils/string/printf.h"

COMMON_DECLARE_bool(vmm_v2_remap_on_oom);
COMMON_DECLARE_bool(vmm_v2_sync_before_oom_release);

#if defined(PADDLE_WITH_CUDA)
#include "paddle/phi/backends/gpu/cuda/cuda_graph.h"
#include "paddle/phi/core/memory/allocation/shared_pool_stream_bridge.h"
#include "paddle/phi/core/memory/allocation/vmm_auto_growth_best_fit_multi_pool_allocator_v2.h"
#include "paddle/phi/core/platform/cuda_device_guard.h"
#elif defined(PADDLE_WITH_HIP)
#include "paddle/phi/backends/gpu/rocm/hip_graph.h"
#endif

namespace paddle::memory::allocation {

namespace {

#if defined(PADDLE_WITH_CUDA)
VMMAutoGrowthBestFitMultiPoolAllocatorV2* GetVMMV2MultiPoolAllocator(
    const std::shared_ptr<Allocator>& allocator) {
  if (allocator == nullptr) {
    return nullptr;
  }
  if (auto* vmm = dynamic_cast<VMMAutoGrowthBestFitMultiPoolAllocatorV2*>(
          allocator.get())) {
    return vmm;
  }
  if (auto* port =
          dynamic_cast<SharedPoolStreamBridge::Port*>(allocator.get())) {
    return GetVMMV2MultiPoolAllocator(port->GetUnderLyingAllocator());
  }
  if (auto* retry = dynamic_cast<RetryAllocator*>(allocator.get())) {
    return GetVMMV2MultiPoolAllocator(retry->GetUnderLyingAllocator());
  }
  if (auto* stat = dynamic_cast<StatAllocator*>(allocator.get())) {
    return GetVMMV2MultiPoolAllocator(stat->GetUnderLyingAllocator());
  }
  return nullptr;
}

std::shared_ptr<SharedPoolStreamBridge> GetSharedPoolBridge(
    const std::shared_ptr<Allocator>& allocator) {
  if (auto* port =
          dynamic_cast<SharedPoolStreamBridge::Port*>(allocator.get())) {
    return port->bridge();
  }
  return nullptr;
}

bool DrainBridgeAndReclaim(
    SharedPoolStreamBridge* bridge,
    const std::vector<StreamSafeCUDAAllocator*>& allocators) {
  if (!bridge->DrainAllStreams()) return false;
  if (bridge->attached_stream_count() <= 1) return true;
  size_t reclaimed = 0;
  for (auto* alloc : allocators) reclaimed += alloc->ReclaimCompletedPending();
  return reclaimed == 0 || bridge->DrainAllStreams();
}

enum class VMMV2RemapOutcome {
  kDisabled,
  kNotAttempted,
  kInsufficientMovableMemory,
  kNoMovableMemory,
  kAttemptedNoProgress,
  kRetryWithoutRemapFailed,
  kRetryFailed,
};

std::string ExtractAllocationFailureSummary(const BadAlloc& error) {
  std::string message = error.what();
  constexpr char kSummaryMarker[] = "Error Message Summary:";
  const auto marker = message.rfind(kSummaryMarker);
  if (marker != std::string::npos) {
    auto summary_start = message.find('\n', marker);
    if (summary_start != std::string::npos) {
      summary_start = message.find('\n', summary_start + 1);
    }
    if (summary_start != std::string::npos) {
      message.erase(0, summary_start + 1);
    }
  }

  const auto first = message.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) {
    return "unknown allocation failure";
  }
  const auto last = message.find_last_not_of(" \t\r\n");
  return message.substr(first, last - first + 1);
}

std::string BuildVMMV2OOMSummary(
    VMMAutoGrowthBestFitMultiPoolAllocatorV2* allocator,
    const GPUPlace& place,
    size_t requested_size,
    VMMV2RemapOutcome remap_outcome,
    size_t remapped_bytes = 0,
    size_t movable_bytes = 0,
    size_t required_bytes = 0) {
  size_t total_free = 0;
  size_t largest_free_block = 0;
  allocator->GetFreeBlockStats(
      &total_free, &largest_free_block, requested_size);

  size_t available = 0;
  size_t total = 0;
  size_t driver_available = 0;
  size_t driver_total = 0;
  const bool memory_limited = platform::RecordedGpuMemGetInfo(
      &available, &total, &driver_available, &driver_total, place.device);
  const int64_t paddle_allocated =
      paddle::memory::DeviceMemoryStatCurrentValue("Allocated", place.device);
  const int64_t paddle_reserved =
      paddle::memory::DeviceMemoryStatCurrentValue("Reserved", place.device);

  std::string remap_result;
  switch (remap_outcome) {
    case VMMV2RemapOutcome::kDisabled:
      remap_result =
          "remap was not attempted because memory defragmentation is disabled";
      break;
    case VMMV2RemapOutcome::kNotAttempted:
      remap_result =
          "remap was not attempted because no useful remap work was identified";
      break;
    case VMMV2RemapOutcome::kInsufficientMovableMemory:
      remap_result = string::Sprintf(
          "remap was not attempted; %s could be safely moved, but %s was "
          "required to recover this allocation",
          string::HumanReadableSize(movable_bytes),
          string::HumanReadableSize(required_bytes));
      break;
    case VMMV2RemapOutcome::kNoMovableMemory:
      remap_result =
          "remap was not attempted because no safely movable free memory was "
          "available";
      break;
    case VMMV2RemapOutcome::kAttemptedNoProgress:
      remap_result = "remap was attempted, but no memory was moved";
      break;
    case VMMV2RemapOutcome::kRetryWithoutRemapFailed:
      remap_result =
          "remap was skipped because a sufficiently large free block was "
          "available, but the allocation retry still failed";
      break;
    case VMMV2RemapOutcome::kRetryFailed:
      remap_result = string::Sprintf(
          "remap moved %s, but the allocation retry still failed",
          string::HumanReadableSize(remapped_bytes));
      break;
  }

  std::string configured_limit;
  if (memory_limited) {
    configured_limit = string::Sprintf(
        "\nConfigured Paddle memory limit: available=%s, limit=%s.",
        string::HumanReadableSize(available),
        string::HumanReadableSize(total));
  }

  std::string oom_summary = string::Sprintf(
      "\n\nOut of memory error on GPU %d. Cannot allocate %s memory.\n"
      "Paddle allocator memory:\n"
      "  Allocated (in use): %s\n"
      "  Reserved by Paddle: %s\n"
      "  Free in Paddle memory pool: %s\n"
      "  Largest contiguous free block: %s\n"
      "CUDA driver memory:\n"
      "  Free on device: %s\n"
      "  Total device capacity: %s%s\n"
      "Memory defragmentation: %s.\n",
      place.device,
      string::HumanReadableSize(requested_size),
      string::HumanReadableSize(std::max<int64_t>(paddle_allocated, 0)),
      string::HumanReadableSize(std::max<int64_t>(paddle_reserved, 0)),
      string::HumanReadableSize(total_free),
      string::HumanReadableSize(largest_free_block),
      string::HumanReadableSize(driver_available),
      string::HumanReadableSize(driver_total),
      configured_limit,
      remap_result);
  return oom_summary +
         paddle::memory::BuildOOMMemoryDiagnostics(allocator,
                                                   place,
                                                   paddle_allocated,
                                                   paddle_reserved,
                                                   driver_available,
                                                   driver_total);
}

void MarkVMMV2RemapPendingStream(StreamSafeCUDAAllocator* allocator,
                                 StreamSafeCUDAAllocation* allocation) {
  if (!FLAGS_vmm_v2_remap_on_oom || allocator->IsStreamDetached()) {
    return;
  }
  if (allocator->GetVMMV2Allocator() == nullptr) {
    return;
  }
  PADDLE_ENFORCE_EQ(
      allocation->SetVMMV2RemapEvent(),
      true,
      common::errors::PreconditionNotMet(
          "VMM V2 allocation %p cannot record its remap-safety stream.",
          allocation->ptr()));
}

#else
VMMAutoGrowthBestFitMultiPoolAllocatorV2* GetVMMV2MultiPoolAllocator(
    const std::shared_ptr<Allocator>& allocator) {
  (void)allocator;
  return nullptr;
}

void MarkVMMV2RemapPendingStream(StreamSafeCUDAAllocator* allocator,
                                 StreamSafeCUDAAllocation* allocation) {
  (void)allocator;
  (void)allocation;
}
#endif

void ClearGpuLastError() {
#ifdef PADDLE_WITH_CUDA
  cudaGetLastError();
#elif defined(PADDLE_WITH_HIP)
  hipGetLastError();
#endif
}

// Whether `allocator` routes through MultiScalePoolAllocator, the only place
// kAlloc / kFreeCompleted are emitted (the VMM V1 stack). Gates the
// kFreeRequested hook so other stacks never record unmatched free events.
bool UnderlyingRecordsMemHistory(
    const std::shared_ptr<Allocator>& allocator) {  // NOLINT
  if (allocator == nullptr) {
    return false;
  }
  if (dynamic_cast<MultiScalePoolAllocator*>(allocator.get()) != nullptr) {
    return true;
  }
#if defined(PADDLE_WITH_CUDA)
  if (auto* port =
          dynamic_cast<SharedPoolStreamBridge::Port*>(allocator.get())) {
    return UnderlyingRecordsMemHistory(port->GetUnderLyingAllocator());
  }
#endif
  if (auto* retry = dynamic_cast<RetryAllocator*>(allocator.get())) {
    return UnderlyingRecordsMemHistory(retry->GetUnderLyingAllocator());
  }
  if (auto* stat = dynamic_cast<StatAllocator*>(allocator.get())) {
    return UnderlyingRecordsMemHistory(stat->GetUnderLyingAllocator());
  }
  return false;
}

}  // namespace

StreamSafeCUDAAllocation::StreamSafeCUDAAllocation(
    DecoratedAllocationPtr underlying_allocation,
    gpuStream_t owning_stream,
    StreamSafeCUDAAllocator* allocator)
    : Allocation(underlying_allocation->ptr(),
                 underlying_allocation->base_ptr(),
                 underlying_allocation->size(),
                 underlying_allocation->place()),
      underlying_allocation_(std::move(underlying_allocation)),
#if defined(PADDLE_WITH_CUDA)
      vmm_v2_remap_allocation_(
          dynamic_cast<VMMRemapEventAllocation*>(underlying_allocation_.get())),
#else
      vmm_v2_remap_allocation_(nullptr),
#endif
      owning_stream_(owning_stream),
      allocator_(allocator->shared_from_this()) {
}

bool StreamSafeCUDAAllocation::RecordStream(gpuStream_t stream) {
  VLOG(8) << "Try record stream " << stream << " for address " << ptr();
  if (stream == owning_stream_) {
    return false;
  }

  std::call_once(once_flag_,
                 [this] { phi::backends::gpu::SetDeviceId(place_.device); });

  std::lock_guard<SpinLock> lock_guard(outstanding_event_map_lock_);
  has_cross_stream_events_.store(true, std::memory_order_release);
#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
  if (UNLIKELY(phi::backends::gpu::CUDAGraph::IsThisThreadCapturing())) {
    graph_capturing_stream_set_.insert(stream);
    return true;
  }
#endif

  RecordStreamWithNoGraphCapturing(stream);
  RecordGraphCapturingStreams();
  return true;
}

void StreamSafeCUDAAllocation::EraseStream(gpuStream_t stream) {
  VLOG(8) << "Try remove stream " << stream << " for address " << ptr();
  std::lock_guard<SpinLock> lock_guard(outstanding_event_map_lock_);
  auto it = outstanding_event_map_.find(stream);
  if (it == outstanding_event_map_.end()) {
    return;
  }

#ifdef PADDLE_WITH_CUDA
  PADDLE_ENFORCE_GPU_SUCCESS(cudaEventDestroy(it->second));
#else
  PADDLE_ENFORCE_GPU_SUCCESS(hipEventDestroy(it->second));
#endif
  outstanding_event_map_.erase(it);
}

bool StreamSafeCUDAAllocation::CanBeFreed() {
  if (LIKELY(!has_cross_stream_events_.load(std::memory_order_acquire))) {
    return true;
  }

  std::lock_guard<SpinLock> lock_guard(outstanding_event_map_lock_);
#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
  if (UNLIKELY(phi::backends::gpu::CUDAGraph::IsThisThreadCapturing())) {
    const bool empty =
        graph_capturing_stream_set_.empty() && outstanding_event_map_.empty();
    if (empty) {
      has_cross_stream_events_.store(false, std::memory_order_release);
    }
    return empty;
  }
#endif

  std::call_once(once_flag_,
                 [this] { phi::backends::gpu::SetDeviceId(place_.device); });

  RecordGraphCapturingStreams();

  for (auto it = outstanding_event_map_.begin();
       it != outstanding_event_map_.end();) {
    gpuEvent_t event = it->second;
#ifdef PADDLE_WITH_CUDA
    gpuError_t err = cudaEventQuery(event);
    if (err == cudaErrorNotReady) {
      VLOG(9) << "Event " << event << " for " << ptr() << " is not completed";
      return false;
    }
    PADDLE_ENFORCE_GPU_SUCCESS(err);
    it = outstanding_event_map_.erase(it);
    PADDLE_ENFORCE_GPU_SUCCESS(cudaEventDestroy(event));
#else
    gpuError_t err = hipEventQuery(event);
    if (err == hipErrorNotReady) {
      VLOG(9) << "Event " << event << " for " << ptr() << " is not completed";
      return false;
    }
    PADDLE_ENFORCE_GPU_SUCCESS(err);
    it = outstanding_event_map_.erase(it);
    PADDLE_ENFORCE_GPU_SUCCESS(hipEventDestroy(event));
#endif
    VLOG(8) << "Destroy event " << event;
  }
  has_cross_stream_events_.store(false, std::memory_order_release);
  return true;
}

gpuStream_t StreamSafeCUDAAllocation::GetOwningStream() const {
  return owning_stream_;
}

void StreamSafeCUDAAllocation::RecordGraphCapturingStreams() {
  for (gpuStream_t stream : graph_capturing_stream_set_) {
    RecordStreamWithNoGraphCapturing(stream);
  }
  graph_capturing_stream_set_.clear();
}

bool StreamSafeCUDAAllocation::SetVMMV2RemapEvent() {
#if defined(PADDLE_WITH_CUDA)
  if (vmm_v2_remap_allocation_ == nullptr) {
    return false;
  }
  // Keep the free path cheap: store the owning stream here and let the remap
  // scanner lazily create/query an event only if this block becomes a move
  // candidate. Creating one CUDA event for every free is measurable in steady
  // training even when compaction never runs.
  return vmm_v2_remap_allocation_->SetVMMRemapEvent(owning_stream_, nullptr);
#else
  return false;
#endif
}

void StreamSafeCUDAAllocation::RecordStreamWithNoGraphCapturing(
    gpuStream_t stream) {
  gpuEvent_t record_event;
  auto it = outstanding_event_map_.find(stream);
  if (it == outstanding_event_map_.end()) {
    gpuEvent_t new_event;
#ifdef PADDLE_WITH_CUDA
    PADDLE_ENFORCE_GPU_SUCCESS(
        cudaEventCreateWithFlags(&new_event, cudaEventDisableTiming));
#else
    PADDLE_ENFORCE_GPU_SUCCESS(
        hipEventCreateWithFlags(&new_event, hipEventDisableTiming));
#endif
    outstanding_event_map_[stream] = new_event;
    record_event = new_event;
    VLOG(9) << "Create a new event " << new_event;
  } else {
    record_event = it->second;
    VLOG(9) << "Reuse event " << record_event;
  }

#ifdef PADDLE_WITH_CUDA
  PADDLE_ENFORCE_GPU_SUCCESS(cudaEventRecord(record_event, stream));
#else
  PADDLE_ENFORCE_GPU_SUCCESS(hipEventRecord(record_event, stream));
#endif
  VLOG(8) << "Record event " << record_event << " to stream " << stream;
}

StreamSafeCUDAAllocator::StreamSafeCUDAAllocator(
    std::shared_ptr<Allocator> underlying_allocator,
    GPUPlace place,
    gpuStream_t default_stream,
    bool in_cuda_graph_capturing)
    : underlying_allocator_(std::move(underlying_allocator)),
      vmm_v2_allocator_(GetVMMV2MultiPoolAllocator(underlying_allocator_)),
      underlying_records_mem_history_(
          UnderlyingRecordsMemHistory(underlying_allocator_)),
      place_(place),
      default_stream_(default_stream),
      in_cuda_graph_capturing_(in_cuda_graph_capturing) {
  if (LIKELY(!in_cuda_graph_capturing)) {
    std::lock_guard<SpinLock> lock_guard(allocator_map_lock_);
    allocator_map_[place].emplace_back(this);
  }
}

StreamSafeCUDAAllocator::~StreamSafeCUDAAllocator() {
  if (LIKELY(!in_cuda_graph_capturing_)) {
    std::lock_guard<SpinLock> lock_guard(allocator_map_lock_);
    std::vector<StreamSafeCUDAAllocator*>& allocators = allocator_map_[place_];
    allocators.erase(std::remove(allocators.begin(), allocators.end(), this),
                     allocators.end());
  }
}

std::vector<StreamSafeCUDAAllocator*>
StreamSafeCUDAAllocator::CopyAllocatorsByPlace() const {
  std::lock_guard<SpinLock> lock_guard(allocator_map_lock_);
  auto it = allocator_map_.find(place_);
  return it == allocator_map_.end() ? std::vector<StreamSafeCUDAAllocator*>{}
                                    : it->second;
}

bool StreamSafeCUDAAllocator::IsAllocThreadSafe() const { return true; }

gpuStream_t StreamSafeCUDAAllocator::GetDefaultStream() const {
  return default_stream_;
}

void StreamSafeCUDAAllocator::SetDefaultStream(gpuStream_t stream) {
  default_stream_ = stream;
}

void StreamSafeCUDAAllocator::SetAutoRecordCrossStreamFree(bool enabled) {
  auto_record_cross_stream_free_.store(enabled, std::memory_order_release);
}

phi::Allocation* StreamSafeCUDAAllocator::AllocateImpl(size_t size) {
  phi::RecordEvent record("StreamSafeCUDAAllocator::Allocate",
                          phi::TracerEventType::UserDefined,
                          9 /*level*/);
  if (UNLIKELY(stream_destroyed_.load(std::memory_order_relaxed))) {
    stream_destroyed_.store(false, std::memory_order_relaxed);
  }
  ProcessUnfreedAllocations();
  VLOG(8) << "Try allocate " << size << " bytes";
  AllocationPtr underlying_allocation;
  try {
    underlying_allocation = underlying_allocator_->Allocate(size);
  } catch (const BadAlloc& first_bad_alloc) {
    const std::string first_failure = first_bad_alloc.what();
    VLOG(4) << "Allocation failed when allocating " << size << " bytes";
    auto* vmm = GetVMMV2MultiPoolAllocator(underlying_allocator_);
    if (vmm == nullptr) {
      ReleaseImpl(place_);
      try {
        underlying_allocation = underlying_allocator_->Allocate(size);
      } catch (const BadAlloc& second_bad_alloc) {
        ClearGpuLastError();
        PADDLE_THROW_BAD_ALLOC(common::errors::ResourceExhausted(
            "Allocation of %zu bytes failed after releasing memory from all "
            "streams.\n"
            "Initial allocation failure:\n%s\n"
            "Retry allocation failure:\n%s",
            size,
            first_failure.c_str(),
            second_bad_alloc.what()));
      }
    }
#if defined(PADDLE_WITH_CUDA)
    if (vmm != nullptr) {
      for (auto* alloc : CopyAllocatorsByPlace()) {
        alloc->ProcessUnfreedAllocations();
      }
      try {
        underlying_allocation = underlying_allocator_->Allocate(size);
      } catch (const BadAlloc& second_bad_alloc) {
        VMMV2RemapOutcome remap_status_outcome = VMMV2RemapOutcome::kDisabled;
        VMMRemapAttemptResult remap_result;
        size_t remapped_bytes = 0;
        std::string recovery_retry_summary;
        bool run_remap = FLAGS_vmm_v2_remap_on_oom;
        if (auto bridge = run_remap ? GetSharedPoolBridge(underlying_allocator_)
                                    : nullptr;
            bridge != nullptr && bridge->attached_stream_count() > 1) {
          run_remap =
              DrainBridgeAndReclaim(bridge.get(), CopyAllocatorsByPlace());
          if (run_remap) {
            try {
              underlying_allocation = underlying_allocator_->Allocate(size);
            } catch (const BadAlloc&) {
            }
          }
        }
        if (run_remap && !underlying_allocation) {
          const auto* grow_oom =
              dynamic_cast<const VMMGrowOOM*>(&second_bad_alloc);
          const auto remap_start = std::chrono::steady_clock::now();
          remapped_bytes = vmm->RemapForAllocation(
              place_,
              size,
              grow_oom == nullptr ? nullptr : &grow_oom->info(),
              &remap_result);
          const auto remap_us =
              std::chrono::duration_cast<std::chrono::microseconds>(
                  std::chrono::steady_clock::now() - remap_start)
                  .count();
          remap_status_outcome = VMMV2RemapOutcome::kNotAttempted;
          switch (remap_result.status) {
            case VMMRemapAttemptStatus::kNotAttempted:
              break;
            case VMMRemapAttemptStatus::kRetryWithoutRemap:
              remap_status_outcome =
                  VMMV2RemapOutcome::kRetryWithoutRemapFailed;
              break;
            case VMMRemapAttemptStatus::kInsufficientMovableMemory:
              remap_status_outcome =
                  VMMV2RemapOutcome::kInsufficientMovableMemory;
              break;
            case VMMRemapAttemptStatus::kNoMovableMemory:
              remap_status_outcome = VMMV2RemapOutcome::kNoMovableMemory;
              break;
            case VMMRemapAttemptStatus::kAttempted:
              remap_status_outcome = VMMV2RemapOutcome::kAttemptedNoProgress;
              break;
          }
          const bool retry_without_remap =
              remap_result.status == VMMRemapAttemptStatus::kRetryWithoutRemap;
          if (remapped_bytes > 0 || retry_without_remap) {
            try {
              underlying_allocation = underlying_allocator_->Allocate(size);
              if (remapped_bytes > 0) {
                VLOG(0)
                    << "Recovered the " << string::HumanReadableSize(size)
                    << " allocation on GPU " << static_cast<int>(place_.device)
                    << " after memory defragmentation; the remap phase moved "
                    << string::HumanReadableSize(remapped_bytes) << " and took "
                    << static_cast<double>(remap_us) / 1000.0 << " ms.";
              } else {
                VLOG(3) << "Recovered the " << string::HumanReadableSize(size)
                        << " allocation on GPU "
                        << static_cast<int>(place_.device)
                        << " after a sufficiently large free block became "
                           "available during OOM recovery.";
              }
            } catch (const BadAlloc& recovery_bad_alloc) {
              if (remapped_bytes > 0) {
                VLOG(3) << "The remap phase moved "
                        << string::HumanReadableSize(remapped_bytes) << " in "
                        << static_cast<double>(remap_us) / 1000.0
                        << " ms, but the " << string::HumanReadableSize(size)
                        << " allocation retry still failed on GPU "
                        << static_cast<int>(place_.device) << ".";
              } else {
                VLOG(3) << "A sufficiently large free block was detected "
                           "during OOM recovery, but the "
                        << string::HumanReadableSize(size)
                        << " allocation retry still failed on GPU "
                        << static_cast<int>(place_.device) << ".";
              }
              if (remapped_bytes > 0) {
                remap_status_outcome = VMMV2RemapOutcome::kRetryFailed;
              }
              const char* recovery_retry_label =
                  retry_without_remap
                      ? "Retry after detecting an available free block"
                      : "Retry after memory defragmentation";
              recovery_retry_summary = string::Sprintf(
                  "3. %s: %s\n",
                  recovery_retry_label,
                  ExtractAllocationFailureSummary(recovery_bad_alloc));
            }
          }
        }
        if (!underlying_allocation) {
          // ReleaseImpl normally drains pending frees *before* its conditional
          // backing sync. Wait earlier so this pass can reclaim completed work.
          if (FLAGS_vmm_v2_sync_before_oom_release &&
              remap_result.status != VMMRemapAttemptStatus::kNotAttempted &&
              !in_cuda_graph_capturing_) {
            platform::CUDADeviceGuard device_guard(place_.device);
            VLOG(3) << "VMM V2 sync before OOM release: device="
                    << static_cast<int>(place_.device);
            PADDLE_ENFORCE_GPU_SUCCESS(cudaDeviceSynchronize());
          }
          ReleaseImpl(place_);
          try {
            underlying_allocation = underlying_allocator_->Allocate(size);
          } catch (const BadAlloc& final_bad_alloc) {
            const std::string oom_summary =
                BuildVMMV2OOMSummary(vmm,
                                     place_,
                                     size,
                                     remap_status_outcome,
                                     remapped_bytes,
                                     remap_result.movable_bytes,
                                     remap_result.required_bytes);
            const std::string initial_summary =
                ExtractAllocationFailureSummary(first_bad_alloc);
            const std::string reclaim_retry_summary =
                ExtractAllocationFailureSummary(second_bad_alloc);
            const std::string final_summary =
                ExtractAllocationFailureSummary(final_bad_alloc);
            const int final_attempt = recovery_retry_summary.empty() ? 3 : 4;
            ClearGpuLastError();
            PADDLE_THROW_BAD_ALLOC(common::errors::ResourceExhausted(
                "%s%s"
                "1. Initial attempt: %s\n"
                "2. Retry after reclaiming pending frees: %s\n"
                "%s"
                "%d. Retry after releasing memory from all registered "
                "allocators: %s",
                oom_summary,
                paddle::memory::MessageSectionHeader(
                    "Allocation Failure Summary:"),
                initial_summary.c_str(),
                reclaim_retry_summary.c_str(),
                recovery_retry_summary.c_str(),
                final_attempt,
                final_summary.c_str()));
          }
        }
      }
    }
#endif
  }
  StreamSafeCUDAAllocation* allocation = new StreamSafeCUDAAllocation(
      static_unique_ptr_cast<Allocation>(std::move(underlying_allocation)),
      default_stream_,
      this);
  VLOG(8) << "Thread " << std::this_thread::get_id() << " Allocate "
          << allocation->size() << " bytes at address " << allocation->ptr()
          << "  , stream: " << default_stream_;
  return allocation;
}

void StreamSafeCUDAAllocator::FreeImpl(phi::Allocation* allocation) {
  phi::RecordEvent record("StreamSafeCUDAAllocator::Free",
                          phi::TracerEventType::UserDefined,
                          9 /*level*/);
  StreamSafeCUDAAllocation* stream_safe_cuda_allocation =
      static_cast<StreamSafeCUDAAllocation*>(allocation);

  if (underlying_records_mem_history_ && memory::MemHistoryEnabled()) {
    memory::RecordMemHistory(
        memory::MemHistoryAction::kFreeRequested,
        allocation->place().GetDeviceId(),
        reinterpret_cast<uintptr_t>(allocation->ptr()),
        allocation->size(),
        0,
        reinterpret_cast<uint64_t>(
            stream_safe_cuda_allocation->GetOwningStream()));
  }

  VLOG(8) << "Try free allocation " << stream_safe_cuda_allocation->ptr();
  if (UNLIKELY(
          auto_record_cross_stream_free_.load(std::memory_order_acquire))) {
    const auto* active_cuda_stream = phi::TryGetActiveCUDAStream(place_);
    if (active_cuda_stream != nullptr &&
        active_cuda_stream->raw_stream() !=
            stream_safe_cuda_allocation->GetOwningStream()) {
      const gpuStream_t current = active_cuda_stream->raw_stream();
      phi::backends::gpu::GPUDeviceGuard dev_guard(place_.device);
      try {
        stream_safe_cuda_allocation->RecordStream(current);
      } catch (const std::exception& e) {
        LOG(WARNING) << "Auto-record cross-stream free failed: " << e.what();
#ifdef PADDLE_WITH_CUDA
        if (phi::backends::gpu::CUDAGraph::IsThisThreadCapturing() ||
            cudaStreamSynchronize(current) != cudaSuccess)
          return;
#else
        if (phi::backends::gpu::CUDAGraph::IsThisThreadCapturing() ||
            hipStreamSynchronize(current) != hipSuccess)
          return;
#endif
      }
    }
  }
  if (stream_safe_cuda_allocation->CanBeFreed()) {
    VLOG(9) << "Directly delete allocation";
    MarkVMMV2RemapPendingStream(this, stream_safe_cuda_allocation);
    delete stream_safe_cuda_allocation;
  } else {
    VLOG(9) << "Put into unfreed_allocation list";
    std::lock_guard<SpinLock> lock_guard(unfreed_allocation_lock_);
    unfreed_allocations_.emplace_back(stream_safe_cuda_allocation);
    unfreed_count_.fetch_add(1, std::memory_order_release);
  }
}

uint64_t StreamSafeCUDAAllocator::ReleaseImpl(const Place& place) {
  if (UNLIKELY(in_cuda_graph_capturing_)) {
    VLOG(7) << "Memory release forbidden in CUDA Graph Capturing";
    return 0;
  }

  std::lock_guard<SpinLock> lock_guard(allocator_map_lock_);
  std::vector<StreamSafeCUDAAllocator*>& allocators = allocator_map_[place];
  uint64_t released_size = 0;
  uint64_t device_sync_us = 0;
  const bool log_release_stats = VLOG_IS_ON(3);
  const auto release_start = std::chrono::steady_clock::now();

#if defined(PADDLE_WITH_CUDA)
  std::vector<VMMAutoGrowthBestFitMultiPoolAllocatorV2*> vmm_allocators;
  std::vector<std::shared_ptr<SharedPoolStreamBridge>> bridges;
  for (auto* allocator : allocators) {
    auto* vmm = allocator->vmm_v2_allocator_;
    if (vmm != nullptr &&
        std::find(vmm_allocators.begin(), vmm_allocators.end(), vmm) ==
            vmm_allocators.end()) {
      vmm_allocators.push_back(vmm);
    }
    if (auto bridge = GetSharedPoolBridge(allocator->underlying_allocator_);
        bridge != nullptr &&
        std::find(bridges.begin(), bridges.end(), bridge) == bridges.end()) {
      bridges.push_back(std::move(bridge));
    }
  }
  const bool use_coordinated_vmm_release = !vmm_allocators.empty();
#else
  constexpr bool use_coordinated_vmm_release = false;
#endif

  for (size_t i = 0; i < allocators.size(); ++i) {
    StreamSafeCUDAAllocator* allocator = allocators[i];
    PendingAllocationStats pending_before;
    if (log_release_stats) {
      pending_before = allocator->GetPendingAllocationStats();
    }
    const auto stream_start = std::chrono::steady_clock::now();
    uint64_t stream_released = 0;
    allocator->ProcessUnfreedAllocations();
#if defined(PADDLE_WITH_CUDA)
    if (GetSharedPoolBridge(allocator->underlying_allocator_) == nullptr &&
        (!use_coordinated_vmm_release ||
         allocator->vmm_v2_allocator_ == nullptr)) {
      stream_released = allocator->underlying_allocator_->Release(place_);
    }
#else
    if (!use_coordinated_vmm_release) {
      stream_released = allocator->underlying_allocator_->Release(place_);
    }
#endif
    released_size += stream_released;
    if (log_release_stats) {
      const auto pending_after = allocator->GetPendingAllocationStats();
      const auto stream_us =
          std::chrono::duration_cast<std::chrono::microseconds>(
              std::chrono::steady_clock::now() - stream_start)
              .count();
      VLOG(3) << "Allocator stream cache release: device="
              << static_cast<int>(place_.device) << " stream_index=" << i
              << " stream=" << allocator->default_stream_
              << " pending_before=" << pending_before.count
              << " pending_bytes_before=" << pending_before.bytes
              << " pending_after=" << pending_after.count
              << " pending_bytes_after=" << pending_after.bytes
              << " released_bytes=" << stream_released
              << " elapsed_us=" << stream_us;
    }
  }

#if defined(PADDLE_WITH_CUDA)
  bool all_bridges_drained = true;
  for (const auto& bridge : bridges) {
    const bool drained = DrainBridgeAndReclaim(bridge.get(), allocators);
    all_bridges_drained = all_bridges_drained && drained;
  }
  if (!use_coordinated_vmm_release && all_bridges_drained) {
    for (const auto& bridge : bridges) {
      released_size += bridge->primary_port()->Release(place_);
    }
  }
  if (use_coordinated_vmm_release && all_bridges_drained) {
    bool has_release_candidate = false;
    for (auto* allocator : vmm_allocators) {
      has_release_candidate =
          allocator->PrepareBackingRelease() || has_release_candidate;
    }
    if (has_release_candidate) {
      platform::CUDADeviceGuard device_guard(place_.device);
      const auto sync_start = std::chrono::steady_clock::now();
      PADDLE_ENFORCE_GPU_SUCCESS(cudaDeviceSynchronize());
      device_sync_us = std::chrono::duration_cast<std::chrono::microseconds>(
                           std::chrono::steady_clock::now() - sync_start)
                           .count();
      for (auto* allocator : vmm_allocators) {
        released_size += allocator->ReleaseAfterDeviceSynchronize(place_);
      }
    }
  }
#endif
  if (log_release_stats) {
    const auto total_us = std::chrono::duration_cast<std::chrono::microseconds>(
                              std::chrono::steady_clock::now() - release_start)
                              .count();
    VLOG(3) << "Allocator cache release complete: device="
            << static_cast<int>(place_.device)
            << " streams=" << allocators.size()
            << " released_bytes=" << released_size
            << " device_sync_us=" << device_sync_us
            << " elapsed_us=" << total_us;
  }
  VLOG(8) << "Release " << released_size << " bytes memory from all streams";
  return released_size;
}

size_t StreamSafeCUDAAllocator::CompactImpl(const Place& place) {
  std::lock_guard<SpinLock> lock_guard(allocator_map_lock_);
  std::vector<StreamSafeCUDAAllocator*>& allocators = allocator_map_[place];

  // Execution layer for compact(remap): first reclaim cross-stream pending
  // frees. Only the current stream allocator can satisfy this allocation
  // retry, so remap compaction must stay local to the allocator that observed
  // OOM. Compacting other stream allocators cannot provide a block to this
  // retry and may unnecessarily remap communication-stream memory.
  for (StreamSafeCUDAAllocator* allocator : allocators) {
    allocator->ProcessUnfreedAllocations();
  }

  return underlying_allocator_->Compact(place_);
}

void StreamSafeCUDAAllocator::ProcessUnfreedAllocations() {
  (void)ReclaimCompletedPending();
}

size_t StreamSafeCUDAAllocator::ReclaimCompletedPending() {
  if (LIKELY(unfreed_count_.load(std::memory_order_acquire) == 0)) {
    return 0;
  }

  struct ReclaimDeleter {
    StreamSafeCUDAAllocator* self;
    void operator()(StreamSafeCUDAAllocation* alloc) const {
      MarkVMMV2RemapPendingStream(self, alloc);
      delete alloc;
    }
  };
  // Delete outside unfreed_allocation_lock_ so underlying FreeImpl cannot
  // deadlock with cross-stream reclaim callbacks.
  std::vector<std::unique_ptr<StreamSafeCUDAAllocation, ReclaimDeleter>>
      to_delete;
  {
    std::lock_guard<SpinLock> lock_guard(unfreed_allocation_lock_);
    for (auto it = unfreed_allocations_.begin();
         it != unfreed_allocations_.end();) {
      if ((*it)->CanBeFreed()) {
        to_delete.emplace_back(nullptr, ReclaimDeleter{this});
        to_delete.back().reset(*it);
        it = unfreed_allocations_.erase(it);
        unfreed_count_.fetch_sub(1, std::memory_order_release);
      } else {
        ++it;
      }
    }
  }
  return to_delete.size();
}

StreamSafeCUDAAllocator::PendingAllocationStats
StreamSafeCUDAAllocator::GetPendingAllocationStats() {
  std::lock_guard<SpinLock> lock_guard(unfreed_allocation_lock_);
  PendingAllocationStats stats;
  stats.count = unfreed_allocations_.size();
  for (const auto* allocation : unfreed_allocations_) {
    stats.bytes += allocation->size();
  }
  return stats;
}

thread_local std::once_flag StreamSafeCUDAAllocation::once_flag_;

std::map<Place, std::vector<StreamSafeCUDAAllocator*>>
    StreamSafeCUDAAllocator::allocator_map_;
SpinLock StreamSafeCUDAAllocator::allocator_map_lock_;

}  // namespace paddle::memory::allocation
