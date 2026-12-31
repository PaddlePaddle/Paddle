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

#include "paddle/phi/core/memory/allocation/allocator_facade.h"
#include <cstdint>
#include <cstdlib>

#include "paddle/common/macros.h"
#include "paddle/phi/common/place.h"
#include "paddle/phi/core/enforce.h"
#include "paddle/phi/core/memory/allocation/aligned_allocator.h"
#include "paddle/phi/core/memory/allocation/allocator.h"
#include "paddle/phi/core/memory/allocation/allocator_strategy.h"
#include "paddle/phi/core/memory/allocation/auto_growth_best_fit_allocator.h"
#include "paddle/phi/core/memory/allocation/auto_growth_best_fit_allocator_v2.h"
#include "paddle/phi/core/memory/allocation/cpu_allocator.h"
#include "paddle/phi/core/memory/allocation/naive_best_fit_allocator.h"
#include "paddle/phi/core/memory/allocation/retry_allocator.h"
#include "paddle/phi/core/memory/allocation/stat_allocator.h"
#include "paddle/phi/core/platform/device_context.h"

#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
#include <shared_mutex>
#include <utility>

#include "paddle/phi/backends/gpu/gpu_context.h"
#include "paddle/phi/core/memory/allocation/cuda_allocator.h"
#include "paddle/phi/core/memory/allocation/cuda_managed_allocator.h"
#include "paddle/phi/core/memory/allocation/pinned_allocator.h"
#include "paddle/phi/core/memory/allocation/stream_safe_cuda_allocator.h"
#include "paddle/phi/core/memory/allocation/thread_local_allocator.h"
#include "paddle/phi/core/platform/device/gpu/gpu_info.h"

#if defined(PADDLE_WITH_CUDA)
#include <atomic>
#include "paddle/phi/backends/dynload/cuda_driver.h"
#include "paddle/phi/backends/gpu/cuda/cuda_graph.h"
#include "paddle/phi/core/memory/allocation/cuda_malloc_async_allocator.h"
#include "paddle/phi/core/memory/allocation/cuda_virtual_mem_allocator.h"
#include "paddle/phi/core/memory/allocation/cuda_virtual_mem_allocator_v2.h"
#include "paddle/phi/core/memory/allocation/shared_pool_stream_bridge.h"
#include "paddle/phi/core/memory/allocation/virtual_memory_auto_growth_best_fit_allocator.h"
#include "paddle/phi/core/memory/allocation/vmm_auto_growth_best_fit_allocator_v2.h"
#include "paddle/phi/core/memory/allocation/vmm_auto_growth_best_fit_multi_pool_allocator_v2.h"
#elif defined(PADDLE_WITH_HIP)
#include "paddle/phi/backends/gpu/rocm/hip_graph.h"
#include "paddle/phi/core/memory/allocation/cuda_malloc_async_allocator.h"  // NOLINT
#endif
#endif

#ifdef PADDLE_WITH_XPU
#include "paddle/phi/backends/cpu/cpu_info.h"
#include "paddle/phi/backends/xpu/cuda_graph.h"
#include "paddle/phi/backends/xpu/xpu_context.h"
#include "paddle/phi/core/memory/allocation/stream_safe_xpu_allocator.h"
#include "paddle/phi/core/memory/allocation/xpu_allocator.h"
#include "paddle/phi/core/memory/allocation/xpu_pinned_allocator.h"
#include "paddle/phi/core/platform/device/xpu/xpu_info.h"
#endif

#ifdef PADDLE_WITH_IPU
#include "paddle/phi/core/platform/device/ipu/ipu_info.h"
#endif

#ifdef PADDLE_WITH_CUSTOM_DEVICE
#include "paddle/phi/backends/custom/cuda_graph.h"
#include "paddle/phi/core/memory/allocation/stream_safe_custom_device_allocator.h"
#endif

#include "paddle/common/flags.h"

PHI_DEFINE_EXPORTED_int64(
    gpu_allocator_retry_time,
    10000,
    "The retry time (milliseconds) when allocator fails "
    "to allocate memory. No retry if this value is not greater than 0");

PHI_DEFINE_EXPORTED_bool(
    use_system_allocator,
    false,
    "Whether to use system allocator to allocate CPU and GPU memory. "
    "Only used for unittests.");

PHI_DEFINE_EXPORTED_bool(use_virtual_memory_auto_growth,
                         false,
                         "Use VirtualMemoryAutoGrowthBestFitAllocator.");
PHI_DEFINE_EXPORTED_bool(use_vmm_auto_growth_best_fit_allocator_v2,
                         true,
                         "Use VMMAutoGrowthBestFitAllocatorV2 by default for "
                         "CUDA auto_growth. Explicit allocator selections take "
                         "precedence.");
PHI_DEFINE_EXPORTED_bool(
    vmm_v2_remap_on_oom,
    true,
    "Whether VMM V2 remap recovery is enabled on OOM. When true, "
    "StreamSafeCUDAAllocator may run request-bounded remap before its final "
    "allocation retry.");
PHI_DEFINE_EXPORTED_bool(
    vmm_v2_sync_before_remap,
    false,
    "Synchronize the CUDA device before each VMM V2 remap scan, including "
    "explicit compaction and OOM recovery.");
PHI_DEFINE_EXPORTED_bool(
    vmm_v2_sync_before_oom_release,
    false,
    "Synchronize the CUDA device before reclaiming pending frees in the "
    "release fallback when VMM V2 remap recovery does not resolve an OOM.");
// VMM driver calls are paid per handle, so a larger handle makes grow and
// release faster, at the cost of coarser empty_cache/remap granularity.
PHI_DEFINE_EXPORTED_uint64(vmm_v2_large_pool_handle_size_in_mb,
                           64,
                           "VMM V2 large-pool physical handle size in MiB.");
PHI_DEFINE_EXPORTED_int64(
    vmm_v2_driver_reserved_mb,
    128,
    "Driver memory (in MiB) that VMM V2 keeps free for driver-side "
    "allocations made by libraries such as cuBLAS/cuDNN/NCCL. VMM V2 growth "
    "stops before consuming this margin. Set to 0 to disable the reservation.");
PHI_DEFINE_EXPORTED_bool(
    vmm_v2_skip_tail_reuse,
    false,
    "Disable reusing the trailing free block when growing the VMM V2 pool.");
PHI_DEFINE_EXPORTED_bool(
    vmm_v2_skip_whole_release,
    false,
    "Skip releasing whole idle backings when reclaiming VMM V2 pools.");
PHI_DEFINE_EXPORTED_bool(
    vmm_v2_skip_partial_release,
    false,
    "Skip releasing idle ranges inside partially free backings when "
    "reclaiming VMM V2 pools.");
PHI_DEFINE_EXPORTED_bool(
    vmm_v2_debug_probe_map,
    false,
    "Probe CUDA VMM mappings for VMM V2 blocks during debug validation.");

// NOTE(Ruibiao): This FLAGS is just to be compatible with
// the old single-stream CUDA allocator. It will be removed
// after StreamSafeCudaAllocator has been fully tested.
PHI_DEFINE_EXPORTED_bool(use_stream_safe_cuda_allocator,
                         true,
                         "Enable StreamSafeCUDAAllocator");

PHI_DEFINE_EXPORTED_bool(use_cuda_managed_memory,
                         false,
                         "Whether to use CUDAManagedAllocator to allocate "
                         "managed memory, only available for auto_growth "
                         "strategy");

PHI_DEFINE_EXPORTED_bool(
    use_auto_growth_v2,
    false,
    "Whether to use AutoGrowthBestFitAllocatorV2 for auto_growth "
    "strategy");

COMMON_DECLARE_string(allocator_strategy);
COMMON_DECLARE_uint64(auto_growth_chunk_size_in_mb);
COMMON_DECLARE_uint64(alignment_size);
COMMON_DECLARE_uint64(vmm_small_pool_size_in_mb);
COMMON_DECLARE_uint64(vmm_v2_large_pool_handle_size_in_mb);
COMMON_DECLARE_uint64(small_pool_size_in_mb);
COMMON_DECLARE_bool(use_auto_growth_pinned_allocator);
COMMON_DECLARE_bool(use_cuda_malloc_async_allocator);
COMMON_DECLARE_bool(auto_free_cudagraph_allocations_on_launch);

namespace {

bool UseVMMV1AutoGrowthAllocator() {
#if defined(PADDLE_WITH_CUDA)
  return FLAGS_use_virtual_memory_auto_growth &&
         !FLAGS_use_cuda_managed_memory &&
         !FLAGS_use_cuda_malloc_async_allocator && !FLAGS_use_auto_growth_v2;
#else
  return false;
#endif
}

bool UseVMMV2AutoGrowthAllocator() {
#if defined(PADDLE_WITH_CUDA)
  return FLAGS_use_vmm_auto_growth_best_fit_allocator_v2 &&
         !FLAGS_use_cuda_managed_memory &&
         !FLAGS_use_cuda_malloc_async_allocator && !FLAGS_use_auto_growth_v2 &&
         !UseVMMV1AutoGrowthAllocator();
#else
  return false;
#endif
}

}  // namespace

namespace paddle::memory::allocation {
namespace {

constexpr size_t kVMMV2SmallPoolHandleSize = 2UL << 20;

#if defined(PADDLE_WITH_CUDA)
std::atomic<bool> g_allocator_facade_initialized{false};

bool IsVMMBackedAllocator(const std::shared_ptr<Allocator>& allocator) {
  if (allocator == nullptr) return false;
  return dynamic_cast<VMMAutoGrowthBestFitMultiPoolAllocatorV2*>(
             allocator.get()) != nullptr ||
         dynamic_cast<VirtualMemoryAutoGrowthBestFitMultiScalePoolAllocator*>(
             allocator.get()) != nullptr ||
         dynamic_cast<VirtualMemoryAutoGrowthBestFitAllocator*>(
             allocator.get()) != nullptr;
}
#endif

}  // namespace

static bool IsCUDAGraphCapturing() {
#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP) || \
    defined(PADDLE_WITH_CUSTOM_DEVICE)
  return UNLIKELY(phi::backends::gpu::CUDAGraph::IsThisThreadCapturing());
#else
  return false;
#endif
}

#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP) || \
    defined(PADDLE_WITH_CUSTOM_DEVICE)
class CUDAGraphAllocator
    : public Allocator,
      public std::enable_shared_from_this<CUDAGraphAllocator> {
 private:
  class PrivateAllocation : public Allocation {
   public:
    PrivateAllocation(CUDAGraphAllocator* allocator,
                      DecoratedAllocationPtr underlying_allocation)
        : Allocation(underlying_allocation->ptr(),
                     underlying_allocation->base_ptr(),
                     underlying_allocation->size(),
                     underlying_allocation->place()),
          allocator_(allocator->shared_from_this()),
          underlying_allocation_(std::move(underlying_allocation)) {}

   private:
    std::shared_ptr<Allocator> allocator_;
    DecoratedAllocationPtr underlying_allocation_;
  };

  explicit CUDAGraphAllocator(std::shared_ptr<Allocator> allocator)
      : underlying_allocator_(std::move(allocator)) {}

 public:
  ~CUDAGraphAllocator() override = default;

  static std::shared_ptr<Allocator> Create(
      const std::shared_ptr<Allocator>& allocator) {
    return std::shared_ptr<Allocator>(new CUDAGraphAllocator(allocator));
  }

 protected:
  phi::Allocation* AllocateImpl(size_t size) override {
    VLOG(10) << "Allocate " << size << " for CUDA Graph";
    if (IsCUDAGraphCapturing()) {
#if defined(PADDLE_WITH_CUSTOM_DEVICE)
      phi::backends::gpu::CUDAGraphCaptureModeGuard capture_mode_guard;
#endif
      return new PrivateAllocation(this,
                                   static_unique_ptr_cast<Allocation>(
                                       underlying_allocator_->Allocate(size)));
    } else {
      return new PrivateAllocation(this,
                                   static_unique_ptr_cast<Allocation>(
                                       underlying_allocator_->Allocate(size)));
    }
  }

  void FreeImpl(phi::Allocation* allocation) override {
    VLOG(10) << "delete for CUDA Graph";
    delete allocation;
  }

 private:
  std::shared_ptr<Allocator> underlying_allocator_;
};
#endif

class AllocatorFacadePrivate {
 public:
  using AllocatorMap = std::map<Place, std::shared_ptr<Allocator>>;

#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
  using CUDAAllocatorMap =
      std::map<GPUPlace, std::map<gpuStream_t, std::shared_ptr<Allocator>>>;
#endif
#ifdef PADDLE_WITH_XPU
  using XPUAllocatorMap =
      std::map<XPUPlace, std::map<XPUStream, std::shared_ptr<Allocator>>>;
#endif
#ifdef PADDLE_WITH_CUSTOM_DEVICE
  using CustomDeviceAllocatorMap =
      std::map<CustomPlace,
               std::map<phi::stream::stream_t, std::shared_ptr<Allocator>>>;
#endif

  explicit AllocatorFacadePrivate(bool allow_free_idle_chunk = true)
      :
#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
        default_stream_safe_cuda_allocators_(),
        cuda_allocators_(),
#endif
#ifdef PADDLE_WITH_CUDA
        default_cuda_malloc_async_allocators_(),
#endif
        allocators_() {
    strategy_ = GetAllocatorStrategy();
    is_stream_safe_cuda_allocator_used_ = false;
    is_cuda_malloc_async_allocator_used_ = false;
    VLOG(6) << "selected allocator strategy:" << int(strategy_) << std::endl;
    switch (strategy_) {
      case AllocatorStrategy::kNaiveBestFit: {
        InitNaiveBestFitCPUAllocator();
#ifdef PADDLE_WITH_IPU
        for (int dev_id = 0; dev_id < platform::GetIPUDeviceCount(); ++dev_id) {
          InitNaiveBestFitIPUAllocator(IPUPlace(dev_id));
        }
#endif
#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
        for (int dev_id = 0; dev_id < platform::GetGPUDeviceCount(); ++dev_id) {
          InitNaiveBestFitCUDAAllocator(GPUPlace(dev_id));
        }
        InitNaiveBestFitCUDAPinnedAllocator();
#endif
#ifdef PADDLE_WITH_XPU
        for (int dev_id = 0; dev_id < platform::GetXPUDeviceCount(); ++dev_id) {
          InitNaiveBestFitXPUAllocator(XPUPlace(dev_id));
        }
        InitNaiveBestFitXPUPinnedAllocator();
#endif
#ifdef PADDLE_WITH_CUSTOM_DEVICE
        auto device_types = phi::DeviceManager::GetAllCustomDeviceTypes();
        for (const auto& dev_type : device_types) {
          for (auto& dev_id :
               phi::DeviceManager::GetSelectedDeviceList(dev_type)) {
            InitNaiveBestFitCustomDeviceAllocator(
                CustomPlace(dev_type, dev_id));
          }
        }
#endif
        break;
      }

      case AllocatorStrategy::kAutoGrowth: {
        InitNaiveBestFitCPUAllocator();
#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
        allow_free_idle_chunk_ = allow_free_idle_chunk;
        for (int dev_id = 0; dev_id < platform::GetGPUDeviceCount(); ++dev_id) {
          InitAutoGrowthCUDAAllocator(GPUPlace(dev_id), allow_free_idle_chunk_);
          PreAllocCUDAAllocator(GPUPlace(dev_id));
        }
        auto_growth_allocators_ = allocators_;

        // Note(Ruibiao): For GPU multi-stream case without CUDA graph
        // capturing, the 'allocators_' map(place -> Allocator) hold the
        // StreamSafeCUDAAllocator relate to default stream (i.e., the stream
        // directly got from DeviceContext), while the 'cuda_allocators_' map
        // (place -> map(stream -> Allocator)) hold the StreamSafeCUDAAllocator
        // relate to non-default stream (i.e., the stream users pass in). The
        // default stream Allocator is built in the structure of
        // AllocatorFacadePrivate, while the non-default stream is build in a
        // manner in GetAllocator function with 'create_if_not_found = true'.
        // We make special treatment for the default stream for performance
        // reasons. Since most Alloc calls are for default stream in
        // application, treating it separately can avoid lots of overhead of
        // acquiring default stream and applying read-write lock.
        if (FLAGS_use_cuda_malloc_async_allocator) {
          PADDLE_ENFORCE_EQ(FLAGS_use_cuda_managed_memory,
                            false,
                            common::errors::InvalidArgument(
                                "Async allocator cannot be used with CUDA "
                                "managed memory."));
          WrapCUDAMallocAsyncAllocatorForDefault();
          is_cuda_malloc_async_allocator_used_ = true;
        } else {
          if (FLAGS_use_stream_safe_cuda_allocator) {
            if (LIKELY(!IsCUDAGraphCapturing())) {
              WrapStreamSafeCUDAAllocatorForDefault();
            }
            is_stream_safe_cuda_allocator_used_ = true;
          }
        }

        InitNaiveBestFitCUDAPinnedAllocator();
#endif
#ifdef PADDLE_WITH_XPU
        allow_free_idle_chunk_ = allow_free_idle_chunk;
        for (int dev_id = 0; dev_id < platform::GetXPUDeviceCount(); ++dev_id) {
          InitAutoGrowthXPUAllocator(XPUPlace(dev_id), allow_free_idle_chunk_);
        }
        if (FLAGS_use_stream_safe_cuda_allocator) {
          WrapStreamSafeXPUAllocatorForDefault();
          is_stream_safe_cuda_allocator_used_ = true;
        }
        InitNaiveBestFitXPUPinnedAllocator();
#endif
#ifdef PADDLE_WITH_IPU
        for (int dev_id = 0; dev_id < platform::GetIPUDeviceCount(); ++dev_id) {
          InitNaiveBestFitIPUAllocator(IPUPlace(dev_id));
        }
#endif
#ifdef PADDLE_WITH_CUSTOM_DEVICE
        auto device_types = phi::DeviceManager::GetAllCustomDeviceTypes();
        for (const auto& dev_type : device_types) {
          for (auto& dev_id :
               phi::DeviceManager::GetSelectedDeviceList(dev_type)) {
            InitAutoGrowthCustomDeviceAllocator(CustomPlace(dev_type, dev_id),
                                                allow_free_idle_chunk);
            PreAllocCustomDeviceAllocator(CustomPlace(dev_type, dev_id));
          }
        }
        if (FLAGS_use_stream_safe_cuda_allocator) {
          WrapStreamSafeCustomDeviceAllocatorForDefault();
          is_stream_safe_cuda_allocator_used_ = true;
        }
#endif
        break;
      }

      case AllocatorStrategy::kThreadLocal: {
        InitNaiveBestFitCPUAllocator();
#ifdef PADDLE_WITH_XPU
        for (int dev_id = 0; dev_id < platform::GetXPUDeviceCount(); ++dev_id) {
          InitNaiveBestFitXPUAllocator(XPUPlace(dev_id));
        }
        InitNaiveBestFitXPUPinnedAllocator();
#endif
#ifdef PADDLE_WITH_IPU
        for (int dev_id = 0; dev_id < platform::GetIPUDeviceCount(); ++dev_id) {
          InitNaiveBestFitIPUAllocator(IPUPlace(dev_id));
        }
#endif
#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
        for (int dev_id = 0; dev_id < platform::GetGPUDeviceCount(); ++dev_id) {
          InitThreadLocalCUDAAllocator(GPUPlace(dev_id));
        }
        InitNaiveBestFitCUDAPinnedAllocator();
#endif
        break;
      }

      default: {
        PADDLE_THROW(common::errors::InvalidArgument(
            "Unsupported allocator strategy: %d", static_cast<int>(strategy_)));
      }
    }
    InitZeroSizeAllocators();
    InitSystemAllocators();

    if (FLAGS_gpu_allocator_retry_time > 0) {
      WrapCUDARetryAllocator(FLAGS_gpu_allocator_retry_time);
    }

    WrapStatAllocator();

    CheckAllocThreadSafe();

#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP) || \
    defined(PADDLE_WITH_CUSTOM_DEVICE)
    // No need to wrap CUDAGraphAllocator for StreamSafeCUDAAllocator
    if (!is_stream_safe_cuda_allocator_used_ &&
        UNLIKELY(IsCUDAGraphCapturing())) {
      WrapCUDAGraphAllocator();
    }
#endif
#if defined(PADDLE_WITH_CUDA)
    if (allow_free_idle_chunk) {
      g_allocator_facade_initialized.store(true, std::memory_order_release);
    }
#endif
  }

  inline const AllocatorMap& GetAutoGrowthAllocatorMap() {
    return auto_growth_allocators_;
  }

  inline const std::shared_ptr<Allocator>& GetAllocator(const Place& place,
                                                        size_t size) {
    const auto& allocators =
        (size > 0 ? (UNLIKELY(FLAGS_use_system_allocator) ? system_allocators_
                                                          : GetAllocatorMap())
                  : zero_size_allocators_);
    auto iter = allocators.find(place);
    PADDLE_ENFORCE_NE(iter,
                      allocators.end(),
                      common::errors::NotFound(
                          "No allocator found for the place, %s", place));
    VLOG(7) << "[GetAllocator]"
            << " place = " << place << " size = " << size
            << " Allocator = " << iter->second;
    return iter->second;
  }

  void* GetBasePtr(const std::shared_ptr<phi::Allocation>& allocation) {
    return static_cast<Allocation*>(allocation.get())->base_ptr();
  }

  bool IsStreamSafeCUDAAllocatorUsed() {
    return is_stream_safe_cuda_allocator_used_ &&
           LIKELY(FLAGS_use_system_allocator == false);
  }

  bool IsCUDAMallocAsyncAllocatorUsed() {
    return is_cuda_malloc_async_allocator_used_ &&
           LIKELY(FLAGS_use_system_allocator == false);
  }

#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
  bool HasCUDAAllocator(const GPUPlace& place, gpuStream_t stream) {
    auto it = cuda_allocators_.find(place);
    if (it == cuda_allocators_.end()) {
      return false;
    }
    const std::map<gpuStream_t, std::shared_ptr<Allocator>>& allocator_map =
        it->second;
    return allocator_map.find(stream) != allocator_map.end();
  }

  const std::shared_ptr<Allocator>& GetAllocator(
      const GPUPlace& place,
      gpuStream_t stream,
      bool create_if_not_found = false) {
    if (LIKELY(!IsCUDAGraphCapturing())) {
      if (stream == GetDefaultStream(place)) {
        VLOG(7) << "Get Allocator by passing in a default stream";
        return GetAllocator(place, /* A non-zero num to choose allocator_ */ 1);
      }
    }

    /* shared_lock_guard */ {
      std::shared_lock<std::shared_timed_mutex> lock_guard(
          cuda_allocator_mutex_);
      if (LIKELY(HasCUDAAllocator(place, stream))) {
        return cuda_allocators_[place][stream];
      } else {
        PADDLE_ENFORCE_NE(create_if_not_found,
                          false,
                          common::errors::NotFound(
                              "No allocator found for stream %s in place %s "
                              "with create_if_not_found = false",
                              stream,
                              place));
      }
    }

    /* unique_lock_guard */ {
      std::unique_lock<std::shared_timed_mutex> lock_guard(
          cuda_allocator_mutex_);
      InitCUDAAllocator(place, stream);
      return cuda_allocators_[place][stream];
    }
  }

  const std::shared_ptr<Allocator> GetDefaultStreamSafeCUDAAllocator(
      const GPUPlace& place) const {
    if (auto iter = default_stream_safe_cuda_allocators_.find(place);
        iter != default_stream_safe_cuda_allocators_.end())
      return iter->second;
#ifdef PADDLE_WITH_CUDA
    if (auto iter = default_cuda_malloc_async_allocators_.find(place);
        iter != default_cuda_malloc_async_allocators_.end())
      return iter->second;
#endif
    PADDLE_THROW(common::errors::NotFound(
        "No StreamSafeCUDAAllocator found for the place, %s", place));
  }

  gpuStream_t GetDefaultStream(const GPUPlace& place) const {
    if (auto allocator = std::dynamic_pointer_cast<StreamSafeCUDAAllocator>(
            GetDefaultStreamSafeCUDAAllocator(place))) {
      return allocator->GetDefaultStream();
#ifdef PADDLE_WITH_CUDA
    } else if (auto allocator =
                   std::dynamic_pointer_cast<CUDAMallocAsyncAllocator>(
                       GetDefaultStreamSafeCUDAAllocator(place))) {
      return allocator->GetDefaultStream();
#endif
    } else {
      PADDLE_THROW(common::errors::NotFound(
          "No StreamSafeCUDAAllocator or CUDAMallocAsyncAllocator found for "
          "the place, %s",
          place));
    }
  }

  void SetDefaultStream(const GPUPlace& place, gpuStream_t stream) {
    if (auto allocator = std::dynamic_pointer_cast<StreamSafeCUDAAllocator>(
            GetDefaultStreamSafeCUDAAllocator(place))) {
      PADDLE_ENFORCE_EQ(allocator->GetDefaultStream(),
                        nullptr,
                        common::errors::Unavailable(
                            "The default stream for "
                            "StreamSafeCUDAAllocator(%p) in %s has been "
                            "set to %p, not allow to change it to %p.",
                            allocator.get(),
                            place,
                            allocator->GetDefaultStream(),
                            stream));

#if defined(PADDLE_WITH_CUDA)
      if (auto bridge = FindBridge(place)) {
        std::unique_lock<std::shared_timed_mutex> lock(cuda_allocator_mutex_);
        bridge->SetPrimaryStream(stream);
      }
#endif
      allocator->SetDefaultStream(stream);
      VLOG(8) << "Set default stream to " << stream
              << " for StreamSafeCUDAAllocator(" << allocator.get() << ") in "
              << place;
#ifdef PADDLE_WITH_CUDA
    } else if (auto allocator =
                   std::dynamic_pointer_cast<CUDAMallocAsyncAllocator>(
                       GetDefaultStreamSafeCUDAAllocator(place))) {
      PADDLE_ENFORCE_EQ(allocator->GetDefaultStream(),
                        nullptr,
                        common::errors::Unavailable(
                            "The default stream for "
                            "StreamSafeCUDAAllocator(%p) in %s has been "
                            "set to %p, not allow to change it to %p.",
                            allocator.get(),
                            place,
                            allocator->GetDefaultStream(),
                            stream));
      allocator->SetDefaultStream(stream);
      VLOG(8) << "Set default stream to " << stream
              << " for CUDAMallocAsyncAllocator(" << allocator.get() << ") in "
              << place;
#endif
    } else {
      PADDLE_THROW(common::errors::NotFound(
          "No StreamSafeCUDAAllocator or CUDAMallocAsyncAllocator found for "
          "the place, %s",
          place));
    }
  }

  bool RecordStream(std::shared_ptr<phi::Allocation> allocation,
                    gpuStream_t stream) {
    if (auto stream_safe_cuda_allocation =
            std::dynamic_pointer_cast<StreamSafeCUDAAllocation>(allocation)) {
      return stream_safe_cuda_allocation->RecordStream(stream);
#ifdef PADDLE_WITH_CUDA
    } else if (auto cuda_malloc_async_allocation =
                   std::dynamic_pointer_cast<CUDAMallocAsyncAllocation>(
                       allocation)) {
      return cuda_malloc_async_allocation->RecordStream(stream);
#endif
    } else {
      VLOG(6) << "RecordStream for a non-StreamSafeCUDAAllocation";
      return false;
    }
  }

  void EraseStream(std::shared_ptr<phi::Allocation> allocation,
                   gpuStream_t stream) {
    if (auto stream_safe_cuda_allocation =
            std::dynamic_pointer_cast<StreamSafeCUDAAllocation>(allocation)) {
      stream_safe_cuda_allocation->EraseStream(stream);
#ifdef PADDLE_WITH_CUDA
    } else if (auto cuda_malloc_async_allocation =
                   std::dynamic_pointer_cast<CUDAMallocAsyncAllocation>(
                       allocation)) {
      cuda_malloc_async_allocation->EraseStream(stream);
#endif
    } else {
      VLOG(6) << "EraseStream for a non-StreamSafeCUDAAllocation";
    }
  }

  gpuStream_t GetStream(
      const std::shared_ptr<phi::Allocation>& allocation) const {
    if (const std::shared_ptr<StreamSafeCUDAAllocation>
            stream_safe_cuda_allocation =
                std::dynamic_pointer_cast<StreamSafeCUDAAllocation>(
                    allocation)) {
      return stream_safe_cuda_allocation->GetOwningStream();
#ifdef PADDLE_WITH_CUDA
    } else if (const std::shared_ptr<CUDAMallocAsyncAllocation>
                   cuda_malloc_async_allocation =
                       std::dynamic_pointer_cast<CUDAMallocAsyncAllocation>(
                           allocation)) {
      return cuda_malloc_async_allocation->GetOwningStream();
#endif
    }

    VLOG(6) << "GetStream for a non-StreamSafeCUDAAllocation";
    return static_cast<phi::GPUContext*>(
               phi::DeviceContextPool::Instance().Get(allocation->place()))
        ->stream();
  }

#if defined(PADDLE_WITH_CUDA)
  // Both maps are populated once during AllocatorFacade singleton construction
  // (happens-before all Instance() callers) and remain immutable thereafter.
  std::shared_ptr<SharedPoolStreamBridge> FindBridge(
      const GPUPlace& place) const {
    auto it = shared_pool_bridges_.find(place);
    return it == shared_pool_bridges_.end() ? nullptr : it->second;
  }

  std::shared_ptr<StreamSafeCUDAAllocator> FindDefaultStreamSafe(
      const GPUPlace& place) const {
    auto it = default_stream_safe_cuda_allocators_.find(place);
    return it == default_stream_safe_cuda_allocators_.end() ? nullptr
                                                            : it->second;
  }

  static std::shared_ptr<StreamSafeCUDAAllocator> UnwrapStreamSafeCUDAAllocator(
      const std::shared_ptr<Allocator>& alloc) {
    for (std::shared_ptr<Allocator> cur = alloc; cur != nullptr;) {
      if (auto ss = std::dynamic_pointer_cast<StreamSafeCUDAAllocator>(cur))
        return ss;
      if (auto* stat = dynamic_cast<StatAllocator*>(cur.get())) {
        cur = stat->GetUnderLyingAllocator();
      } else if (auto* retry = dynamic_cast<RetryAllocator*>(cur.get())) {
        cur = retry->GetUnderLyingAllocator();
      } else {
        break;
      }
    }
    return nullptr;
  }

  std::shared_ptr<SharedPoolStreamBridge> GetSharedPoolBridge(
      const GPUPlace& place) const {
    if (!is_stream_safe_cuda_allocator_used_ || FLAGS_use_system_allocator ||
        !allow_free_idle_chunk_ || IsCUDAGraphCapturing()) {
      return nullptr;
    }
    return FindBridge(place);
  }

  bool IsSharedPoolStream(const GPUPlace& place, gpuStream_t stream) const {
    auto bridge = GetSharedPoolBridge(place);
    return bridge != nullptr && bridge->HasStream(stream);
  }

  bool AttachSharedPoolStream(const GPUPlace& place, gpuStream_t stream) {
#if defined(_WIN32)
    (void)place;
    (void)stream;
    return false;
#else
    auto bridge = GetSharedPoolBridge(place);
    if (bridge == nullptr) return false;
    std::shared_ptr<StreamSafeCUDAAllocator> retired_dedicated_ss;
    {
      std::unique_lock<std::shared_timed_mutex> lock(cuda_allocator_mutex_);
      if (stream == GetDefaultStream(place) || bridge->HasStream(stream)) {
        return true;
      }
      if (auto pit = cuda_allocators_.find(place);
          pit != cuda_allocators_.end()) {
        if (auto sit = pit->second.find(stream); sit != pit->second.end()) {
          retired_dedicated_ss = UnwrapStreamSafeCUDAAllocator(sit->second);
          if (retired_dedicated_ss == nullptr ||
              !retired_dedicated_ss->IsStreamDestroyed()) {
            PADDLE_THROW(common::errors::PreconditionNotMet(
                "Cannot attach stream %p on %s to the shared memory pool "
                "because a dedicated allocator already exists for this stream. "
                "Call _attach_shared_pool() before using the stream for "
                "allocation.",
                stream,
                place));
          }
        }
      }
      auto port = bridge->AttachStream(stream);
      if (retired_dedicated_ss != nullptr) {
        auto& place_map = cuda_allocators_[place];
        auto sit = place_map.find(stream);
        if (sit != place_map.end()) {
          // Keep the destroyed dedicated allocator stack alive (refcount > 0)
          // so no destructor runs under cuda_allocator_mutex_; its private VMM
          // pool remains reachable by Release(place) via allocator_map_.
          retired_dedicated_ss->MarkStreamDetached();
          retired_cuda_allocators_.push_back(std::move(sit->second));
          place_map.erase(sit);
        }
      }
      try {
        auto ss = std::make_shared<StreamSafeCUDAAllocator>(
            port, place, stream, /* in_cuda_graph_capturing = */ false);
        ss->SetAutoRecordCrossStreamFree(true);
        cuda_allocators_[place][stream] = ss;
        if (FLAGS_gpu_allocator_retry_time > 0) {
          WrapCUDARetryAllocator(place, stream, FLAGS_gpu_allocator_retry_time);
        }
        WrapStatAllocator(place, stream);
      } catch (...) {
        cuda_allocators_[place].erase(stream);
        try {
          bridge->DetachStream(stream, /*allow_during_capture=*/true);
        } catch (...) {
        }
        throw;
      }
      if (auto def_ss = FindDefaultStreamSafe(place)) {
        def_ss->SetAutoRecordCrossStreamFree(true);
      }
    }
    if (retired_dedicated_ss != nullptr) {
      // retired_dedicated_ss owns its own private VMM V2 pool (per-instance,
      // disjoint from the shared pool), and the previous owner of `stream` was
      // destroyed without synchronization before CUDA recycled this handle.
      if (auto* vmm = retired_dedicated_ss->GetVMMV2Allocator()) {
        vmm->ClearRemapStream(stream, /*synchronized=*/false);
      }
      retired_dedicated_ss->ReclaimCompletedPending();
    }
    return true;
#endif
  }

  void OnStreamDestroy(const GPUPlace& place, gpuStream_t stream) {
    auto bridge = FindBridge(place);
    if (!is_stream_safe_cuda_allocator_used_ || !allow_free_idle_chunk_ ||
        bridge == nullptr || stream == GetDefaultStream(place)) {
      return;
    }
    if (!bridge->HasStream(stream)) {
      // Non-shared stream: keep its map slot intact so subsequent dedicated
      // streams reusing this CUstream_st* handle keep reusing the private pool,
      // and only record liveness via an atomic latch under shared_lock.
      std::shared_lock<std::shared_timed_mutex> lock(cuda_allocator_mutex_);
      if (auto pit = cuda_allocators_.find(place);
          pit != cuda_allocators_.end()) {
        if (auto sit = pit->second.find(stream); sit != pit->second.end()) {
          if (auto ss = UnwrapStreamSafeCUDAAllocator(sit->second)) {
            ss->MarkStreamDestroyed();
          }
        }
      }
      return;
    }
    std::shared_ptr<StreamSafeCUDAAllocator> detached_ss;
    auto default_ss = FindDefaultStreamSafe(place);
    bool synced = false;
    {
      std::unique_lock<std::shared_timed_mutex> lock(cuda_allocator_mutex_);
      if (!bridge->DetachStream(
              stream, /*allow_during_capture=*/true, &synced)) {
        return;
      }
      auto pit = cuda_allocators_.find(place);
      if (pit != cuda_allocators_.end()) {
        if (auto sit = pit->second.find(stream); sit != pit->second.end()) {
          detached_ss = UnwrapStreamSafeCUDAAllocator(sit->second);
          if (detached_ss != nullptr) detached_ss->MarkStreamDetached();
          // Keep the lightweight wrapper stack alive (0 GPU bytes) so raw
          // pointers in GPUContext and StreamSafeCUDAAllocator::allocator_map_
          // never dangle while freeing the map slot for future handle reuse.
          retired_cuda_allocators_.push_back(std::move(sit->second));
          pit->second.erase(sit);
        }
      }
      if (default_ss != nullptr && bridge->attached_stream_count() <= 1) {
        default_ss->SetAutoRecordCrossStreamFree(false);
      }
    }
    if (default_ss != nullptr && default_ss->GetVMMV2Allocator() != nullptr) {
      default_ss->GetVMMV2Allocator()->ClearRemapStream(stream, synced);
    }
    if (detached_ss != nullptr) detached_ss->ReclaimCompletedPending();
    if (default_ss != nullptr) default_ss->ReclaimCompletedPending();
  }
#endif
#endif

#ifdef PADDLE_WITH_XPU
  bool HasXPUAllocator(const XPUPlace& place, XPUStream stream) {
    auto it = xpu_allocators_.find(place);
    if (it == xpu_allocators_.end()) {
      return false;
    }
    const std::map<XPUStream, std::shared_ptr<Allocator>>& allocator_map =
        it->second;
    return allocator_map.find(stream) != allocator_map.end();
  }

  const std::shared_ptr<Allocator>& GetAllocator(
      const XPUPlace& place,
      XPUStream stream,
      bool create_if_not_found = false) {
    if (stream == GetDefaultStream(place)) {
      VLOG(7) << "Get Allocator by passing in a default stream";
      return GetAllocator(place, /* A non-zero num to choose allocator_ */ 1);
    }

    /* shared_lock_guard */ {
      std::shared_lock<std::shared_timed_mutex> lock_guard(
          xpu_allocator_mutex_);
      if (LIKELY(HasXPUAllocator(place, stream))) {
        return xpu_allocators_[place][stream];
      } else {
        PADDLE_ENFORCE_NE(create_if_not_found,
                          false,
                          common::errors::NotFound(
                              "No allocator found for stream %s in place %s "
                              "with create_if_not_found = false",
                              stream,
                              place));
      }
    }

    /* unique_lock_guard */ {
      std::unique_lock<std::shared_timed_mutex> lock_guard(
          xpu_allocator_mutex_);
      InitStreamSafeXPUAllocator(place, stream);
      return xpu_allocators_[place][stream];
    }
  }

  const std::shared_ptr<StreamSafeXPUAllocator>
  GetDefaultStreamSafeXPUAllocator(const XPUPlace& place) const {
    const auto iter = default_stream_safe_xpu_allocators_.find(place);
    PADDLE_ENFORCE_NE(
        iter,
        default_stream_safe_xpu_allocators_.end(),
        common::errors::NotFound(
            "No StreamSafeXPUAllocator found for the place, %s", place));
    return iter->second;
  }

  XPUStream GetDefaultStream(const XPUPlace& place) const {
    const std::shared_ptr<StreamSafeXPUAllocator>& allocator =
        GetDefaultStreamSafeXPUAllocator(place);
    return allocator->GetDefaultStream();
  }

  void SetDefaultStream(const XPUPlace& place, XPUStream stream) {
    const std::shared_ptr<StreamSafeXPUAllocator>& allocator =
        GetDefaultStreamSafeXPUAllocator(place);

    PADDLE_ENFORCE_EQ(
        allocator->GetDefaultStream(),
        nullptr,
        common::errors::Unavailable(
            "The default stream for StreamSafeXPUAllocator(%p) in %s has been "
            "set to %p, not allow to change it to %p.",
            allocator.get(),
            place,
            allocator->GetDefaultStream(),
            stream));

    allocator->SetDefaultStream(stream);
    VLOG(8) << "Set default stream to " << stream
            << " for StreamSafeXPUAllocator(" << allocator.get() << ") in "
            << place;
  }

  bool RecordStream(std::shared_ptr<phi::Allocation> allocation,
                    XPUStream stream) {
    std::shared_ptr<StreamSafeXPUAllocation> stream_safe_xpu_allocation =
        std::dynamic_pointer_cast<StreamSafeXPUAllocation>(allocation);
    if (stream_safe_xpu_allocation != nullptr) {
      return stream_safe_xpu_allocation->RecordStream(stream);
    } else {
      VLOG(6) << "RecordStream for a non-StreamSafeXPUAllocation";
      return false;
    }
  }

  void EraseStream(std::shared_ptr<phi::Allocation> allocation,
                   phi::stream::stream_t stream) {
    if (auto stream_safe_cuda_allocation =
            std::dynamic_pointer_cast<StreamSafeXPUAllocation>(allocation)) {
      stream_safe_cuda_allocation->EraseStream(stream);
    } else {
      VLOG(6) << "EraseStream for a non-StreamSafeCUDAAllocation";
    }
  }

  XPUStream GetStream(
      const std::shared_ptr<phi::Allocation>& allocation) const {
    const std::shared_ptr<StreamSafeXPUAllocation> stream_safe_xpu_allocation =
        std::dynamic_pointer_cast<StreamSafeXPUAllocation>(allocation);
    if (stream_safe_xpu_allocation != nullptr) {
      return stream_safe_xpu_allocation->GetOwningStream();
    }

    VLOG(6) << "GetStream for a non-StreamSafeXPUAllocation";
    return static_cast<phi::XPUContext*>(
               phi::DeviceContextPool::Instance().Get(allocation->place()))
        ->stream();
  }
#endif

#ifdef PADDLE_WITH_CUSTOM_DEVICE
  bool HasCustomDeviceAllocator(const CustomPlace& place,
                                phi::stream::stream_t stream) {
    auto it = custom_device_allocators_.find(place);
    if (it == custom_device_allocators_.end()) {
      return false;
    }
    const std::map<phi::stream::stream_t, std::shared_ptr<Allocator>>&
        allocator_map = it->second;
    return allocator_map.find(stream) != allocator_map.end();
  }

  const std::shared_ptr<Allocator>& GetAllocator(
      const CustomPlace& place,
      phi::stream::stream_t stream,
      bool create_if_not_found = false) {
    if (stream == GetDefaultStream(place)) {
      VLOG(7) << "Get Allocator by passing in a default stream";
      return GetAllocator(place, /* A non-zero num to choose allocator_ */ 1);
    }

    /* shared_lock_guard */ {
      std::shared_lock<std::shared_timed_mutex> lock_guard(
          custom_device_allocator_mutex_);
      if (LIKELY(HasCustomDeviceAllocator(place, stream))) {
        return custom_device_allocators_[place][stream];
      } else {
        PADDLE_ENFORCE_NE(create_if_not_found,
                          false,
                          common::errors::NotFound(
                              "No allocator found for stream %s in place %s "
                              "with create_if_not_found = false",
                              stream,
                              place));
      }
    }

    /* unique_lock_guard */ {
      std::unique_lock<std::shared_timed_mutex> lock_guard(
          custom_device_allocator_mutex_);
      InitStreamSafeCustomDeviceAllocator(place, stream);
      return custom_device_allocators_[place][stream];
    }
  }

  const std::shared_ptr<StreamSafeCustomDeviceAllocator>
  GetDefaultStreamSafeCustomDeviceAllocator(const CustomPlace& place) const {
    const auto iter = default_stream_safe_custom_device_allocators_.find(place);
    PADDLE_ENFORCE_NE(
        iter,
        default_stream_safe_custom_device_allocators_.end(),
        common::errors::NotFound(
            "No StreamSafeCustomDeviceAllocator found for the place, %s",
            place));
    return iter->second;
  }

  phi::stream::stream_t GetDefaultStream(const CustomPlace& place) const {
    const std::shared_ptr<StreamSafeCustomDeviceAllocator>& allocator =
        GetDefaultStreamSafeCustomDeviceAllocator(place);
    return allocator->GetDefaultStream();
  }

  void SetDefaultStream(const CustomPlace& place,
                        phi::stream::stream_t stream) {
    const std::shared_ptr<StreamSafeCustomDeviceAllocator>& allocator =
        GetDefaultStreamSafeCustomDeviceAllocator(place);

    PADDLE_ENFORCE_EQ(allocator->GetDefaultStream(),
                      nullptr,
                      common::errors::Unavailable(
                          "The default stream for "
                          "StreamSafeCustomDeviceAllocator(%p) in %s has been "
                          "set to %p, not allow to change it to %p.",
                          allocator.get(),
                          place,
                          allocator->GetDefaultStream(),
                          stream));

    allocator->SetDefaultStream(stream);
    VLOG(8) << "Set default stream to " << stream
            << " for StreamSafeCustomDeviceAllocator(" << allocator.get()
            << ") in " << place;
  }

  bool RecordStream(std::shared_ptr<phi::Allocation> allocation,
                    phi::stream::stream_t stream) {
    std::shared_ptr<StreamSafeCustomDeviceAllocation>
        stream_safe_custom_device_allocation =
            std::dynamic_pointer_cast<StreamSafeCustomDeviceAllocation>(
                allocation);
    if (stream_safe_custom_device_allocation != nullptr) {
      return stream_safe_custom_device_allocation->RecordStream(stream);
    } else {
      VLOG(6) << "RecordStream for a non-StreamSafeCustomDeviceAllocation";
      return false;
    }
  }

  void EraseStream(std::shared_ptr<phi::Allocation> allocation,
                   phi::stream::stream_t stream) {
    if (auto stream_safe_cuda_allocation =
            std::dynamic_pointer_cast<StreamSafeCustomDeviceAllocation>(
                allocation)) {
      stream_safe_cuda_allocation->EraseStream(stream);
    } else {
      VLOG(6) << "EraseStream for a non-StreamSafeCUDAAllocation";
    }
  }

  phi::stream::stream_t GetStream(
      const std::shared_ptr<phi::Allocation>& allocation) const {
    const std::shared_ptr<StreamSafeCustomDeviceAllocation>
        stream_safe_custom_device_allocation =
            std::dynamic_pointer_cast<StreamSafeCustomDeviceAllocation>(
                allocation);
    if (stream_safe_custom_device_allocation != nullptr) {
      return stream_safe_custom_device_allocation->GetOwningStream();
    }

    VLOG(6) << "GetStream for a non-StreamSafeCustomDeviceAllocation";
    return static_cast<phi::CustomContext*>(
               phi::DeviceContextPool::Instance().Get(allocation->place()))
        ->stream();
  }
#endif

 private:
  class ZeroSizeAllocator : public Allocator {
   public:
    explicit ZeroSizeAllocator(Place place) : place_(place) {}
    bool IsAllocThreadSafe() const override { return true; }

   protected:
    phi::Allocation* AllocateImpl(size_t size) override {
      return new Allocation(nullptr, 0, place_);
    }
    void FreeImpl(phi::Allocation* allocation) override { delete allocation; }

   private:
    Place place_;
  };

  const AllocatorMap& GetAllocatorMap() { return allocators_; }

  void InitNaiveBestFitCPUAllocator() {
#if defined(__APPLE__) && defined(__arm64__)
    // NOTE(wuweilong): It is more efficient to use CPUAllocator directly,
    // but it will cause some problem in Mac OS m1 chip, so we use
    // NaiveBestFitAllocator instead.
    allocators_[CPUPlace()] =
        std::make_shared<NaiveBestFitAllocator>(CPUPlace());
#else
    allocators_[CPUPlace()] = std::make_shared<CPUAllocator>();
#endif
  }

#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
  void InitNaiveBestFitCUDAPinnedAllocator() {
    if (FLAGS_use_auto_growth_pinned_allocator) {
      auto chunk_size = FLAGS_auto_growth_chunk_size_in_mb << 20;
      VLOG(4) << "FLAGS_auto_growth_chunk_size_in_mb is "
              << FLAGS_auto_growth_chunk_size_in_mb;
      auto pinned_allocator = std::make_shared<CPUPinnedAllocator>();
      allocators_[GPUPinnedPlace()] =
          std::make_shared<AutoGrowthBestFitAllocator>(
              pinned_allocator,
              phi::backends::cpu::CUDAPinnedMinChunkSize(),
              chunk_size,
              allow_free_idle_chunk_);
    } else {
      allocators_[GPUPinnedPlace()] =
          std::make_shared<NaiveBestFitAllocator>(GPUPinnedPlace());
    }
  }

  void InitNaiveBestFitCUDAAllocator(GPUPlace p) {
    allocators_[p] = std::make_shared<NaiveBestFitAllocator>(p);
  }

  // Create a new CUDAAllocator or CUDAManagedAllocator for the given device
  std::shared_ptr<Allocator> CreateCUDAAllocator(GPUPlace p) {
    if (FLAGS_use_cuda_managed_memory) {
      PADDLE_ENFORCE_EQ(
          strategy_,
          AllocatorStrategy::kAutoGrowth,
          common::errors::InvalidArgument(
              "CUDA managed memory is only implemented for auto_growth "
              "strategy, not support %s strategy.\n"
              "Please use auto_growth strategy by command `export "
              "FLAGS_allocator_strategy=\"auto_growth\"`, or disable managed "
              "memory by command `export FLAGS_use_cuda_managed_memory=false`",
              FLAGS_allocator_strategy));

      if (!platform::IsGPUManagedMemorySupported(p.device)) {
        PADDLE_THROW(common::errors::Unavailable(
            "Failed to create CUDAManagedAllocator on GPU %d.\n\n"
            "You have enabled CUDA managed memory, but the gpu device does not "
            "support allocating managed memory.\n"
            "If you don't actually need to use managed memory, please disable "
            "it with command `export FLAGS_use_cuda_managed_memory=false`.\n"
            "Or you must use the gpu device that supports managed memory.",
            p.device));
      }
      return std::make_shared<CUDAManagedAllocator>(p);
    }
    return std::make_shared<CUDAAllocator>(p);
  }

  void InitCUDAAllocator(GPUPlace p, gpuStream_t stream) {
    PADDLE_ENFORCE_EQ(
        strategy_,
        AllocatorStrategy::kAutoGrowth,
        common::errors::Unimplemented(
            "Only support auto-growth strategy for StreamSafeCUDAAllocator, "
            "the allocator strategy %d is unsupported for multi-stream",
            static_cast<int>(strategy_)));
    if (FLAGS_use_cuda_malloc_async_allocator) {
      PADDLE_ENFORCE_EQ(
          FLAGS_use_cuda_managed_memory,
          false,
          common::errors::InvalidArgument(
              "Async allocator cannot be used with CUDA managed memory."));
      VLOG(8) << "[CUDAMallocAsyncAllocator] Init CUDA allocator for stream "
              << stream << " in place " << p;
      InitCUDAMallocAsyncAllocator(p, stream);
      WrapCUDARetryAllocator(p, stream, FLAGS_gpu_allocator_retry_time);
      WrapStatAllocator(p, stream);
    } else {
      if (LIKELY(!HasCUDAAllocator(p, stream))) {
        VLOG(8) << "Init CUDA allocator for stream " << stream << " in place "
                << p;
        InitAutoGrowthCUDAAllocator(p, stream);
        WrapStreamSafeCUDAAllocator(p, stream);
        WrapCUDARetryAllocator(p, stream, FLAGS_gpu_allocator_retry_time);
        WrapStatAllocator(p, stream);
      }
    }
  }

#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
  void PreAllocCUDAAllocator(GPUPlace p) {
    // fallback to single pool.
    if (FLAGS_small_pool_size_in_mb <= 0) {
      return;
    }
    if (FLAGS_use_auto_growth_v2 || FLAGS_use_cuda_malloc_async_allocator ||
        UseVMMV2AutoGrowthAllocator()) {
      VLOG(6) << "PreAlloc is not implemented for "
                 "AutoGrowthBestFitAllocatorV2, "
                 "VMMAutoGrowthBestFitAllocatorV2 or "
                 "CUDAMallocAsyncAllocator.";
      return;
    }
    const auto current_device_id = phi::backends::gpu::GetCurrentDeviceId();
    auto it = allocators_.find(p);
    PADDLE_ENFORCE_NE(it,
                      allocators_.end(),
                      common::errors::NotFound("No allocator for %s", p));
    if (current_device_id == p.GetDeviceId()) {
      auto allocator = it->second;
      VLOG(8) << "PreAlloc for dev_id=" << p.GetDeviceId();
      allocator->PreAlloc();
    }
  }
#endif

  void InitCUDAMallocAsyncAllocator(GPUPlace p, gpuStream_t stream) {
#ifdef PADDLE_WITH_CUDA
    std::shared_ptr<Allocator>& allocator = cuda_allocators_[p][stream];
    cuda_allocators_[p][stream] =
        std::make_shared<CUDAMallocAsyncAllocator>(allocator, p, stream);
#else
    PADDLE_THROW(
        common::errors::Unavailable("CUDAMallocAsyncAllocator is not enabled"));
#endif
  }

#if defined(PADDLE_WITH_CUDA)
  std::shared_ptr<VMMAutoGrowthBestFitAllocatorV2>
  CreateVMMAutoGrowthBestFitPoolAllocatorV2(GPUPlace p,
                                            size_t handle_size,
                                            PoolType pool_type) {
    auto cuda_allocator =
        std::make_shared<CUDAVirtualMemAllocatorV2>(p, handle_size, pool_type);
    return std::make_shared<VMMAutoGrowthBestFitAllocatorV2>(
        cuda_allocator, platform::GpuMinChunkSize(), p, pool_type);
  }

  std::shared_ptr<Allocator> CreateVMMAutoGrowthBestFitAllocatorV2(GPUPlace p) {
    PADDLE_ENFORCE_GT(
        FLAGS_vmm_v2_large_pool_handle_size_in_mb,
        0,
        common::errors::InvalidArgument(
            "FLAGS_vmm_v2_large_pool_handle_size_in_mb must be greater than "
            "0."));
    const size_t small_handle_size = kVMMV2SmallPoolHandleSize;
    const size_t large_handle_size = FLAGS_vmm_v2_large_pool_handle_size_in_mb
                                     << 20;
    const size_t small_threshold = FLAGS_vmm_small_pool_size_in_mb
                                       ? (FLAGS_vmm_small_pool_size_in_mb << 20)
                                       : kVMMV2SmallPoolHandleSize;
    auto transient_small_allocator = CreateVMMAutoGrowthBestFitPoolAllocatorV2(
        p, small_handle_size, PoolType::kSmall);
    auto transient_large_allocator = CreateVMMAutoGrowthBestFitPoolAllocatorV2(
        p, large_handle_size, PoolType::kLarge);
    return std::make_shared<VMMAutoGrowthBestFitMultiPoolAllocatorV2>(
        transient_small_allocator,
        transient_large_allocator,
        small_threshold,
        p);
  }
#endif

  void InitAutoGrowthCUDAAllocator(GPUPlace p, gpuStream_t stream) {
    auto chunk_size = FLAGS_auto_growth_chunk_size_in_mb << 20;
    auto alignment_size = FLAGS_alignment_size;
    VLOG(4) << "FLAGS_auto_growth_chunk_size_in_mb is "
            << FLAGS_auto_growth_chunk_size_in_mb << ", alignment_size is "
            << alignment_size;
#if defined(PADDLE_WITH_HIP)
    auto cuda_allocator = CreateCUDAAllocator(p);
    if (FLAGS_use_auto_growth_v2) {
      cuda_allocators_[p][stream] =
          std::make_shared<AutoGrowthBestFitAllocatorV2>(
              cuda_allocator,
              platform::GpuMinChunkSize(),
              p,
              chunk_size,
              allow_free_idle_chunk_);
    } else {
      cuda_allocators_[p][stream] =
          std::make_shared<AutoGrowthBestFitAllocator>(cuda_allocator,
                                                       alignment_size,
                                                       chunk_size,
                                                       allow_free_idle_chunk_);
    }
#endif

#if defined(PADDLE_WITH_CUDA)
    CUdevice device;
    int val;
    try {
      PADDLE_ENFORCE_GPU_SUCCESS(
          phi::dynload::cuDeviceGet(&device, p.GetDeviceId()));

      PADDLE_ENFORCE_GPU_SUCCESS(phi::dynload::cuDeviceGetAttribute(
          &val,
          CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED,
          device));
    } catch (...) {
      val = 0;
    }

    if (val > 0 && UseVMMV2AutoGrowthAllocator()) {
      cuda_allocators_[p][stream] = CreateVMMAutoGrowthBestFitAllocatorV2(p);
    } else if (val > 0 && UseVMMV1AutoGrowthAllocator()) {
      auto cuda_allocator_small =
          FLAGS_vmm_small_pool_size_in_mb
              ? std::make_shared<CUDAVirtualMemAllocator>(p)
              : nullptr;
      auto vmm_allocator_small =
          FLAGS_vmm_small_pool_size_in_mb
              ? std::make_shared<VirtualMemoryAutoGrowthBestFitAllocator>(
                    cuda_allocator_small, platform::GpuMinChunkSize(), p)
              : nullptr;
      auto cuda_allocator_large = std::make_shared<CUDAVirtualMemAllocator>(p);
      auto vmm_allocator_large =
          std::make_shared<VirtualMemoryAutoGrowthBestFitAllocator>(
              cuda_allocator_large, platform::GpuMinChunkSize(), p);

      cuda_allocators_[p][stream] = std::make_shared<
          VirtualMemoryAutoGrowthBestFitMultiScalePoolAllocator>(
          vmm_allocator_small,
          vmm_allocator_large,
          platform::GpuMinChunkSize(),
          p);

    } else {
      auto cuda_allocator = CreateCUDAAllocator(p);
      if (FLAGS_use_auto_growth_v2) {
        cuda_allocators_[p][stream] =
            std::make_shared<AutoGrowthBestFitAllocatorV2>(
                cuda_allocator,
                platform::GpuMinChunkSize(),
                p,
                /*chunk_size=*/chunk_size,
                allow_free_idle_chunk_);
      } else {
        cuda_allocators_[p][stream] =
            std::make_shared<AutoGrowthBestFitAllocator>(
                cuda_allocator,
                platform::GpuMinChunkSize(),
                /*chunk_size=*/chunk_size,
                allow_free_idle_chunk_);
      }
    }
#endif
  }

  // NOTE(Ruibiao): Old single-stream version, will be removed later
  void InitAutoGrowthCUDAAllocator(GPUPlace p, bool allow_free_idle_chunk) {
    auto chunk_size = FLAGS_auto_growth_chunk_size_in_mb << 20;
    VLOG(7) << "FLAGS_auto_growth_chunk_size_in_mb is "
            << FLAGS_auto_growth_chunk_size_in_mb;
#if defined(PADDLE_WITH_HIP)
    auto cuda_allocator = CreateCUDAAllocator(p);
    if (FLAGS_use_auto_growth_v2) {
      allocators_[p] = std::make_shared<AutoGrowthBestFitAllocatorV2>(
          cuda_allocator,
          platform::GpuMinChunkSize(),
          p,
          /*chunk_size=*/chunk_size,
          allow_free_idle_chunk);
    } else {
      allocators_[p] = std::make_shared<AutoGrowthBestFitAllocator>(
          cuda_allocator,
          platform::GpuMinChunkSize(),
          /*chunk_size=*/chunk_size,
          allow_free_idle_chunk);
    }
#endif

#if defined(PADDLE_WITH_CUDA)
    CUdevice device;
    int val;
    try {
      PADDLE_ENFORCE_GPU_SUCCESS(
          phi::dynload::cuDeviceGet(&device, p.GetDeviceId()));

      PADDLE_ENFORCE_GPU_SUCCESS(phi::dynload::cuDeviceGetAttribute(
          &val,
          CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED,
          device));
    } catch (...) {
      val = 0;
    }

    if (val > 0 && UseVMMV2AutoGrowthAllocator()) {
      allocators_[p] = CreateVMMAutoGrowthBestFitAllocatorV2(p);
    } else if (val > 0 && UseVMMV1AutoGrowthAllocator()) {
      auto cuda_allocator_small =
          FLAGS_vmm_small_pool_size_in_mb
              ? std::make_shared<CUDAVirtualMemAllocator>(p)
              : nullptr;
      auto vmm_allocator_small =
          FLAGS_vmm_small_pool_size_in_mb
              ? std::make_shared<VirtualMemoryAutoGrowthBestFitAllocator>(
                    cuda_allocator_small, platform::GpuMinChunkSize(), p)
              : nullptr;
      auto cuda_allocator_large = std::make_shared<CUDAVirtualMemAllocator>(p);
      auto vmm_allocator_large =
          std::make_shared<VirtualMemoryAutoGrowthBestFitAllocator>(
              cuda_allocator_large, platform::GpuMinChunkSize(), p);

      allocators_[p] = std::make_shared<
          VirtualMemoryAutoGrowthBestFitMultiScalePoolAllocator>(
          vmm_allocator_small,
          vmm_allocator_large,
          platform::GpuMinChunkSize(),
          p);
    } else {
      auto cuda_allocator = CreateCUDAAllocator(p);
      if (FLAGS_use_auto_growth_v2) {
        allocators_[p] = std::make_shared<AutoGrowthBestFitAllocatorV2>(
            cuda_allocator,
            platform::GpuMinChunkSize(),
            p,
            /*chunk_size=*/chunk_size,
            allow_free_idle_chunk);
      } else {
        allocators_[p] = std::make_shared<AutoGrowthBestFitAllocator>(
            cuda_allocator,
            platform::GpuMinChunkSize(),
            /*chunk_size=*/chunk_size,
            allow_free_idle_chunk);
      }
    }
#endif
  }

  void InitThreadLocalCUDAAllocator(GPUPlace p) {
    allocators_[p] = std::make_shared<ThreadLocalCUDAAllocator>(p);
  }

  void WrapStreamSafeCUDAAllocator(GPUPlace p, gpuStream_t stream) {
    VLOG(8) << "[StreamSafeCUDAAllocator] Init CUDA allocator for stream "
            << stream << " in place " << p;
    std::shared_ptr<Allocator>& allocator = cuda_allocators_[p][stream];
    allocator = std::make_shared<StreamSafeCUDAAllocator>(
        allocator,
        p,
        stream,
        /* in_cuda_graph_capturing = */ !allow_free_idle_chunk_);
  }

  void WrapStreamSafeCUDAAllocatorForDefault() {
    for (auto& pair : allocators_) {
      auto& place = pair.first;
      if (phi::is_gpu_place(place)) {
        std::shared_ptr<Allocator> underlying = pair.second;
#if defined(PADDLE_WITH_CUDA)
        if (allow_free_idle_chunk_ && IsVMMBackedAllocator(underlying)) {
          auto bridge = SharedPoolStreamBridge::Create(
              underlying, GPUPlace(place.GetDeviceId()), nullptr);
          shared_pool_bridges_[place] = bridge;
          underlying = bridge->primary_port();
        }
#endif
        std::shared_ptr<StreamSafeCUDAAllocator>&& allocator =
            std::make_shared<StreamSafeCUDAAllocator>(
                underlying,
                place,
                /* default_stream = */ nullptr,
                /* in_cuda_graph_capturing = */ !allow_free_idle_chunk_);
        pair.second = allocator;

        // NOTE(Ruibiao): A tricky implement to give StreamSafeCUDAAllocator an
        // ability to interact with the outside world, i.e., change default
        // stream from outside
        default_stream_safe_cuda_allocators_[place] = allocator;
        VLOG(8) << "WrapStreamSafeCUDAAllocator for " << place
                << ", allocator address = " << pair.second.get();
      }
    }
  }

  void WrapCUDAMallocAsyncAllocatorForDefault() {
#ifdef PADDLE_WITH_CUDA
    for (auto& pair : allocators_) {
      auto& place = pair.first;
      if (phi::is_gpu_place(place)) {
        // we set default stream of the Allocator to 0 (nullptr) here, but we
        // would set it to the compute stream of the device with
        // SetDefaultStream later

        std::shared_ptr<CUDAMallocAsyncAllocator>&& allocator =
            std::make_shared<CUDAMallocAsyncAllocator>(
                pair.second,
                place,
                /* default_stream = */ nullptr);
        pair.second = allocator;

        default_cuda_malloc_async_allocators_[place] = allocator;
        VLOG(8) << "[WrapCUDAMallocAsyncAllocatorForDefault] " << place
                << ", allocator address = " << pair.second.get();
      }
    }
#else
    PADDLE_THROW(
        common::errors::Unavailable("CUDAMallocAsyncAllocator is not enabled"));
#endif
  }

  void WrapCUDARetryAllocator(GPUPlace p,
                              gpuStream_t stream,
                              size_t retry_time) {
    PADDLE_ENFORCE_GT(
        retry_time,
        0,
        common::errors::InvalidArgument(
            "Retry time should be larger than 0, but got %d", retry_time));
    std::shared_ptr<Allocator>& allocator = cuda_allocators_[p][stream];
    allocator = std::make_shared<RetryAllocator>(allocator, p, retry_time);
  }

  void WrapStatAllocator(GPUPlace p, gpuStream_t stream) {
    std::shared_ptr<Allocator>& allocator = cuda_allocators_[p][stream];
    allocator = std::make_shared<StatAllocator>(allocator);
  }

  static void CheckCUDAAllocThreadSafe(const CUDAAllocatorMap& allocators) {
    for (auto& place_pair : allocators) {
      for (auto& stream_pair : place_pair.second) {
        PADDLE_ENFORCE_EQ(stream_pair.second->IsAllocThreadSafe(),
                          true,
                          common::errors::InvalidArgument(
                              "Public allocators must be thread safe"));
      }
    }
  }
#endif

#ifdef PADDLE_WITH_CUSTOM_DEVICE
  void PreAllocCustomDeviceAllocator(CustomPlace p) {
    // fallback to single pool.
    if (FLAGS_small_pool_size_in_mb <= 0) {
      return;
    }
    if (FLAGS_use_auto_growth_v2 || FLAGS_use_cuda_malloc_async_allocator ||
        FLAGS_use_virtual_memory_auto_growth) {
      VLOG(6) << "PreAlloc is not implemented for "
                 "AutoGrowthBestFitAllocatorV2, CUDAMallocAsyncAllocator or "
                 "VirtualMemoryAutoGrowthBestFitAllocator.";
      return;
    }
    const auto current_device_id =
        phi::DeviceManager::GetDevice(p.GetDeviceType());
    auto it = allocators_.find(p);
    PADDLE_ENFORCE_NE(it,
                      allocators_.end(),
                      common::errors::NotFound("No allocator for %s", p));
    if (current_device_id == p.GetDeviceId()) {
      auto allocator =
          std::dynamic_pointer_cast<AutoGrowthBestFitAllocator>(it->second);
      VLOG(8) << "PreAlloc for dev_id=" << p.GetDeviceId();
      allocator->PreAlloc();
    }
  }
#endif

#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP) || \
    defined(PADDLE_WITH_CUSTOM_DEVICE)
  void WrapCUDAGraphAllocator() {
    for (auto& item : allocators_) {
      auto& allocator = item.second;
      allocator = CUDAGraphAllocator::Create(allocator);
    }
  }
#endif

#ifdef PADDLE_WITH_XPU
  void InitNaiveBestFitXPUAllocator(XPUPlace p) {
    allocators_[p] = std::make_shared<NaiveBestFitAllocator>(p);
  }

  void InitNaiveBestFitXPUPinnedAllocator() {
    if (FLAGS_use_auto_growth_pinned_allocator) {
      auto chunk_size = FLAGS_auto_growth_chunk_size_in_mb << 20;
      VLOG(4) << "FLAGS_auto_growth_chunk_size_in_mb is "
              << FLAGS_auto_growth_chunk_size_in_mb;
      auto pinned_allocator = std::make_shared<XPUPinnedAllocator>();
      allocators_[XPUPinnedPlace()] =
          std::make_shared<AutoGrowthBestFitAllocator>(
              pinned_allocator,
              phi::backends::cpu::CUDAPinnedMinChunkSize(),
              chunk_size,
              allow_free_idle_chunk_);
    } else {
      allocators_[XPUPinnedPlace()] =
          std::make_shared<NaiveBestFitAllocator>(XPUPinnedPlace());
    }
  }

  // Create a new XPUAllocator or XPUManagedAllocator for the given device
  std::shared_ptr<Allocator> CreateXPUAllocator(XPUPlace p) {
    return std::make_shared<XPUAllocator>(p);
  }

  void InitStreamSafeXPUAllocator(XPUPlace p, XPUStream stream) {
    PADDLE_ENFORCE_EQ(
        strategy_,
        AllocatorStrategy::kAutoGrowth,
        common::errors::Unimplemented(
            "Only support auto-growth strategy for StreamSafeXPUAllocator, "
            "the allocator strategy %d is unsupported for multi-stream",
            static_cast<int>(strategy_)));
    if (LIKELY(!HasXPUAllocator(p, stream))) {
      VLOG(8) << "Init XPU allocator for stream " << stream << " in place "
              << p;
      InitAutoGrowthXPUAllocator(p, stream);

      WrapStreamSafeXPUAllocator(p, stream);

      WrapXPURetryAllocator(p, stream, FLAGS_gpu_allocator_retry_time);
      WrapStatAllocator(p, stream);
    }
  }

  void InitAutoGrowthXPUAllocator(XPUPlace p, XPUStream stream) {
    auto chunk_size = FLAGS_auto_growth_chunk_size_in_mb << 6;
    VLOG(4) << "FLAGS_auto_growth_chunk_size_in_mb is "
            << FLAGS_auto_growth_chunk_size_in_mb;
    auto xpu_allocator = CreateXPUAllocator(p);
    auto alignment = platform::XPUMinChunkSize();

    std::shared_ptr<Allocator> underlying_allocator{nullptr};

    VLOG(10) << "not use AlignedAllocator with alignment: " << alignment;
    underlying_allocator = xpu_allocator;

    xpu_allocators_[p][stream] = std::make_shared<AutoGrowthBestFitAllocator>(
        underlying_allocator, alignment, chunk_size, allow_free_idle_chunk_);
  }

  void InitAutoGrowthXPUAllocator(XPUPlace p, bool allow_free_idle_chunk) {
    auto chunk_size = FLAGS_auto_growth_chunk_size_in_mb << 6;
    VLOG(4) << "FLAGS_auto_growth_chunk_size_in_mb is "
            << FLAGS_auto_growth_chunk_size_in_mb;
    auto xpu_allocator = CreateXPUAllocator(p);
    auto alignment = platform::XPUMinChunkSize();

    std::shared_ptr<Allocator> underlying_allocator{nullptr};

    VLOG(10) << "not use AlignedAllocator with alignment: " << alignment;
    underlying_allocator = xpu_allocator;

    allocators_[p] = std::make_shared<AutoGrowthBestFitAllocator>(
        underlying_allocator, alignment, chunk_size, allow_free_idle_chunk);
  }

  void WrapStreamSafeXPUAllocator(XPUPlace p, XPUStream stream) {
    std::shared_ptr<Allocator>& allocator = xpu_allocators_[p][stream];
    allocator = std::make_shared<StreamSafeXPUAllocator>(allocator, p, stream);
  }

  void WrapStreamSafeXPUAllocatorForDefault() {
    for (auto& pair : allocators_) {
      auto& place = pair.first;
      if (phi::is_xpu_place(place)) {
        std::shared_ptr<StreamSafeXPUAllocator>&& allocator =
            std::make_shared<StreamSafeXPUAllocator>(
                pair.second,
                place,
                /* default_stream = */ nullptr);
        pair.second = allocator;
        default_stream_safe_xpu_allocators_[place] = allocator;
        VLOG(8) << "WrapStreamSafeXPUAllocator for " << place
                << ", allocator address = " << pair.second.get();
      }
    }
  }

  void WrapXPURetryAllocator(XPUPlace p, XPUStream stream, size_t retry_time) {
    PADDLE_ENFORCE_GT(
        retry_time,
        0,
        common::errors::InvalidArgument(
            "Retry time should be larger than 0, but got %d", retry_time));
    std::shared_ptr<Allocator>& allocator = xpu_allocators_[p][stream];
    allocator = std::make_shared<RetryAllocator>(allocator, p, retry_time);
  }

  void WrapStatAllocator(XPUPlace p, XPUStream stream) {
    std::shared_ptr<Allocator>& allocator = xpu_allocators_[p][stream];
    allocator = std::make_shared<StatAllocator>(allocator);
  }

#endif

#ifdef PADDLE_WITH_IPU
  void InitNaiveBestFitIPUAllocator(IPUPlace p) {
    allocators_[p] = std::make_shared<NaiveBestFitAllocator>(p);
  }
#endif

#ifdef PADDLE_WITH_CUSTOM_DEVICE
  void InitNaiveBestFitCustomDeviceAllocator(CustomPlace p) {
    allocators_[p] = std::make_shared<NaiveBestFitAllocator>(p);
  }

  std::shared_ptr<Allocator> CreateCustomDeviceAllocator(CustomPlace p) {
    return std::make_shared<CustomAllocator>(p);
  }

  void InitStreamSafeCustomDeviceAllocator(CustomPlace p,
                                           phi::stream::stream_t stream) {
    PADDLE_ENFORCE_EQ(
        strategy_,
        AllocatorStrategy::kAutoGrowth,
        common::errors::Unimplemented(
            "Only support auto-growth strategy for "
            "StreamSafeCustomDeviceAllocator, "
            "the allocator strategy %d is unsupported for multi-stream",
            static_cast<int>(strategy_)));
    if (LIKELY(!HasCustomDeviceAllocator(p, stream))) {
      VLOG(8) << "Init StreamSafeCustomDeviceAllocator for stream " << stream
              << " in place " << p;
      InitAutoGrowthCustomDeviceAllocator(p, stream);
      WrapStreamSafeCustomDeviceAllocator(p, stream);
    }
  }

  void InitAutoGrowthCustomDeviceAllocator(CustomPlace p,
                                           phi::stream::stream_t stream) {
    auto chunk_size = FLAGS_auto_growth_chunk_size_in_mb << 20;
    VLOG(4) << "FLAGS_auto_growth_chunk_size_in_mb is "
            << FLAGS_auto_growth_chunk_size_in_mb;

    auto custom_allocator =
        std::make_shared<paddle::memory::allocation::CustomAllocator>(p);
    auto alignment = phi::DeviceManager::GetMinChunkSize(p);
    custom_device_allocators_[p][stream] =
        std::make_shared<AutoGrowthBestFitAllocator>(
            custom_allocator,
            alignment,
            chunk_size,
            allow_free_idle_chunk_,
            phi::DeviceManager::GetExtraPaddingSize(p));
  }

  void InitAutoGrowthCustomDeviceAllocator(CustomPlace p,
                                           bool allow_free_idle_chunk) {
    auto chunk_size = FLAGS_auto_growth_chunk_size_in_mb << 20;
    VLOG(4) << "FLAGS_auto_growth_chunk_size_in_mb is "
            << FLAGS_auto_growth_chunk_size_in_mb;
    auto custom_allocator =
        std::make_shared<paddle::memory::allocation::CustomAllocator>(p);
    allocators_[p] = std::make_shared<AutoGrowthBestFitAllocator>(
        custom_allocator,
        phi::DeviceManager::GetMinChunkSize(p),
        /*chunk_size=*/chunk_size,
        allow_free_idle_chunk,
        phi::DeviceManager::GetExtraPaddingSize(p));
  }

  void WrapStreamSafeCustomDeviceAllocatorForDefault() {
    for (auto& pair : allocators_) {
      auto& place = pair.first;
      if (phi::is_custom_place(place)) {
        std::shared_ptr<StreamSafeCustomDeviceAllocator>&& allocator =
            std::make_shared<StreamSafeCustomDeviceAllocator>(
                pair.second,
                place,
                /* default_stream = */
                nullptr);
        pair.second = allocator;
        default_stream_safe_custom_device_allocators_[place] = allocator;
        VLOG(8) << "WrapStreamSafeCustomDeviceAllocatorForDefault for " << place
                << ", allocator address = " << pair.second.get();
      }
    }
  }

  void WrapStreamSafeCustomDeviceAllocator(CustomPlace p,
                                           phi::stream::stream_t stream) {
    std::shared_ptr<Allocator>& allocator =
        custom_device_allocators_[p][stream];
    allocator =
        std::make_shared<StreamSafeCustomDeviceAllocator>(allocator, p, stream);
  }
#endif

  void InitSystemAllocators() {
    if (!system_allocators_.empty()) return;
    system_allocators_[CPUPlace()] = std::make_shared<CPUAllocator>();
#ifdef PADDLE_WITH_XPU
    system_allocators_[XPUPinnedPlace()] =
        std::make_shared<XPUPinnedAllocator>();
    int device_count = platform::GetXPUDeviceCount();
    for (int i = 0; i < device_count; ++i) {
      XPUPlace p(i);
      system_allocators_[p] = CreateXPUAllocator(p);
    }
#endif
#ifdef PADDLE_WITH_IPU
    int device_count = platform::GetIPUDeviceCount();
    for (int i = 0; i < device_count; ++i) {
      IPUPlace p(i);
      system_allocators_[p] = std::make_shared<NaiveBestFitAllocator>(p);
    }
#endif
#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
    system_allocators_[GPUPinnedPlace()] =
        std::make_shared<CPUPinnedAllocator>();
    int device_count = platform::GetGPUDeviceCount();
    for (int i = 0; i < device_count; ++i) {
      GPUPlace p(i);
      system_allocators_[p] = CreateCUDAAllocator(p);
    }
#endif
#ifdef PADDLE_WITH_CUSTOM_DEVICE
    auto device_types = phi::DeviceManager::GetAllCustomDeviceTypes();
    for (const auto& dev_type : device_types) {
      for (auto& dev_id : phi::DeviceManager::GetSelectedDeviceList(dev_type)) {
        CustomPlace p(dev_type, dev_id);
        system_allocators_[p] = std::make_shared<NaiveBestFitAllocator>(p);
      }
    }
#endif
  }

  void InitZeroSizeAllocators() {
    if (!zero_size_allocators_.empty()) return;
    std::vector<Place> places;
    places.emplace_back(CPUPlace());
#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
    int device_count = platform::GetGPUDeviceCount();
    for (int dev_id = 0; dev_id < device_count; ++dev_id) {
      places.emplace_back(GPUPlace(dev_id));
    }
    places.emplace_back(GPUPinnedPlace());
#endif
#ifdef PADDLE_WITH_XPU
    int device_count = platform::GetXPUDeviceCount();
    for (int dev_id = 0; dev_id < device_count; ++dev_id) {
      places.emplace_back(XPUPlace(dev_id));
    }
    places.emplace_back(XPUPinnedPlace());
#endif
#ifdef PADDLE_WITH_IPU
    int device_count = platform::GetIPUDeviceCount();
    for (int dev_id = 0; dev_id < device_count; ++dev_id) {
      places.emplace_back(IPUPlace(dev_id));
    }
#endif
#ifdef PADDLE_WITH_CUSTOM_DEVICE
    auto device_types = phi::DeviceManager::GetAllCustomDeviceTypes();
    for (const auto& dev_type : device_types) {
      for (auto& dev_id : phi::DeviceManager::GetSelectedDeviceList(dev_type)) {
        places.emplace_back(CustomPlace(dev_type, dev_id));
      }
    }
#endif

    for (auto& p : places) {
      zero_size_allocators_[p] = std::make_shared<ZeroSizeAllocator>(p);
    }
  }

  static void CheckAllocThreadSafe(const AllocatorMap& allocators) {
    for (auto& pair : allocators) {
      PADDLE_ENFORCE_EQ(pair.second->IsAllocThreadSafe(),
                        true,
                        common::errors::InvalidArgument(
                            "Public allocators must be thread safe"));
    }
  }

  void CheckAllocThreadSafe() const {
    CheckAllocThreadSafe(allocators_);
    CheckAllocThreadSafe(zero_size_allocators_);
    CheckAllocThreadSafe(system_allocators_);
#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
    if (is_stream_safe_cuda_allocator_used_) {
      CheckCUDAAllocThreadSafe(cuda_allocators_);
    }
#endif
  }

  void WrapCUDARetryAllocator(size_t retry_time) {
    PADDLE_ENFORCE_GT(
        retry_time,
        0,
        common::errors::InvalidArgument(
            "Retry time should be larger than 0, but got %d", retry_time));
    for (auto& pair : allocators_) {
      if (phi::is_gpu_place(pair.first) || phi::is_xpu_place(pair.first)) {
        pair.second = std::make_shared<RetryAllocator>(
            pair.second, pair.first, retry_time);
      }
    }
  }

  void WrapStatAllocator() {
    for (auto& pair : allocators_) {
      // Now memory stats is only supported for CPU, GPU, XPU and CustomDevice
      const Place& place = pair.first;
      if (phi::is_cpu_place(place) || phi::is_cuda_pinned_place(place) ||
          phi::is_gpu_place(place) || phi::is_custom_place(place) ||
          phi::is_xpu_place(place) || phi::is_xpu_pinned_place(place)) {
        pair.second = std::make_shared<StatAllocator>(pair.second);
      }
    }
  }

#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
  // a standalone CUDA allocator to support multi-stream GC in new executor
  std::map<Place, std::shared_ptr<StreamSafeCUDAAllocator>>
      default_stream_safe_cuda_allocators_;
  CUDAAllocatorMap cuda_allocators_;
  mutable std::shared_timed_mutex cuda_allocator_mutex_;
#endif

#if defined(PADDLE_WITH_CUDA)
  std::map<Place, std::shared_ptr<CUDAMallocAsyncAllocator>>
      default_cuda_malloc_async_allocators_;
  std::map<Place, std::shared_ptr<SharedPoolStreamBridge>> shared_pool_bridges_;
  std::vector<std::shared_ptr<Allocator>> retired_cuda_allocators_;
#endif

#ifdef PADDLE_WITH_XPU
  // a standalone XPU allocator to support multi-stream GC in new executor
  std::map<Place, std::shared_ptr<StreamSafeXPUAllocator>>
      default_stream_safe_xpu_allocators_;
  XPUAllocatorMap xpu_allocators_;
  std::shared_timed_mutex xpu_allocator_mutex_;
#endif

#ifdef PADDLE_WITH_CUSTOM_DEVICE
  // a standalone custom device allocator to support multi-stream GC in new
  // executor
  std::map<Place, std::shared_ptr<StreamSafeCustomDeviceAllocator>>
      default_stream_safe_custom_device_allocators_;
  CustomDeviceAllocatorMap custom_device_allocators_;
  std::shared_timed_mutex custom_device_allocator_mutex_;
#endif

  AllocatorStrategy strategy_;
  AllocatorMap allocators_;
  AllocatorMap auto_growth_allocators_;
  static AllocatorMap zero_size_allocators_;
  static AllocatorMap system_allocators_;
  bool allow_free_idle_chunk_;
  bool is_stream_safe_cuda_allocator_used_;
  bool is_cuda_malloc_async_allocator_used_;
};
AllocatorFacadePrivate::AllocatorMap
    AllocatorFacadePrivate::zero_size_allocators_;
AllocatorFacadePrivate::AllocatorMap AllocatorFacadePrivate::system_allocators_;

// Pimpl. Make interface clean.
AllocatorFacade::AllocatorFacade() : m_(new AllocatorFacadePrivate()) {}
// delete m_ may cause core dump when the destructor of python in conflict with
// cpp.
AllocatorFacade::~AllocatorFacade() = default;

AllocatorFacade& AllocatorFacade::Instance() {
  static AllocatorFacade* instance = new AllocatorFacade;
  return *instance;
}

AllocatorFacadePrivate* AllocatorFacade::GetPrivate() const {
#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP) || \
    defined(PADDLE_WITH_CUSTOM_DEVICE)
  // if we use cuda_malloc_async_allocator, we don't need to open a private pool
  // for each graph
  if (UNLIKELY(IsCUDAGraphCapturing()) &&
      !FLAGS_use_cuda_malloc_async_allocator) {
    auto id = phi::backends::gpu::CUDAGraph::CapturingPoolID();
    auto iter = cuda_graph_map_.find(id);
    PADDLE_ENFORCE_NE(
        iter,
        cuda_graph_map_.end(),
        common::errors::PermissionDenied(
            "No memory pool is prepared for CUDA Graph capturing."));
    VLOG(10) << "Choose CUDA Graph memory pool";
    return iter->second.get();
  }
#endif
#if defined(PADDLE_WITH_XPU)
  if (UNLIKELY(IsCUDAGraphCapturing()) &&
      !FLAGS_use_cuda_malloc_async_allocator) {
    auto id = phi::backends::xpu::CUDAGraph::CapturingPoolID();
    auto iter = cuda_graph_map_.find(id);
    PADDLE_ENFORCE_NE(
        iter,
        cuda_graph_map_.end(),
        common::errors::PermissionDenied(
            "No memory pool is prepared for CUDA Graph capturing."));
    VLOG(10) << "Choose CUDA Graph memory pool";
    return iter->second.get();
  }
#endif
  return m_;
}

const std::shared_ptr<Allocator>& AllocatorFacade::GetAllocator(
    const Place& place) {
  return GetPrivate()->GetAllocator(
      place, /* A non-zero num to choose allocator_ */ 1);
}

const std::shared_ptr<Allocator>& AllocatorFacade::GetAutoGrowthAllocator(
    const Place& place) {
  return GetPrivate()->GetAutoGrowthAllocatorMap().at(place);
}

void* AllocatorFacade::GetBasePtr(
    const std::shared_ptr<phi::Allocation>& allocation) {
  PADDLE_ENFORCE_EQ(GetAllocatorStrategy(),
                    AllocatorStrategy::kAutoGrowth,
                    common::errors::Unimplemented(
                        "GetBasePtr() is only implemented for auto_growth "
                        "strategy, not support allocator strategy: %d",
                        static_cast<int>(GetAllocatorStrategy())));
  PADDLE_ENFORCE_EQ(phi::is_gpu_place(allocation->place()),
                    true,
                    common::errors::Unimplemented(
                        "GetBasePtr() is only implemented for CUDAPlace(), not "
                        "support place: %s",
                        allocation->place()));
  return GetPrivate()->GetBasePtr(allocation);
}

const std::shared_ptr<Allocator>& AllocatorFacade::GetZeroAllocator(
    const Place& place) {
  return GetPrivate()->GetAllocator(place, /* zero size */ 0);
}

std::shared_ptr<phi::Allocation> AllocatorFacade::AllocShared(
    const Place& place, size_t size) {
  return std::shared_ptr<phi::Allocation>(Alloc(place, size));
}

AllocationPtr AllocatorFacade::Alloc(const Place& place, size_t size) {
  return GetPrivate()->GetAllocator(place, size)->Allocate(size);
}

uint64_t AllocatorFacade::Release(const Place& place) {
  return GetPrivate()
      ->GetAllocator(place, /* A non-zero num to choose allocator_ */ 1)
      ->Release(place);
}

void AllocatorFacade::Accept(const Place& place, AllocatorVisitor* visitor) {
  GetPrivate()
      ->GetAllocator(place, /* A non-zero num to choose allocator_ */ 1)
      ->Accept(visitor);
}

size_t AllocatorFacade::Compact(const Place& place) {
  return GetPrivate()
      ->GetAllocator(place, /* A non-zero num to choose allocator_ */ 1)
      ->Compact(place);
}

std::shared_ptr<phi::Allocation> AllocatorFacade::AllocShared(
    const Place& place, size_t size, const phi::Stream& stream) {
  return std::shared_ptr<phi::Allocation>(Alloc(place, size, stream));
}

AllocationPtr AllocatorFacade::Alloc(const Place& place,
                                     size_t size,
                                     const phi::Stream& stream) {
#ifdef PADDLE_WITH_CUSTOM_DEVICE
  if (phi::is_custom_place(place)) {
    if (!GetPrivate()->IsStreamSafeCUDAAllocatorUsed()) {
      VLOG(6) << "Warning: StreamSafeCustomDeviceAllocator is not used!";
      return Alloc(place, size);
    }
    CustomPlace p(place);
    if (LIKELY(size > 0 && FLAGS_use_system_allocator == false)) {
      phi::stream::stream_t s =
          reinterpret_cast<phi::stream::stream_t>(stream.id());
      return GetPrivate()
          ->GetAllocator(p, s, /* create_if_not_found = */ true)
          ->Allocate(size);
    } else {
      return GetPrivate()->GetAllocator(p, size)->Allocate(size);
    }
  }
#endif
#if defined(PADDLE_WITH_XPU)
  if (phi::is_xpu_place(place)) {
    if (!GetPrivate()->IsStreamSafeCUDAAllocatorUsed()) {
      return Alloc(place, size);
    }
    XPUPlace p(place);
    if (LIKELY(size > 0 && FLAGS_use_system_allocator == false)) {
      XPUStream s = reinterpret_cast<XPUStream>(stream.id());
      return GetPrivate()
          ->GetAllocator(p, s, /* create_if_not_found = */ true)
          ->Allocate(size);
    } else {
      return GetPrivate()->GetAllocator(p, size)->Allocate(size);
    }
  }
#endif
#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
  AllocatorFacadePrivate* m = GetPrivate();
  if (!m->IsStreamSafeCUDAAllocatorUsed() &&
      !m->IsCUDAMallocAsyncAllocatorUsed()) {
    VLOG(6) << "Warning: StreamSafeCUDAAllocator and CUDAMallocAsyncAllocator "
               "are not used!";
    return Alloc(place, size);
  }

  GPUPlace p(place.GetDeviceId());
  if (LIKELY(size > 0 && FLAGS_use_system_allocator == false)) {
    gpuStream_t s = reinterpret_cast<gpuStream_t>(stream.id());  // NOLINT
    return m->GetAllocator(p, s, /* create_if_not_found = */ true)
        ->Allocate(size);
  } else {
    return m->GetAllocator(p, size)->Allocate(size);
  }
#else
  PADDLE_THROW(common::errors::PreconditionNotMet(
      "Not compiled with GPU or XPU or CustomDevice."));
#endif
}

bool AllocatorFacade::InSameStream(
    const std::shared_ptr<phi::Allocation>& allocation,
    const phi::Stream& stream) {
#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
  gpuStream_t s = reinterpret_cast<gpuStream_t>(stream.id());  // NOLINT
  return s == GetStream(allocation);
#else
  PADDLE_THROW(common::errors::PreconditionNotMet("Not compiled with GPU."));
#endif
}

bool AllocatorFacade::IsStreamSafeCUDAAllocatorUsed() {
  return GetPrivate()->IsStreamSafeCUDAAllocatorUsed();
}

bool AllocatorFacade::IsCUDAMallocAsyncAllocatorUsed() {
  return GetPrivate()->IsCUDAMallocAsyncAllocatorUsed();
}

#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
uint64_t AllocatorFacade::Release(const GPUPlace& place, gpuStream_t stream) {
  AllocatorFacadePrivate* m = GetPrivate();
  if (!m->IsStreamSafeCUDAAllocatorUsed() &&
      !m->IsCUDAMallocAsyncAllocatorUsed()) {
    VLOG(6) << "Warning: StreamSafeCUDAAllocator and CUDAMallocAsyncAllocator "
               "are not used!";
    return Release(place);
  }

  return m->GetAllocator(place, stream)->Release(place);
}

bool AllocatorFacade::RecordStream(std::shared_ptr<phi::Allocation> allocation,
                                   gpuStream_t stream) {
  return GetPrivate()->RecordStream(allocation, stream);
}

void AllocatorFacade::EraseStream(std::shared_ptr<phi::Allocation> allocation,
                                  gpuStream_t stream) {
  GetPrivate()->EraseStream(allocation, stream);
}

const std::shared_ptr<Allocator>& AllocatorFacade::GetAllocator(
    const Place& place, gpuStream_t stream) {
  AllocatorFacadePrivate* m = GetPrivate();

  if (!m->IsStreamSafeCUDAAllocatorUsed() &&
      !m->IsCUDAMallocAsyncAllocatorUsed()) {
    VLOG(6) << "Warning: StreamSafeCUDAAllocator and CUDAMallocAsyncAllocator "
               "are not used!";
    return GetAllocator(place);
  }

  if (phi::is_gpu_place(place) && FLAGS_use_system_allocator == false) {
    return m->GetAllocator(place,
                           stream,
                           /*create_if_not_found=*/true);
  }
  return m->GetAllocator(place, /* A non-zero num to choose allocator_ */ 1);
}

gpuStream_t AllocatorFacade::GetStream(
    const std::shared_ptr<phi::Allocation>& allocation) const {
  return GetPrivate()->GetStream(allocation);
}

void AllocatorFacade::SetDefaultStream(const GPUPlace& place,
                                       gpuStream_t stream) {
  VLOG(8) << "Set default stream to " << stream << " for AllocatorFacade in "
          << place;
  if (m_->IsStreamSafeCUDAAllocatorUsed() ||
      m_->IsCUDAMallocAsyncAllocatorUsed()) {
    m_->SetDefaultStream(place, stream);
  }
}

#if defined(PADDLE_WITH_CUDA)
bool AllocatorFacade::AttachSharedPoolStream(const GPUPlace& place,
                                             gpuStream_t stream) {
  if (phi::DeviceContextPool::IsInitialized()) {
    const auto& ctx_map = phi::DeviceContextPool::Instance().device_contexts();
    if (ctx_map.find(place) != ctx_map.end()) {
      (void)phi::DeviceContextPool::Instance().Get(place);
    }
  }
  return GetPrivate()->AttachSharedPoolStream(place, stream);
}

bool AllocatorFacade::IsSharedPoolStream(const GPUPlace& place,
                                         gpuStream_t stream) const {
  return GetPrivate()->IsSharedPoolStream(place, stream);
}

std::shared_ptr<SharedPoolStreamBridge> AllocatorFacade::GetSharedPoolBridge(
    const GPUPlace& place) const {
  return GetPrivate()->GetSharedPoolBridge(place);
}

void AllocatorFacade::OnStreamDestroy(const GPUPlace& place,
                                      gpuStream_t stream) noexcept {
  if (stream == nullptr ||
      !g_allocator_facade_initialized.load(std::memory_order_acquire)) {
    return;
  }
  try {
    AllocatorFacade::Instance().m_->OnStreamDestroy(place, stream);
  } catch (const std::exception& e) {
    VLOG(4) << "OnStreamDestroy cleanup failed for stream " << stream << " on "
            << place << ": " << e.what();
  } catch (...) {
  }
}
#endif
#elif defined(PADDLE_WITH_XPU)
void AllocatorFacade::PrepareMemoryPoolForXPUGraph(int64_t id) {
  PADDLE_ENFORCE_EQ(GetAllocatorStrategy(),
                    AllocatorStrategy::kAutoGrowth,
                    common::errors::InvalidArgument(
                        "CUDA Graph is only supported when the "
                        "FLAGS_allocator_strategy=\"auto_growth\", but got "
                        "FLAGS_allocator_strategy=\"%s\"",
                        FLAGS_allocator_strategy));
  auto& allocator = cuda_graph_map_[id];
  auto& ref_cnt = cuda_graph_ref_cnt_[id];
  ++ref_cnt;

  if (FLAGS_use_cuda_malloc_async_allocator) return;
  if (allocator.get() == nullptr) {
    allocator = std::make_unique<AllocatorFacadePrivate>(
        /*allow_free_idle_chunk=*/false);
    VLOG(10) << "Create memory pool for CUDA Graph with memory ID " << id;
  } else {
    VLOG(10) << "Use created memory pool for CUDA Graph with memory ID " << id;
  }
}

void AllocatorFacade::RemoveMemoryPoolOfXPUGraph(int64_t id) {
  auto ref_cnt_iter = cuda_graph_ref_cnt_.find(id);
  PADDLE_ENFORCE_NE(ref_cnt_iter,
                    cuda_graph_ref_cnt_.end(),
                    common::errors::InvalidArgument(
                        "Cannot find CUDA Graph with memory ID = %d", id));
  auto& ref_cnt = ref_cnt_iter->second;
  --ref_cnt;
  if (ref_cnt == 0) {
    cuda_graph_map_.erase(id);
    cuda_graph_ref_cnt_.erase(ref_cnt_iter);
  } else {
    VLOG(10) << "Decrease memory pool ID " << id << " reference count to be "
             << ref_cnt;
  }
}
const std::shared_ptr<Allocator>& AllocatorFacade::GetAllocator(
    const Place& place, XPUStream stream) {
  AllocatorFacadePrivate* m = GetPrivate();

  // The XPU currently does not have the concept of MallocAsyncAllocatorUsed
  // and shares the logic of IsStreamSafeCUDAAllocatorUsed.
  if (!m->IsStreamSafeCUDAAllocatorUsed()) {
    VLOG(6) << "Warning: StreamSafeCUDAAllocator "
               "are not used!";
    return GetAllocator(place);
  }

  if (phi::is_xpu_place(place) && FLAGS_use_system_allocator == false) {
    return m->GetAllocator(place,
                           stream,
                           /*create_if_not_found=*/true);
  }
  return m->GetAllocator(place, /* A non-zero num to choose allocator_ */ 1);
}
void AllocatorFacade::SetDefaultStream(const XPUPlace& place,
                                       XPUStream stream) {
  if (m_->IsStreamSafeCUDAAllocatorUsed()) {
    m_->SetDefaultStream(place, stream);
  }
}
#endif

#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP) || \
    defined(PADDLE_WITH_CUSTOM_DEVICE)
void AllocatorFacade::PrepareMemoryPoolForCUDAGraph(int64_t id) {
  PADDLE_ENFORCE_EQ(GetAllocatorStrategy(),
                    AllocatorStrategy::kAutoGrowth,
                    common::errors::InvalidArgument(
                        "CUDA Graph is only supported when the "
                        "FLAGS_allocator_strategy=\"auto_growth\", but got "
                        "FLAGS_allocator_strategy=\"%s\"",
                        FLAGS_allocator_strategy));
  auto& allocator = cuda_graph_map_[id];
  auto& ref_cnt = cuda_graph_ref_cnt_[id];
  ++ref_cnt;

  if (FLAGS_use_cuda_malloc_async_allocator) return;
  if (allocator.get() == nullptr) {
    allocator = std::make_unique<AllocatorFacadePrivate>(
        /*allow_free_idle_chunk=*/false);
    VLOG(10) << "Create memory pool for CUDA Graph with memory ID " << id;
  } else {
    VLOG(10) << "Use created memory pool for CUDA Graph with memory ID " << id;
  }
}

void AllocatorFacade::RemoveMemoryPoolOfCUDAGraph(int64_t id) {
  auto ref_cnt_iter = cuda_graph_ref_cnt_.find(id);
  PADDLE_ENFORCE_NE(ref_cnt_iter,
                    cuda_graph_ref_cnt_.end(),
                    common::errors::InvalidArgument(
                        "Cannot find CUDA Graph with memory ID = %d", id));
  auto& ref_cnt = ref_cnt_iter->second;
  --ref_cnt;
  if (ref_cnt == 0) {
    cuda_graph_map_.erase(id);
    cuda_graph_ref_cnt_.erase(ref_cnt_iter);
  } else {
    VLOG(10) << "Decrease memory pool ID " << id << " reference count to be "
             << ref_cnt;
  }
}
#endif

#ifdef PADDLE_WITH_XPU

bool AllocatorFacade::RecordStream(std::shared_ptr<phi::Allocation> allocation,
                                   XPUStream stream) {
  return GetPrivate()->RecordStream(allocation, stream);
}
#endif

#ifdef PADDLE_WITH_CUSTOM_DEVICE
uint64_t AllocatorFacade::Release(const CustomPlace& place,
                                  phi::stream::stream_t stream) {
  AllocatorFacadePrivate* m = GetPrivate();
  if (!m->IsStreamSafeCUDAAllocatorUsed()) {
    VLOG(6) << "Warning: StreamSafeCustomDeviceAllocator is not used!";
    return Release(place);
  }

  return m->GetAllocator(place, stream)->Release(place);
}

bool AllocatorFacade::RecordStream(std::shared_ptr<phi::Allocation> allocation,
                                   phi::stream::stream_t stream) {
  return GetPrivate()->RecordStream(allocation, stream);
}

void AllocatorFacade::EraseStream(std::shared_ptr<phi::Allocation> allocation,
                                  phi::stream::stream_t stream) {
  GetPrivate()->EraseStream(allocation, stream);
}

const std::shared_ptr<Allocator>& AllocatorFacade::GetAllocator(
    const Place& place, phi::stream::stream_t stream) {
  AllocatorFacadePrivate* m = GetPrivate();

  if (!m->IsStreamSafeCUDAAllocatorUsed()) {
    VLOG(6) << "Warning: StreamSafeCustomDeviceAllocator is not used!";
    return GetAllocator(place);
  }

  if (phi::is_custom_place(place) && FLAGS_use_system_allocator == false) {
    return m->GetAllocator(place,
                           stream,
                           /*create_if_not_found=*/true);
  }
  return m->GetAllocator(place, /* A non-zero num to choose allocator_ */ 1);
}

phi::stream::stream_t AllocatorFacade::GetStream(
    const std::shared_ptr<phi::Allocation>& allocation) const {
  return GetPrivate()->GetStream(allocation);
}

void AllocatorFacade::SetDefaultStream(const CustomPlace& place,
                                       phi::stream::stream_t stream) {
  if (m_->IsStreamSafeCUDAAllocatorUsed()) {
    m_->SetDefaultStream(place, stream);
  }
}

#endif

UNUSED static std::shared_ptr<NaiveBestFitAllocator> unused_obj =
    std::make_shared<NaiveBestFitAllocator>(CPUPlace());

}  // namespace paddle::memory::allocation
