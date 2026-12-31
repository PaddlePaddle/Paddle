/* Copyright (c) 2022 PaddlePaddle Authors. All Rights Reserved.
Copyright (c) 2022 NVIDIA Corporation. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License. */

#include "paddle/phi/backends/gpu/gpu_context.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "glog/logging.h"
#include "paddle/common/exception.h"
#include "paddle/phi/backends/gpu/gpu_decls.h"
#include "paddle/phi/backends/gpu/gpu_info.h"
#include "paddle/phi/backends/gpu/gpu_resources.h"
#include "paddle/phi/backends/gpu/no_throw_gpu_device_guard.h"
#include "paddle/phi/common/place.h"
#include "paddle/phi/core/allocator.h"
#include "paddle/phi/core/cuda_stream.h"
#include "paddle/phi/core/memory/allocation/allocator_facade.h"
#ifdef PADDLE_WITH_CUDA
#include "paddle/phi/backends/dynload/cublas.h"
#include "paddle/phi/backends/dynload/cudnn.h"
#include "paddle/phi/backends/dynload/cusolver.h"
#include "paddle/phi/backends/dynload/cusparse.h"
#include "paddle/phi/backends/gpu/cuda/cuda_graph.h"
#if !defined(__APPLE__) && defined(PADDLE_WITH_NCCL)
#include "paddle/phi/backends/dynload/nccl.h"
#endif  // !defined(__APPLE__) && defined(PADDLE_WITH_NCCL)
#endif  // PADDLE_WITH_CUDA

#ifdef PADDLE_WITH_HIP
#include "paddle/phi/backends/dynload/miopen.h"
#include "paddle/phi/backends/dynload/rocblas.h"
#include "paddle/phi/backends/dynload/rocsparse.h"
#include "paddle/phi/backends/gpu/rocm/hip_graph.h"
#if !defined(__APPLE__) && defined(PADDLE_WITH_RCCL)
#include "paddle/phi/backends/dynload/rccl.h"
#endif  // !defined(__APPLE__) && defined(PADDLE_WITH_RCCL)
#endif  // PADDLE_WITH_HIP

// NOTE: The paddle framework should add WITH_EIGEN option to support compile
// without eigen.
#include "unsupported/Eigen/CXX11/Tensor"

#include "paddle/common/flags.h"
#include "paddle/phi/core/enforce.h"

COMMON_DECLARE_bool(use_default_stream);
COMMON_DECLARE_bool(cublas_allow_tf32);
COMMON_DECLARE_bool(use_legacy_gemm);
namespace phi {

namespace internal {

class EigenGpuStreamDevice : public Eigen::StreamInterface {
 public:
  EigenGpuStreamDevice()
      : stream_(nullptr),
        allocator_(nullptr),
        device_prop_(nullptr),
        scratch_(nullptr),
        semaphore_(nullptr),
        allocations_() {
    Eigen::initializeDeviceProp();
  }
  ~EigenGpuStreamDevice() override = default;

  void Reinitialize(gpuStream_t cuda_stream,
                    Allocator* allocator,
                    GPUPlace place) {
    stream_ = cuda_stream;
    place_ = place;
    allocator_ = allocator;
    device_prop_ = &Eigen::m_deviceProperties[place.device];
  }

  const gpuStream_t& stream() const override { return stream_; }

  const gpuDeviceProp& deviceProperties() const override {
    return *device_prop_;
  }

  void* allocate(size_t num_bytes) const override {
    if (UNLIKELY(num_bytes == 0)) {
      return nullptr;
    }
    auto buf = allocator_->Allocate(num_bytes);
    VLOG(4) << "Eigen allocated at " << buf->ptr() << " requested "
            << num_bytes;
    void* retv = buf->ptr();
    {
      std::lock_guard<std::mutex> lock(mtx_);
      allocations_.emplace(retv, std::move(buf));
    }
    return retv;
  }

  void deallocate(void* buffer) const override {
    if (LIKELY(buffer)) {
      std::lock_guard<std::mutex> lock(mtx_);
      allocations_.erase(buffer);
    }
  }

  void* scratchpad() const override {
    if (scratch_ == nullptr) {
      scratch_ = allocate(Eigen::kGpuScratchSize + sizeof(unsigned int));
    }
    return scratch_;
  }

  unsigned int* semaphore() const override {
    if (semaphore_ == nullptr) {
      char* scratch = static_cast<char*>(scratchpad()) + Eigen::kGpuScratchSize;
      semaphore_ = reinterpret_cast<unsigned int*>(scratch);
#ifdef PADDLE_WITH_HIP
      PADDLE_ENFORCE_GPU_SUCCESS(
          hipMemsetAsync(semaphore_, 0, sizeof(unsigned int), stream()));
#else
      PADDLE_ENFORCE_GPU_SUCCESS(
          cudaMemsetAsync(semaphore_, 0, sizeof(unsigned int), stream()));
#endif
    }
    return semaphore_;
  }

 private:
  GPUPlace place_;
  gpuStream_t stream_;                // not owned;
  Allocator* allocator_;              // not owned;
  const gpuDeviceProp* device_prop_;  // not owned;
  mutable void* scratch_;
  mutable unsigned int* semaphore_;
  mutable std::mutex mtx_;  // to protect allocations_
  mutable std::unordered_map<void*, Allocator::AllocationPtr> allocations_;
};

#ifdef PADDLE_WITH_HIP
static void StreamCallbackFunc(gpuStream_t stream,
                               gpuError_t status,
                               void* user_data)
#endif
#ifdef PADDLE_WITH_CUDA
    static void CUDART_CB StreamCallbackFunc(void* user_data)
#endif
{
  std::unique_ptr<std::function<void()>> func(
      reinterpret_cast<std::function<void()>*>(user_data));
  (*func)();
}

}  // namespace internal

void DnnWorkspaceHandle::RunFuncSync(
    const std::function<void(void*)>& cudnn_func,
    size_t required_workspace_bytes,
    bool use_cached_allocation) {
  bool need_realloc = required_workspace_bytes > WorkspaceSize();
  if (need_realloc && !use_cached_allocation) {
    void* workspace_ptr = nullptr;
    size_t size = ((required_workspace_bytes + 255) >> 8) << 8;
    std::lock_guard<std::mutex> guard(*mtx_);
#ifdef PADDLE_WITH_HIP
    auto status = hipMalloc(&workspace_ptr, size);
#else
    auto status = cudaMalloc(&workspace_ptr, size);
#endif
    if (status == gpuSuccess) {
      cudnn_func(workspace_ptr);
      phi::backends::gpu::GpuStreamSync(stream_);
#ifdef PADDLE_WITH_HIP
      PADDLE_ENFORCE_GPU_SUCCESS(hipFree(workspace_ptr));
#else
      PADDLE_ENFORCE_GPU_SUCCESS(cudaFree(workspace_ptr));
#endif
      return;
    }
  }

  RunFunc(cudnn_func, required_workspace_bytes);
  if (need_realloc) {
    // Release the workspace allocated in this running.
    ResetWorkspace();
  }
}

void DnnWorkspaceHandle::ResetWorkspace() { allocation_ = nullptr; }

void DnnWorkspaceHandle::ReallocWorkspace(size_t required_workspace_bytes) {
  if (required_workspace_bytes <= WorkspaceSize()) return;
  // reset allocation first before re-allocate to save memory
  allocation_.reset();
  allocation_ = allocator_->Allocate(required_workspace_bytes);
}

struct GPUContext::Impl {
  static bool IsStreamCapturing(gpuStream_t s) noexcept {
    if (backends::gpu::CUDAGraph::IsThisThreadCapturing()) return true;
#ifdef PADDLE_WITH_HIP
    hipStreamCaptureStatus st = hipStreamCaptureStatusNone;
    return hipStreamIsCapturing(s, &st) == hipSuccess &&
           st != hipStreamCaptureStatusNone;
#else
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(s, &st) == cudaSuccess &&
           st != cudaStreamCaptureStatusNone;
#endif
  }

  struct StreamResources {
    StreamResources() = default;
    StreamResources(gpuStream_t s,
                    int dev_id,
                    bool is_owned,
                    bool use_creators = false)
        : stream(s),
          device_id_(dev_id),
          owned_(is_owned),
          use_custom_creators_(use_creators) {}
    ~StreamResources() { Release(); }

    gpuStream_t stream{nullptr};
    int device_id_{-1};
    bool owned_{false};
    bool destroy_stream_on_release_{false};
    std::atomic<bool> use_custom_creators_{false};
    Eigen::GpuDevice* eigen_device_{nullptr};
    std::unique_ptr<internal::EigenGpuStreamDevice> eigen_stream_{nullptr};
    blasHandle_t blas_handle_{nullptr};
    blasHandle_t blas_tensor_core_handle_{nullptr};
    blasHandle_t blas_tf32_tensor_core_handle_{nullptr};
    void* cublas_workspace_{nullptr};
    size_t cublas_workspace_size_{0};
    void* cublaslt_workspace_{nullptr};
    size_t cublaslt_workspace_size_{0};
    std::vector<void*> retired_cublaslt_workspaces_;
    dnnHandle_t dnn_handle_{nullptr};
    solverHandle_t solver_handle_{nullptr};
    sparseHandle_t sparse_handle_{nullptr};

    std::once_flag flag_blas_;
    std::once_flag flag_cublas_workspace_;
    std::once_flag flag_dnn_;
    std::once_flag flag_solver_;
    std::once_flag flag_sparse_;
    std::once_flag flag_eigen_device_;

    mutable std::mutex blas_mtx_;
    mutable std::mutex blas_tensor_core_mtx_;
    mutable std::mutex blas_tf32_mtx_;
    mutable std::mutex sparse_mtx_;
    mutable std::mutex cublaslt_workspace_mtx_;

    std::atomic<bool> any_handle_initialized_{false};

    bool UseCreators() const noexcept {
      return use_custom_creators_.load(std::memory_order_acquire);
    }

    void Release() noexcept {
      if (!owned_ || device_id_ < 0) return;
      backends::gpu::NoThrowGPUDeviceGuard guard(device_id_);
      if (!guard.ok()) return;
      if (destroy_stream_on_release_ && stream != nullptr &&
          !IsStreamCapturing(stream)) {
#ifdef PADDLE_WITH_HIP
        (void)hipStreamSynchronize(stream);
#else
        (void)cudaStreamSynchronize(stream);
#endif
      }
      delete eigen_device_;
      eigen_device_ = nullptr;
      eigen_stream_.reset();
      auto free_dev = [](void*& ptr, size_t& sz) noexcept {
        if (ptr != nullptr) {
#ifdef PADDLE_WITH_HIP
          (void)hipFree(ptr);
#else
          (void)cudaFree(ptr);
#endif
          ptr = nullptr;
          sz = 0;
        }
      };
#ifndef PADDLE_WITH_HIP
      free_dev(cublas_workspace_, cublas_workspace_size_);
#endif
      free_dev(cublaslt_workspace_, cublaslt_workspace_size_);
      for (void* ws : retired_cublaslt_workspaces_) {
        size_t dummy = 0;
        free_dev(ws, dummy);
      }
      retired_cublaslt_workspaces_.clear();
      auto destroy_h = [](auto& h, auto fn) noexcept {
        if (h) {
          (void)fn(h);
          h = nullptr;
        }
      };
#ifdef PADDLE_WITH_HIP
      destroy_h(sparse_handle_, phi::dynload::rocsparse_destroy_handle);
      destroy_h(solver_handle_, phi::dynload::rocblas_destroy_handle);
      destroy_h(dnn_handle_, phi::dynload::miopenDestroy);
      destroy_h(blas_handle_, phi::dynload::rocblas_destroy_handle);
      destroy_h(blas_tensor_core_handle_, phi::dynload::rocblas_destroy_handle);
      destroy_h(blas_tf32_tensor_core_handle_,
                phi::dynload::rocblas_destroy_handle);
#else
      destroy_h(sparse_handle_, phi::dynload::cusparseDestroy);
      destroy_h(solver_handle_, phi::dynload::cusolverDnDestroy);
      destroy_h(dnn_handle_, phi::dynload::cudnnDestroy);
      destroy_h(blas_handle_, phi::dynload::cublasDestroy);
      destroy_h(blas_tensor_core_handle_, phi::dynload::cublasDestroy);
      destroy_h(blas_tf32_tensor_core_handle_, phi::dynload::cublasDestroy);
#endif
      if (destroy_stream_on_release_ && stream != nullptr) {
#ifdef PADDLE_WITH_HIP
        (void)hipStreamDestroy(stream);
#elif defined(PADDLE_WITH_CUDA)
        paddle::memory::allocation::AllocatorFacade::OnStreamDestroy(
            GPUPlace(device_id_), stream);
        (void)cudaStreamDestroy(stream);
#endif
        stream = nullptr;
        destroy_stream_on_release_ = false;
      }
    }
  };

  using ResPtr = std::shared_ptr<StreamResources>;
#if defined(__cpp_lib_atomic_shared_ptr) && \
    __cpp_lib_atomic_shared_ptr >= 201711L
  using AtomicResPtr = std::atomic<ResPtr>;
  static ResPtr AtomicLoad(const AtomicResPtr& p) {
    return p.load(std::memory_order_acquire);
  }
  static void AtomicStore(AtomicResPtr* p, ResPtr v) {
    p->store(std::move(v), std::memory_order_release);
  }
#else
  using AtomicResPtr = ResPtr;
  static ResPtr AtomicLoad(const AtomicResPtr& p) {
    return std::atomic_load_explicit(&p, std::memory_order_acquire);
  }
  static void AtomicStore(AtomicResPtr* p, ResPtr v) {
    std::atomic_store_explicit(p, std::move(v), std::memory_order_release);
  }
#endif

  ResPtr LoadActive() const { return AtomicLoad(active_); }
  void StoreActive(ResPtr res) { AtomicStore(&active_, std::move(res)); }
  ResPtr LoadPrimary() const { return AtomicLoad(primary_); }
  void StorePrimary(ResPtr res) { AtomicStore(&primary_, std::move(res)); }

  ResPtr BindPrimaryStream(gpuStream_t s) {
    std::lock_guard<std::mutex> lock(stream_resources_mtx_);
    auto pri = LoadPrimary();
    primary_stream_ = s;
    primary_stream_set_ = true;
    pri->stream = s;
    pri->owned_ = true;
    StoreActive(pri);
    return pri;
  }

  void Init() {
    owned_ = true;
    backends::gpu::GPUDeviceGuard guard(place_.device);
    phi::InitGpuProperties(place_,
                           &compute_capability_,
                           &runtime_version_,
                           &driver_version_,
                           &multi_process_,
                           &max_threads_per_mp_,
                           &max_threads_per_block_,
                           &max_grid_dim_size_);
    stream_ = new CUDAStream(place_);
    auto pri = BindPrimaryStream(stream_->raw_stream());
    std::call_once(pri->flag_eigen_device_, [&]() {
      gpuStream_t target_stream = ClaimStreamForHandleInit(pri.get());
      InitEigenDeviceFor(pri.get(), target_stream);
    });
    InitDnnWorkspace();
  }

  void PartialInitWithoutAllocator(int stream_priority) {
    owned_ = true;
    stream_owned_ = true;
    backends::gpu::GPUDeviceGuard guard(place_.device);
    phi::InitGpuProperties(place_,
                           &compute_capability_,
                           &runtime_version_,
                           &driver_version_,
                           &multi_process_,
                           &max_threads_per_mp_,
                           &max_threads_per_block_,
                           &max_grid_dim_size_);
    stream_ = new CUDAStream(place_, stream_priority);
    BindPrimaryStream(stream_->raw_stream());
  }

  void PartialInitWithAllocator() {
    owned_ = true;
    stream_owned_ = true;
    {
      std::lock_guard<std::mutex> lock(stream_resources_mtx_);
      LoadPrimary()->owned_ = true;
    }
    backends::gpu::GPUDeviceGuard guard(place_.device);
    InitDnnWorkspace();
  }

  explicit Impl(const GPUPlace& place) : place_(place) {
    auto init_pri = std::make_shared<StreamResources>(nullptr,
                                                      place_.GetDeviceId(),
                                                      /*is_owned=*/false,
                                                      /*use_creators=*/true);
    StorePrimary(init_pri);
    StoreActive(std::move(init_pri));
  }

  ~Impl() {
    destroying_.store(true, std::memory_order_release);
    auto pri = LoadPrimary();
    StoreActive(pri);
    if (owned_) {
      std::unordered_map<gpuStream_t, ResPtr> secondary;
      {
        std::lock_guard<std::mutex> lock(stream_resources_mtx_);
        secondary.swap(stream_resources_);
      }
      secondary.clear();
      DestroyInternalWorkspace();
      pri->Release();
#if defined(PADDLE_WITH_NCCL) || defined(PADDLE_WITH_RCCL)
      if (nccl_comm_) {
        // NOTE(liyurui): It is not recommend calling CUDA runtime API
        // in destructor. Since we can not ensure the release order of
        // static object, calling ncclCommDestroy in static object destructor
        // is a undefined behavior, CUDA driver may be already unloaded
        // from process.
        // If you really need to release the resource of nccl_comm,
        // try to get the nccl_comm out and use ncclCommDestroy outside.
      }
#endif
      if (blaslt_handle_) {
        backends::gpu::NoThrowGPUDeviceGuard guard(place_.GetDeviceId());
        if (guard.ok()) {
          phi::DestroyBlasLtHandle(blaslt_handle_);
          blaslt_handle_ = nullptr;
        }
      }
    }
    if (stream_owned_ && stream_) {
      delete stream_;
      stream_ = nullptr;
    }
  }

  const Place& GetPlace() const { return place_; }

  bool IsTensorCoreAvailable() const {
    auto res = LoadActive();
    auto pri = LoadPrimary();
    return (res != nullptr && res->blas_tensor_core_handle_ != nullptr) ||
           (pri != nullptr && pri->blas_tensor_core_handle_ != nullptr);
  }

  // Returns the cublas workspace size matching PyTorch's behavior
  // for different GPU architectures.
  // SM 9.x and later: 32 MiB, others: ~8.125 MiB.
  static size_t GetCublasWorkspaceSize(int compute_capability) {
    int major = compute_capability / 10;
    if (major >= 9) {
      return 4096 * 8 * 1024;  // 32 MiB
    }
    return 4096 * 1024 * 2 + 16 * 1024 * 8;  // ~8.125 MiB
  }

  gpuStream_t TargetStreamFor(const StreamResources* res) const {
    if (!owned_ && res == LoadPrimary().get()) {
      return stream();
    }
    return res->stream;
  }

  gpuStream_t ClaimStreamForHandleInit(StreamResources* res) {
    std::lock_guard<std::mutex> lock(stream_resources_mtx_);
    res->any_handle_initialized_.store(true, std::memory_order_release);
    return TargetStreamFor(res);
  }

  void InitCublasWorkspace(StreamResources* res) {
#if defined(PADDLE_WITH_CUDA) && !defined(_WIN32)
    std::call_once(res->flag_cublas_workspace_, [&]() {
      backends::gpu::GPUDeviceGuard guard(place_.device);
      size_t workspace_size = GetCublasWorkspaceSize(compute_capability_);
      PADDLE_ENFORCE_GPU_SUCCESS(
          cudaMalloc(&res->cublas_workspace_, workspace_size));
      res->cublas_workspace_size_ = workspace_size;
    });
#else
    (void)res;
#endif
  }

  void SetCublasWorkspace(StreamResources* res, blasHandle_t handle) {
#if defined(PADDLE_WITH_CUDA) && !defined(_WIN32)
    // cublasSetWorkspace requires cuBLAS >= 11.4 (CUDA >= 11.4).
    // The dynload wrapper does not check for null, so we must verify
    // the symbol exists before calling to avoid a null-function-pointer
    // segfault on older CUDA versions.
    InitCublasWorkspace(res);
    PADDLE_RETRY_CUDA_SUCCESS(phi::dynload::cublasSetWorkspace(
        handle, res->cublas_workspace_, res->cublas_workspace_size_));
#else
    (void)res;
    (void)handle;
#endif
  }

  // Persistent per-stream cublasLt workspace: grow-only, freed in Release().
  std::pair<void*, size_t> GetCublasLtWorkspace(size_t required_size) {
#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
#ifdef PADDLE_WITH_CUDA
    if (compute_capability_ / 10 >= 9) {
      required_size =
          std::max(required_size, GetCublasWorkspaceSize(compute_capability_));
    }
#endif
    auto res = LoadActive();
    std::lock_guard<std::mutex> guard(res->cublaslt_workspace_mtx_);
    if (res->cublaslt_workspace_size_ >= required_size &&
        res->cublaslt_workspace_) {
      return {res->cublaslt_workspace_, res->cublaslt_workspace_size_};
    }
    backends::gpu::GPUDeviceGuard dev_guard(place_.device);
    gpuStream_t sync_stream = ClaimStreamForHandleInit(res.get());
    if (res->cublaslt_workspace_) {
      if (IsStreamCapturing(sync_stream)) {
        res->retired_cublaslt_workspaces_.push_back(res->cublaslt_workspace_);
      } else {
#ifdef PADDLE_WITH_HIP
        PADDLE_ENFORCE_GPU_SUCCESS(hipStreamSynchronize(sync_stream));
        hipFree(res->cublaslt_workspace_);
#else
        PADDLE_ENFORCE_GPU_SUCCESS(cudaStreamSynchronize(sync_stream));
        cudaFree(res->cublaslt_workspace_);
#endif
      }
      res->cublaslt_workspace_ = nullptr;
      res->cublaslt_workspace_size_ = 0;
    }
#ifdef PADDLE_WITH_HIP
    PADDLE_ENFORCE_GPU_SUCCESS(
        hipMalloc(&res->cublaslt_workspace_, required_size));
#else
    PADDLE_ENFORCE_GPU_SUCCESS(
        cudaMalloc(&res->cublaslt_workspace_, required_size));
#endif
    res->cublaslt_workspace_size_ = required_size;
    return {res->cublaslt_workspace_, res->cublaslt_workspace_size_};
#else
    return {nullptr, 0};
#endif
  }

  void InitDnnWorkspace() {
    PADDLE_ENFORCE_NOT_NULL(allocator_,
                            common::errors::InvalidArgument(
                                "The device allocator for GPU context is "
                                "nullptr. It must not be null."));
    workspace_ = new DnnWorkspaceHandle(allocator_, stream());
  }

  void DestroyInternalWorkspace() {
    if (owned_ && workspace_ != nullptr) {
      delete workspace_;
      workspace_ = nullptr;
    }
  }

  // TODO(wilber): The return type is a pointer, to be modified later.
  // DnnWorkspaceHandle* GetDnnWorkspace() {
  //   PD_CHECK(workspace_ != nullptr, "the gpu cudnn workspace is nullptr.");
  //   return workspace_;
  // }
  DnnWorkspaceHandle GetDnnWorkspace() {
    PADDLE_ENFORCE_NOT_NULL(allocator_,
                            common::errors::InvalidArgument(
                                "The device allocator for GPU context is "
                                "nullptr. It must not be null."));
    return DnnWorkspaceHandle(allocator_, stream());
  }

  void SwitchActiveStreamResources(gpuStream_t s) {
    std::lock_guard<std::mutex> lock(stream_resources_mtx_);
    if (primary_stream_set_ && s == primary_stream_) {
      StoreActive(LoadPrimary());
      return;
    }
    auto& entry = stream_resources_[s];
    if (!entry) {
      entry = std::make_shared<StreamResources>(
          s, place_.GetDeviceId(), /*is_owned=*/true);
    }
    StoreActive(entry);
  }

  bool ReleaseStreamResources(gpuStream_t s, bool destroy_stream = false) {
    if (destroying_.load(std::memory_order_acquire) || !owned_) return false;
    ResPtr to_release;
    {
      std::lock_guard<std::mutex> lock(stream_resources_mtx_);
      if (primary_stream_set_ && s == primary_stream_) return false;
      auto it = stream_resources_.find(s);
      if (it == stream_resources_.end()) return false;
      to_release = std::move(it->second);
      stream_resources_.erase(it);
      if (LoadActive() == to_release) StoreActive(LoadPrimary());
      if (destroy_stream) to_release->destroy_stream_on_release_ = true;
    }
    return true;
  }

  void SetStream(gpuStream_t s) {
    if (stream_ == nullptr) {
      auto st = Stream(reinterpret_cast<StreamId>(s));
      stream_ = new CUDAStream(place_, st);
      stream_owned_ = true;
    }
    stream_->set_raw_stream(s);
    if (!owned_) {
      std::lock_guard<std::mutex> lock(stream_resources_mtx_);
      auto pri = LoadPrimary();
      pri->stream = s;
      StoreActive(std::move(pri));
      return;
    }
    {
      std::lock_guard<std::mutex> lock(stream_resources_mtx_);
      auto pri = LoadPrimary();
      if (!primary_stream_set_ ||
          (!pri->any_handle_initialized_.load(std::memory_order_acquire) &&
           stream_resources_.empty())) {
        primary_stream_ = s;
        primary_stream_set_ = true;
        pri->stream = s;
        StoreActive(std::move(pri));
        return;
      }
    }
    SwitchActiveStreamResources(s);
  }

  void SetCUDAStream(CUDAStream* s, bool clear = true) {
    PADDLE_ENFORCE_NOT_NULL(
        s,
        common::errors::InvalidArgument(
            "The CUDAStream passed to SetCUDAStream must not be null."));
    if (s == stream_) return;
    CUDAStream* old_stream = nullptr;
    const bool replaced_owned = (clear && stream_owned_ && stream_);
    if (replaced_owned) {
      PADDLE_ENFORCE_NE(
          stream_->raw_stream(),
          s->raw_stream(),
          common::errors::InvalidArgument(
              "Cannot clear owned CUDAStream aliasing the same raw stream."));
      old_stream = stream_;
    }
    stream_owned_ = false;
    stream_ = s;
    const gpuStream_t raw = s->raw_stream();
    if (!owned_) {
      {
        std::lock_guard<std::mutex> lock(stream_resources_mtx_);
        auto pri = LoadPrimary();
        pri->stream = raw;
        StoreActive(std::move(pri));
      }
      delete old_stream;
      return;
    }
    bool handled = false;
    {
      std::lock_guard<std::mutex> lock(stream_resources_mtx_);
      auto pri = LoadPrimary();
      const gpuStream_t old_raw =
          old_stream ? old_stream->raw_stream() : nullptr;
      if (!primary_stream_set_ ||
          (replaced_owned &&
           !pri->any_handle_initialized_.load(std::memory_order_acquire) &&
           stream_resources_.empty())) {
        primary_stream_ = raw;
        primary_stream_set_ = true;
        pri->stream = raw;
        StoreActive(std::move(pri));
        handled = true;
      } else if (replaced_owned && old_raw == primary_stream_) {
        ResPtr new_pri;
        auto it = stream_resources_.find(raw);
        if (it != stream_resources_.end()) {
          new_pri = std::move(it->second);
          stream_resources_.erase(it);
        } else {
          new_pri = std::make_shared<StreamResources>(
              raw, place_.GetDeviceId(), /*is_owned=*/true);
        }
        pri->use_custom_creators_.store(false, std::memory_order_release);
        stream_resources_[old_raw] = std::move(pri);
        primary_stream_ = raw;
        StorePrimary(new_pri);
        StoreActive(std::move(new_pri));
        handled = true;
      }
    }
    if (!handled) SwitchActiveStreamResources(raw);
    if (old_stream != nullptr) {
      const gpuStream_t old_raw = old_stream->raw_stream();
      delete old_stream;
      ReleaseStreamResources(old_raw, /*destroy_stream=*/false);
    }
  }

  gpuStream_t stream() const {
    auto s = stream_->raw_stream();
    if (!FLAGS_use_default_stream) {
      PADDLE_ENFORCE_NOT_NULL(
          s,
          common::errors::InvalidArgument(
              "The GPU stream is nullptr. It must not be null."));
    }
    return s;
  }

  gpuStream_t raw_stream_noexcept() const noexcept {
    return stream_ ? stream_->raw_stream() : nullptr;
  }

  CUDAStream* cuda_stream() const {
    PADDLE_ENFORCE_NOT_NULL(
        stream_,
        common::errors::InvalidArgument(
            "The GPU stream is nullptr. It must not be null."));
    return stream_;
  }

  CUDAStream* cuda_stream_or_null() const noexcept { return stream_; }

  void InitEigenDeviceFor(StreamResources* res, gpuStream_t target_stream) {
    PADDLE_ENFORCE_NOT_NULL(
        allocator_,
        common::errors::InvalidArgument(
            "The allocator for eigen device is nullptr. It must not be null."));
    res->eigen_stream_ = std::make_unique<internal::EigenGpuStreamDevice>();
    res->eigen_stream_->Reinitialize(target_stream, allocator_, place_);
    res->eigen_device_ = new Eigen::GpuDevice(res->eigen_stream_.get());
  }

  void SetEigenDevice(Eigen::GpuDevice* device) {
    LoadPrimary()->eigen_device_ = device;
  }

  void SetEigenDevice(std::function<Eigen::GpuDevice*()>&& creator) {
    eigen_device_creator_ = std::move(creator);
  }

  Eigen::GpuDevice* eigen_device() {
    auto res = LoadActive();
    std::call_once(res->flag_eigen_device_, [&]() {
      gpuStream_t target_stream = ClaimStreamForHandleInit(res.get());
      if (!res->eigen_device_) {
        if (!res->UseCreators() || !eigen_device_creator_)
          InitEigenDeviceFor(res.get(), target_stream);
        else
          res->eigen_device_ = eigen_device_creator_();
      }
    });
    PADDLE_ENFORCE_NOT_NULL(
        res->eigen_device_,
        common::errors::InvalidArgument(
            "The GPU eigen_device is nullptr. It must not be null."));
    return res->eigen_device_;
  }

  void EnsureBlasHandles(StreamResources* res) {
    std::call_once(res->flag_blas_, [&]() {
      backends::gpu::GPUDeviceGuard guard(place_.device);
      gpuStream_t target_stream = ClaimStreamForHandleInit(res);
      const bool use_creators = res->UseCreators();
      if (!res->blas_handle_) {
        if (!use_creators || !blas_handle_creator_) {
          phi::InitBlasHandle(&res->blas_handle_, target_stream);
        } else {
          res->blas_handle_ = blas_handle_creator_();
        }
      }
#ifdef PADDLE_WITH_CUDA
      if (!res->blas_tensor_core_handle_) {
        if (!use_creators || !blas_tensor_core_handle_creator_) {
          phi::InitBlasHandle(&res->blas_tensor_core_handle_, target_stream);
        } else {
          res->blas_tensor_core_handle_ = blas_tensor_core_handle_creator_();
        }
        PADDLE_RETRY_CUDA_SUCCESS(phi::dynload::cublasSetMathMode(
            res->blas_tensor_core_handle_, CUBLAS_TENSOR_OP_MATH));
      }
      if (!res->blas_tf32_tensor_core_handle_) {
        if (!use_creators || !blas_tf32_tensor_core_handle_creator_) {
          phi::InitBlasHandle(&res->blas_tf32_tensor_core_handle_,
                              target_stream);
        } else {
          res->blas_tf32_tensor_core_handle_ =
              blas_tf32_tensor_core_handle_creator_();
        }
        cublasMath_t tf32_mode = FLAGS_cublas_allow_tf32
                                     ? CUBLAS_TF32_TENSOR_OP_MATH
                                     : CUBLAS_DEFAULT_MATH;
        PADDLE_RETRY_CUDA_SUCCESS(phi::dynload::cublasSetMathMode(
            res->blas_tf32_tensor_core_handle_, tf32_mode));
      }
#endif
#if defined(PADDLE_WITH_CUDA) && !defined(_WIN32)
      if (!FLAGS_use_legacy_gemm) {
        if (res->blas_handle_) SetCublasWorkspace(res, res->blas_handle_);
        if (res->blas_tensor_core_handle_)
          SetCublasWorkspace(res, res->blas_tensor_core_handle_);
        if (res->blas_tf32_tensor_core_handle_)
          SetCublasWorkspace(res, res->blas_tf32_tensor_core_handle_);
      }
#endif
    });
  }

  blasHandle_t GetBlasHandle() {
    auto res = LoadActive();
    EnsureBlasHandles(res.get());
    PADDLE_ENFORCE_NOT_NULL(
        res->blas_handle_,
        common::errors::InvalidArgument(
            "The GPU blas handle is nullptr. It must not be null."));
    return res->blas_handle_;
  }

  void SetBlasHandle(blasHandle_t blas) { LoadPrimary()->blas_handle_ = blas; }

  void SetBlasHandle(std::function<blasHandle_t()>&& handle_creator) {
    blas_handle_creator_ = std::move(handle_creator);
  }

  void SetBlasTensorCoreHandle(blasHandle_t handle) {
    LoadPrimary()->blas_tensor_core_handle_ = handle;
  }

  void SetBlasTensorCoreHandle(std::function<blasHandle_t()>&& handle_creator) {
    blas_tensor_core_handle_creator_ = std::move(handle_creator);
  }

  void SetBlasTF32Handle(blasHandle_t handle) {
    LoadPrimary()->blas_tf32_tensor_core_handle_ = handle;
  }

  void SetBlasTF32Handle(std::function<blasHandle_t()>&& handle_creator) {
    blas_tf32_tensor_core_handle_creator_ = std::move(handle_creator);
  }

  void SetBlasLtHandle(blasLtHandle_t blaslt) { blaslt_handle_ = blaslt; }

  void SetBlasLtHandle(std::function<blasLtHandle_t()>&& handle_creator) {
    blaslt_handle_creator_ = std::move(handle_creator);
  }

  blasLtHandle_t GetBlasLtHandle() {
    std::call_once(flag_blaslt_, [&]() {
      if (!blaslt_handle_) {
        if (!blaslt_handle_creator_)
          phi::InitBlasLtHandle(&blaslt_handle_);
        else
          blaslt_handle_ = blaslt_handle_creator_();
      }
    });
    PADDLE_ENFORCE_NOT_NULL(
        blaslt_handle_,
        common::errors::InvalidArgument(
            "The GPU blasLt handle is nullptr. It must not be null."));
    return blaslt_handle_;
  }

  dnnHandle_t GetDnnHandle() {
    auto res = LoadActive();
    std::call_once(res->flag_dnn_, [&]() {
      backends::gpu::GPUDeviceGuard guard(place_.device);
      gpuStream_t target_stream = ClaimStreamForHandleInit(res.get());
      if (!res->dnn_handle_) {
        if (!res->UseCreators() || !dnn_handle_creator_) {
          phi::InitDnnHandle(&res->dnn_handle_, target_stream, place_);
        } else {
          res->dnn_handle_ = dnn_handle_creator_();
        }
      }
    });
    PADDLE_ENFORCE_NOT_NULL(
        res->dnn_handle_,
        common::errors::InvalidArgument(
            "The GPU dnn handle is nullptr. It must not be null."));
    return res->dnn_handle_;
  }

  void SetDnnHandle(dnnHandle_t handle) { LoadPrimary()->dnn_handle_ = handle; }

  void SetDnnHandle(std::function<dnnHandle_t()>&& handle_creator) {
    dnn_handle_creator_ = std::move(handle_creator);
  }

  solverHandle_t GetSolverHandle() {
    auto res = LoadActive();
    std::call_once(res->flag_solver_, [&]() {
      backends::gpu::GPUDeviceGuard guard(place_.device);
      gpuStream_t target_stream = ClaimStreamForHandleInit(res.get());
      if (!res->solver_handle_) {
        if (!res->UseCreators() || !solver_handle_creator_) {
          phi::InitSolverHandle(&res->solver_handle_, target_stream);
        } else {
          res->solver_handle_ = solver_handle_creator_();
        }
      }
    });
    PADDLE_ENFORCE_NOT_NULL(
        res->solver_handle_,
        common::errors::InvalidArgument(
            "The GPU solver handle is nullptr. It must not be null."));
    return res->solver_handle_;
  }

  void SetSolverHandle(solverHandle_t handle) {
    LoadPrimary()->solver_handle_ = handle;
  }

  void SetSolverHandle(std::function<solverHandle_t()>&& handle_creator) {
    solver_handle_creator_ = std::move(handle_creator);
  }

  void EnsureSparseHandle(StreamResources* res) {
    std::call_once(res->flag_sparse_, [&]() {
      backends::gpu::GPUDeviceGuard guard(place_.device);
      gpuStream_t target_stream = ClaimStreamForHandleInit(res);
      if (!res->sparse_handle_) {
        if (!res->UseCreators() || !sparse_handle_creator_) {
          phi::InitSparseHandle(&res->sparse_handle_, target_stream);
        } else {
          res->sparse_handle_ = sparse_handle_creator_();
        }
      }
    });
    PADDLE_ENFORCE_NOT_NULL(
        res->sparse_handle_,
        common::errors::InvalidArgument(
            "The GPU sparse handle is nullptr. It must not be null."));
  }

  sparseHandle_t GetSparseHandle() {
    auto res = LoadActive();
    EnsureSparseHandle(res.get());
    return res->sparse_handle_;
  }

  void SetSparseHandle(sparseHandle_t handle) {
    LoadPrimary()->sparse_handle_ = handle;
  }

  void SetSparseHandle(std::function<sparseHandle_t()>&& handle_creator) {
    sparse_handle_creator_ = std::move(handle_creator);
  }

  void Wait() const {
#ifdef PADDLE_WITH_HIP
    hipError_t e_sync = hipSuccess;
#if !defined(_WIN32)
    e_sync = hipStreamSynchronize(stream());
#else
    while (e_sync = hipStreamQuery(stream())) {
      if (e_sync == hipErrorNotReady) continue;
      break;
    }
#endif  // !defined(_WIN32)
#else   // PADDLE_WITH_HIP
    cudaError_t e_sync = cudaSuccess;
#if !defined(_WIN32)
    e_sync = cudaStreamSynchronize(stream());
#else
    while (e_sync = cudaStreamQuery(stream())) {
      if (e_sync == cudaErrorNotReady) continue;
      break;
    }
#endif  // !defined(_WIN32)
#endif  // PADDLE_WITH_HIP

    PADDLE_ENFORCE_GPU_SUCCESS(e_sync);
  }

  void WaitEvent(gpuEvent_t ev) const {
#ifdef PADDLE_WITH_HIP
    PADDLE_ENFORCE_GPU_SUCCESS(hipStreamWaitEvent(stream(), ev, 0));
#else
    PADDLE_ENFORCE_GPU_SUCCESS(cudaStreamWaitEvent(stream(), ev, 0));
#endif
  }

  ncclComm_t GetNcclComm() const {
#if defined(PADDLE_WITH_NCCL) || defined(PADDLE_WITH_RCCL)
    // PD_CHECK(nccl_comm_ != nullptr, "the gpu nccl_comm is nullptr.");
    return nccl_comm_;
#endif
    return nullptr;
  }

  void SetNcclComm(ncclComm_t comm) {
#if defined(PADDLE_WITH_NCCL) || defined(PADDLE_WITH_RCCL)
    nccl_comm_ = comm;
#endif
  }

  // Runs one cuBLAS call and, on failure, reports the driver memory state.
  // cuBLAS loads kernel modules and allocates driver memory lazily at call
  // time, so a failure here is often caused by the driver being out of free
  // memory rather than by an invalid argument. Keeping the free driver memory
  // in the log makes that distinction visible.
  inline void InvokeBlas(const char* tag,
                         blasHandle_t handle,
                         const std::function<void(blasHandle_t)>& callback) {
    try {
      callback(handle);
    } catch (...) {
      size_t free_bytes = 0;
      size_t total_bytes = 0;
      cudaError_t info = cudaMemGetInfo(&free_bytes, &total_bytes);
      LOG(ERROR) << "cuBLAS call failed in " << tag
                 << ": device=" << place_.device << " handle=" << handle
                 << " driver_free=" << free_bytes
                 << " driver_total=" << total_bytes
                 << " mem_info_err=" << static_cast<int>(info);
      throw;
    }
  }

  inline void CublasCall(const std::function<void(blasHandle_t)>& callback) {
    auto res = LoadActive();
    EnsureBlasHandles(res.get());
    if (res->blas_tf32_tensor_core_handle_ && FLAGS_cublas_allow_tf32) {
      std::lock_guard<std::mutex> guard(res->blas_tf32_mtx_);
      InvokeBlas(
          "CublasCall(tf32)", res->blas_tf32_tensor_core_handle_, callback);
    } else {
      std::lock_guard<std::mutex> guard(res->blas_mtx_);
      InvokeBlas("CublasCall", res->blas_handle_, callback);
    }
  }

  inline void TensorCoreCublasCallIfAvailable(
      const std::function<void(blasHandle_t)>& callback) {
    auto res = LoadActive();
    EnsureBlasHandles(res.get());
    if (res->blas_tensor_core_handle_ != nullptr) {
      std::lock_guard<std::mutex> guard(res->blas_tensor_core_mtx_);
      InvokeBlas("TensorCoreCublasCallIfAvailable",
                 res->blas_tensor_core_handle_,
                 callback);
    } else {
      std::lock_guard<std::mutex> guard(res->blas_mtx_);
      InvokeBlas(
          "TensorCoreCublasCallIfAvailable(blas)", res->blas_handle_, callback);
    }
  }

  inline void CusparseCall(
      const std::function<void(sparseHandle_t)>& callback) {
    auto res = LoadActive();
    EnsureSparseHandle(res.get());
    std::lock_guard<std::mutex> guard(res->sparse_mtx_);
    callback(res->sparse_handle_);
  }

  void RecordEvent(gpuEvent_t ev, const std::function<void()>& callback) const {
    callback();
    RecordEvent(ev);
  }

  void RecordEvent(gpuEvent_t ev) const {
#ifdef PADDLE_WITH_HIP
    PADDLE_ENFORCE_GPU_SUCCESS(hipEventRecord(ev, stream()));
#else
    PADDLE_ENFORCE_GPU_SUCCESS(cudaEventRecord(ev, stream()));
#endif
  }

  void AddStreamCallback(const std::function<void()>& callback) const {
    // NOTE(zhiqiu): better use threadpool here, otherwise "std::async" may
    // launch too many threads and result in thread oversubscription.
    auto* callback_func = new std::function<void()>(callback);
    auto* func = new std::function<void()>([this, callback_func] {
      std::lock_guard<std::mutex> lock(stream_call_back_mtx_);
      VLOG(4) << "Stream callback";
      last_future_ = std::async(std::launch::async, [callback_func]() {
        std::unique_ptr<std::function<void()>> releaser(callback_func);
        (*callback_func)();
      });
    });

#ifdef PADDLE_WITH_HIP
    PADDLE_ENFORCE_GPU_SUCCESS(
        hipStreamAddCallback(stream(), internal::StreamCallbackFunc, func, 0));
#endif
#ifdef PADDLE_WITH_CUDA
    PADDLE_ENFORCE_GPU_SUCCESS(
        cudaLaunchHostFunc(stream(), internal::StreamCallbackFunc, func));
#endif
  }

  void WaitStreamCallback() const {
#if defined(PADDLE_WITH_HIP) || defined(PADDLE_WITH_CUDA)
    phi::backends::gpu::GpuStreamSync(stream());
#endif
    {
      std::lock_guard<std::mutex> lock(stream_call_back_mtx_);
      if (last_future_.valid()) {
        last_future_.wait();
      }
    }
  }

  bool HasDnnAttr(const std::string& attr_name) const {
    return dnn_attrs_.count(attr_name) != 0UL;
  }

  const Attribute& GetDnnAttr(const std::string& attr_name) const {
    auto iter = dnn_attrs_.find(attr_name);
    PADDLE_ENFORCE_NE(
        iter,
        dnn_attrs_.end(),
        common::errors::NotFound("Attribute `%s` is not found in GPUContext.",
                                 attr_name));
    return iter->second;
  }

  void SetDnnAttr(const std::string& attr_name, Attribute attr) {
    dnn_attrs_[attr_name] = attr;
  }

  void ClearDnnAttr() { dnn_attrs_.clear(); }

  // use one flag for all handles?
  // they should be accessed consistently
  bool owned_{false};
  bool stream_owned_{false};
  Place place_;
  int compute_capability_ = 0;
  int runtime_version_ = 0;
  int driver_version_ = 0;
  int multi_process_ = 0;
  int max_threads_per_mp_ = 0;
  int max_threads_per_block_ = 0;
  std::array<unsigned int, 3> max_grid_dim_size_;

  CUDAStream* stream_{nullptr};
  gpuStream_t primary_stream_{nullptr};
  bool primary_stream_set_{false};
  std::atomic<bool> destroying_{false};

  AtomicResPtr primary_;
  AtomicResPtr active_;
  mutable std::mutex stream_resources_mtx_;
  std::unordered_map<gpuStream_t, ResPtr> stream_resources_;

  std::function<Eigen::GpuDevice*()> eigen_device_creator_{nullptr};
  std::function<blasHandle_t()> blas_handle_creator_{nullptr};
  std::function<blasHandle_t()> blas_tensor_core_handle_creator_{nullptr};
  std::function<blasHandle_t()> blas_tf32_tensor_core_handle_creator_{nullptr};
  blasLtHandle_t blaslt_handle_{nullptr};
  std::function<blasLtHandle_t()> blaslt_handle_creator_{nullptr};
  std::function<dnnHandle_t()> dnn_handle_creator_{nullptr};
  std::function<solverHandle_t()> solver_handle_creator_{nullptr};
  std::function<sparseHandle_t()> sparse_handle_creator_{nullptr};
  DnnWorkspaceHandle* workspace_{nullptr};

  std::once_flag flag_blaslt_;

#if defined(PADDLE_WITH_NCCL) || defined(PADDLE_WITH_RCCL)
  // NCCL communicator (single process version) for NCCL collective operations.
  // NCCL collective operations provides fast collectives over multiple GPUs
  // both within and across nodes.
  // But, this collectives is used for collectives over multiple GPUs within
  // nodes.

  // NOTE: Distributed communicator, distributed framework manages its
  // resources.
  ncclComm_t nccl_comm_{nullptr};
#endif

  mutable std::mutex stream_call_back_mtx_;
  mutable std::future<void> last_future_;

  Allocator* allocator_{nullptr};  // external resource.

  // Holds some attributes only used by the gpudnn kernel calculation
  // Because DeviceContext is a global singleton, you need to ensure thread
  // safety, use the thread_local variable
  static thread_local AttributeMap dnn_attrs_;
};

thread_local AttributeMap GPUContext::Impl::dnn_attrs_ = {};

GPUContext::GPUContext(GPUContext&&) = default;  // NOLINT

GPUContext& GPUContext::operator=(GPUContext&&) = default;  // NOLINT

GPUContext::GPUContext(const GPUPlace& place, bool init, int stream_priority)
    : DeviceContext(), impl_(std::make_unique<Impl>(place)) {
  if (init) {
    impl_->PartialInitWithoutAllocator(stream_priority);
  }
}

GPUContext::~GPUContext() = default;

const Place& GPUContext::GetPlace() const { return impl_->GetPlace(); }

gpuStream_t GPUContext::stream() const { return impl_->stream(); }

gpuStream_t GPUContext::raw_stream_noexcept() const noexcept {
  return impl_ ? impl_->raw_stream_noexcept() : nullptr;
}

bool GPUContext::ReleaseStreamResources(gpuStream_t stream,
                                        bool destroy_stream) {
  return impl_ ? impl_->ReleaseStreamResources(stream, destroy_stream) : false;
}

CUDAStream* GPUContext::cuda_stream() const { return impl_->cuda_stream(); }

CUDAStream* GPUContext::cuda_stream_or_null() const noexcept {
  return impl_ ? impl_->cuda_stream_or_null() : nullptr;
}

dnnHandle_t GPUContext::cudnn_handle() const { return impl_->GetDnnHandle(); }

blasHandle_t GPUContext::cublas_handle() const {
  return impl_->GetBlasHandle();
}

blasLtHandle_t GPUContext::cublaslt_handle() const {
  return impl_->GetBlasLtHandle();
}

std::pair<void*, size_t> GPUContext::cublaslt_workspace(
    size_t required_size) const {
  return impl_->GetCublasLtWorkspace(required_size);
}

solverHandle_t GPUContext::cusolver_dn_handle() const {
  return impl_->GetSolverHandle();
}

sparseHandle_t GPUContext::cusparse_handle() const {
  return impl_->GetSparseHandle();
}

void GPUContext::Wait() const { impl_->Wait(); }

void GPUContext::WaitEvent(gpuEvent_t ev) const { impl_->WaitEvent(ev); }

bool GPUContext::tensor_core_available() const {
  return impl_->IsTensorCoreAvailable();
}

int GPUContext::GetComputeCapability() const {
  return impl_->compute_capability_;
}

int GPUContext::GetMaxPhysicalThreadCount() const {
  return impl_->multi_process_ * impl_->max_threads_per_mp_;
}

int GPUContext::GetSMCount() const { return impl_->multi_process_; }

int GPUContext::GetMaxThreadsPerBlock() const {
  return impl_->max_threads_per_block_;
}

std::array<unsigned int, 3> GPUContext::GetCUDAMaxGridDimSize() const {
  return impl_->max_grid_dim_size_;
}

Eigen::GpuDevice* GPUContext::eigen_device() const {
  return impl_->eigen_device();
}

DnnWorkspaceHandle GPUContext::cudnn_workspace_handle() const {
  return impl_->GetDnnWorkspace();
}

void GPUContext::CublasCall(
    const std::function<void(blasHandle_t)>& callback) const {
  impl_->CublasCall(callback);
}

void GPUContext::TensorCoreCublasCallIfAvailable(
    const std::function<void(blasHandle_t)>& callback) const {
  impl_->TensorCoreCublasCallIfAvailable(callback);
}

void GPUContext::CusparseCall(
    const std::function<void(sparseHandle_t)>& callback) const {
  impl_->CusparseCall(callback);
}

void GPUContext::RecordEvent(gpuEvent_t ev,
                             const std::function<void()>& callback) const {
  impl_->RecordEvent(ev, callback);
}

void GPUContext::RecordEvent(gpuEvent_t ev) const { impl_->RecordEvent(ev); }

void GPUContext::AddStreamCallback(
    const std::function<void()>& callback) const {
  impl_->AddStreamCallback(callback);
}

void GPUContext::WaitStreamCallback() const { impl_->WaitStreamCallback(); }

ncclComm_t GPUContext::nccl_comm() const { return impl_->GetNcclComm(); }

void GPUContext::set_nccl_comm(ncclComm_t comm) { impl_->SetNcclComm(comm); }

void GPUContext::Init() {
  impl_->allocator_ = const_cast<Allocator*>(&this->GetAllocator());  // NOLINT
  impl_->Init();
}

void GPUContext::SetStream(gpuStream_t stream) {
#if !defined(_WIN32)
  this->SetAllocator(paddle::memory::allocation::AllocatorFacade::Instance()
                         .GetAllocator(impl_->GetPlace(), stream)
                         .get());
#endif
  impl_->allocator_ = const_cast<Allocator*>(&this->GetAllocator());  // NOLINT
  impl_->SetStream(stream);
}

void GPUContext::SetCUDAStream(CUDAStream* stream, bool clear) {
  PADDLE_ENFORCE_NOT_NULL(
      stream,
      common::errors::InvalidArgument(
          "The CUDAStream passed to SetCUDAStream must not be null."));
#if !defined(_WIN32)
  this->SetAllocator(paddle::memory::allocation::AllocatorFacade::Instance()
                         .GetAllocator(stream->place(), stream->raw_stream())
                         .get());
#endif
  impl_->allocator_ = const_cast<Allocator*>(&this->GetAllocator());  // NOLINT
  impl_->SetCUDAStream(stream, clear);
}

void GPUContext::SetEigenDevice(Eigen::GpuDevice* device) {
  impl_->SetEigenDevice(device);
}

void GPUContext::SetEigenDevice(std::function<Eigen::GpuDevice*()>&& creator) {
  impl_->SetEigenDevice(std::move(creator));
}

void GPUContext::SetBlasHandle(blasHandle_t blas) {
  impl_->SetBlasHandle(blas);
}

void GPUContext::SetBlasHandle(std::function<blasHandle_t()>&& func) {
  impl_->SetBlasHandle(std::move(func));
}

void GPUContext::SetBlasTensorCoreHandle(blasHandle_t handle) {
  impl_->SetBlasTensorCoreHandle(handle);
}

void GPUContext::SetBlasTensorCoreHandle(std::function<blasHandle_t()>&& func) {
  impl_->SetBlasTensorCoreHandle(std::move(func));
}

void GPUContext::SetBlasTF32Handle(blasHandle_t handle) {
  impl_->SetBlasTF32Handle(handle);
}

void GPUContext::SetBlasTF32Handle(std::function<blasHandle_t()>&& func) {
  impl_->SetBlasTF32Handle(std::move(func));
}

void GPUContext::SetBlasLtHandle(blasLtHandle_t blaslt) {
  impl_->SetBlasLtHandle(blaslt);
}

void GPUContext::SetBlasLtHandle(std::function<blasLtHandle_t()>&& func) {
  impl_->SetBlasLtHandle(std::move(func));
}

void GPUContext::SetDnnHandle(dnnHandle_t handle) {
  impl_->SetDnnHandle(handle);
}

void GPUContext::SetDnnHandle(std::function<dnnHandle_t()>&& func) {
  impl_->SetDnnHandle(std::move(func));
}

void GPUContext::SetSolverHandle(solverHandle_t handle) {
  impl_->SetSolverHandle(handle);
}

void GPUContext::SetSolverHandle(std::function<solverHandle_t()>&& func) {
  impl_->SetSolverHandle(std::move(func));
}

void GPUContext::SetSparseHandle(sparseHandle_t handle) {
  impl_->SetSparseHandle(handle);
}

void GPUContext::SetSparseHandle(std::function<sparseHandle_t()>&& func) {
  impl_->SetSparseHandle(std::move(func));
}

void GPUContext::SetDnnWorkspaceHandle(DnnWorkspaceHandle* handle) {
  impl_->workspace_ = handle;
}

void GPUContext::PartialInitWithoutAllocator(int stream_priority) {
  impl_->PartialInitWithoutAllocator(stream_priority);
}

void GPUContext::PartialInitWithAllocator() {
  impl_->allocator_ = const_cast<Allocator*>(&this->GetAllocator());  // NOLINT
  impl_->PartialInitWithAllocator();
}

void GPUContext::SetComputeCapability(int val) {
  impl_->compute_capability_ = val;
}

void GPUContext::SetMaxThreadsPerMultiProcessor(int val) {
  impl_->max_threads_per_mp_ = val;
}

void GPUContext::SetMultiProcessors(int val) { impl_->multi_process_ = val; }

void GPUContext::SetMaxThreadsPerBlock(int val) {
  impl_->max_threads_per_block_ = val;
}

void GPUContext::SetMaxGridDimSize(const std::array<unsigned int, 3>& val) {
  impl_->max_grid_dim_size_ = val;
}

void GPUContext::SetDriverVersion(int val) { impl_->driver_version_ = val; }

void GPUContext::SetRuntimeVersion(int val) { impl_->runtime_version_ = val; }

bool GPUContext::HasDnnAttr(const std::string& attr_name) const {
  return impl_->HasDnnAttr(attr_name);
}

const Attribute& GPUContext::GetDnnAttr(const std::string& attr_name) const {
  return impl_->GetDnnAttr(attr_name);
}

void GPUContext::SetDnnAttr(const std::string& attr_name, Attribute attr) {
  return impl_->SetDnnAttr(attr_name, std::move(attr));
}

void GPUContext::ClearDnnAttr() { return impl_->ClearDnnAttr(); }

#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
GPUPinnedContext::GPUPinnedContext() {
  eigen_device_ = std::make_unique<Eigen::DefaultDevice>();
}

GPUPinnedContext::GPUPinnedContext(GPUPinnedPlace place) : place_(place) {
  eigen_device_ = std::make_unique<Eigen::DefaultDevice>();
}

Eigen::DefaultDevice* GPUPinnedContext::eigen_device() const {
  return eigen_device_.get();
}

const Place& GPUPinnedContext::GetPlace() const { return place_; }
#endif

}  // namespace phi
