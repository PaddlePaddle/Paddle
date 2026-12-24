/* Copyright (c) 2021 PaddlePaddle Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License. */

#include "paddle/phi/core/tensor_utils.h"

#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
#include <chrono>
#include <future>
#endif
#include <cstring>

#include "glog/logging.h"

#include "paddle/common/enforce.h"
#include "paddle/phi/api/lib/data_transform.h"
#include "paddle/phi/backends/context_pool.h"
#include "paddle/phi/backends/gpu/gpu_context.h"
#ifdef PADDLE_WITH_DNNL
#include "paddle/phi/backends/onednn/onednn_context.h"
#endif
#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
#ifdef PADDLE_WITH_CUDA
#include "paddle/phi/backends/gpu/cuda/cuda_graph.h"
#elif defined(PADDLE_WITH_HIP)
#include "paddle/phi/backends/gpu/rocm/hip_graph.h"
#endif
#include "paddle/phi/backends/gpu/cuda/cuda_graph_with_memory_pool.h"
#include "paddle/phi/backends/gpu/gpu_info.h"
#include "paddle/phi/backends/gpu/gpu_types.h"
#include "paddle/phi/core/cuda_stream.h"
#include "paddle/phi/core/memory/allocation/allocator_facade.h"
#endif
#include "paddle/phi/common/data_type.h"
#include "paddle/phi/common/memory_utils.h"
#include "paddle/phi/core/compat/convert_utils.h"
#include "paddle/phi/core/kernel_registry.h"

namespace phi {

#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
namespace {

gpuStream_t GetRawStreamSafe(const phi::GPUContext& ctx) {
  try {
    auto* cuda_stream = ctx.cuda_stream();
    return cuda_stream ? cuda_stream->raw_stream() : nullptr;
  } catch (const common::enforce::EnforceNotMet& e) {
    if (e.code() != common::ErrorCode::INVALID_ARGUMENT) {
      throw;
    }
    VLOG(4) << "Skip blocking-copy stream sync on " << ctx.GetPlace()
            << ": GPUContext has no active CUDAStream (" << e.simple_error_str()
            << ").";
    return nullptr;
  }
}

bool IsNonBlockingGPUStream(const Place& place, gpuStream_t stream) {
  if (!is_gpu_place(place) || stream == nullptr) {
    return false;
  }
  backends::gpu::GPUDeviceGuard dev_guard(place.GetDeviceId());
  unsigned int flags = 0;
#ifdef PADDLE_WITH_CUDA
  const gpuError_t err = cudaStreamGetFlags(stream, &flags);
  if (err != cudaSuccess) {
    LOG(WARNING) << "Skip non-blocking stream sync on " << place
                 << ": cudaStreamGetFlags failed (" << cudaGetErrorString(err)
                 << ").";
    return false;
  }
  return (flags & cudaStreamNonBlocking) != 0;
#else
  const gpuError_t err = hipStreamGetFlags(stream, &flags);
  if (err != hipSuccess) {
    LOG(WARNING) << "Skip non-blocking stream sync on " << place
                 << ": hipStreamGetFlags failed (" << hipGetErrorString(err)
                 << ").";
    return false;
  }
  return (flags & hipStreamNonBlocking) != 0;
#endif
}

gpuStream_t TryGetActiveGPUStream(const Place& place) {
  if (!is_gpu_place(place)) {
    return nullptr;
  }
  if (!DeviceContextPool::IsInitialized()) {
    VLOG(4) << "Skip blocking-copy stream sync on " << place
            << ": DeviceContextPool is not initialized.";
    return nullptr;
  }
  const auto& ctx_map = DeviceContextPool::Instance().device_contexts();
  auto it = ctx_map.find(place);
  if (it == ctx_map.end() || !it->second.valid()) {
    VLOG(4) << "Skip blocking-copy stream sync on " << place
            << ": no DeviceContext entry in DeviceContextPool.";
    return nullptr;
  }
  const auto status = it->second.wait_for(std::chrono::seconds(0));
  if (status != std::future_status::ready) {
    if (status == std::future_status::deferred) {
      VLOG(4) << "Skip blocking-copy stream sync on " << place
              << ": DeviceContext is deferred (not yet materialized).";
    } else {
      LOG(WARNING) << "Skip blocking-copy stream sync on " << place
                   << ": DeviceContext initialization is still in progress.";
    }
    return nullptr;
  }
  const auto& ctx_ptr = it->second.get();
  if (!ctx_ptr) {
    VLOG(4) << "Skip blocking-copy stream sync on " << place
            << ": DeviceContext pointer is null.";
    return nullptr;
  }
  if (auto* gpu_ctx = dynamic_cast<GPUContext*>(ctx_ptr.get())) {
    return GetRawStreamSafe(*gpu_ctx);
  }
  VLOG(4) << "Skip blocking-copy stream sync on " << place
          << ": DeviceContext is not a GPUContext.";
  return nullptr;
}

void SyncGPUStreamBeforeBlockingCopyWithStream(const Place& place,
                                               gpuStream_t cur_stream) {
  if (!is_gpu_place(place) ||
      backends::gpu::CUDAGraph::IsThisThreadCapturing() ||
      !IsNonBlockingGPUStream(place, cur_stream)) {
    return;
  }
  backends::gpu::GPUDeviceGuard dev_guard(place.GetDeviceId());
  backends::gpu::GpuStreamSync(cur_stream);
}

void SyncLegacyGPUStreamAfterBlockingDeviceWriteWithStream(
    const Place& place, gpuStream_t cur_stream) {
  if (!is_gpu_place(place) ||
      backends::gpu::CUDAGraph::IsThisThreadCapturing() ||
      !IsNonBlockingGPUStream(place, cur_stream)) {
    return;
  }
  backends::gpu::GPUDeviceGuard dev_guard(place.GetDeviceId());
  backends::gpu::GpuStreamSync(nullptr);
}

}  // namespace

void SyncCurrentGPUStreamBeforeBlockingCopy(const Place& place) {
  if (!is_gpu_place(place) ||
      backends::gpu::CUDAGraph::IsThisThreadCapturing()) {
    return;
  }
  SyncGPUStreamBeforeBlockingCopyWithStream(place,
                                            TryGetActiveGPUStream(place));
}

void SyncLegacyGPUStreamAfterBlockingDeviceWrite(const Place& place) {
  if (!is_gpu_place(place) ||
      backends::gpu::CUDAGraph::IsThisThreadCapturing()) {
    return;
  }
  SyncLegacyGPUStreamAfterBlockingDeviceWriteWithStream(
      place, TryGetActiveGPUStream(place));
}
#endif

template <typename Context>
void Copy(const Context& dev_ctx,
          const DenseTensor& src,
          Place dst_place,
          bool blocking,
          DenseTensor* dst) {
  VLOG(5) << "TensorCopy: "
          << "src Tensor(" << &src << ")"
          << " is_contiguous: " << src.meta().is_contiguous() << " dims "
          << src.dims() << " from " << src.place() << " to " << dst_place;
  if (!src.meta().is_contiguous()) {
    DenseTensor src_copy = paddle::experimental::Trans2Contiguous(src);
    Copy(dev_ctx, src_copy, dst_place, blocking, dst);
    return;
  }

  auto* src_ptr = src.data();
  const auto& src_place = src.place();

  if (&src == dst) {
    if (src_place.GetType() == dst_place.GetType()) {
      VLOG(7) << "Skip copy the same data(" << src_ptr << ") from " << src_place
              << " to " << dst_place;
    } else {
      VLOG(7) << "Src and dst are the same Tensor, in-place copy data("
              << src_ptr << ") from " << src_place << " to " << dst_place;
      const DenseTensor src_copy = src;
      Copy(dev_ctx, src_copy, dst_place, blocking, dst);
    }
    return;
  }

  dst->Resize(src.dims());

  void* dst_ptr = nullptr;
  if (dst_place.GetType() == AllocationType::CPU) {
    dst_ptr = dev_ctx.HostAlloc(dst, src.dtype());
#ifdef PADDLE_WITH_DNNL
    dst->set_layout(src.layout());
#endif
#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
  } else if (dst_place.GetType() == AllocationType::GPU ||
             dst_place.GetType() == AllocationType::GPUPINNED) {
    dst_ptr = dev_ctx.Alloc(
        dst, src.dtype(), 0, dst_place.GetType() == AllocationType::GPUPINNED);
#endif
#ifdef PADDLE_WITH_XPU
  } else if (dst_place.GetType() == AllocationType::XPU ||
             dst_place.GetType() == AllocationType::XPUPINNED) {
    dst_ptr = dev_ctx.Alloc(
        dst, src.dtype(), 0, dst_place.GetType() == AllocationType::XPUPINNED);
#endif
#ifdef PADDLE_WITH_CUSTOM_DEVICE
  } else if (dst_place.GetType() == AllocationType::CUSTOM) {
    dst_ptr = dev_ctx.Alloc(dst, src.dtype());
#endif
  }

  auto size = src.numel() * phi::SizeOf(src.dtype());
  if (UNLIKELY(size) == 0) {
    return;
  }

  PADDLE_ENFORCE_EQ(
      dst->place(),
      dst_place,
      errors::Unavailable(
          "The Dst Tensor's place and dst_place do not match, Tensor's place "
          "place is %s, dst_place is %s.",
          dst->place(),
          dst_place));

  if (src_ptr == dst_ptr && src_place == dst_place) {
    VLOG(3) << "Skip copy the same data async from " << src_place << " to "
            << dst_place;
    return;
  }
  VLOG(7) << "TensorCopy: src:" << src_ptr << ", dst:" << dst_ptr;
  PADDLE_ENFORCE_EQ(dst->layout(),
                    src.layout(),
                    common::errors::PreconditionNotMet(
                        "dst's layout differs from src's layout"));

  if (src_place.GetType() == AllocationType::CPU &&
      dst_place.GetType() == AllocationType::CPU) {
    memory_utils::Copy(src_place, dst_ptr, src_place, src_ptr, size);
#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
  } else if ((src_place.GetType() == AllocationType::CPU ||
              src_place.GetType() == AllocationType::GPUPINNED) &&  // NOLINT
             (dst_place.GetType() == AllocationType::CPU ||
              dst_place.GetType() == AllocationType::GPUPINNED)) {
    memory_utils::Copy(dst_place, dst_ptr, src_place, src_ptr, size, nullptr);
  } else if (src_place.GetType() == AllocationType::GPU &&  // NOLINT
             dst_place.GetType() == AllocationType::CPU) {
    auto src_gpu_place = src_place;
    auto dst_cpu_place = dst_place;
    auto ctx_place = dev_ctx.GetPlace();
    PADDLE_ENFORCE_EQ(
        ctx_place.GetType() == AllocationType::GPU,
        true,
        errors::PreconditionNotMet(
            "Context place error, excepted GPUPlace, but actually %s.",
            ctx_place));
    auto ctx_gpu_place = ctx_place;
    PADDLE_ENFORCE_EQ(src_gpu_place,
                      ctx_gpu_place,
                      errors::Unavailable(
                          "Source place and context place do not match, source "
                          "place is %s, context place is %s.",
                          src_gpu_place,
                          ctx_gpu_place));
    auto stream =
        blocking ? nullptr
                 : reinterpret_cast<const phi::GPUContext&>(dev_ctx).stream();
    if (blocking) {
      SyncGPUStreamBeforeBlockingCopyWithStream(
          src_gpu_place,
          GetRawStreamSafe(reinterpret_cast<const phi::GPUContext&>(dev_ctx)));
    }
    memory_utils::Copy(
        dst_cpu_place, dst_ptr, src_gpu_place, src_ptr, size, stream);
  } else if ((src_place.GetType() == AllocationType::CPU ||
              src_place.GetType() == AllocationType::GPUPINNED) &&  // NOLINT
             dst_place.GetType() == AllocationType::GPU) {
    auto src_cpu_place = src_place;
    auto dst_gpu_place = dst_place;
    auto ctx_place = dev_ctx.GetPlace();
    PADDLE_ENFORCE_EQ(
        ctx_place.GetType() == AllocationType::GPU,
        true,
        errors::PreconditionNotMet(
            "Context place error, excepted GPUPlace, but actually %s.",
            ctx_place));
    auto ctx_gpu_place = ctx_place;
    PADDLE_ENFORCE_EQ(
        dst_gpu_place,
        ctx_gpu_place,
        errors::Unavailable("Destination place and context place do not match, "
                            "destination place is %s, context place is %s.",
                            dst_gpu_place,
                            ctx_gpu_place));
    auto stream =
        blocking ? nullptr
                 : reinterpret_cast<const phi::GPUContext&>(dev_ctx).stream();
    // During CUDA Graph capturing, the host pointer may be freed or modified
    // after the graph is captured but before replay. Restore the host memory
    // into a stable buffer whose lifetime is tied to the graph.
    const void* stable_src_ptr =
        backends::gpu::RestoreHostMemIfCapturingCUDAGraph(
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(src_ptr)),
            size);
    if (blocking) {
      const gpuStream_t cur_stream =
          GetRawStreamSafe(reinterpret_cast<const phi::GPUContext&>(dev_ctx));
      SyncGPUStreamBeforeBlockingCopyWithStream(dst_gpu_place, cur_stream);
      memory_utils::Copy(
          dst_gpu_place, dst_ptr, src_cpu_place, stable_src_ptr, size, stream);
      SyncLegacyGPUStreamAfterBlockingDeviceWriteWithStream(dst_gpu_place,
                                                            cur_stream);
    } else {
      memory_utils::Copy(
          dst_gpu_place, dst_ptr, src_cpu_place, stable_src_ptr, size, stream);
    }
  } else if (src_place.GetType() == AllocationType::GPU &&  // NOLINT
             dst_place.GetType() == AllocationType::GPU) {
    auto src_gpu_place = src_place;
    auto dst_gpu_place = dst_place;
    auto ctx_place = dev_ctx.GetPlace();

    PADDLE_ENFORCE_EQ(
        ctx_place.GetType() == AllocationType::GPU,
        true,
        errors::PreconditionNotMet(
            "Context place error, excepted GPUPlace, but actually %s.",
            ctx_place));
    auto stream =
        blocking ? nullptr
                 : reinterpret_cast<const phi::GPUContext&>(dev_ctx).stream();
    if (src_place.GetDeviceId() == dst_place.GetDeviceId()) {
      const gpuStream_t cur_stream =
          blocking ? GetRawStreamSafe(
                         reinterpret_cast<const phi::GPUContext&>(dev_ctx))
                   : nullptr;
      if (blocking && IsNonBlockingGPUStream(src_gpu_place, cur_stream)) {
        // On a non-blocking stream, enqueue the same-GPU D2D copy directly on
        // the active stream instead of legacy stream 0 so it orders naturally
        // with prior/subsequent kernels without blocking the CPU or stalling
        // legacy stream 0. Record cur_stream after enqueueing so cross-stream
        // freeing cannot reclaim src/dst before the asynchronous copy finishes.
        memory_utils::Copy(
            dst_gpu_place, dst_ptr, src_gpu_place, src_ptr, size, cur_stream);
        backends::gpu::GPUDeviceGuard dev_guard(src_gpu_place.GetDeviceId());
        auto& facade = paddle::memory::allocation::AllocatorFacade::Instance();
        if (const auto& src_holder = DenseTensorUtils::GetHolder(src)) {
          facade.RecordStream(src_holder, cur_stream);
        }
        if (const auto& dst_holder = DenseTensorUtils::GetHolder(*dst)) {
          facade.RecordStream(dst_holder, cur_stream);
        }
      } else {
        memory_utils::Copy(
            dst_gpu_place, dst_ptr, src_gpu_place, src_ptr, size, stream);
      }
    } else {
      if (ctx_place.GetDeviceId() == src_place.GetDeviceId()) {
        if (blocking) {
          SyncGPUStreamBeforeBlockingCopyWithStream(
              src_gpu_place,
              GetRawStreamSafe(
                  reinterpret_cast<const phi::GPUContext&>(dev_ctx)));
          SyncCurrentGPUStreamBeforeBlockingCopy(dst_gpu_place);
        }
        memory_utils::Copy(
            dst_gpu_place, dst_ptr, src_gpu_place, src_ptr, size, stream);
        phi::DeviceContextPool::Instance().Get(src.place())->Wait();
        if (blocking) {
          SyncLegacyGPUStreamAfterBlockingDeviceWrite(dst_gpu_place);
        }
      } else if (ctx_place.GetDeviceId() == dst_place.GetDeviceId()) {
        phi::DeviceContextPool::Instance().Get(src.place())->Wait();
        const gpuStream_t cur_stream =
            blocking ? GetRawStreamSafe(
                           reinterpret_cast<const phi::GPUContext&>(dev_ctx))
                     : nullptr;
        if (blocking) {
          SyncGPUStreamBeforeBlockingCopyWithStream(dst_gpu_place, cur_stream);
        }
        memory_utils::Copy(
            dst_gpu_place, dst_ptr, src_gpu_place, src_ptr, size, stream);
        phi::DeviceContextPool::Instance().Get(dst_place)->Wait();
        if (blocking) {
          SyncLegacyGPUStreamAfterBlockingDeviceWriteWithStream(dst_gpu_place,
                                                                cur_stream);
        }
      } else {
        PADDLE_THROW(errors::Unavailable(
            "Context place dose not match the source and destination place."));
      }
    }
  } else if (src_place.GetType() == AllocationType::GPU &&  // NOLINT
             dst_place.GetType() == AllocationType::GPUPINNED) {
    auto src_gpu_place = src_place;
    auto dst_cuda_pinned_place = dst_place;
    auto ctx_place = dev_ctx.GetPlace();
    PADDLE_ENFORCE_EQ(
        ctx_place.GetType() == AllocationType::GPU,
        true,
        errors::PreconditionNotMet(
            "Context place error, excepted GPUPlace, but actually %s.",
            ctx_place));
    auto ctx_gpu_place = ctx_place;
    PADDLE_ENFORCE_EQ(src_gpu_place,
                      ctx_gpu_place,
                      errors::Unavailable(
                          "Source place and context place do not match, source "
                          "place is %s, context place is %s.",
                          src_gpu_place,
                          ctx_gpu_place));
    auto stream =
        blocking ? nullptr
                 : reinterpret_cast<const phi::GPUContext&>(dev_ctx).stream();
    if (blocking) {
      SyncGPUStreamBeforeBlockingCopyWithStream(
          src_gpu_place,
          GetRawStreamSafe(reinterpret_cast<const phi::GPUContext&>(dev_ctx)));
    }
    memory_utils::Copy(
        dst_cuda_pinned_place, dst_ptr, src_gpu_place, src_ptr, size, stream);
#endif
#ifdef PADDLE_WITH_XPU
  } else if ((src_place.GetType() == AllocationType::CPU ||
              src_place.GetType() == AllocationType::XPUPINNED) &&  // NOLINT
             (dst_place.GetType() == AllocationType::CPU ||
              dst_place.GetType() == AllocationType::XPUPINNED)) {
    memory_utils::Copy(dst_place, dst_ptr, src_place, src_ptr, size);
  } else if (src_place.GetType() == AllocationType::XPU &&  // NOLINT
             dst_place.GetType() == AllocationType::CPU) {
    memory_utils::Copy(dst_place, dst_ptr, src_place, src_ptr, size);
  } else if (src_place.GetType() == AllocationType::CPU &&
             dst_place.GetType() == AllocationType::XPU) {
    memory_utils::Copy(dst_place, dst_ptr, src_place, src_ptr, size);
  } else if (src_place.GetType() == AllocationType::XPU &&
             dst_place.GetType() == AllocationType::XPU) {
    if (src_ptr == dst_ptr) {
      VLOG(3) << "Skip copy the same data async from " << src_place << " to "
              << dst_place;
      return;
    }
    memory_utils::Copy(dst_place, dst_ptr, src_place, src_ptr, size);
  } else if ((src_place.GetType() == AllocationType::XPU &&
              dst_place.GetType() == AllocationType::XPUPINNED) ||
             (src_place.GetType() == AllocationType::XPUPINNED &&
              dst_place.GetType() == AllocationType::XPU)) {
    auto stream =
        blocking ? nullptr
                 : reinterpret_cast<const phi::XPUContext&>(dev_ctx).stream();
    memory_utils::Copy(dst_place, dst_ptr, src_place, src_ptr, size, stream);
#endif
#ifdef PADDLE_WITH_CUSTOM_DEVICE
  } else if (src_place.GetType() == AllocationType::CUSTOM &&  // NOLINT
             dst_place.GetType() == AllocationType::CPU) {
    auto stream =
        blocking
            ? nullptr
            : reinterpret_cast<const phi::CustomContext&>(dev_ctx).stream();
    memory_utils::Copy(dst_place, dst_ptr, src_place, src_ptr, size, stream);
  } else if (src_place.GetType() == AllocationType::CPU &&  // NOLINT
             dst_place.GetType() == AllocationType::CUSTOM) {
    auto stream =
        blocking
            ? nullptr
            : reinterpret_cast<const phi::CustomContext&>(dev_ctx).stream();
    memory_utils::Copy(dst_place, dst_ptr, src_place, src_ptr, size, stream);
  } else if (src_place.GetType() == AllocationType::CUSTOM &&  // NOLINT
             dst_place.GetType() == AllocationType::CUSTOM) {
    auto stream =
        blocking
            ? nullptr
            : reinterpret_cast<const phi::CustomContext&>(dev_ctx).stream();
    memory_utils::Copy(dst_place, dst_ptr, src_place, src_ptr, size, stream);
#endif
  } else {
    PADDLE_THROW(errors::Unimplemented(
        "Copy from %s to %s is not supported.", src_place, dst_place));
  }
  dst->set_strides(src.strides());
}

template <typename Context>
void Copy(const Context& dev_ctx,
          const SelectedRows& src,
          Place dst_place,
          bool blocking,
          SelectedRows* dst) {
  if (src.value().Holder() != dst->value().Holder() ||
      src.value().data() != dst->value().data()) {
    dst->set_rows(src.rows());
    dst->set_height(src.height());
  }
  Copy<Context>(
      dev_ctx, src.value(), dst_place, blocking, dst->mutable_value());
}

template <typename Context>
void Copy(const Context& dev_ctx,
          const SparseCooTensor& src,
          Place dst_place,
          bool blocking,
          SparseCooTensor* dst) {
  phi::Copy<Context>(dev_ctx,
                     src.non_zero_indices(),
                     dst_place,
                     blocking,
                     dst->mutable_non_zero_indices());

  phi::Copy<Context>(dev_ctx,
                     src.non_zero_elements(),
                     dst_place,
                     blocking,
                     dst->mutable_non_zero_elements());
  dst->set_meta(src.meta());
  dst->SetCoalesced(src.coalesced());
}

template <typename Context>
void Copy(const Context& dev_ctx,
          const SparseCsrTensor& src,
          Place dst_place,
          bool blocking,
          SparseCsrTensor* dst) {
  phi::Copy<Context>(dev_ctx,
                     src.non_zero_crows(),
                     dst_place,
                     blocking,
                     dst->mutable_non_zero_crows());

  phi::Copy<Context>(dev_ctx,
                     src.non_zero_cols(),
                     dst_place,
                     blocking,
                     dst->mutable_non_zero_cols());

  phi::Copy<Context>(dev_ctx,
                     src.non_zero_elements(),
                     dst_place,
                     blocking,
                     dst->mutable_non_zero_elements());
  dst->set_dims(src.dims());
}

template <typename Context>
void Copy(const Context& dev_ctx UNUSED,
          const TensorArray& src UNUSED,
          Place dst_place UNUSED,
          bool blocking UNUSED,
          TensorArray* dst UNUSED) {
  // NOTE(Ruibiao): implements Copy() for TensorArray when needed.
  PADDLE_THROW(errors::Unimplemented("Copy for TensorArray is unimplemented."));
}

template void PADDLE_API Copy(const CPUContext& dev_ctx,
                              const DenseTensor& src,
                              Place dst_place,
                              bool blocking,
                              DenseTensor* dst);

template void PADDLE_API Copy(const DeviceContext& dev_ctx,
                              const DenseTensor& src,
                              Place dst_place,
                              bool blocking,
                              DenseTensor* dst);

template void PADDLE_API Copy(const CPUContext& dev_ctx,
                              const SelectedRows& src,
                              Place dst_place,
                              bool blocking,
                              SelectedRows* dst);
template void PADDLE_API Copy(const DeviceContext& dev_ctx,
                              const SelectedRows& src,
                              Place dst_place,
                              bool blocking,
                              SelectedRows* dst);

template void PADDLE_API Copy(const CPUContext& dev_ctx,
                              const SparseCooTensor& src,
                              Place dst_place,
                              bool blocking,
                              SparseCooTensor* dst);

template void PADDLE_API Copy(const DeviceContext& dev_ctx,
                              const SparseCooTensor& src,
                              Place dst_place,
                              bool blocking,
                              SparseCooTensor* dst);

template void PADDLE_API Copy(const CPUContext& dev_ctx,
                              const SparseCsrTensor& src,
                              Place dst_place,
                              bool blocking,
                              SparseCsrTensor* dst);

template void PADDLE_API Copy(const DeviceContext& dev_ctx,
                              const SparseCsrTensor& src,
                              Place dst_place,
                              bool blocking,
                              SparseCsrTensor* dst);

template void PADDLE_API Copy(const CPUContext& dev_ctx,
                              const TensorArray& src,
                              Place dst_place,
                              bool blocking,
                              TensorArray* dst);

template void PADDLE_API Copy(const DeviceContext& dev_ctx,
                              const TensorArray& src,
                              Place dst_place,
                              bool blocking,
                              TensorArray* dst);

#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
template PADDLE_API void Copy(const GPUContext& dev_ctx,
                              const DenseTensor& src,
                              Place dst_place,
                              bool blocking,
                              DenseTensor* dst);
template void Copy(const GPUContext& dev_ctx,
                   const SelectedRows& src,
                   Place dst_place,
                   bool blocking,
                   SelectedRows* dst);
template void Copy(const GPUContext& dev_ctx,
                   const SparseCooTensor& src,
                   Place dst_place,
                   bool blocking,
                   SparseCooTensor* dst);
template void Copy(const GPUContext& dev_ctx,
                   const SparseCsrTensor& src,
                   Place dst_place,
                   bool blocking,
                   SparseCsrTensor* dst);
template void Copy(const GPUContext& dev_ctx,
                   const TensorArray& src,
                   Place dst_place,
                   bool blocking,
                   TensorArray* dst);
#endif

#ifdef PADDLE_WITH_XPU
template void Copy(const XPUContext& dev_ctx,
                   const DenseTensor& src,
                   Place dst_place,
                   bool blocking,
                   DenseTensor* dst);
template void Copy(const XPUContext& dev_ctx,
                   const TensorArray& src,
                   Place dst_place,
                   bool blocking,
                   TensorArray* dst);
#endif

#ifdef PADDLE_WITH_CUSTOM_DEVICE
template void Copy(const CustomContext& dev_ctx,
                   const DenseTensor& src,
                   Place dst_place,
                   bool blocking,
                   DenseTensor* dst);
template void Copy(const CustomContext& dev_ctx,
                   const TensorArray& src,
                   Place dst_place,
                   bool blocking,
                   TensorArray* dst);
#endif

#ifdef PADDLE_WITH_DNNL
template void Copy(const OneDNNContext& dev_ctx,
                   const DenseTensor& src,
                   Place dst_place,
                   bool blocking,
                   DenseTensor* dst);
template void Copy(const OneDNNContext& dev_ctx,
                   const TensorArray& src,
                   Place dst_place,
                   bool blocking,
                   TensorArray* dst);
#endif

template <typename T>
void TensorFromVector(const std::vector<T>& src,
                      const phi::DeviceContext& ctx,
                      DenseTensor* dst) {
  auto dst_place = ctx.GetPlace();
  auto src_ptr = static_cast<const void*>(src.data());
  phi::CPUPlace src_place;
  dst->Resize({static_cast<int64_t>(src.size())});
  ctx.template Alloc<T>(dst);
  auto dst_ptr = static_cast<void*>(dst->data<T>());
  auto size = src.size() * sizeof(T);

  if (dst_place.GetType() == AllocationType::CPU) {
    memory_utils::Copy(dst_place, dst_ptr, src_place, src_ptr, size);
  }
#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
  else if (dst_place.GetType() == AllocationType::GPU) {  // NOLINT
    const void* stable_src_ptr =
        backends::gpu::RestoreHostMemIfCapturingCUDAGraph(
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(src_ptr)),
            size);
    memory_utils::Copy(dst_place,
                       dst_ptr,
                       src_place,
                       stable_src_ptr,
                       size,
                       reinterpret_cast<const phi::GPUContext&>(ctx).stream());
  }
#endif
#ifdef PADDLE_WITH_CUSTOM_DEVICE
  else if (dst_place.GetType() == AllocationType::CUSTOM) {  // NOLINT
    memory_utils::Copy(
        dst_place,
        dst_ptr,
        src_place,
        src_ptr,
        size,
        reinterpret_cast<const phi::CustomContext&>(ctx).stream());
  }
#endif
#ifdef PADDLE_WITH_XPU
  else if (dst_place.GetType() == AllocationType::XPU) {  // NOLINT
    memory_utils::Copy(dst_place, dst_ptr, src_place, src_ptr, size);
  }
#endif
  else {  // NOLINT
    PADDLE_THROW(common::errors::Unimplemented(
        "TensorFromVector on %s is not supported.", dst_place));
  }
}

template <>
void TensorFromVector(const std::vector<bool>& src,
                      const phi::DeviceContext& ctx,
                      DenseTensor* dst) {
  // vector<bool> has no data() member, use array instead.
  // See details:
  // https://stackoverflow.com/questions/46115669/why-does-stdvectorbool-have-no-data/46115714
  bool* array = new bool[src.size()];
  for (unsigned int i = 0; i < src.size(); i++) {
    array[i] = static_cast<bool>(src[i]);
  }

  auto dst_place = ctx.GetPlace();
  auto src_ptr = static_cast<const void*>(array);
  phi::CPUPlace src_place{};
  dst->Resize({static_cast<int64_t>(src.size())});
  auto dst_ptr = ctx.template Alloc<bool>(dst);
  auto size = src.size() * sizeof(bool);

  if (dst_place.GetType() == AllocationType::CPU) {
    memory_utils::Copy(dst_place, dst_ptr, src_place, src_ptr, size);
  }
#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
  else if (dst_place.GetType() == AllocationType::GPU) {  // NOLINT
    const void* stable_src_ptr =
        backends::gpu::RestoreHostMemIfCapturingCUDAGraph(
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(src_ptr)),
            size);
    memory_utils::Copy(dst_place,
                       dst_ptr,
                       src_place,
                       stable_src_ptr,
                       size,
                       reinterpret_cast<const phi::GPUContext&>(ctx).stream());
  }
#endif
#ifdef PADDLE_WITH_CUSTOM_DEVICE
  else if (dst_place.GetType() == AllocationType::CUSTOM) {  // NOLINT
    auto stream = reinterpret_cast<const phi::CustomContext&>(ctx).stream();
    memory_utils::Copy(dst_place, dst_ptr, src_place, src_ptr, size, stream);
  }
#endif
#ifdef PADDLE_WITH_XPU
  else if (dst_place.GetType() == AllocationType::XPU) {  // NOLINT
    memory_utils::Copy(dst_place, dst_ptr, src_place, src_ptr, size);
  }
#endif
  else {  // NOLINT
    PADDLE_THROW(common::errors::Unimplemented(
        "TensorFromVector on %s is not supported.", dst_place));
  }
  delete[] array;
}

template void TensorFromVector<int8_t>(const std::vector<int8_t>& src,
                                       const phi::DeviceContext& ctx,
                                       DenseTensor* dst);

template void TensorFromVector<uint8_t>(const std::vector<uint8_t>& src,
                                        const phi::DeviceContext& ctx,
                                        DenseTensor* dst);

template void TensorFromVector<int16_t>(const std::vector<int16_t>& src,
                                        const phi::DeviceContext& ctx,
                                        DenseTensor* dst);

template void TensorFromVector<int>(const std::vector<int>& src,
                                    const phi::DeviceContext& ctx,
                                    DenseTensor* dst);

template void TensorFromVector<int64_t>(const std::vector<int64_t>& src,
                                        const phi::DeviceContext& ctx,
                                        DenseTensor* dst);

template void TensorFromVector<float>(const std::vector<float>& src,
                                      const phi::DeviceContext& ctx,
                                      DenseTensor* dst);

template void TensorFromVector<double>(const std::vector<double>& src,
                                       const phi::DeviceContext& ctx,
                                       DenseTensor* dst);

template void TensorFromVector<phi::dtype::bfloat16>(
    const std::vector<phi::dtype::bfloat16>& src,
    const phi::DeviceContext& ctx,
    DenseTensor* dst);

template void TensorFromVector<phi::dtype::float16>(
    const std::vector<phi::dtype::float16>& src,
    const phi::DeviceContext& ctx,
    DenseTensor* dst);

template void TensorFromVector<phi::dtype::complex<float>>(
    const std::vector<phi::dtype::complex<float>>& src,
    const phi::DeviceContext& ctx,
    DenseTensor* dst);

template void TensorFromVector<phi::dtype::complex<double>>(
    const std::vector<phi::dtype::complex<double>>& src,
    const phi::DeviceContext& ctx,
    DenseTensor* dst);

template <typename T>
void TensorFromArray(const T* src,
                     const size_t& array_size,
                     const phi::DeviceContext& ctx,
                     DenseTensor* dst) {
  auto dst_place = ctx.GetPlace();
  auto src_ptr = static_cast<const void*>(src);
  phi::CPUPlace src_place;
  dst->Resize({static_cast<int64_t>(array_size)});
  ctx.template Alloc<T>(dst);
  auto dst_ptr = static_cast<void*>(dst->data<T>());
  auto size = array_size * sizeof(T);

  if (dst_place.GetType() == AllocationType::CPU) {
    memory_utils::Copy(dst_place, dst_ptr, src_place, src_ptr, size);
  }
#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
  else if (dst_place.GetType() == AllocationType::GPU) {  // NOLINT
    const void* stable_src_ptr =
        backends::gpu::RestoreHostMemIfCapturingCUDAGraph(
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(src_ptr)),
            size);
    memory_utils::Copy(dst_place,
                       dst_ptr,
                       src_place,
                       stable_src_ptr,
                       size,
                       reinterpret_cast<const phi::GPUContext&>(ctx).stream());
  }
#endif
#ifdef PADDLE_WITH_CUSTOM_DEVICE
  else if (dst_place.GetType() == AllocationType::CUSTOM) {  // NOLINT
    memory_utils::Copy(
        dst_place,
        dst_ptr,
        src_place,
        src_ptr,
        size,
        reinterpret_cast<const phi::CustomContext&>(ctx).stream());
  }
#endif
#ifdef PADDLE_WITH_XPU
  else if (dst_place.GetType() == AllocationType::XPU) {  // NOLINT
    memory_utils::Copy(dst_place, dst_ptr, src_place, src_ptr, size);
  }
#endif
  else {  // NOLINT
    PADDLE_THROW(common::errors::Unimplemented(
        "TensorFromArray on %s is not supported.", dst_place));
  }
}

template void TensorFromArray<bool>(const bool* src,
                                    const size_t& array_size,
                                    const phi::DeviceContext& ctx,
                                    DenseTensor* dst);

template void TensorFromArray<int16_t>(const int16_t* src,
                                       const size_t& array_size,
                                       const phi::DeviceContext& ctx,
                                       DenseTensor* dst);

template void TensorFromArray<int>(const int* src,
                                   const size_t& array_size,
                                   const phi::DeviceContext& ctx,
                                   DenseTensor* dst);

template void TensorFromArray<int64_t>(const int64_t* src,
                                       const size_t& array_size,
                                       const phi::DeviceContext& ctx,
                                       DenseTensor* dst);

template void TensorFromArray<float>(const float* src,
                                     const size_t& array_size,
                                     const phi::DeviceContext& ctx,
                                     DenseTensor* dst);

template void TensorFromArray<double>(const double* src,
                                      const size_t& array_size,
                                      const phi::DeviceContext& ctx,
                                      DenseTensor* dst);

template void TensorFromArray<phi::dtype::bfloat16>(
    const phi::dtype::bfloat16* src,
    const size_t& array_size,
    const phi::DeviceContext& ctx,
    DenseTensor* dst);

template void TensorFromArray<phi::dtype::float16>(
    const phi::dtype::float16* src,
    const size_t& array_size,
    const phi::DeviceContext& ctx,
    DenseTensor* dst);

template void TensorFromArray<phi::dtype::complex<float>>(
    const phi::dtype::complex<float>* src,
    const size_t& array_size,
    const phi::DeviceContext& ctx,
    DenseTensor* dst);

template void TensorFromArray<phi::dtype::complex<double>>(
    const phi::dtype::complex<double>* src,
    const size_t& array_size,
    const phi::DeviceContext& ctx,
    DenseTensor* dst);

template <typename T>
void TensorToVector(const DenseTensor& src,
                    const phi::DeviceContext& ctx,
                    std::vector<T>* dst) {
  auto src_ptr = static_cast<const void*>(src.data<T>());
  auto size = src.numel() * sizeof(T);

  phi::CPUPlace dst_place{};
  dst->resize(src.numel());
  auto dst_ptr = static_cast<void*>(dst->data());

  if (src.place().GetType() == AllocationType::CPU) {
    memory_utils::Copy(dst_place, dst_ptr, src.place(), src_ptr, size);
  }
#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
  else if (src.place().GetType() == AllocationType::GPU) {  // NOLINT
    memory_utils::Copy(dst_place,
                       dst_ptr,
                       src.place(),
                       src_ptr,
                       size,
                       reinterpret_cast<const phi::GPUContext&>(ctx).stream());
  }
#endif
#if defined(PADDLE_WITH_XPU)
  else if (src.place().GetType() == AllocationType::XPU) {  // NOLINT
    memory_utils::Copy(dst_place, dst_ptr, src.place(), src_ptr, size);
  }
#endif
#ifdef PADDLE_WITH_CUSTOM_DEVICE
  else if (src.place().GetType() == AllocationType::CUSTOM) {  // NOLINT
    memory_utils::Copy(dst_place, dst_ptr, src.place(), src_ptr, size, nullptr);
  }
#endif
  else {  // NOLINT
    PADDLE_THROW(common::errors::Unimplemented(
        "TensorToVector on %s is not supported.", src.place()));
  }
}

template <>
void TensorToVector(const DenseTensor& src,
                    const phi::DeviceContext& ctx,
                    std::vector<bool>* dst) {
  auto src_ptr = static_cast<const void*>(src.data<bool>());
  auto size = src.numel() * sizeof(bool);

  bool* array = new bool[src.numel()];

  phi::CPUPlace dst_place{};
  dst->resize(src.numel());
  auto dst_ptr = static_cast<void*>(array);

  if (src.place().GetType() == AllocationType::CPU) {
    memory_utils::Copy(dst_place, dst_ptr, src.place(), src_ptr, size);
  }
#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
  else if (src.place().GetType() == AllocationType::GPU) {  // NOLINT
    memory_utils::Copy(dst_place,
                       dst_ptr,
                       src.place(),
                       src_ptr,
                       size,
                       reinterpret_cast<const phi::GPUContext&>(ctx).stream());
  }
#endif
#if defined(PADDLE_WITH_XPU)
  else if (src.place().GetType() == AllocationType::XPU) {  // NOLINT
    memory_utils::Copy(dst_place, dst_ptr, src.place(), src_ptr, size);
  }
#endif
#ifdef PADDLE_WITH_CUSTOM_DEVICE
  else if (src.place().GetType() == AllocationType::CUSTOM) {  // NOLINT
    memory_utils::Copy(dst_place, dst_ptr, src.place(), src_ptr, size, nullptr);
  }
#endif
  for (int64_t i = 0; i < src.numel(); i++) {
    (*dst)[i] = static_cast<bool>(array[i]);
  }
  delete[] array;
}

template void TensorToVector(const DenseTensor& src,
                             const phi::DeviceContext& ctx,
                             std::vector<int16_t>* dst);

template void TensorToVector(const DenseTensor& src,
                             const phi::DeviceContext& ctx,
                             std::vector<int>* dst);

template void TensorToVector(const DenseTensor& src,
                             const phi::DeviceContext& ctx,
                             std::vector<int64_t>* dst);

template void TensorToVector(const DenseTensor& src,
                             const phi::DeviceContext& ctx,
                             std::vector<float>* dst);

template void TensorToVector(const DenseTensor& src,
                             const phi::DeviceContext& ctx,
                             std::vector<double>* dst);

template void TensorToVector(const DenseTensor& src,
                             const phi::DeviceContext& ctx,
                             std::vector<phi::dtype::bfloat16>* dst);

template void TensorToVector(const DenseTensor& src,
                             const phi::DeviceContext& ctx,
                             std::vector<phi::dtype::float16>* dst);

template void TensorToVector(const DenseTensor& src,
                             const phi::DeviceContext& ctx,
                             std::vector<phi::dtype::complex<float>>* dst);

template void TensorToVector(const DenseTensor& src,
                             const phi::DeviceContext& ctx,
                             std::vector<phi::dtype::complex<double>>* dst);

template <typename T>
void TensorToVector(const DenseTensor& src, std::vector<T>* dst) {
  auto src_ptr = static_cast<const void*>(src.data<T>());
  auto size = src.numel() * sizeof(T);

  phi::CPUPlace dst_place{};
  dst->resize(src.numel());
  auto dst_ptr = static_cast<void*>(dst->data());

  PADDLE_ENFORCE_EQ(
      src.place().GetType() == AllocationType::CPU,
      true,
      common::errors::InvalidArgument(
          "The input tensor should be CPU device, but actually it is in %s.",
          src.place()));

  memory_utils::Copy(dst_place, dst_ptr, src.place(), src_ptr, size);
}

template <>
void TensorToVector(const DenseTensor& src, std::vector<bool>* dst) {
  auto src_ptr = static_cast<const void*>(src.data<bool>());
  auto size = src.numel() * sizeof(bool);

  bool* array = new bool[src.numel()];

  phi::CPUPlace dst_place{};
  dst->resize(src.numel());
  auto dst_ptr = static_cast<void*>(array);

  PADDLE_ENFORCE_EQ(
      src.place().GetType() == AllocationType::CPU,
      true,
      common::errors::InvalidArgument(
          "The input tensor should be CPU device, but actually it is in %s.",
          src.place()));

  memory_utils::Copy(dst_place, dst_ptr, src.place(), src_ptr, size);

  for (int64_t i = 0; i < src.numel(); i++) {
    (*dst)[i] = static_cast<bool>(array[i]);
  }
  delete[] array;
}

template void TensorToVector(const DenseTensor& src, std::vector<int16_t>* dst);

template void TensorToVector(const DenseTensor& src, std::vector<int>* dst);

template void TensorToVector(const DenseTensor& src, std::vector<int64_t>* dst);

template void TensorToVector(const DenseTensor& src, std::vector<float>* dst);

template void TensorToVector(const DenseTensor& src, std::vector<double>* dst);

template void TensorToVector(const DenseTensor& src,
                             std::vector<phi::dtype::bfloat16>* dst);

template void TensorToVector(const DenseTensor& src,
                             std::vector<phi::dtype::float16>* dst);

template void TensorToVector(const DenseTensor& src,
                             std::vector<phi::dtype::complex<float>>* dst);

template void TensorToVector(const DenseTensor& src,
                             std::vector<phi::dtype::complex<double>>* dst);

DenseTensor ReshapeToMatrix(const DenseTensor& src, int num_col_dims) {
  int rank = src.dims().size();
  PADDLE_ENFORCE_GE(
      rank,
      2,
      common::errors::InvalidArgument(
          "'ReshapeToMatrix()' is only used for flatten high rank "
          "tensors to matrixs. The dimensions of DenseTensor must be "
          "greater or equal than 2. "
          "But received dimensions of DenseTensor is %d",
          rank));
  if (rank == 2) {
    return src;
  }
  DenseTensor res;
  res.ShareDataWith(src);
  res.Resize(common::flatten_to_2d(src.dims(), num_col_dims));
  return res;
}

template <typename T>
T GetValue(const DenseTensor* x) {
  T value = static_cast<T>(0);
  if (x->place().GetType() != AllocationType::CPU) {
    DenseTensor cpu_x{};
    phi::DeviceContextPool& pool = phi::DeviceContextPool::Instance();
    phi::DeviceContext* dev_ctx = pool.Get(x->place());
    phi::Copy(*dev_ctx, *x, phi::CPUPlace(), true, &cpu_x);
    value = cpu_x.data<T>()[0];
  } else {
    value = x->data<T>()[0];
  }
  return value;
}

template bool GetValue(const DenseTensor* x);

template int16_t GetValue(const DenseTensor* x);

template int GetValue(const DenseTensor* x);

template int64_t GetValue(const DenseTensor* x);

template float GetValue(const DenseTensor* x);

template double GetValue(const DenseTensor* x);

template phi::dtype::bfloat16 GetValue(const DenseTensor* x);

template phi::dtype::float16 GetValue(const DenseTensor* x);

template phi::dtype::complex<float> GetValue(const DenseTensor* x);

template phi::dtype::complex<double> GetValue(const DenseTensor* x);

template <typename T>
std::vector<T> GetVectorFromTensor(const DenseTensor* x) {
  std::vector<T> vec_new_data;
  if (x->dtype() == DataType::INT32) {
    auto* data = x->data<int>();
    DenseTensor cpu_attr_tensor;
    if (x->place().GetType() != phi::AllocationType::CPU) {
      phi::DeviceContextPool& pool = phi::DeviceContextPool::Instance();
      auto dev_ctx = pool.Get(x->place());
      phi::Copy(*dev_ctx, *x, CPUPlace(), true, &cpu_attr_tensor);
      data = cpu_attr_tensor.data<int>();
    }
    vec_new_data = std::vector<T>(data, data + x->numel());
  } else if (x->dtype() == DataType::INT64) {
    auto* data = x->data<int64_t>();
    DenseTensor cpu_attr_tensor;
    if (x->place().GetType() != phi::AllocationType::CPU) {
      phi::DeviceContextPool& pool = phi::DeviceContextPool::Instance();
      auto dev_ctx = pool.Get(x->place());
      phi::Copy(*dev_ctx, *x, CPUPlace(), true, &cpu_attr_tensor);
      data = cpu_attr_tensor.data<int64_t>();
    }
    // NOTE: Converting int64 to int32 may cause data overflow.
    vec_new_data = std::vector<T>(data, data + x->numel());
  } else {
    PADDLE_THROW(common::errors::InvalidArgument(
        "The dtype of Tensor must be int32 or int64, but received: %s",
        x->dtype()));
  }
  return vec_new_data;
}

template std::vector<int32_t> GetVectorFromTensor(const DenseTensor* x);

template std::vector<int64_t> GetVectorFromTensor(const DenseTensor* x);

namespace {

template <typename T>
std::vector<T> _GetVectorFromTensor(const DenseTensor* x) {
  auto* data = x->data<T>();
  DenseTensor cpu_attr_tensor;
  if (x->place().GetType() != phi::AllocationType::CPU) {
    phi::DeviceContextPool& pool = phi::DeviceContextPool::Instance();
    auto dev_ctx = pool.Get(x->place());
    phi::Copy(*dev_ctx, *x, CPUPlace(), true, &cpu_attr_tensor);
    data = cpu_attr_tensor.data<T>();
  }
  return std::vector<T>(data, data + x->numel());
}

}  // namespace

namespace {

// Whether num_rows rows of row_numel elements, consecutive rows starting
// row_stride elements apart, lie within the first numel elements:
// (num_rows - 1) * row_stride + row_numel <= numel, written so that no
// argument can overflow it.
bool RowsFit(int64_t numel,
             int64_t row_stride,
             int64_t row_numel,
             int64_t num_rows) {
  return row_numel <= numel &&
         (num_rows == 1 || row_stride <= (numel - row_numel) / (num_rows - 1));
}

}  // namespace

void CopyRows(const DenseTensor& src,
              int64_t src_row_stride,
              int64_t dst_row_stride,
              int64_t row_numel,
              int64_t num_rows,
              DenseTensor* dst) {
  PADDLE_ENFORCE_NOT_NULL(
      dst, common::errors::InvalidArgument("CopyRows: dst is nullptr."));
  PADDLE_ENFORCE_EQ(src.initialized() && dst->initialized(),
                    true,
                    common::errors::PreconditionNotMet(
                        "CopyRows: src and dst must be initialized."));
  PADDLE_ENFORCE_EQ(src.meta().is_contiguous() && dst->meta().is_contiguous(),
                    true,
                    common::errors::InvalidArgument(
                        "CopyRows: src and dst must be contiguous."));
  PADDLE_ENFORCE_EQ(
      src.dtype(),
      dst->dtype(),
      common::errors::InvalidArgument(
          "CopyRows: src is %s but dst is %s.", src.dtype(), dst->dtype()));
  PADDLE_ENFORCE_EQ(src.place(),
                    dst->place(),
                    common::errors::InvalidArgument(
                        "CopyRows: src is on %s but dst is on %s.",
                        src.place(),
                        dst->place()));
  PADDLE_ENFORCE_EQ(
      row_numel > 0 && num_rows > 0,
      true,
      common::errors::InvalidArgument(
          "CopyRows: row_numel and num_rows must be positive, but received "
          "row_numel = %lld, num_rows = %lld.",
          row_numel,
          num_rows));
  PADDLE_ENFORCE_EQ(
      src_row_stride >= row_numel && dst_row_stride >= row_numel,
      true,
      common::errors::InvalidArgument(
          "CopyRows: a row stride must be at least row_numel = %lld, but "
          "received src_row_stride = %lld, dst_row_stride = %lld.",
          row_numel,
          src_row_stride,
          dst_row_stride));
  PADDLE_ENFORCE_EQ(
      RowsFit(src.numel(), src_row_stride, row_numel, num_rows),
      true,
      common::errors::OutOfRange(
          "CopyRows: %lld rows of %lld elements with a row stride of %lld do "
          "not fit in the %lld elements of src.",
          num_rows,
          row_numel,
          src_row_stride,
          src.numel()));
  PADDLE_ENFORCE_EQ(
      RowsFit(dst->numel(), dst_row_stride, row_numel, num_rows),
      true,
      common::errors::OutOfRange(
          "CopyRows: %lld rows of %lld elements with a row stride of %lld do "
          "not fit in the %lld elements of dst.",
          num_rows,
          row_numel,
          dst_row_stride,
          dst->numel()));

  const size_t element_size = SizeOf(src.dtype());
  const size_t row_bytes = row_numel * element_size;
  const size_t src_pitch = src_row_stride * element_size;
  const size_t dst_pitch = dst_row_stride * element_size;
  const char* src_ptr = static_cast<const char*>(src.data());
  char* dst_ptr = static_cast<char*>(dst->data());
  PADDLE_ENFORCE_EQ(
      src_ptr + (num_rows - 1) * src_pitch + row_bytes <= dst_ptr ||
          dst_ptr + (num_rows - 1) * dst_pitch + row_bytes <= src_ptr,
      true,
      common::errors::InvalidArgument(
          "CopyRows: the rows of src and dst overlap."));

  const Place& place = src.place();
  if (place.GetType() == AllocationType::CPU) {
    for (int64_t row = 0; row < num_rows; ++row) {
      std::memcpy(
          dst_ptr + row * dst_pitch, src_ptr + row * src_pitch, row_bytes);
    }
    return;
  }
#ifdef PADDLE_WITH_CUDA
  if (place.GetType() == AllocationType::GPU) {
    const auto* gpu_context = static_cast<const GPUContext*>(
        DeviceContextPool::Instance().Get(place));
    backends::gpu::SetDeviceId(place.GetDeviceId());
    backends::gpu::GpuMemcpy2DAsync(dst_ptr,
                                    dst_pitch,
                                    src_ptr,
                                    src_pitch,
                                    row_bytes,
                                    num_rows,
                                    gpuMemcpyDeviceToDevice,
                                    gpu_context->stream());
    return;
  }
#endif
  PADDLE_THROW(common::errors::Unimplemented(
      "CopyRows supports CPU and CUDA GPU tensors, but received %s.", place));
}

template <>
std::vector<float> GetVectorFromTensor<float>(const DenseTensor* x) {
  if (x->dtype() != DataType::FLOAT32) {
    PADDLE_THROW(common::errors::InvalidArgument(
        "The dtype of Tensor must be float32, but received: %s", x->dtype()));
  }
  return _GetVectorFromTensor<float>(x);
}

template <>
std::vector<double> GetVectorFromTensor<double>(const DenseTensor* x) {
  if (x->dtype() != DataType::FLOAT64) {
    PADDLE_THROW(common::errors::InvalidArgument(
        "The dtype of Tensor must be float64, but received: %s", x->dtype()));
  }
  return _GetVectorFromTensor<double>(x);
}

}  // namespace phi
