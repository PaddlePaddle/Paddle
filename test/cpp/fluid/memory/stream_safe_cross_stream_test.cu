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

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <thread>  // NOLINT
#include <vector>

#include "paddle/phi/backends/context_pool.h"
#ifdef PADDLE_WITH_CUDA
#include "paddle/phi/backends/gpu/cuda/cuda_graph.h"
#endif
#include "paddle/phi/backends/gpu/gpu_context.h"
#include "paddle/phi/backends/gpu/gpu_info.h"
#include "paddle/phi/common/memory_utils.h"
#include "paddle/phi/core/cuda_stream.h"
#include "paddle/phi/core/memory/allocation/allocator_facade.h"
#include "paddle/phi/core/memory/allocation/auto_growth_best_fit_allocator.h"
#include "paddle/phi/core/memory/allocation/cuda_allocator.h"
#include "paddle/phi/core/memory/allocation/stream_safe_cuda_allocator.h"
#include "paddle/phi/core/memory/malloc.h"

#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
namespace paddle::memory::allocation {
namespace {

// Upper-bound spin timeout (~5-10s) so a kernel never hangs indefinitely if a
// host assertion aborts before releasing the mapped flag.
constexpr uint64_t kMaxSpinTimeoutCycles = 15000000000ULL;

__global__ void WaitFlagAndWriteKernel(volatile uint32_t* mapped_words,
                                       uint32_t* dst,
                                       uint32_t value,
                                       uint64_t max_cycles) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    uint64_t start = clock64();
    while (mapped_words[0] == 0 && (clock64() - start) < max_cycles) {
    }
    if (mapped_words[0] == 0) {
      mapped_words[1] = 1;
    }
    if (dst != nullptr) {
      dst[0] = value;
    }
  }
}

__global__ void ShortWriteKernel(uint32_t* dst, uint32_t value) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    dst[0] = value;
  }
}

#ifdef PADDLE_WITH_CUDA
#define GPU_TEST_CALL(fn, ...) cuda##fn(__VA_ARGS__)
#define GPU_TEST_D2H cudaMemcpyDeviceToHost
#define GPU_TEST_ALLOC_MAPPED(p, n) cudaHostAlloc((p), (n), cudaHostAllocMapped)
#define GPU_TEST_ALLOC_PINNED(p, n) cudaHostAlloc((p), (n), 0)
#define GPU_TEST_FREE_HOST(p) cudaFreeHost(p)
#else
#define GPU_TEST_CALL(fn, ...) hip##fn(__VA_ARGS__)
#define GPU_TEST_D2H hipMemcpyDeviceToHost
#define GPU_TEST_ALLOC_MAPPED(p, n) \
  hipHostMalloc((p), (n), hipHostMallocMapped | hipHostMallocCoherent)
#define GPU_TEST_ALLOC_PINNED(p, n) hipHostMalloc((p), (n), 0)
#define GPU_TEST_FREE_HOST(p) hipHostFree(p)
#endif

gpuError_t LaunchWaitAndWrite(volatile uint32_t* dev_flag,
                              uint32_t* dst,
                              uint32_t value,
                              gpuStream_t stream) {
#ifdef PADDLE_WITH_HIP
  hipLaunchKernelGGL(WaitFlagAndWriteKernel,
                     dim3(1),
                     dim3(1),
                     0,
                     stream,
                     dev_flag,
                     dst,
                     value,
                     kMaxSpinTimeoutCycles);
#else
  WaitFlagAndWriteKernel<<<1, 1, 0, stream>>>(
      dev_flag, dst, value, kMaxSpinTimeoutCycles);
#endif
  return GPU_TEST_CALL(GetLastError);
}

gpuError_t LaunchShortWrite(uint32_t* dst, uint32_t value, gpuStream_t stream) {
#ifdef PADDLE_WITH_HIP
  hipLaunchKernelGGL(ShortWriteKernel, dim3(1), dim3(1), 0, stream, dst, value);
#else
  ShortWriteKernel<<<1, 1, 0, stream>>>(dst, value);
#endif
  return GPU_TEST_CALL(GetLastError);
}

// Host-controlled mapped pinned flag for deterministic in-flight GPU kernels.
// Destructor always releases the flag and synchronizes registered streams
// before freeing host memory, preventing hangs or illegal access on failure.
class MappedReleaseFlag {
 public:
  MappedReleaseFlag() {
    void* host_raw = nullptr;
    void* dev_raw = nullptr;
    PADDLE_ENFORCE_GPU_SUCCESS(
        GPU_TEST_ALLOC_MAPPED(&host_raw, 2 * sizeof(uint32_t)));
    PADDLE_ENFORCE_GPU_SUCCESS(
        GPU_TEST_CALL(HostGetDevicePointer, &dev_raw, host_raw, 0));
    host_ptr_ = static_cast<volatile uint32_t*>(host_raw);
    dev_ptr_ = static_cast<volatile uint32_t*>(dev_raw);
    host_ptr_[0] = 0;  // release flag
    host_ptr_[1] = 0;  // timed_out indicator
    std::atomic_thread_fence(std::memory_order_seq_cst);
  }

  ~MappedReleaseFlag() {
    Release();
    for (gpuStream_t s : streams_) {
      if (s != nullptr) {
        (void)GPU_TEST_CALL(StreamSynchronize, s);
      }
    }
    if (host_ptr_ != nullptr) {
      (void)GPU_TEST_FREE_HOST(const_cast<uint32_t*>(host_ptr_));
    }
  }

  void TrackStream(gpuStream_t s) { streams_.push_back(s); }

  void Release() {
    if (host_ptr_ != nullptr && !released_) {
      host_ptr_[0] = 1;
      std::atomic_thread_fence(std::memory_order_seq_cst);
      released_ = true;
    }
  }

  bool TimedOut() const { return host_ptr_ != nullptr && host_ptr_[1] != 0; }
  volatile uint32_t* dev_ptr() const { return dev_ptr_; }

  MappedReleaseFlag(const MappedReleaseFlag&) = delete;
  MappedReleaseFlag& operator=(const MappedReleaseFlag&) = delete;

 private:
  volatile uint32_t* host_ptr_{nullptr};
  volatile uint32_t* dev_ptr_{nullptr};
  std::vector<gpuStream_t> streams_;
  bool released_{false};
};

class PinnedUint32 {
 public:
  PinnedUint32() {
    void* raw = nullptr;
    PADDLE_ENFORCE_GPU_SUCCESS(GPU_TEST_ALLOC_PINNED(&raw, sizeof(uint32_t)));
    ptr_ = static_cast<uint32_t*>(raw);
    *ptr_ = 0;
  }
  ~PinnedUint32() {
    if (ptr_ != nullptr) {
      (void)GPU_TEST_FREE_HOST(ptr_);
    }
  }
  uint32_t* ptr() { return ptr_; }
  uint32_t value() const { return *ptr_; }
  PinnedUint32(const PinnedUint32&) = delete;
  PinnedUint32& operator=(const PinnedUint32&) = delete;

 private:
  uint32_t* ptr_{nullptr};
};

class ScopedContextStreamGuard {
 public:
  ScopedContextStreamGuard(phi::GPUContext* ctx,
                           phi::CUDAStream* next,
                           phi::CUDAStream* orig)
      : ctx_(ctx), orig_(orig) {
    ctx_->SetCUDAStream(next, /*clear=*/false);
  }
  ~ScopedContextStreamGuard() { ctx_->SetCUDAStream(orig_, /*clear=*/false); }
  ScopedContextStreamGuard(const ScopedContextStreamGuard&) = delete;
  ScopedContextStreamGuard& operator=(const ScopedContextStreamGuard&) = delete;

 private:
  phi::GPUContext* ctx_;
  phi::CUDAStream* orig_;
};

phi::CUDAStream MakeNBStream(const phi::GPUPlace& place) {
  return phi::CUDAStream(
      place, /*priority=*/0, phi::CUDAStream::StreamFlag::kStreamNonBlocking);
}

// Caching underlying allocator: FreeImpl only returns blocks to host-side free
// lists and never invokes synchronizing cudaFree/hipFree while kernels run.
class CountingUnderlyingAllocator : public Allocator {
 public:
  explicit CountingUnderlyingAllocator(const phi::GPUPlace& place)
      : inner_(std::make_shared<AutoGrowthBestFitAllocator>(
            std::make_shared<CUDAAllocator>(place),
            256,
            /*chunk_size=*/1 << 20,
            /*allow_free_idle_chunk=*/true)) {}

  bool IsAllocThreadSafe() const override { return true; }
  int alloc_count() const { return alloc_count_.load(); }
  int free_count() const { return free_count_.load(); }

 protected:
  phi::Allocation* AllocateImpl(size_t size) override {
    alloc_count_.fetch_add(1);
    return inner_->Allocate(size).release();
  }
  void FreeImpl(phi::Allocation* allocation) override {
    free_count_.fetch_add(1);
    inner_->Free(allocation);
  }

 private:
  std::shared_ptr<Allocator> inner_;
  std::atomic<int> alloc_count_{0};
  std::atomic<int> free_count_{0};
};

}  // namespace

TEST(StreamSafeCrossStreamTest, MemoryUtilsAllocUsesCurrentStream) {
  auto& facade = AllocatorFacade::Instance();
  if (!facade.IsStreamSafeCUDAAllocatorUsed() &&
      !facade.IsCUDAMallocAsyncAllocatorUsed()) {
    return;
  }

  phi::GPUPlace place(0);
  auto* ctx = static_cast<phi::GPUContext*>(
      phi::DeviceContextPool::Instance().Get(place));
  auto* original = ctx->cuda_stream();
  auto side = MakeNBStream(place);
  ASSERT_NE(side.raw_stream(), original->raw_stream());
  {
    ScopedContextStreamGuard guard(ctx, &side, original);
    EXPECT_EQ(GetStream(phi::memory_utils::Alloc(place, 256)),
              side.raw_stream());
    EXPECT_EQ(GetStream(phi::memory_utils::AllocShared(place, 256)),
              side.raw_stream());
    EXPECT_EQ(GetStream(phi::memory_utils::Alloc(
                  place, 256, phi::Stream(original->id()))),
              original->raw_stream());
  }
  EXPECT_EQ(GetStream(phi::memory_utils::Alloc(place, 256)),
            original->raw_stream());
  EXPECT_EQ(GetStream(phi::memory_utils::AllocShared(place, 256)),
            original->raw_stream());
}

TEST(StreamSafeCrossStreamTest, AutoRecordCrossStreamFreeAndReclaim) {
  phi::GPUPlace place(0);
  auto* ctx = static_cast<phi::GPUContext*>(
      phi::DeviceContextPool::Instance().Get(place));
  phi::CUDAStream* orig_stream = ctx->cuda_stream();
  ASSERT_NE(orig_stream, nullptr);

  auto side_stream = MakeNBStream(place);
  auto underlying = std::make_shared<CountingUnderlyingAllocator>(place);
  auto ss_alloc = std::make_shared<StreamSafeCUDAAllocator>(
      underlying, place, orig_stream->raw_stream());
  EXPECT_FALSE(ss_alloc->AutoRecordCrossStreamFree());
  ss_alloc->SetAutoRecordCrossStreamFree(true);
  EXPECT_TRUE(ss_alloc->AutoRecordCrossStreamFree());

  PinnedUint32 observed;
  auto a = ss_alloc->Allocate(4096);
  void* a_ptr = a->ptr();
  ASSERT_NE(a_ptr, nullptr);

  // Declare `flag` AFTER `a` and `observed` so early ASSERT failure releases
  // and syncs `side_stream` before freeing either buffer.
  MappedReleaseFlag flag;
  flag.TrackStream(side_stream.raw_stream());

  // Switch active stream to side_stream, launch gated write + async D2H copy
  // to pinned host memory, then drop `a` without calling RecordStream.
  {
    ScopedContextStreamGuard stream_guard(ctx, &side_stream, orig_stream);
    ASSERT_EQ(LaunchWaitAndWrite(flag.dev_ptr(),
                                 static_cast<uint32_t*>(a_ptr),
                                 0x12345678u,
                                 side_stream.raw_stream()),
              gpuSuccess);
    ASSERT_EQ(GPU_TEST_CALL(MemcpyAsync,
                            observed.ptr(),
                            a_ptr,
                            sizeof(uint32_t),
                            GPU_TEST_D2H,
                            side_stream.raw_stream()),
              gpuSuccess);
    a.reset();
  }

  // Deterministic while `flag` is held: `a` must stay pending and cannot alias.
  EXPECT_EQ(ss_alloc->PendingUnfreedCount(), static_cast<size_t>(1));
  EXPECT_EQ(underlying->free_count(), 0);
  EXPECT_EQ(ss_alloc->ReclaimCompletedPending(), static_cast<size_t>(0));

  auto b = ss_alloc->Allocate(4096);
  EXPECT_NE(b->ptr(), a_ptr);
  ASSERT_EQ(LaunchShortWrite(static_cast<uint32_t*>(b->ptr()),
                             0xDEADBEEFu,
                             orig_stream->raw_stream()),
            gpuSuccess);
  b.reset();

  // Release side_stream kernel and verify uncorrupted value & reclaim.
  flag.Release();
  phi::backends::gpu::GpuStreamSync(side_stream.raw_stream());
  phi::backends::gpu::GpuStreamSync(orig_stream->raw_stream());
  EXPECT_FALSE(flag.TimedOut());
  EXPECT_EQ(observed.value(), 0x12345678u);

  EXPECT_EQ(ss_alloc->ReclaimCompletedPending(), static_cast<size_t>(1));
  EXPECT_EQ(ss_alloc->PendingUnfreedCount(), static_cast<size_t>(0));
  EXPECT_EQ(underlying->free_count(), 2);

  // Disabling auto-record restores direct free on cross-stream drop.
  ss_alloc->SetAutoRecordCrossStreamFree(false);
  EXPECT_FALSE(ss_alloc->AutoRecordCrossStreamFree());
  auto c = ss_alloc->Allocate(4096);
  {
    ScopedContextStreamGuard stream_guard(ctx, &side_stream, orig_stream);
    c.reset();
  }
  EXPECT_EQ(ss_alloc->PendingUnfreedCount(), static_cast<size_t>(0));
  EXPECT_EQ(underlying->free_count(), 3);
}

TEST(StreamSafeCrossStreamTest, SingleStreamFastPathAndEraseStream) {
  phi::GPUPlace place(0);
  auto s1 = MakeNBStream(place);
  auto s2 = MakeNBStream(place);

  auto underlying = std::make_shared<CountingUnderlyingAllocator>(place);
  auto ss_alloc = std::make_shared<StreamSafeCUDAAllocator>(
      underlying, place, s1.raw_stream());

  // Single-stream fast path: no cross-stream events recorded.
  EXPECT_EQ(phi::TryGetActiveCUDAStream(phi::CPUPlace()), nullptr);
  EXPECT_EQ(phi::TryGetActiveCUDAStream(phi::GPUPlace(999)), nullptr);
  auto single = ss_alloc->Allocate(2048);
  auto* single_raw = static_cast<StreamSafeCUDAAllocation*>(single.get());
  EXPECT_FALSE(single_raw->RecordStream(s1.raw_stream()));
  EXPECT_TRUE(single_raw->CanBeFreed());
  single.reset();
  EXPECT_EQ(ss_alloc->PendingUnfreedCount(), static_cast<size_t>(0));
  EXPECT_EQ(underlying->free_count(), 1);

  // EraseStream removes an active in-flight event so CanBeFreed succeeds.
  {
    auto erased = ss_alloc->Allocate(2048);
    auto* erased_raw = static_cast<StreamSafeCUDAAllocation*>(erased.get());
    MappedReleaseFlag flag;
    flag.TrackStream(s2.raw_stream());
    ASSERT_EQ(LaunchWaitAndWrite(flag.dev_ptr(),
                                 static_cast<uint32_t*>(erased->ptr()),
                                 0x11u,
                                 s2.raw_stream()),
              gpuSuccess);
    ASSERT_TRUE(erased_raw->RecordStream(s2.raw_stream()));
    EXPECT_FALSE(erased_raw->CanBeFreed());
    erased_raw->EraseStream(s2.raw_stream());
    EXPECT_TRUE(erased_raw->CanBeFreed());
    flag.Release();
    phi::backends::gpu::GpuStreamSync(s2.raw_stream());
    EXPECT_FALSE(flag.TimedOut());
    erased.reset();
    EXPECT_EQ(underlying->free_count(), 2);
  }
  EXPECT_EQ(GPU_TEST_CALL(GetLastError), gpuSuccess);
}

TEST(StreamSafeCrossStreamTest, ConcurrentRecordEraseAndCanBeFreed) {
  phi::GPUPlace place(0);
  auto s_main = MakeNBStream(place);
  auto s1 = MakeNBStream(place);
  auto s2 = MakeNBStream(place);

  auto underlying = std::make_shared<CountingUnderlyingAllocator>(place);
  auto ss_alloc = std::make_shared<StreamSafeCUDAAllocator>(
      underlying, place, s_main.raw_stream());

  MappedReleaseFlag flag;
  flag.TrackStream(s1.raw_stream());
  flag.TrackStream(s2.raw_stream());
  ASSERT_EQ(LaunchWaitAndWrite(flag.dev_ptr(), nullptr, 0u, s1.raw_stream()),
            gpuSuccess);
  ASSERT_EQ(LaunchWaitAndWrite(flag.dev_ptr(), nullptr, 0u, s2.raw_stream()),
            gpuSuccess);

  auto blk = ss_alloc->Allocate(4096);
  auto* ss_raw = static_cast<StreamSafeCUDAAllocation*>(blk.get());

  std::atomic<int> ready{0};
  std::atomic<bool> go{false};
  std::atomic<bool> stop{false};

  std::thread recorder([&]() {
    ready.fetch_add(1, std::memory_order_release);
    while (!go.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    for (int i = 0; i < 200; ++i) {
      ss_raw->RecordStream((i & 1) == 0 ? s1.raw_stream() : s2.raw_stream());
      if ((i % 7) == 0) {
        ss_raw->EraseStream((i & 1) == 0 ? s2.raw_stream() : s1.raw_stream());
      }
    }
    stop.store(true, std::memory_order_release);
  });
  std::thread poller([&]() {
    ready.fetch_add(1, std::memory_order_release);
    while (!go.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    while (!stop.load(std::memory_order_acquire)) {
      (void)ss_raw->CanBeFreed();
    }
  });
  while (ready.load(std::memory_order_acquire) < 2) {
    std::this_thread::yield();
  }
  go.store(true, std::memory_order_release);
  recorder.join();
  poller.join();

  flag.Release();
  phi::backends::gpu::GpuStreamSync(s1.raw_stream());
  phi::backends::gpu::GpuStreamSync(s2.raw_stream());
  EXPECT_FALSE(flag.TimedOut());
  EXPECT_TRUE(ss_raw->CanBeFreed());
  blk.reset();
  EXPECT_EQ(ss_alloc->PendingUnfreedCount(), static_cast<size_t>(0));
  EXPECT_EQ(underlying->free_count(), 1);
  EXPECT_EQ(GPU_TEST_CALL(GetLastError), gpuSuccess);
}

TEST(StreamSafeCrossStreamTest, ConcurrentFreeAndReclaimCompletedPending) {
  phi::GPUPlace place(0);
  auto s_main = MakeNBStream(place);
  auto s_side = MakeNBStream(place);

  auto underlying = std::make_shared<CountingUnderlyingAllocator>(place);
  auto ss_alloc = std::make_shared<StreamSafeCUDAAllocator>(
      underlying, place, s_main.raw_stream());

  constexpr int kNumAllocs = 64;
  std::atomic<bool> producers_done{false};
  std::atomic<size_t> total_reclaimed{0};

  // Gate s_side behind a mapped flag so all 64 cross-stream frees are
  // deterministically deferred to `unfreed_allocations_` before release.
  MappedReleaseFlag flag;
  flag.TrackStream(s_side.raw_stream());
  ASSERT_EQ(
      LaunchWaitAndWrite(flag.dev_ptr(), nullptr, 0u, s_side.raw_stream()),
      gpuSuccess);

  std::thread reclaimer([&]() {
    while (!producers_done.load(std::memory_order_acquire)) {
      total_reclaimed.fetch_add(ss_alloc->ReclaimCompletedPending(),
                                std::memory_order_relaxed);
      std::this_thread::yield();
    }
  });
  struct ReclaimerJoinGuard {
    std::atomic<bool>* done;
    std::thread* th;
    ~ReclaimerJoinGuard() {
      done->store(true, std::memory_order_release);
      if (th->joinable()) {
        th->join();
      }
    }
  } join_guard{&producers_done, &reclaimer};

  for (int i = 0; i < kNumAllocs; ++i) {
    auto blk = ss_alloc->Allocate(4096);
    EXPECT_EQ(LaunchShortWrite(static_cast<uint32_t*>(blk->ptr()),
                               static_cast<uint32_t>(i),
                               s_side.raw_stream()),
              gpuSuccess);
    EXPECT_TRUE(static_cast<StreamSafeCUDAAllocation*>(blk.get())->RecordStream(
        s_side.raw_stream()));
    blk.reset();
  }
  EXPECT_EQ(ss_alloc->PendingUnfreedCount(), static_cast<size_t>(kNumAllocs));

  // Release s_side while the reclaimer thread is actively polling.
  flag.Release();
  phi::backends::gpu::GpuStreamSync(s_side.raw_stream());
  EXPECT_FALSE(flag.TimedOut());
  producers_done.store(true, std::memory_order_release);
  reclaimer.join();

  total_reclaimed.fetch_add(ss_alloc->ReclaimCompletedPending(),
                            std::memory_order_relaxed);
  EXPECT_EQ(ss_alloc->PendingUnfreedCount(), static_cast<size_t>(0));
  EXPECT_EQ(underlying->free_count(), underlying->alloc_count());
  EXPECT_EQ(underlying->alloc_count(), kNumAllocs);
  EXPECT_EQ(total_reclaimed.load(), static_cast<size_t>(kNumAllocs));
}

#ifdef PADDLE_WITH_CUDA
TEST(StreamSafeCrossStreamTest, CanBeFreedDuringGraphCapture) {
  phi::GPUPlace place(0);
  auto s_main = MakeNBStream(place);
  auto s_side = MakeNBStream(place);
  auto underlying = std::make_shared<CountingUnderlyingAllocator>(place);
  auto ss_alloc = std::make_shared<StreamSafeCUDAAllocator>(
      underlying, place, s_main.raw_stream());

  auto blk_busy = ss_alloc->Allocate(4096);
  auto blk_erased = ss_alloc->Allocate(4096);
  auto* raw_busy = static_cast<StreamSafeCUDAAllocation*>(blk_busy.get());
  auto* raw_erased = static_cast<StreamSafeCUDAAllocation*>(blk_erased.get());
  EXPECT_TRUE(raw_erased->RecordStream(s_side.raw_stream()));
  raw_erased->EraseStream(s_side.raw_stream());

  phi::backends::gpu::CUDAGraph::BeginCapture(
      place, s_side.raw_stream(), cudaStreamCaptureModeRelaxed);
  EXPECT_TRUE(raw_busy->RecordStream(s_side.raw_stream()));
  EXPECT_FALSE(raw_busy->CanBeFreed());
  EXPECT_TRUE(raw_erased->CanBeFreed());
  auto captured = phi::backends::gpu::CUDAGraph::EndCapture();
  EXPECT_NE(captured, nullptr);

  blk_busy.reset();
  blk_erased.reset();
  phi::backends::gpu::GpuStreamSync(s_side.raw_stream());
  ss_alloc->ReclaimCompletedPending();
  EXPECT_EQ(ss_alloc->PendingUnfreedCount(), static_cast<size_t>(0));
  EXPECT_EQ(underlying->free_count(), underlying->alloc_count());
}

TEST(StreamSafeCrossStreamTest, AutoRecordFailureSkipsPrematureFree) {
  phi::GPUPlace place(0);
  auto* ctx = static_cast<phi::GPUContext*>(
      phi::DeviceContextPool::Instance().Get(place));
  phi::CUDAStream* orig_stream = ctx->cuda_stream();
  ASSERT_NE(orig_stream, nullptr);

  auto side_stream = MakeNBStream(place);
  auto underlying = std::make_shared<CountingUnderlyingAllocator>(place);
  auto ss_alloc = std::make_shared<StreamSafeCUDAAllocator>(
      underlying, place, orig_stream->raw_stream());
  ss_alloc->SetAutoRecordCrossStreamFree(true);

  auto blk = ss_alloc->Allocate(4096);
  auto* raw = static_cast<StreamSafeCUDAAllocation*>(blk.get());

  // Put side_stream into an invalidated capture state without setting Paddle's
  // CUDAGraph thread-capturing flag so RecordStream throws and the catch
  // fallback's cudaStreamSynchronize(side_stream) also fails.
  ASSERT_EQ(cudaStreamBeginCapture(side_stream.raw_stream(),
                                   cudaStreamCaptureModeRelaxed),
            cudaSuccess);
  EXPECT_NE(cudaStreamSynchronize(side_stream.raw_stream()), cudaSuccess);

  {
    ScopedContextStreamGuard stream_guard(ctx, &side_stream, orig_stream);
    blk.reset();
  }

  // FreeImpl must skip premature deletion and not enqueue a broken record.
  EXPECT_EQ(underlying->free_count(), 0);
  EXPECT_EQ(ss_alloc->PendingUnfreedCount(), static_cast<size_t>(0));

  cudaGraph_t graph = nullptr;
  EXPECT_NE(cudaStreamEndCapture(side_stream.raw_stream(), &graph),
            cudaSuccess);
  if (graph != nullptr) {
    cudaGraphDestroy(graph);
  }
  (void)cudaGetLastError();

  // Clean up the intentionally retained allocation and created event.
  raw->EraseStream(side_stream.raw_stream());
  delete raw;
  EXPECT_EQ(underlying->free_count(), 1);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}
#endif

}  // namespace paddle::memory::allocation
#endif  // defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
