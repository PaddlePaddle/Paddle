// Copyright (c) 2022 PaddlePaddle Authors. All Rights Reserved.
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

#include "paddle/fluid/distributed/collective/process_group_nccl.h"

#include <atomic>
#include <cstring>

#include "glog/logging.h"
#include "paddle/common/flags.h"
#include "paddle/fluid/distributed/collective/common.h"
#include "paddle/phi/api/lib/utils/allocator.h"
#include "paddle/phi/backends/gpu/gpu_info.h"
#include "paddle/phi/common/memory_utils.h"
#include "paddle/phi/core/distributed/check/nccl_dynamic_check.h"
#include "paddle/phi/core/distributed/check/static_check.h"
#include "paddle/phi/core/distributed/comm_task_manager.h"
#include "paddle/phi/core/distributed/nccl_comm_task.h"
#include "paddle/phi/core/distributed/nccl_tools.h"
#include "paddle/phi/core/distributed/utils.h"
#include "paddle/phi/core/enforce.h"
#include "paddle/phi/core/platform/cuda_device_guard.h"
#include "paddle/phi/core/platform/device/gpu/nccl_helper.h"
#include "paddle/phi/core/utils/data_type.h"
#include "paddle/utils/string/string_helper.h"

#ifdef PADDLE_WITH_GIN_OVERLAP
#include "paddle/fluid/distributed/collective/gin_overlap/kernels/comm.h"
#endif

COMMON_DECLARE_bool(benchmark);
COMMON_DECLARE_bool(benchmark_nccl);
COMMON_DECLARE_bool(nccl_blocking_wait);
COMMON_DECLARE_bool(use_stream_safe_cuda_allocator);
COMMON_DECLARE_bool(use_cuda_malloc_async_allocator);
COMMON_DECLARE_bool(enable_async_trace);
COMMON_DECLARE_bool(eager_communication_connection);
COMMON_DECLARE_bool(enable_nccl_dynamic_check);

constexpr int64_t kWaitBlockTImeout = 10;

namespace paddle::distributed {

using phi::distributed::CheckSizeOnEachRank;
using phi::distributed::IsP2POP;
using phi::distributed::NCCLDTypeToString;
using phi::distributed::NCCLRedTypeToString;
using phi::distributed::SerializeNCCLUniqueId;
using phi::distributed::ToNCCLRedType;

uint64_t ProcessGroupNCCL::s_group_call_counter = 0;

namespace {

bool IsCommBufferRegistered(phi::distributed::NCCLCommContext* comm_context,
                            const phi::DenseTensor& tensor) {
  return comm_context->IsRegistered(
      tensor.data(), tensor.numel() * phi::SizeOf(tensor.dtype()));
}

// Raises Unavailable when the GIN primitives cannot be used.
void CheckGinSupported() {
  PADDLE_ENFORCE_EQ(
      ProcessGroupNCCL::IsGinSupported(),
      true,
      common::errors::Unavailable(
          "The GIN primitives of ProcessGroupNCCL are not "
          "available. They need Paddle built with PADDLE_WITH_GIN_OVERLAP "
          "(WITH_DISTRIBUTE, WITH_GPU and WITH_NCCL for an arch of sm_90 or "
          "newer, CUDA 13.0 or newer and NCCL 2.30.7 or newer with "
          "nccl_device.h), a GPU of compute capability 9.0 or newer, and a "
          "loaded NCCL library that provides the device API."));
}

#ifdef PADDLE_WITH_GIN_OVERLAP
// Checks that [offset, offset + bytes) lies in `window` and that `offset` is
// a multiple of `alignment`, and returns the start of the window's buffer.
// `range_name` names the argument in the error.
void* CheckWindowRange(phi::distributed::NCCLCommContext* comm_context,
                       void* window,
                       size_t offset,
                       size_t bytes,
                       size_t alignment,
                       const char* range_name) {
  void* window_base = nullptr;
  size_t window_bytes = 0;
  PADDLE_ENFORCE_EQ(
      comm_context->GetWindowRange(window, &window_base, &window_bytes),
      true,
      common::errors::InvalidArgument(
          "The %s window %p is not registered on this process group.",
          range_name,
          window));
  PADDLE_ENFORCE_EQ(
      offset <= window_bytes && bytes <= window_bytes - offset,
      true,
      common::errors::InvalidArgument(
          "The %s range [%d, %d + %d) is outside window %p of %d bytes.",
          range_name,
          offset,
          offset,
          bytes,
          window,
          window_bytes));
  PADDLE_ENFORCE_EQ(offset % alignment,
                    static_cast<size_t>(0),
                    common::errors::InvalidArgument(
                        "The %s offset %d must be a multiple of %d bytes.",
                        range_name,
                        offset,
                        alignment));
  return window_base;
}

// Size and alignment of a counter.
constexpr size_t kCounterBytes = sizeof(uint64_t);
#endif

}  // namespace

ProcessGroupNCCL::NCCLTask::NCCLTask(const Place& place,
                                     int rank,
                                     CommType comm_type,
                                     bool sync_op,
                                     bool use_calc_stream,
                                     int gid)
    : TaskStream(rank, comm_type, sync_op, use_calc_stream),
      task_place_(place),
      gid_(gid) {
  if (!use_calc_stream) {
    comm_event_ = std::make_shared<platform::DeviceEvent>(
        place, platform::GenerateDeviceEventFlag());
  }
}

ProcessGroupNCCL::NCCLTask::~NCCLTask() = default;

bool ProcessGroupNCCL::NCCLTask::IsCompleted() {
  if (comm_event_) {
    return comm_event_->Query();
  } else {
    return true;
  }
}

void ProcessGroupNCCL::NCCLTask::UpdateWaitChain(
    const phi::DeviceContext& ctx) {
  if (comm_event_) {
    comm_event_->Record(&ctx);
  }
}

void ProcessGroupNCCL::NCCLTask::RemoveHolderStreamInGroup() {
  auto map = distributed::ProcessGroupMapFromGid::getInstance();
  distributed::ProcessGroup* pg = map->get(gid_);
  if (!pg) return;
  auto* pg_nccl = dynamic_cast<ProcessGroupNCCL*>(pg);
  if (!pg_nccl) return;
  pg_nccl->EraseTensorHolders();
}

// TODO(sheniang03): Add timeout for wait, now timeout unused
bool ProcessGroupNCCL::NCCLTask::Wait(std::chrono::milliseconds timeout) {
  // Warning here when use calc stream but also invoke waiting explicitly.
  if (UseCalcStream()) {
    VLOG(5) << "Warning: The communication is on calc stream, wait here is "
               "useless.";
    return true;
  }

  const auto* calc_ctx =
      platform::DeviceContextPool::Instance().Get(task_place_);
  if (comm_event_) {
    comm_event_->Wait(platform::Place2DeviceType(task_place_), calc_ctx);
  }

  if (FLAGS_nccl_blocking_wait) {
    // NOTE(shenliang03): It will block host for sync
    while (!IsCompleted()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(kWaitBlockTImeout));
    }
  }

  if (IsBlockCPUInWait()) {
    // If we use the work to do barrier, we should block cpu
#ifdef PADDLE_WITH_CUDA
    PADDLE_ENFORCE_GPU_SUCCESS(cudaDeviceSynchronize());
#else  // PADDLE_WITH_HIP
    PADDLE_ENFORCE_GPU_SUCCESS(hipDeviceSynchronize());
#endif
  }
  RemoveHolderStreamInGroup();
  return true;
}

// Same as Wait
void ProcessGroupNCCL::NCCLTask::Synchronize() { Wait(kWaitTimeout); }

ProcessGroupNCCL::ProcessGroupNCCL(
    const std::shared_ptr<phi::distributed::Store>& store,
    int rank,
    int size,
    int gid,
    int64_t timeout,
    int nccl_comm_init_option,
    std::shared_ptr<phi::distributed::NCCLConfig> nccl_config_ptr)
    : ProcessGroupWithStream(rank, size, gid),
      store_(store),
      place_to_calc_event_(),
      place_to_calc_ctx_(),
      place_to_comm_ctx_(),
      p2p_comm_seq_(),
      place_to_group_key_(),
      pg_timeout_(timeout),
      nccl_comm_init_option_(nccl_comm_init_option),
      allocation_stream_pairs_(),
      place_to_p2p_opts_(),
      create_count_(0),
      nccl_config_ptr_(nccl_config_ptr) {
  LOG(INFO) << "ProcessGroupNCCL pg_timeout_ " << pg_timeout_;
  LOG(INFO) << "ProcessGroupNCCL nccl_comm_init_option_ "
            << nccl_comm_init_option_;
  if (FLAGS_eager_communication_connection) {
    EagerConnect();
  }
}

ProcessGroupNCCL::ProcessGroupNCCL(
    SplitTag,
    int rank,
    int size,
    int gid,
    int64_t timeout,
    int nccl_comm_init_option,
    std::shared_ptr<phi::distributed::NCCLConfig> nccl_config_ptr)
    : ProcessGroupWithStream(rank, size, gid),
      store_(nullptr),
      place_to_calc_event_(),
      place_to_calc_ctx_(),
      place_to_comm_ctx_(),
      p2p_comm_seq_(),
      place_to_group_key_(),
      pg_timeout_(timeout),
      nccl_comm_init_option_(nccl_comm_init_option),
      allocation_stream_pairs_(),
      place_to_p2p_opts_(),
      create_count_(0),
      nccl_config_ptr_(std::move(nccl_config_ptr)),
      is_split_(true) {}

ProcessGroupNCCL::~ProcessGroupNCCL() {
  LOG(INFO) << "ProcessGroupNCCL destruct ";
  if (gid_ != kIgnoreId) {
    auto map = distributed::ProcessGroupMapFromGid::getInstance();
    map->erase(gid_, this);
  }
  if (is_split_) {
    auto& comm_context_manager =
        phi::distributed::CommContextManager::GetInstance();
    for (const auto& kv : place_to_group_key_) {
      comm_context_manager.Erase(kv.second);
    }
  }
  if (FLAGS_enable_async_trace) {
    auto& comm_task_manager = phi::distributed::CommTaskManager::GetInstance();
    comm_task_manager.Stop();
  }
}

void ProcessGroupNCCL::EraseStream(const DenseTensor& tensor) const {
  if (!tensor.initialized()) return;
  auto place = tensor.place();
  auto iter = place_to_comm_ctx_.find(GetKeyFromPlace(place));
  if (iter != place_to_comm_ctx_.end()) {
    memory::EraseStream(tensor.Holder(), iter->second->stream());
  }
}

void ProcessGroupNCCL::GroupStart() {
  NCCL_CHECK(phi::dynload::ncclGroupStart());
  ++s_group_call_counter;
}

void ProcessGroupNCCL::GroupEnd() {
  NCCL_CHECK(phi::dynload::ncclGroupEnd());
  --s_group_call_counter;
  // NOTE: This is to sync the calc stream and comm stream for debug using
  // batch_isend_irecv
  if (FLAGS_benchmark || FLAGS_benchmark_nccl) {
#ifdef PADDLE_WITH_CUDA
    PADDLE_ENFORCE_GPU_SUCCESS(cudaDeviceSynchronize());
#else  // PADDLE_WITH_HIP
    PADDLE_ENFORCE_GPU_SUCCESS(hipDeviceSynchronize());
#endif
  }
}

phi::DeviceContext* ProcessGroupNCCL::GetDeviceContext(
    const Place& place) const {
  return GetDeviceContext(place, /*use_calc_stream*/ false);
}

// NOTE(shenliang03): GetDeviceContext is only used for collective, it can't
// be used for p2p op.
phi::DeviceContext* ProcessGroupNCCL::GetDeviceContext(
    const Place& place, bool use_calc_stream) const {
  const std::string& key = GetKeyFromPlace(place);
  if (use_calc_stream) {
    const auto& iter = place_to_calc_ctx_.find(key);
    return iter->second;
  } else {
    const auto& iter = place_to_comm_ctx_.find(key);
    PADDLE_ENFORCE_NE(
        iter,
        place_to_comm_ctx_.end(),
        common::errors::NotFound(
            "Cannot find the device context in this process group."));
    return iter->second.get();
  }
}

ncclComm_t ProcessGroupNCCL::NCCLComm(const Place& place) const {
  const std::string& key = GetKeyFromPlace(place);
  const auto& iter = place_to_comm_ctx_.find(key);
  PADDLE_ENFORCE_NE(
      iter,
      place_to_comm_ctx_.end(),
      common::errors::NotFound(
          "Cannot find the NCCL communicator in this process group."));
  return iter->second->nccl_comm();
}

phi::distributed::NCCLCommContext* ProcessGroupNCCL::GetOrCreateCommContext(
    const Place& place, CommType comm_type) {
  const auto& key = GetKeyFromPlace(place);
  std::string store_key;
  GetStoreKey(key, comm_type, &store_key);
  if (place_to_comm_ctx_.find(key) == place_to_comm_ctx_.end()) {
    CreateNCCLEnvCache(place, key, store_key, comm_type, 0, nccl_config_ptr_);
  }
  return GetCommContext(&store_key);
}

std::shared_ptr<ProcessGroup::Task> ProcessGroupNCCL::AllGather(
    DenseTensor* out_tensor,
    const DenseTensor& in_tensor,
    int64_t offset,
    int64_t numel,
    bool sync_op,
    bool use_calc_stream) {
  CheckTensorContiguous(in_tensor);
  CheckTensorContiguous(*out_tensor);

  // numel > 0 indicates the tensor need to be sliced
  const DenseTensor& in_tensor_maybe_partial =
      numel > 0 ? GetPartialTensor(in_tensor, offset, numel) : in_tensor;
  return Collective(
      [&](phi::distributed::NCCLCommContext* comm_context, gpuStream_t stream) {
        VLOG(3) << "[ncclAllGather] "
                << "sendbuff: " << in_tensor_maybe_partial.data()
                << ", recvbuff: " << out_tensor->data()
                << ", count: " << in_tensor_maybe_partial.numel()
                << ", nccl datatype: "
                << NCCLDTypeToString(
                       phi::ToNCCLDataType(in_tensor_maybe_partial.dtype()))
                << ", datatype: "
                << phi::DataTypeToString(in_tensor_maybe_partial.dtype())
                << ", ncclcomm: " << comm_context->GetNcclComm()
                << ", stream: " << stream << ", rank_in_group: " << rank_
                << ", nranks: " << size_ << ", offset: " << offset
                << ", sync_op: " << sync_op
                << ", use_calc_stream: " << use_calc_stream << ", "
                << GetGroupMessage();
        comm_context->AllGather(out_tensor, in_tensor_maybe_partial, stream);
      },
      in_tensor_maybe_partial,
      CommType::ALLGATHER,
      sync_op,
      use_calc_stream);
}

std::shared_ptr<ProcessGroup::Task> ProcessGroupNCCL::AllReduce(
    DenseTensor* out_tensor,
    const DenseTensor& in_tensor,
    const AllreduceOptions& opts,
    bool sync_op,
    bool use_calc_stream) {
  CheckTensorContiguous(in_tensor);
  CheckTensorContiguous(*out_tensor);

  PADDLE_ENFORCE_EQ(
      in_tensor.dtype() != DataType::FLOAT8_E4M3FN &&
          in_tensor.dtype() != DataType::FLOAT8_E5M2,
      true,
      common::errors::InvalidArgument(
          "float8 dtypes are not currently supported for NCCL reductions"));

  return Collective(
      [&](phi::distributed::NCCLCommContext* comm_context, gpuStream_t stream) {
        VLOG(3) << "[ncclAllReduce] "
                << "sendbuff: " << in_tensor.data()
                << ", recvbuff: " << out_tensor->data()
                << ", count: " << in_tensor.numel() << ", nccl datatype: "
                << NCCLDTypeToString(phi::ToNCCLDataType(in_tensor.dtype()))
                << ", datatype: " << phi::DataTypeToString(in_tensor.dtype())
                << ", redop: "
                << NCCLRedTypeToString(ToNCCLRedType(opts.reduce_op))
                << ", ncclcomm: " << comm_context->GetNcclComm()
                << ", stream: " << stream << ", rank_in_group: " << rank_
                << ", nranks: " << size_ << ", sync_op: " << sync_op
                << ", use_calc_stream: " << use_calc_stream << ", "
                << GetGroupMessage();

        comm_context->AllReduce(
            out_tensor, in_tensor, ToNCCLRedType(opts.reduce_op), stream);
      },
      in_tensor,
      CommType::ALLREDUCE,
      sync_op,
      use_calc_stream);
}

std::shared_ptr<ProcessGroup::Task> ProcessGroupNCCL::AllToAll(
    DenseTensor* out_tensor,
    const DenseTensor& in_tensor,
    const std::vector<int64_t>& out_size_each_rank,
    const std::vector<int64_t>& in_size_each_rank,
    bool sync_op,
    bool use_calc_stream) {
  CheckTensorContiguous(in_tensor);
  CheckTensorContiguous(*out_tensor);

  std::vector<int64_t> out_split_sizes;
  std::vector<int64_t> in_split_sizes;
  // Whether the caller asked for the even split. Unlike the split sizes it
  // yields, this is a rank-symmetric property of a legal all-to-all, which is
  // what lets the symmetric path below be chosen without asking the group.
  const bool even_split =
      out_size_each_rank.empty() && in_size_each_rank.empty();
  if (even_split) {
    out_split_sizes =
        std::vector<int64_t>(size_, out_tensor->dims()[0] / size_);
    in_split_sizes = std::vector<int64_t>(size_, in_tensor.dims()[0] / size_);
  } else {
    out_split_sizes = out_size_each_rank;
    in_split_sizes = in_size_each_rank;
  }

  const DDim& out_dim = out_tensor->dims();
  const DDim& in_dim = in_tensor.dims();
  CheckSizeOnEachRank(out_dim, out_split_sizes, size_);
  CheckSizeOnEachRank(in_dim, in_split_sizes, size_);

  return Collective(
      [&](phi::distributed::NCCLCommContext* comm_context, gpuStream_t stream) {
        if (FLAGS_enable_nccl_dynamic_check) {
          phi::distributed::NCCLDynamicCheck::CheckShape(
              *out_tensor,
              in_tensor,
              in_split_sizes,
              rank_,
              size_,
              comm_context->GetNcclComm());
        }

        int64_t in_row_size =
            in_dim[0] == 0 ? 0 : in_tensor.numel() / in_dim[0];
        int64_t out_row_size =
            out_dim[0] == 0 ? 0 : out_tensor->numel() / out_dim[0];

        // A single ncclAlltoAll is a symmetric collective, so it can run on the
        // zero-SM path (Copy Engines intra-node, RMA proxy inter-node), while
        // the group of Send/Recv calls below always launches a point-to-point
        // device kernel and therefore occupies SMs. It needs one count shared
        // by the whole group, which the even split is the only form to
        // guarantee: with a per-peer count of in_dim[0] / size_ on every rank
        // and out_dim[0] / size_ received from every rank, a legal all-to-all
        // forces all those counts to be the same number group-wide. Explicit
        // split sizes cannot be judged here, since a rank whose own splits are
        // uniform says nothing about what its peers send to each other, and
        // taking this path on one rank only would hang the group.
        if (even_split && in_row_size == out_row_size &&
            in_tensor.numel() == out_tensor->numel() &&
            in_tensor.dtype() == out_tensor->dtype() &&
            comm_context->IsAllToAllAvailable() &&
            IsCommBufferRegistered(comm_context, in_tensor) &&
            IsCommBufferRegistered(comm_context, *out_tensor)) {
          VLOG(3) << "[AllToAll] symmetric ncclAlltoAll path, count per rank: "
                  << in_tensor.numel() / size_;
          comm_context->AllToAll(out_tensor, in_tensor, stream);
          return;
        }

        int64_t in_offset = 0, in_numel = 0, out_offset = 0, out_numel = 0;
        DenseTensor input_partial, output_partial;

        VLOG(3) << "[AllToAll] "
                << "sendbuff: " << in_tensor.data()
                << ", recvbuff: " << out_tensor->data()
                << ", count: " << in_tensor.numel() << ", nccl datatype: "
                << NCCLDTypeToString(phi::ToNCCLDataType(in_tensor.dtype()))
                << ", datatype: " << phi::DataTypeToString(in_tensor.dtype())
                << ", ncclcomm: " << comm_context->GetNcclComm()
                << ", stream: " << stream << ", rank_in_group: " << rank_
                << ", nranks: " << size_ << ", out_split_sizes: "
                << string::join_strings(out_split_sizes, ',')
                << ", in_split_sizes: "
                << string::join_strings(in_split_sizes, ',')
                << ", sync_op: " << sync_op
                << ", use_calc_stream: " << use_calc_stream << ", "
                << GetGroupMessage();

        GroupStart();
        for (auto i = 0; i < size_; i++) {
          in_numel = in_split_sizes[i] * in_row_size;

          if (in_numel > 0) {
            input_partial = GetPartialTensor(in_tensor, in_offset, in_numel);
            comm_context->Send(input_partial, in_numel, i, stream);
          }
          in_offset += in_numel;
          out_numel = out_split_sizes[i] * out_row_size;
          if (out_numel > 0) {
            output_partial =
                GetPartialTensor(*out_tensor, out_offset, out_numel);
            comm_context->Recv(&output_partial, out_numel, i, stream);
          }
          out_offset += out_numel;
        }
        GroupEnd();
      },
      in_tensor,
      CommType::ALLTOALL,
      sync_op,
      use_calc_stream);
}

std::shared_ptr<ProcessGroup::Task> ProcessGroupNCCL::AllToAll(
    std::vector<DenseTensor>* out_tensors,
    const std::vector<DenseTensor>& in_tensors,
    bool sync_op,
    bool use_calc_stream) {
  CheckTensorContiguous(in_tensors);
  CheckTensorContiguous(*out_tensors);
  CheckTensorSamePlace(in_tensors);
  CheckTensorSamePlace(*out_tensors);
  phi::distributed::CommStaticCheck::CheckDataType(*out_tensors, in_tensors);

  PADDLE_ENFORCE_EQ(
      out_tensors->size(),
      size_,
      common::errors::InvalidArgument(
          "Number of out tensors[%d] do not match the world size[%d].",
          out_tensors->size(),
          size_));
  PADDLE_ENFORCE_EQ(
      in_tensors.size(),
      size_,
      common::errors::InvalidArgument(
          "Number of in tensors[%d] do not match the world size[%d].",
          in_tensors.size(),
          size_));

  return Collective(
      [&](phi::distributed::NCCLCommContext* comm_context, gpuStream_t stream) {
        if (FLAGS_enable_nccl_dynamic_check) {
          phi::distributed::NCCLDynamicCheck::CheckAlltoAllShape(
              *out_tensors,
              in_tensors,
              rank_,
              size_,
              comm_context->GetNcclComm());
        }

        VLOG(3) << "[AllToAll] "
                << "sendbuff: "
                << string::join_strings(GetTensorPtrs(in_tensors), ',')
                << ", recvbuff: "
                << string::join_strings(GetTensorPtrs(*out_tensors), ',')
                << ", datatype: "
                << NCCLDTypeToString(phi::ToNCCLDataType(in_tensors[0].dtype()))
                << ", ncclcomm: " << comm_context->GetNcclComm()
                << ", stream: " << stream << ", rank_in_group: " << rank_
                << ", nranks: " << size_ << ", out_split_sizes: "
                << string::join_strings(GetAllToAllSplitSizes(*out_tensors),
                                        ',')
                << ", in_split_sizes: "
                << string::join_strings(GetAllToAllSplitSizes(in_tensors), ',')
                << ", sync_op: " << sync_op
                << ", use_calc_stream: " << use_calc_stream << ", "
                << GetGroupMessage();

        GroupStart();
        for (auto i = 0; i < size_; i++) {
          int64_t in_numel = in_tensors[i].numel();
          int64_t out_numel = (*out_tensors)[i].numel();

          if (in_numel > 0) {
            comm_context->Send(in_tensors[i], in_numel, i, stream);
          }

          if (out_numel > 0) {
            comm_context->Recv(&(*out_tensors)[i], out_numel, i, stream);
          }
        }
        GroupEnd();
      },
      in_tensors,
      CommType::ALLTOALL,
      sync_op,
      use_calc_stream);
}

std::shared_ptr<ProcessGroup::Task> ProcessGroupNCCL::Barrier(
    const BarrierOptions& opts) {
  PADDLE_ENFORCE_GE(opts.device_id,
                    0,
                    common::errors::PreconditionNotMet(
                        "The barrier device id must greater or equal than 0."));
  GPUPlace place(opts.device_id);
  auto allocator = std::unique_ptr<phi::Allocator>(
      new paddle::experimental::DefaultAllocator(place));
  DenseTensorMeta meta(DataType::FLOAT32, DDim{1});
  DenseTensor barrier_tensor{allocator.get(), meta};

  VLOG(3) << "[Barrier] "
          << "barrier opt: " << opts.device_id;

  auto task = AllReduce(&barrier_tensor,
                        barrier_tensor,
                        {},
                        /*sync_op*/ true,
                        /*use_calc_stream*/ false);
  auto nccl_task = dynamic_cast<NCCLTask*>(task.get());
  nccl_task->SetBlockCPUInWait();
  return task;
}

std::shared_ptr<ProcessGroup::Task> ProcessGroupNCCL::Broadcast(
    DenseTensor* out_tensor,
    const DenseTensor& in_tensor,
    const BroadcastOptions& opts,
    bool sync_op,
    bool use_calc_stream) {
  CheckTensorContiguous(in_tensor);
  CheckTensorContiguous(*out_tensor);

  return Collective(
      [&](phi::distributed::NCCLCommContext* comm_context, gpuStream_t stream) {
        int root = opts.source_rank + opts.source_root;

        VLOG(3) << "[ncclBroadcast] "
                << "sendbuff: " << in_tensor.data()
                << ", recvbuff: " << out_tensor->data()
                << ", count: " << in_tensor.numel() << ", nccl datatype: "
                << NCCLDTypeToString(phi::ToNCCLDataType(in_tensor.dtype()))
                << ", datatype: " << phi::DataTypeToString(in_tensor.dtype())
                << ", root: " << root
                << ", ncclcomm: " << comm_context->GetNcclComm()
                << ", stream: " << stream << ", rank_in_group: " << rank_
                << ", nranks: " << size_ << ", sync_op: " << sync_op
                << ", use_calc_stream: " << use_calc_stream << ", "
                << GetGroupMessage();
        comm_context->Broadcast(out_tensor, in_tensor, root, stream);
      },
      in_tensor,
      CommType::BROADCAST,
      sync_op,
      use_calc_stream);
}

std::shared_ptr<ProcessGroup::Task> ProcessGroupNCCL::Reduce(
    DenseTensor* out_tensor,
    const DenseTensor& in_tensor,
    const ReduceOptions& opts,
    bool sync_op,
    bool use_calc_stream) {
  CheckTensorContiguous(in_tensor);
  CheckTensorContiguous(*out_tensor);

  PADDLE_ENFORCE_EQ(
      in_tensor.dtype() != DataType::FLOAT8_E4M3FN &&
          in_tensor.dtype() != DataType::FLOAT8_E5M2,
      true,
      common::errors::InvalidArgument(
          "float8 dtypes are not currently supported for NCCL reductions"));

  return Collective(
      [&](phi::distributed::NCCLCommContext* comm_context, gpuStream_t stream) {
        VLOG(3) << "[ncclReduce] "
                << "sendbuff: " << in_tensor.data()
                << ", recvbuff: " << out_tensor->data()
                << ", count: " << in_tensor.numel() << ", nccl datatype: "
                << NCCLDTypeToString(phi::ToNCCLDataType(in_tensor.dtype()))
                << ", datatype: " << phi::DataTypeToString(in_tensor.dtype())
                << ", redop: "
                << NCCLRedTypeToString(ToNCCLRedType(opts.reduce_op))
                << ", root: " << opts.root_rank
                << ", ncclcomm: " << comm_context->GetNcclComm()
                << ", stream: " << stream << ", rank_in_group: " << rank_
                << ", nranks: " << size_ << ", sync_op: " << sync_op
                << ", use_calc_stream: " << use_calc_stream << ", "
                << GetGroupMessage();
        comm_context->Reduce(out_tensor,
                             in_tensor,
                             ToNCCLRedType(opts.reduce_op),
                             opts.root_rank,
                             stream);
      },
      in_tensor,
      CommType::REDUCE,
      sync_op,
      use_calc_stream);
}

std::shared_ptr<ProcessGroup::Task> ProcessGroupNCCL::ReduceScatter(
    DenseTensor* out_tensor,
    const DenseTensor& in_tensor,
    const ReduceScatterOptions& opts,
    bool sync_op,
    bool use_calc_stream) {
  CheckTensorContiguous(in_tensor);
  CheckTensorContiguous(*out_tensor);

  PADDLE_ENFORCE_EQ(
      in_tensor.dtype() != DataType::FLOAT8_E4M3FN &&
          in_tensor.dtype() != DataType::FLOAT8_E5M2,
      true,
      common::errors::InvalidArgument(
          "float8 dtypes are not currently supported for NCCL reductions"));

  return Collective(
      [&](phi::distributed::NCCLCommContext* comm_context, gpuStream_t stream) {
        VLOG(3) << "[ncclReduceScatter] "
                << "sendbuff: " << in_tensor.data()
                << ", recvbuff: " << out_tensor->data()
                << ", count: " << in_tensor.numel() << ", nccl datatype: "
                << NCCLDTypeToString(phi::ToNCCLDataType(in_tensor.dtype()))
                << ", datatype: " << phi::DataTypeToString(in_tensor.dtype())
                << ", redop: "
                << NCCLRedTypeToString(ToNCCLRedType(opts.reduce_op))
                << ", ncclcomm: " << comm_context->GetNcclComm()
                << ", stream: " << stream << ", rank_in_group: " << rank_
                << ", nranks: " << size_ << ", sync_op: " << sync_op
                << ", use_calc_stream: " << use_calc_stream << ", "
                << GetGroupMessage();
        comm_context->ReduceScatter(
            out_tensor, in_tensor, ToNCCLRedType(opts.reduce_op), stream);
      },
      in_tensor,
      CommType::REDUCE_SCATTER,
      sync_op,
      use_calc_stream);
}

std::shared_ptr<ProcessGroup::Task> ProcessGroupNCCL::Scatter(
    DenseTensor* out_tensor,
    const DenseTensor& in_tensor,
    const ScatterOptions& opts,
    bool sync_op,
    bool use_calc_stream) {
  CheckTensorContiguous(in_tensor);
  CheckTensorContiguous(*out_tensor);

  phi::distributed::CommStaticCheck::ScatterLikeShape(
      *out_tensor,
      in_tensor,
      /*dst_rank*/ opts.root_rank,
      /*cur_rank*/ rank_,
      size_);
  return Collective(
      [&](phi::distributed::NCCLCommContext* comm_context, gpuStream_t stream) {
        if (FLAGS_enable_nccl_dynamic_check) {
          phi::distributed::NCCLDynamicCheck::CheckShape(
              *out_tensor,
              /*root_rank*/ opts.root_rank,
              rank_,
              comm_context->GetNcclComm());
        }

        VLOG(3) << "[Scatter] "
                << "sendbuff: " << in_tensor.data()
                << ", recvbuff: " << out_tensor->data()
                << ", count: " << in_tensor.numel() << ", nccl datatype: "
                << NCCLDTypeToString(phi::ToNCCLDataType(in_tensor.dtype()))
                << ", datatype: " << phi::DataTypeToString(in_tensor.dtype())
                << ", root: " << opts.root_rank
                << ", ncclcomm: " << comm_context->GetNcclComm()
                << ", stream: " << stream << ", rank_in_group: " << rank_
                << ", nranks: " << size_ << ", sync_op: " << sync_op
                << ", use_calc_stream: " << use_calc_stream << ", "
                << GetGroupMessage();

        int64_t numel = in_tensor.numel() / size_;
        if (rank_ == opts.root_rank) {
          int64_t offset = 0;
          DenseTensor partial_tensor;
          GroupStart();
          for (auto i = 0; i < size_; i++) {
            partial_tensor = GetPartialTensor(in_tensor, offset, numel);
            comm_context->Send(partial_tensor, numel, i, stream);
            offset += numel;
          }
          comm_context->Recv(out_tensor, numel, opts.root_rank, stream);
          GroupEnd();
        } else {
          comm_context->Recv(out_tensor, numel, opts.root_rank, stream);
        }
      },
      in_tensor,
      CommType::SCATTER,
      sync_op,
      use_calc_stream);
}

std::shared_ptr<ProcessGroup::Task> ProcessGroupNCCL::Gather(
    DenseTensor* out_tensor,
    const DenseTensor& in_tensor,
    const GatherOptions& opts,
    bool sync_op,
    bool use_calc_stream) {
  CheckTensorContiguous(in_tensor);
  CheckTensorContiguous(*out_tensor);

  std::vector<DenseTensor> partial_tensors;
  if (rank_ == opts.root_rank) {
    partial_tensors.reserve(size_);
    size_t offset = 0;
    size_t numel = out_tensor->numel() / size_;
    for (auto i = 0; i < size_; i++) {
      partial_tensors.push_back(GetPartialTensor(*out_tensor,
                                                 static_cast<int64_t>(offset),
                                                 static_cast<int64_t>(numel)));
      offset += numel;
    }
  }
  return Gather(&partial_tensors, in_tensor, opts, sync_op, use_calc_stream);
}

std::shared_ptr<ProcessGroup::Task> ProcessGroupNCCL::Gather(
    std::vector<DenseTensor>* gather_tensors_ptr,
    const DenseTensor& in_tensor,
    const GatherOptions& opts,
    bool sync_op,
    bool use_calc_stream) {
  CheckTensorContiguous(in_tensor);
  CheckTensorContiguous(*gather_tensors_ptr);

  auto& gather_tensors = *gather_tensors_ptr;
  PADDLE_ENFORCE_GT(size_,
                    opts.root_rank,
                    common::errors::InvalidArgument(
                        "root world size [%d]  is less than root rank [%d]",
                        size_,
                        opts.root_rank));
  auto gather_func = [&](phi::distributed::NCCLCommContext* comm_context,
                         gpuStream_t stream) {
    // shape check
    if (FLAGS_enable_nccl_dynamic_check) {
      phi::distributed::NCCLDynamicCheck::CheckGatherShape(
          in_tensor,
          gather_tensors,
          opts.root_rank,
          rank_,
          size_,
          comm_context->GetNcclComm());
    }

    VLOG(3) << "[Gather] "
            << "sendbuff: " << in_tensor.data()
            << ", count: " << in_tensor.numel() << ", nccl datatype: "
            << NCCLDTypeToString(phi::ToNCCLDataType(in_tensor.dtype()))
            << ", datatype: " << phi::DataTypeToString(in_tensor.dtype())
            << ", root: " << opts.root_rank
            << ", ncclcomm: " << comm_context->GetNcclComm()
            << ", stream: " << stream << ", rank_in_group: " << rank_
            << ", nranks: " << size_ << ", sync_op: " << sync_op
            << ", use_calc_stream: " << use_calc_stream << ", "
            << ", " << GetGroupMessage();

    GroupStart();
    // root receive from all devices
    if (rank_ == opts.root_rank) {
      for (auto i = 0; i < size_; i++) {
        auto& gather_tensor = gather_tensors[i];
        comm_context->Recv(&gather_tensor, gather_tensor.numel(), i, stream);
      }
    }
    // send to root
    comm_context->Send(in_tensor, in_tensor.numel(), opts.root_rank, stream);
    GroupEnd();
  };
  return Collective(
      gather_func, in_tensor, CommType::GATHER, sync_op, use_calc_stream);
}

std::shared_ptr<ProcessGroup::Task> ProcessGroupNCCL::Recv(
    DenseTensor* tensor,
    int src_rank,
    int64_t offset,
    int64_t numel,
    bool sync_op,
    bool use_calc_stream) {
  CheckTensorContiguous(*tensor);
  // numel > 0 indicates the tensor need to be sliced
  DenseTensor partial_tensor;
  if (numel > 0) {
    partial_tensor = GetPartialTensor(*tensor, offset, numel);
    tensor = &partial_tensor;
  }

  return Point2Point(
      [&](phi::distributed::NCCLCommContext* comm_context,
          gpuStream_t stream,
          int rank_in_group) {
        VLOG(3) << "[ncclRecv] "
                << "recvbuff: " << tensor->data()
                << ", count: " << tensor->numel() << ", nccl datatype: "
                << NCCLDTypeToString(phi::ToNCCLDataType(tensor->dtype()))
                << ", datatype: " << phi::DataTypeToString(tensor->dtype())
                << ", src_in_group: " << src_rank
                << ", ncclcomm: " << comm_context->GetNcclComm()
                << ", stream: " << stream
                << ", rank_in_group: " << rank_in_group << ", nranks: " << size_
                << ", offset: " << offset << ", sync_op: " << sync_op
                << ", use_calc_stream: " << use_calc_stream << ", "
                << GetGroupMessage();

        comm_context->Recv(tensor, tensor->numel(), rank_in_group, stream);
      },
      src_rank,
      *tensor,
      CommType::RECV,
      sync_op,
      use_calc_stream);
}

std::shared_ptr<ProcessGroup::Task> ProcessGroupNCCL::Send(
    const DenseTensor& tensor,
    int dst_rank,
    int64_t offset,
    int64_t numel,
    bool sync_op,
    bool use_calc_stream) {
  CheckTensorContiguous(tensor);
  // numel > 0 indicates the tensor need to be sliced
  const DenseTensor& tensor_maybe_partial =
      numel > 0 ? GetPartialTensor(tensor, offset, numel) : tensor;

  return Point2Point(
      [&](phi::distributed::NCCLCommContext* comm_context,
          gpuStream_t stream,
          int rank_in_group) {
        VLOG(3) << "[ncclSend] "
                << "sendbuff: " << tensor_maybe_partial.data()
                << ", count: " << tensor_maybe_partial.numel()
                << ", nccl datatype: "
                << NCCLDTypeToString(
                       phi::ToNCCLDataType(tensor_maybe_partial.dtype()))
                << ", datatype: "
                << phi::DataTypeToString(tensor_maybe_partial.dtype())
                << ", dst_in_group: " << dst_rank
                << ", ncclcomm: " << comm_context->GetNcclComm()
                << ", stream: " << stream
                << ", rank_in_group: " << rank_in_group << ", nranks: " << size_
                << ", offset: " << offset << ", sync_op: " << sync_op
                << ", use_calc_stream: " << use_calc_stream << ", "
                << GetGroupMessage();

        comm_context->Send(tensor_maybe_partial,
                           tensor_maybe_partial.numel(),
                           rank_in_group,
                           stream);
      },
      dst_rank,
      tensor_maybe_partial,
      CommType::SEND,
      sync_op,
      use_calc_stream);
}

std::shared_ptr<ProcessGroupNCCL::NCCLTask> ProcessGroupNCCL::CreateTask(
    const Place& place,
    int rank,
    CommType comm_type,
    bool is_sync,
    bool use_calc_stream,
    int gid) {
  return std::make_shared<ProcessGroupNCCL::NCCLTask>(
      place, rank, comm_type, is_sync, use_calc_stream, gid);
}

void ProcessGroupNCCL::GetStoreKey(const std::string& place_key,
                                   CommType comm_type,
                                   std::string* store_key) {
  bool is_batch_p2p = s_group_call_counter > 0;
  bool is_p2p_op = IsP2POP(comm_type, is_batch_p2p);

  if (!is_p2p_op) {
    *store_key = "nccl_ids/" + std::to_string(gid_) + "/0";
  } else {
    *store_key = "nccl_ids/" + std::to_string(gid_) + "/" + place_key;
  }
  place_to_group_key_[place_key] = *store_key;
}

void ProcessGroupNCCL::CreateNCCLEnvCache(
    const Place& place,
    const std::string& place_key,
    const std::string& store_key,
    CommType comm_type,
    int p2p_rank,
    std::shared_ptr<phi::distributed::NCCLConfig> nccl_config_ptr) {
  PADDLE_ENFORCE_NOT_NULL(
      store_,
      common::errors::PreconditionNotMet(
          "ProcessGroupNCCL created by Split() has no backing Store and "
          "cannot lazily initialize a communicator for key '%s'.",
          place_key));
  VLOG(3) << "init nccl rank_in_group: " << rank_ << ", nranks: " << size_
          << ", gid: " << gid_ << ", place key: " << place_key
          << ", store_key: " << store_key;

  for (size_t i = 0; i < s_group_call_counter; ++i) {
    NCCL_CHECK(phi::dynload::ncclGroupEnd());
  }

  bool is_batch_p2p = s_group_call_counter > 0;
  bool is_p2p_op = IsP2POP(comm_type, is_batch_p2p);

  int num_ranks = is_p2p_op ? 2 : GetSize();
  int rank = is_p2p_op ? p2p_rank : GetRank();

  NCCL_CHECK(phi::dynload::ncclGroupStart());

  phi::distributed::P2POption p2p_opts({is_p2p_op, p2p_rank, num_ranks, rank});
  phi::distributed::CommContextManager::CreateNCCLCommContext(
      store_,
      store_key,
      rank_,
      size_,
      "",
      &p2p_opts,
      nccl_comm_init_option_,
      nccl_config_ptr);

  NCCL_CHECK(phi::dynload::ncclGroupEnd());

  auto nccl_comm_ctx = this->GetCommContext(&store_key);
  VLOG(3) << "Get nccl comm: " << nccl_comm_ctx->GetNcclComm()
          << " for place_key: " << place_key << " on rank_in_group: " << rank
          << " nranks: " << num_ranks << " gid: " << gid_;

  auto comm_ctx = std::make_unique<phi::GPUContext>(place);
  comm_ctx->set_nccl_comm(nccl_comm_ctx->GetNcclComm());

  if (FLAGS_enable_async_trace) {
    // gather global ranks in current group
    size_t gpu_global_rank_size = sizeof(int);
    auto gpu_global_rank = phi::memory_utils::Alloc(
        GPUPlace(phi::backends::gpu::GetCurrentDeviceId()),
        gpu_global_rank_size);

    phi::memory_utils::Copy(GPUPlace(),
                            gpu_global_rank->ptr(),
                            CPUPlace(),
                            &global_rank_,
                            gpu_global_rank_size);

    size_t gpu_global_ranks_size = num_ranks * sizeof(int);
    auto gpu_global_ranks = phi::memory_utils::Alloc(
        GPUPlace(phi::backends::gpu::GetCurrentDeviceId()),
        gpu_global_ranks_size);

    NCCL_CHECK(phi::dynload::ncclAllGather(gpu_global_rank->ptr(),
                                           gpu_global_ranks->ptr(),
                                           1,
                                           ncclInt,
                                           nccl_comm_ctx->GetNcclComm(),
                                           comm_ctx->stream()));

    std::vector<int> global_ranks(num_ranks);
    phi::memory_utils::Copy(CPUPlace(),
                            global_ranks.data(),
                            GPUPlace(),
                            gpu_global_ranks->ptr(),
                            gpu_global_ranks_size);

    // store global_ranks in current group_key
    std::once_flag flag;
    std::call_once(flag, [this]() {
      phi::distributed::CommContextManager::GetInstance().SetStore(store_);
      phi::distributed::CommTaskManager::GetInstance().SetTimeout(pg_timeout_);
    });

    std::string group_key = place_to_group_key_.at(place_key);
    phi::distributed::CommContextManager::GetInstance().AddGroupRanks(
        group_key, global_ranks);
  }

  auto* calc_ctx = static_cast<phi::GPUContext*>(
      phi::DeviceContextPool::Instance().Get(place));

  place_to_calc_event_.emplace(
      place_key,
      platform::DeviceEvent(place, platform::GenerateDeviceEventFlag()));
  place_to_calc_ctx_.emplace(place_key, calc_ctx);
  place_to_comm_ctx_.emplace(place_key, std::move(comm_ctx));
  place_to_p2p_opts_.emplace(place_key, std::move(p2p_opts));

  for (size_t i = 0; i < s_group_call_counter; ++i) {
    NCCL_CHECK(phi::dynload::ncclGroupStart());
  }
}

void ProcessGroupNCCL::Shutdown() {
  for (size_t i = 0; i < s_group_call_counter; ++i) {
    NCCL_CHECK(phi::dynload::ncclGroupEnd());
  }

  for (auto key_iter = place_to_group_key_.begin();
       key_iter != place_to_group_key_.end();
       ++key_iter) {
    std::string store_key = key_iter->second;
    auto nccl_comm_ctx = this->GetCommContext(&store_key);
    nccl_comm_ctx->DestroyNCCLComm();
    if (is_split_) {
      auto comm_iter = place_to_comm_ctx_.find(key_iter->first);
      if (comm_iter != place_to_comm_ctx_.end()) {
        comm_iter->second->set_nccl_comm(nullptr);
      }
    }
  }
}

void ProcessGroupNCCL::Restart() {
  PADDLE_ENFORCE_NOT_NULL(
      store_,
      common::errors::Unimplemented(
          "Restart() is not supported for a ProcessGroupNCCL created by "
          "Split() because it has no backing Store."));
  for (auto key_iter = place_to_group_key_.begin();
       key_iter != place_to_group_key_.end();
       ++key_iter) {
    std::string place_key = key_iter->first;
    std::string store_key = key_iter->second;
    phi::distributed::P2POption p2p_opts = place_to_p2p_opts_.at(place_key);
    phi::distributed::CommContextManager::RecreateNCCLComm(
        store_, store_key, rank_, std::to_string(create_count_), &p2p_opts);
  }
  create_count_++;
}

std::shared_ptr<ProcessGroupNCCL> ProcessGroupNCCL::Split(int color, int key) {
#if defined(PADDLE_WITH_NCCL) && NCCL_VERSION_CODE >= 21800
  PADDLE_ENFORCE_EQ(
      phi::dynload::ncclCommSplit.IsValid(),
      true,
      common::errors::Unimplemented(
          "ncclCommSplit is not provided by the loaded NCCL library "
          "(NCCL 2.18.1 or newer is required)."));
  PADDLE_ENFORCE_EQ(
      s_group_call_counter,
      static_cast<uint64_t>(0),
      common::errors::PreconditionNotMet(
          "ProcessGroupNCCL::Split() cannot be called inside an active "
          "ncclGroupStart/ncclGroupEnd block."));

  const int device_id = phi::backends::gpu::GetCurrentDeviceId();
  const auto place = phi::GPUPlace(device_id);
  platform::CUDADeviceGuard cuda_guard(place);

  auto* parent_comm_ctx = GetOrCreateCommContext(place, CommType::ALLREDUCE);
  ncclComm_t parent_comm = parent_comm_ctx->GetNcclComm();
  PADDLE_ENFORCE_NOT_NULL(
      parent_comm,
      common::errors::PreconditionNotMet(
          "Parent ProcessGroupNCCL (gid=%d) has no valid NCCL communicator on "
          "device %d.",
          gid_,
          device_id));

  const int nccl_color = color < 0 ? NCCL_SPLIT_NOCOLOR : color;
  ncclComm_t child_comm = nullptr;
  NCCL_CHECK(phi::dynload::ncclCommSplit(
      parent_comm, nccl_color, key, &child_comm, nullptr));

  if (nccl_color == NCCL_SPLIT_NOCOLOR || child_comm == nullptr) {
    return nullptr;
  }

  int child_size = 0;
  int child_rank = 0;
  NCCL_CHECK(phi::dynload::ncclCommCount(child_comm, &child_size));
  NCCL_CHECK(phi::dynload::ncclCommUserRank(child_comm, &child_rank));

  // Negative local gid starting from -2: avoids kIgnoreId (-1) so
  // ProcessGroupMapFromGid tracks the child, and never collides with any
  // non-negative gid assigned by dist.new_group().
  static std::atomic<int> next_split_gid{-2};
  const int child_gid = next_split_gid.fetch_sub(1, std::memory_order_relaxed);

  auto child_pg = std::shared_ptr<ProcessGroupNCCL>(
      new ProcessGroupNCCL(SplitTag{},
                           child_rank,
                           child_size,
                           child_gid,
                           pg_timeout_,
                           nccl_comm_init_option_,
                           nccl_config_ptr_));

  const std::string place_key = GetKeyFromPlace(place);
  std::string store_key;
  child_pg->GetStoreKey(place_key, CommType::ALLREDUCE, &store_key);

  phi::distributed::CommContextManager::CreateNCCLCommContextFromComm(
      store_key, child_rank, child_size, child_comm, device_id);

  auto* child_comm_ctx = child_pg->GetCommContext(&store_key);

  auto comm_ctx = std::make_unique<phi::GPUContext>(place);
  comm_ctx->set_nccl_comm(child_comm_ctx->GetNcclComm());

  if (FLAGS_enable_async_trace) {
    size_t gpu_global_rank_size = sizeof(int);
    auto gpu_global_rank =
        phi::memory_utils::Alloc(place, gpu_global_rank_size);
    phi::memory_utils::Copy(GPUPlace(),
                            gpu_global_rank->ptr(),
                            CPUPlace(),
                            &global_rank_,
                            gpu_global_rank_size);

    size_t gpu_global_ranks_size = child_size * sizeof(int);
    auto gpu_global_ranks =
        phi::memory_utils::Alloc(place, gpu_global_ranks_size);
    NCCL_CHECK(phi::dynload::ncclAllGather(gpu_global_rank->ptr(),
                                           gpu_global_ranks->ptr(),
                                           1,
                                           ncclInt,
                                           child_comm_ctx->GetNcclComm(),
                                           comm_ctx->stream()));

    std::vector<int> global_ranks(child_size);
    phi::memory_utils::Copy(CPUPlace(),
                            global_ranks.data(),
                            GPUPlace(),
                            gpu_global_ranks->ptr(),
                            gpu_global_ranks_size);
    phi::distributed::CommContextManager::GetInstance().AddGroupRanks(
        store_key, global_ranks);
  }

  auto* calc_ctx = static_cast<phi::GPUContext*>(
      phi::DeviceContextPool::Instance().Get(place));

  child_pg->place_to_calc_event_.emplace(
      place_key,
      platform::DeviceEvent(place, platform::GenerateDeviceEventFlag()));
  child_pg->place_to_calc_ctx_.emplace(place_key, calc_ctx);
  child_pg->place_to_comm_ctx_.emplace(place_key, std::move(comm_ctx));
  child_pg->place_to_p2p_opts_.emplace(
      place_key,
      phi::distributed::P2POption({false, 0, child_size, child_rank}));

  VLOG(3) << "Split ProcessGroupNCCL parent gid=" << gid_
          << " -> child gid=" << child_gid << ", rank=" << child_rank
          << ", size=" << child_size << ", color=" << color << ", key=" << key
          << ", store_key=" << store_key << ", ncclcomm=" << child_comm;
  return child_pg;
#else
  PADDLE_THROW(common::errors::Unimplemented(
      "ProcessGroupNCCL::Split requires Paddle compiled with NCCL 2.18.1 or "
      "newer (ncclCommSplit is unavailable)."));
#endif
}
phi::CUDAStream ProcessGroupNCCL::GetStream(const Place& place) {
  const auto& place_key = GetKeyFromPlace(place);

  const auto* comm_ctx = place_to_comm_ctx_.at(place_key).get();

  auto comm_stream = comm_ctx->cuda_stream();
  return phi::CUDAStream(comm_stream->place(), phi::Stream(comm_stream->id()));
}

void ProcessGroupNCCL::SetOuterEventWait(bool outer_wait) {
  outer_wait_ = outer_wait;
}

void ProcessGroupNCCL::SyncCalcStream(const Place& place,
                                      const std::string& place_key) {
  if (outer_wait_) {
    return;
  }

  auto& calc_event = place_to_calc_event_.at(place_key);
  const auto* calc_ctx = place_to_calc_ctx_.at(place_key);
  const auto* comm_ctx = place_to_comm_ctx_.at(place_key).get();
  calc_event.Record(calc_ctx);
  calc_event.Wait(platform::Place2DeviceType(place), comm_ctx);
}

void ProcessGroupNCCL::EagerConnect() {
  const auto deviceId = phi::backends::gpu::GetCurrentDeviceId();
  const auto& place = GPUPlace(deviceId);
  const auto key = GetKeyFromPlace(place);

  platform::CUDADeviceGuard cuda_guard(place);
  std::string store_key;
  GetStoreKey(key, CommType::ALLREDUCE, &store_key);

  auto it = place_to_comm_ctx_.find(key);
  if (it == place_to_comm_ctx_.end()) {
    CreateNCCLEnvCache(
        place, key, store_key, CommType::ALLREDUCE, 0, nccl_config_ptr_);
  }
}

void ProcessGroupNCCL::EagerConnectRingExchange(
    std::shared_ptr<phi::distributed::NCCLConfig> nccl_config_ptr) {
  std::vector<std::pair<int, int>> peers;
  const auto& place = GPUPlace(phi::backends::gpu::GetCurrentDeviceId());

  for (int rank = 0; rank < size_; rank++) {
    auto peer_rank = rank + 1 >= size_ ? 0 : rank + 1;
    peers.push_back(std::make_pair(rank, peer_rank));
  }

  for (auto& peer : peers) {
    int f_rank = peer.first;
    int s_rank = peer.second;

    int peer_rank = 0;
    int cur_rank = rank_;
    if (rank_ == f_rank) {
      peer_rank = s_rank;
    } else if (rank_ == s_rank) {
      peer_rank = f_rank;
    } else {
      continue;
    }

    int low_rank = cur_rank < peer_rank ? cur_rank : peer_rank;
    int high_rank = cur_rank < peer_rank ? peer_rank : cur_rank;
    std::string key =
        std::to_string(low_rank) + "->" + std::to_string(high_rank);

    auto p2p_rank = rank_ < peer_rank ? 0 : 1;
    platform::CUDADeviceGuard cuda_guard(place);
    std::string store_key;
    GetStoreKey(key, CommType::SEND, &store_key);
    if (place_to_comm_ctx_.find(key) == place_to_comm_ctx_.end()) {
      CreateNCCLEnvCache(
          place, key, store_key, CommType::SEND, p2p_rank, nccl_config_ptr);
    }
  }
}

void ProcessGroupNCCL::EagerConnectRingExchange() {
  EagerConnectRingExchange(nullptr);
}

std::shared_ptr<ProcessGroup::Task> ProcessGroupNCCL::Collective(
    std::function<void(phi::distributed::NCCLCommContext*, gpuStream_t)> fn,
    const std::vector<DenseTensor>& tensors,
    CommType comm_type,
    bool sync_op,
    bool use_calc_stream) {
  CheckTensorContiguous(tensors);

  comm_seq_++;
  PADDLE_ENFORCE_GT(
      tensors.size(),
      0,
      common::errors::InvalidArgument("Num of tensors must be greater than 0"));
  const auto& place = tensors[0].place();
  const auto& key = GetKeyFromPlace(place);

  platform::CUDADeviceGuard cuda_guard(place);

  std::string store_key;
  GetStoreKey(key, comm_type, &store_key);

  if (place_to_comm_ctx_.find(key) == place_to_comm_ctx_.end()) {
    CreateNCCLEnvCache(place, key, store_key, comm_type, 0, nccl_config_ptr_);
  }

  if (!use_calc_stream) {
    SyncCalcStream(place, key);
  }

  auto task =
      CreateTask(place, rank_, comm_type, sync_op, use_calc_stream, gid_);

  const auto* calc_ctx = place_to_calc_ctx_.at(key);
  const auto& comm_ctx = place_to_comm_ctx_.at(key);
  auto nccl_comm = comm_ctx->nccl_comm();
  auto nccl_stream = use_calc_stream ? calc_ctx->stream() : comm_ctx->stream();

  auto nccl_comm_ctx = this->GetCommContext(&store_key);

  if (!FLAGS_enable_async_trace) {
    fn(nccl_comm_ctx, nccl_stream);
  } else {
    std::string group_key = place_to_group_key_.at(key);
    auto comm_task = std::make_shared<phi::distributed::NCCLCommTask>(
        place,
        group_key,
        rank_,
        size_,
        gid_,
        comm_seq_,
        GetTensorNumel(tensors),
        sync_op,
        use_calc_stream,
        nccl_comm,
        nccl_stream,
        comm_type,
        pg_timeout_);
    comm_task->StartRecord();
    fn(nccl_comm_ctx, nccl_stream);
    comm_task->EndRecord();
    comm_task->SetStore(store_);

    auto& comm_task_manager = phi::distributed::CommTaskManager::GetInstance();
    comm_task_manager.CommTaskEnqueue(std::move(comm_task));
  }

  if (!use_calc_stream) {
    if (!is_coalescing_) {
      if (FLAGS_use_stream_safe_cuda_allocator ||
          FLAGS_use_cuda_malloc_async_allocator) {
        for (size_t i = 0; i < tensors.size(); ++i) {
          memory::RecordStream(tensors[i].Holder(), nccl_stream);
        }
      }
      task->UpdateWaitChain(*comm_ctx);
      for (size_t i = 0; i < tensors.size(); ++i) {
        allocation_stream_pairs_.emplace_back(tensors[i].Holder(), nccl_stream);
      }
    } else {
      for (size_t i = 0; i < tensors.size(); ++i) {
        coalescing_tensors_.emplace_back(
            std::make_shared<DenseTensor>(tensors[i]));
      }
      coalescing_place_keys_.push_back(key);
    }
  }

  if (FLAGS_enable_nccl_dynamic_check) {
    task->SetBlockCPUInWait();
    task->Wait();
  }

  if (sync_op) {
    task->Wait();
  }

  if (FLAGS_benchmark || FLAGS_benchmark_nccl) {
#ifdef PADDLE_WITH_CUDA
    PADDLE_ENFORCE_GPU_SUCCESS(cudaDeviceSynchronize());
#else  // PADDLE_WITH_HIP
    PADDLE_ENFORCE_GPU_SUCCESS(hipDeviceSynchronize());
#endif
  }

  return task;
}

std::shared_ptr<ProcessGroup::Task> ProcessGroupNCCL::Collective(
    std::function<void(phi::distributed::NCCLCommContext*, gpuStream_t)> fn,
    const DenseTensor& tensor,
    CommType comm_type,
    bool sync_op,
    bool use_calc_stream) {
  const std::vector<DenseTensor> tensors = {tensor};
  return Collective(fn, tensors, comm_type, sync_op, use_calc_stream);
}

std::shared_ptr<ProcessGroup::Task> ProcessGroupNCCL::Point2Point(
    std::function<void(phi::distributed::NCCLCommContext*, gpuStream_t, int)>
        fn,
    int peer,
    const DenseTensor& tensor,
    CommType comm_type,
    bool sync_op,
    bool use_calc_stream) {
  CheckTensorContiguous(tensor);

  const auto& place = tensor.place();

  int p2p_rank = 0;
  int p2p_target_rank = 0;
  bool is_batch_p2p = s_group_call_counter > 0;
  std::string key = "";

  int p2p_nrank = 0;
  if (is_batch_p2p) {
    key = GetKeyFromPlace(place);
    p2p_rank = rank_;
    p2p_target_rank = peer;
    p2p_nrank = GetSize();
  } else {
    int low_rank = rank_ < peer ? rank_ : peer;
    int high_rank = rank_ < peer ? peer : rank_;
    key = std::to_string(low_rank) + "->" + std::to_string(high_rank);
    p2p_rank = rank_ < peer ? 0 : 1;
    p2p_target_rank = 1 - p2p_rank;
    p2p_nrank = 2;
  }

  platform::CUDADeviceGuard cuda_guard(place);

  std::string store_key;
  GetStoreKey(key, comm_type, &store_key);

  if (place_to_comm_ctx_.find(key) == place_to_comm_ctx_.end()) {
    CreateNCCLEnvCache(
        place, key, store_key, comm_type, p2p_rank, nccl_config_ptr_);
  }
  if (p2p_comm_seq_.find(key) == p2p_comm_seq_.end()) {
    p2p_comm_seq_[key] = 0;
  }
  p2p_comm_seq_[key]++;

  if (!use_calc_stream) {
    SyncCalcStream(place, key);
  }

  auto task =
      CreateTask(place, rank_, comm_type, sync_op, use_calc_stream, gid_);
  const auto* calc_ctx = place_to_calc_ctx_.at(key);
  const auto& comm_ctx = place_to_comm_ctx_.at(key);

  auto nccl_comm = comm_ctx->nccl_comm();
  auto nccl_stream = use_calc_stream ? calc_ctx->stream() : comm_ctx->stream();

  std::string group_key = place_to_group_key_.at(key);
  auto comm_task =
      std::make_shared<phi::distributed::NCCLCommTask>(place,
                                                       group_key,
                                                       p2p_rank,
                                                       p2p_nrank,
                                                       gid_,
                                                       p2p_comm_seq_[key],
                                                       tensor.numel(),
                                                       sync_op,
                                                       use_calc_stream,
                                                       nccl_comm,
                                                       nccl_stream,
                                                       comm_type,
                                                       pg_timeout_);

  auto nccl_comm_ctx = this->GetCommContext(&store_key);

  if (!FLAGS_enable_async_trace) {
    fn(nccl_comm_ctx, nccl_stream, p2p_target_rank);
  } else {
    comm_task->StartRecord();
    fn(nccl_comm_ctx, nccl_stream, p2p_target_rank);
    comm_task->EndRecord();
    comm_task->SetStore(store_);

    auto& comm_task_manager = phi::distributed::CommTaskManager::GetInstance();
    comm_task_manager.CommTaskEnqueue(std::move(comm_task));
  }

  if (!use_calc_stream) {
    if (!is_coalescing_) {
      if (FLAGS_use_stream_safe_cuda_allocator ||
          FLAGS_use_cuda_malloc_async_allocator) {
        memory::RecordStream(tensor.Holder(), nccl_stream);
      }
      task->UpdateWaitChain(*comm_ctx);
      allocation_stream_pairs_.emplace_back(tensor.Holder(), nccl_stream);
    } else {
      coalescing_tensors_.emplace_back(std::make_shared<DenseTensor>(tensor));
      coalescing_place_keys_.push_back(key);
    }
  }

  if (FLAGS_enable_nccl_dynamic_check) {
    task->SetBlockCPUInWait();
    task->Wait();
  }

  if (sync_op) {
    task->Wait();
  }

  if (!is_batch_p2p && (FLAGS_benchmark || FLAGS_benchmark_nccl)) {
#ifdef PADDLE_WITH_CUDA
    PADDLE_ENFORCE_GPU_SUCCESS(cudaDeviceSynchronize());
#else  // PADDLE_WITH_HIP
    PADDLE_ENFORCE_GPU_SUCCESS(hipDeviceSynchronize());
#endif
  }

  return task;
}

std::shared_ptr<ProcessGroupNCCL> ProcessGroupNCCL::CreateProcessGroupNCCL(
    const std::shared_ptr<phi::distributed::Store>& store,
    int rank,
    int size,
    int gid,
    int64_t timeout,
    int nccl_comm_init_option,
    std::shared_ptr<phi::distributed::NCCLConfig> nccl_config_ptr) {
  auto process_group = std::make_shared<ProcessGroupNCCL>(
      store, rank, size, gid, timeout, nccl_comm_init_option, nccl_config_ptr);
  ProcessGroupIdMap::GetInstance().emplace(gid, process_group);
  return process_group;
}

phi::distributed::NCCLCommContext* ProcessGroupNCCL::GetCommContext(
    const std::string* key) {
  std::string store_key = std::to_string(this->gid_);
  if (key && !key->empty()) {
    store_key = *key;
  }
  const auto& comm_context_manager =
      phi::distributed::CommContextManager::GetInstance();
  auto comm_context = static_cast<phi::distributed::NCCLCommContext*>(
      comm_context_manager.Get(store_key));
  PADDLE_ENFORCE_NE(comm_context,
                    nullptr,
                    common::errors::Unavailable("NCCLCommContext is nullptr"));
  return comm_context;
}

void ProcessGroupNCCL::EraseTensorHolders() {
  for (const auto& allocation_stream : allocation_stream_pairs_) {
    auto holder_ptr = allocation_stream.first.lock();
    if (holder_ptr) {
      memory::EraseStream(holder_ptr, allocation_stream.second);
    }
  }
  VLOG(5) << "After task wait/synchronize, total "
          << allocation_stream_pairs_.size()
          << " tensor(s) allocation stream have been removed.";
  allocation_stream_pairs_.clear();
}

void ProcessGroupNCCL::StartCoalescing() {
  PADDLE_ENFORCE_EQ(is_coalescing_,
                    false,
                    common::errors::PreconditionNotMet(
                        "Coalescing is on, please call EndCoalesce."));
  is_coalescing_ = true;
  GroupStart();
}

void ProcessGroupNCCL::EndCoalescing(
    std::optional<std::vector<std::shared_ptr<ProcessGroup::Task>>> tasks_opt) {
  GroupEnd();

  // NOTE(shenliang03): If using calculate stream, no need to record stream and
  // update task.
  if (!tasks_opt.has_value() || coalescing_tensors_.empty()) {
    is_coalescing_ = false;
    return;
  }

  auto& tasks = tasks_opt.value();

  PADDLE_ENFORCE_EQ(
      tasks.size(),
      coalescing_tensors_.size(),
      common::errors::PreconditionNotMet(
          "Number of tasks[%d] do not match number of collectives[%d].",
          tasks.size(),
          coalescing_tensors_.size()));

  for (size_t i = 0; i < tasks.size(); ++i) {
    auto* nccl_task = static_cast<ProcessGroupNCCL::NCCLTask*>(tasks[i].get());
    const auto& tensor = coalescing_tensors_[i];
    const auto& key = coalescing_place_keys_[i];
    const auto& comm_ctx = place_to_comm_ctx_.at(key);
    auto nccl_stream = comm_ctx->stream();

    if (FLAGS_use_stream_safe_cuda_allocator ||
        FLAGS_use_cuda_malloc_async_allocator) {
      memory::RecordStream(tensor->Holder(), nccl_stream);
    }

    nccl_task->UpdateWaitChain(*comm_ctx);
    allocation_stream_pairs_.emplace_back(tensor->Holder(), nccl_stream);
  }

  is_coalescing_ = false;
  coalescing_tensors_.clear();
  coalescing_place_keys_.clear();
}

bool ProcessGroupNCCL::IsGinSupported() {
#ifdef PADDLE_WITH_GIN_OVERLAP
  return phi::distributed::NCCLCommContext::IsDevCommSupported() &&
         phi::backends::gpu::GetGPUComputeCapability(
             phi::backends::gpu::GetCurrentDeviceId()) >= 90;
#else
  return false;
#endif
}

phi::distributed::NCCLCommContext* ProcessGroupNCCL::GetGinCommContext() {
  const auto place = phi::GPUPlace(phi::backends::gpu::GetCurrentDeviceId());
  PADDLE_ENFORCE_NE(
      place_to_comm_ctx_.find(GetKeyFromPlace(place)),
      place_to_comm_ctx_.end(),
      common::errors::PreconditionNotMet(
          "Process group %d has no NCCL communicator on device %d; call "
          "get_or_create_dev_comm() on every rank first.",
          gid_,
          place.GetDeviceId()));
  return GetOrCreateCommContext(place);
}

int ProcessGroupNCCL::PeerToLsaIndex(
    const phi::distributed::NCCLDevCommInfo& dev_comm_info, int peer) const {
  PADDLE_ENFORCE_EQ(
      peer >= 0 && peer < size_,
      true,
      common::errors::InvalidArgument(
          "Peer %d is not a rank of this process group of size %d.",
          peer,
          size_));
  if (peer / dev_comm_info.lsa_size != rank_ / dev_comm_info.lsa_size) {
    return -1;
  }
  return peer % dev_comm_info.lsa_size;
}

phi::distributed::NCCLDevCommInfo ProcessGroupNCCL::GetOrCreateDevComm(
    int gin_context_count) {
  CheckGinSupported();
  auto* comm_context = GetOrCreateCommContext(
      phi::GPUPlace(phi::backends::gpu::GetCurrentDeviceId()));
  const auto dev_comm_info =
      comm_context->GetOrCreateDevComm(gin_context_count);
  PADDLE_ENFORCE_EQ(
      dev_comm_info.rank == rank_ && dev_comm_info.nranks == size_,
      true,
      common::errors::PreconditionNotMet(
          "The NCCL device communicator has rank %d of %d, but the process "
          "group has rank %d of %d.",
          dev_comm_info.rank,
          dev_comm_info.nranks,
          rank_,
          size_));
  // PeerToLsaIndex() takes the LSA team of rank r to be ranks
  // [r / lsa_size * lsa_size, (r / lsa_size + 1) * lsa_size), which holds when
  // the ranks of each node are consecutive in the group (node-major order).
  PADDLE_ENFORCE_EQ(
      dev_comm_info.lsa_size > 0 && size_ % dev_comm_info.lsa_size == 0 &&
          dev_comm_info.lsa_rank == rank_ % dev_comm_info.lsa_size,
      true,
      common::errors::PreconditionNotMet(
          "The GIN primitives of ProcessGroupNCCL require node-major rank "
          "order: the ranks of each node must be consecutive in the group, "
          "so that group rank r has LSA rank r %% lsa_size in the LSA team "
          "r / lsa_size. Got rank %d of a group of %d with LSA rank %d and "
          "LSA team size %d.",
          rank_,
          size_,
          dev_comm_info.lsa_rank,
          dev_comm_info.lsa_size));
  PADDLE_ENFORCE_GT(
      dev_comm_info.gin_context_count,
      0,
      common::errors::Unavailable(
          "The NCCL device communicator was created without GIN contexts."));
  return dev_comm_info;
}

phi::distributed::NCCLDevCommInfo ProcessGroupNCCL::GetDevCommInfo() {
  CheckGinSupported();
  return GetGinCommContext()->GetDevCommInfo();
}

phi::distributed::NCCLHostWindow ProcessGroupNCCL::AllocHostWindow(
    size_t bytes) {
  CheckGinSupported();
  return GetOrCreateCommContext(
             phi::GPUPlace(phi::backends::gpu::GetCurrentDeviceId()))
      ->AllocHostWindow(bytes);
}

void ProcessGroupNCCL::Put(const std::vector<PutArgs>& puts,
                           gpuStream_t stream,
                           int num_blocks,
                           int context_offset) {
  CheckGinSupported();
#ifdef PADDLE_WITH_GIN_OVERLAP
  PADDLE_ENFORCE_GE(
      num_blocks,
      0,
      common::errors::InvalidArgument(
          "num_blocks must not be negative, but got %d.", num_blocks));
  PADDLE_ENFORCE_GE(
      context_offset,
      0,
      common::errors::InvalidArgument(
          "context_offset must not be negative, but got %d.", context_offset));
  if (puts.empty()) {
    return;
  }
  auto* comm_context = GetGinCommContext();
  const auto& dev_comm_info = comm_context->GetDevCommInfo();
  for (const auto& put : puts) {
    PeerToLsaIndex(dev_comm_info, put.peer);
    PADDLE_ENFORCE_NE(put.peer,
                      rank_,
                      common::errors::InvalidArgument(
                          "Put() cannot target this rank (%d).", rank_));
    PADDLE_ENFORCE_GT(
        put.bytes,
        static_cast<size_t>(0),
        common::errors::InvalidArgument("A put must move at least one byte."));
    CheckWindowRange(
        comm_context, put.src_window, put.src_offset, put.bytes, 1, "source");
    CheckWindowRange(comm_context,
                     put.dst_window,
                     put.dst_offset,
                     put.bytes,
                     1,
                     "destination");
    CheckWindowRange(comm_context,
                     put.counter_window,
                     put.counter_offset,
                     kCounterBytes,
                     kCounterBytes,
                     "counter");
  }
  gin_overlap::PutBatch batch{};
  batch.context_offset = context_offset;
  auto launch_batch = [&]() {
    const int grid_blocks = num_blocks > 0 ? num_blocks : batch.count;
    PADDLE_ENFORCE_GPU_SUCCESS(
        gin_overlap::LaunchPut(dev_comm_info.dev_comm,
                               batch,
                               dev_comm_info.gin_context_count,
                               grid_blocks,
                               stream));
    batch.count = 0;
  };
  for (const auto& put : puts) {
    batch.puts[batch.count++] = put;
    if (batch.count == gin_overlap::kMaxOpsPerLaunch) {
      launch_batch();
    }
  }
  if (batch.count > 0) {
    launch_batch();
  }
#endif
}

void ProcessGroupNCCL::IncrementPeerCounter(
    const std::vector<IncrementPeerCounterArgs>& increments,
    gpuStream_t stream) {
  CheckGinSupported();
#ifdef PADDLE_WITH_GIN_OVERLAP
  if (increments.empty()) {
    return;
  }
  auto* comm_context = GetGinCommContext();
  const auto& dev_comm_info = comm_context->GetDevCommInfo();
  std::vector<int> lsa_indices;
  lsa_indices.reserve(increments.size());
  for (const auto& increment : increments) {
    lsa_indices.push_back(PeerToLsaIndex(dev_comm_info, increment.peer));
    PADDLE_ENFORCE_NE(increment.peer,
                      rank_,
                      common::errors::InvalidArgument(
                          "IncrementPeerCounter() cannot target this rank "
                          "(%d).",
                          rank_));
    CheckWindowRange(comm_context,
                     increment.counter_window,
                     increment.counter_offset,
                     kCounterBytes,
                     kCounterBytes,
                     "counter");
  }
  gin_overlap::IncrementPeerCounterBatch batch{};
  auto launch_batch = [&]() {
    PADDLE_ENFORCE_GPU_SUCCESS(
        gin_overlap::LaunchIncrementPeerCounter(dev_comm_info.dev_comm,
                                                batch,
                                                dev_comm_info.gin_context_count,
                                                stream));
    batch.count = 0;
  };
  for (size_t i = 0; i < increments.size(); ++i) {
    const auto& increment = increments[i];
    IncrementPeerCounterArgs& batched = batch.increments[batch.count++];
    batched = increment;
    batched.lsa_counter = lsa_indices[i] < 0
                              ? nullptr
                              : static_cast<uint64_t*>(comm_context->LsaPointer(
                                    increment.counter_window,
                                    lsa_indices[i],
                                    increment.counter_offset));
    if (batch.count == gin_overlap::kMaxOpsPerLaunch) {
      launch_batch();
    }
  }
  if (batch.count > 0) {
    launch_batch();
  }
#endif
}

void ProcessGroupNCCL::CopyToPeers(const std::vector<CopyToPeersArgs>& copies,
                                   gpuStream_t stream) {
  CheckGinSupported();
#ifdef PADDLE_WITH_GIN_OVERLAP
  if (copies.empty()) {
    return;
  }
  auto* comm_context = GetGinCommContext();
  const auto& dev_comm_info = comm_context->GetDevCommInfo();
  std::vector<void*> dsts;
  std::vector<const void*> srcs;
  std::vector<size_t> sizes;
  dsts.reserve(copies.size());
  srcs.reserve(copies.size());
  sizes.reserve(copies.size());
  for (const auto& copy : copies) {
    const int lsa_index = PeerToLsaIndex(dev_comm_info, copy.peer);
    PADDLE_ENFORCE_GE(
        lsa_index,
        0,
        common::errors::InvalidArgument(
            "CopyToPeers() needs a peer in the LSA team of "
            "rank %d (ranks %d to %d), but got %d.",
            rank_,
            rank_ / dev_comm_info.lsa_size * dev_comm_info.lsa_size,
            rank_ / dev_comm_info.lsa_size * dev_comm_info.lsa_size +
                dev_comm_info.lsa_size - 1,
            copy.peer));
    PADDLE_ENFORCE_NE(
        copy.peer,
        rank_,
        common::errors::InvalidArgument(
            "CopyToPeers() cannot target this rank (%d).", rank_));
    PADDLE_ENFORCE_GT(
        copy.bytes,
        static_cast<size_t>(0),
        common::errors::InvalidArgument("A copy must move at least one byte."));
    const void* src_window_base = CheckWindowRange(comm_context,
                                                   copy.src_window,
                                                   copy.src_offset,
                                                   copy.bytes,
                                                   1,
                                                   "source");
    CheckWindowRange(comm_context,
                     copy.dst_window,
                     copy.dst_offset,
                     copy.bytes,
                     1,
                     "destination");
    dsts.push_back(
        comm_context->LsaPointer(copy.dst_window, lsa_index, copy.dst_offset));
    srcs.push_back(static_cast<const char*>(src_window_base) + copy.src_offset);
    sizes.push_back(copy.bytes);
  }
  cudaMemcpyAttributes copy_attrs;
  std::memset(&copy_attrs, 0, sizeof(copy_attrs));
  copy_attrs.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
  // CUDA 13 signature: (dsts, srcs, sizes, count, attrs, attrsIdxs, numAttrs,
  // stream). The one attribute set applies from copy 0 on.
  size_t attr_start_copy = 0;
  PADDLE_ENFORCE_GPU_SUCCESS(cudaMemcpyBatchAsync(dsts.data(),
                                                  srcs.data(),
                                                  sizes.data(),
                                                  dsts.size(),
                                                  &copy_attrs,
                                                  &attr_start_copy,
                                                  1,
                                                  stream));
#endif
}

void ProcessGroupNCCL::Flush(gpuStream_t stream) {
  CheckGinSupported();
#ifdef PADDLE_WITH_GIN_OVERLAP
  const auto& dev_comm_info = GetGinCommContext()->GetDevCommInfo();
  PADDLE_ENFORCE_GPU_SUCCESS(gin_overlap::LaunchFlush(
      dev_comm_info.dev_comm, dev_comm_info.gin_context_count, stream));
#endif
}
}  // namespace paddle::distributed
