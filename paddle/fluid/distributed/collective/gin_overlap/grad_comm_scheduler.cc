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

#include "paddle/fluid/distributed/collective/gin_overlap/grad_comm_scheduler.h"

#include <sys/prctl.h>

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <iterator>
#include <sstream>

#include "glog/logging.h"
#include "paddle/common/errors.h"
#include "paddle/fluid/distributed/collective/gin_overlap/intra_copy_2d.h"
#include "paddle/fluid/distributed/collective/gin_overlap/kernels/sum.h"
#include "paddle/fluid/distributed/collective/process_group_nccl.h"
#include "paddle/phi/api/include/context_pool.h"
#include "paddle/phi/common/place.h"
#include "paddle/phi/core/cuda_stream.h"
#include "paddle/phi/core/distributed/nccl_comm_context.h"
#include "paddle/phi/core/enforce.h"

namespace paddle {
namespace distributed {
namespace {

// States of the scheduler. kIdle: the caller of Release() releases (also
// between steps). kRun: the proxy thread releases. kDone / kErr / kAborted:
// the proxy thread released the whole step / stopped on an error / stopped on
// request.
enum State { kIdle = 0, kRun = 1, kDone = 2, kErr = 3, kAborted = 4 };

// Which counter a blocked op waits for (Blocker::counter, StuckReportLocked()).
enum Counter {
  kCounterIntraCredit = kGinProfBlockerIntraCredit,
  kCounterIntraArrive = kGinProfBlockerIntraArrive,
  kCounterInterCredit = kGinProfBlockerInterCredit,
  kCounterExpertCredit = kGinProfBlockerExpertCredit,
  kCounterInterSignal = kGinProfBlockerInterSignal,
  kCounterExpertSignal = kGinProfBlockerExpertSignal,
  kCounterRowCredit = kGinProfBlockerRowCredit,
  kCounterColCredit = kGinProfBlockerColCredit,
  kCounterRowSignal = kGinProfBlockerRowSignal,
  kCounterColSignal = kGinProfBlockerColSignal,
  kCounterLocalRowSum = kGinProfBlockerLocalRowSum,
  kCounterLocalFinalSum = kGinProfBlockerLocalFinalSum,
  kCounterRowGatherArrive = kGinProfBlockerRowGatherArrive,
  kCounterColGatherArrive = kGinProfBlockerColGatherArrive,
};

constexpr int kAllOps = kGinOpIntraCopy | kGinOpIntraSum | kGinOpPut |
                        kGinOpFinalSum | kGinOpGather;
// Longest wait of the proxy thread on its condition variable when it has
// neither progress nor a new report. Remote counters do not wake it, so they
// are polled.
constexpr int kPollIntervalUs = 10;
// Sleep of the owner between two polls without progress in FinishStep().
constexpr int kGatherPollUs = 50;
// How long FinishStep() waits for the proxy thread to stop after a timeout.
constexpr double kAbortWaitSeconds = 10.0;
// Sum kernel grid sizes when FinishStep() hands over to the proxy thread
// itself (the step never called ReleaseAsync()): the counts of the pre
// window, not those of the tail.
constexpr int kFallbackIntraSumBlocks = 16;
constexpr int kFallbackFinalSumBlocks = 64;
// activity_ = op * kActivityScale + bucket + 1.
constexpr int kActivityScale = 1000000;
// Intra-node arrival counters per dense bucket (ranks_per_node <= 16).
constexpr int kMaxRanksPerNode = 16;
// Buckets listed per op in StuckReportLocked().
constexpr int kStuckMaxItems = 8;
constexpr int64_t kCounterBytes = 8;
constexpr int64_t kFloatBytes = 4;

const char* OpName(int op) {
  switch (op) {
    case kGinOpIntraCopy:
      return "INTRA_COPY";
    case kGinOpIntraSum:
      return "INTRA_SUM";
    case kGinOpPut:
      return "PUT";
    case kGinOpFinalSum:
      return "FINAL_SUM";
    case kGinOpGather:
      return "GATHER";
    default:
      return "?";
  }
}

const char* CounterName(int counter) {
  switch (counter) {
    case kCounterIntraCredit:
      return "intra-node credit";
    case kCounterIntraArrive:
      return "intra-node arrival";
    case kCounterInterCredit:
      return "inter-node credit";
    case kCounterExpertCredit:
      return "expert credit";
    case kCounterInterSignal:
      return "inter-node signal";
    case kCounterExpertSignal:
      return "expert signal";
    case kCounterRowCredit:
      return "mesh2d row credit";
    case kCounterColCredit:
      return "mesh2d col credit";
    case kCounterRowSignal:
      return "mesh2d row signal";
    case kCounterColSignal:
      return "mesh2d col signal";
    case kCounterLocalRowSum:
      return "local mesh2d row sum";
    case kCounterLocalFinalSum:
      return "local mesh2d final sum";
    case kCounterRowGatherArrive:
      return "mesh2d row gather arrival";
    case kCounterColGatherArrive:
      return "mesh2d col gather arrival";
    case kGinProfBlockerBucketSizeLimit:
      return "bucket size limit";
    default:
      return "?";
  }
}

const char* BucketKindName(int kind) {
  return kind == kGinDenseBucket ? "dense" : "expert";
}

// Slot index in GinBucketDesc::recv_offset / depth for inter-node, expert, or
// mesh2d row-recv buffers: dense uses slot 1 (slot 0 is intra-node), expert
// uses slot 0.
constexpr int RecvSlot(int kind) { return kind == kGinDenseBucket ? 1 : 0; }

// Byte alignment required for send/recv float buffers of `kind` (dense kernels
// vectorize as float4 -> 16-byte alignment; expert buffers are float-aligned).
constexpr int64_t RecvAlignment(int kind) {
  return kind == kGinDenseBucket ? 16 : kFloatBytes;
}

// Paddle's current compute stream of the device, the stream of
// paddle.device.current_stream().
cudaStream_t ComputeStream(int device_id) {
  return paddle::GetCurrentCUDAStream(phi::GPUPlace(device_id))->raw_stream();
}

cudaStream_t CreateStream() {
  cudaStream_t stream = nullptr;
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  return stream;
}

void CreateEvents(size_t count,
                  std::vector<cudaEvent_t>* events,
                  unsigned int flags = cudaEventDisableTiming) {
  events->assign(count, nullptr);
  for (cudaEvent_t& event : *events) {
    PADDLE_ENFORCE_GPU_SUCCESS(cudaEventCreateWithFlags(&event, flags));
  }
}

// Whether [offset, offset + count * unit) lies in a window of `bytes` bytes
// and offset is a multiple of `align`. Nothing can wrap around.
bool InWindow(int64_t offset,
              int64_t count,
              int64_t unit,
              int64_t align,
              size_t window_bytes) {
  if (offset < 0 || count < 0 || offset % align != 0) return false;
  if (static_cast<size_t>(offset) > window_bytes) return false;
  return static_cast<size_t>(count) <=
         (window_bytes - static_cast<size_t>(offset)) /
             static_cast<size_t>(unit);
}

bool InHostWindow(size_t host_bytes, int64_t offset, int64_t count) {
  return InWindow(offset, count, kCounterBytes, kCounterBytes, host_bytes);
}

void ValidateReleaseOrder(const std::vector<GinBucketDesc>& buckets,
                          const std::vector<int>& order,
                          int kind,
                          int count,
                          bool is_reconfigure,
                          std::vector<int>* positions) {
  const char* name = BucketKindName(kind);
  const int num_buckets = static_cast<int>(buckets.size());
  bool is_permutation = static_cast<int>(order.size()) == count;
  for (int position = 0; is_permutation && position < count; ++position) {
    const int bucket = order[position];
    is_permutation = bucket >= 0 && bucket < num_buckets &&
                     buckets[bucket].kind == kind && (*positions)[bucket] < 0;
    if (is_permutation) (*positions)[bucket] = position;
  }
  PADDLE_ENFORCE_EQ(is_permutation,
                    true,
                    common::errors::InvalidArgument(
                        "%s%s release order is not a permutation of the "
                        "ids of the %d %s buckets.",
                        is_reconfigure ? "ReconfigureOrder(): the " : "The ",
                        name,
                        count,
                        name));
}

}  // namespace

GinGradCommScheduler::GinGradCommScheduler(
    const GinGradCommSchedulerConfig& config) {
  PADDLE_ENFORCE_NOT_NULL(
      config.dense_group,
      common::errors::InvalidArgument(
          "GinGradCommScheduler needs the process group of the dense buckets "
          "(the sharding group)."));
  PADDLE_ENFORCE_GPU_SUCCESS(cudaGetDevice(&device_id_));
  int sm_count = 0;
  const cudaError_t attr_err = cudaDeviceGetAttribute(
      &sm_count, cudaDevAttrMultiProcessorCount, device_id_);
  if (attr_err == cudaSuccess && sm_count > 0) {
    sm_count_ = sm_count;
  } else {
    if (attr_err != cudaSuccess) {
      LOG(WARNING) << "[gin_overlap] Failed to query multiprocessor count on "
                   << "device " << device_id_ << ": "
                   << cudaGetErrorString(attr_err)
                   << "; falling back to default tail sum block counts.";
    }
    sm_count_ = 0;
  }
  full_intra_sum_blocks_ = std::max(kFallbackIntraSumBlocks, 2 * sm_count_);
  full_final_sum_blocks_ = std::max(kFallbackFinalSumBlocks, 4 * sm_count_);
  const int num_buckets = static_cast<int>(config.buckets.size());
  int num_dense = 0;
  int num_expert = 0;
  for (const GinBucketDesc& bucket_desc : config.buckets) {
    if (bucket_desc.kind == kGinDenseBucket) {
      ++num_dense;
    } else {
      ++num_expert;
    }
  }
  PADDLE_ENFORCE_EQ(num_expert == 0 || config.expert_group != nullptr,
                    true,
                    common::errors::InvalidArgument(
                        "The bucket table has %d expert buckets but no "
                        "expert process group (moe_sharding group).",
                        num_expert));
  InitGroup(kGinDenseBucket, config.dense_group, config.dense_windows);
  if (config.dense_mesh.enabled) {
    InitMeshGroup(kGinDenseBucket, config.dense_mesh);
  }
  if (num_expert > 0) {
    InitGroup(kGinExpertBucket, config.expert_group, config.expert_windows);
    if (config.expert_mesh.enabled) {
      InitMeshGroup(kGinExpertBucket, config.expert_mesh);
    }
  }
  buckets_ = config.buckets;
  orders_[kGinDenseBucket] = config.dense_order;
  orders_[kGinExpertBucket] = config.expert_order;
  credit_intra_offset_ = config.credit_intra_offset;
  put_credit_offset_[kGinDenseBucket] = config.credit_inter_offset;
  put_credit_offset_[kGinExpertBucket] = config.credit_expert_offset;

  // Each order must be a permutation of the bucket ids of its kind.
  position_.assign(num_buckets, -1);
  const int kind_counts[2] = {num_dense, num_expert};
  for (int kind : {kGinDenseBucket, kGinExpertBucket}) {
    ValidateReleaseOrder(buckets_,
                         orders_[kind],
                         kind,
                         kind_counts[kind],
                         /*is_reconfigure=*/false,
                         &position_);
  }
  CheckTables(buckets_, orders_[kGinExpertBucket]);

  gather_index_.assign(num_buckets, -1);
  int num_hier_gathers = 0;
  int num_mesh_gathers = 0;
  for (size_t entry_index = 0; entry_index < config.gather.size();
       ++entry_index) {
    const GinGatherDesc& gather_desc = config.gather[entry_index];
    const bool is_new_bucket = gather_desc.bucket >= 0 &&
                               gather_desc.bucket < num_buckets &&
                               gather_index_[gather_desc.bucket] < 0;
    const int kind =
        is_new_bucket ? buckets_[gather_desc.bucket].kind : kGinDenseBucket;
    const bool is_mesh = is_new_bucket && mesh_enabled_[kind];
    PADDLE_ENFORCE_EQ(
        is_new_bucket && gather_desc.owner >= 0 &&
            gather_desc.owner < TotalSize(kind) &&
            InHostWindow(
                groups_[kind].host_bytes, gather_desc.arrive_offset, 1) &&
            InHostWindow(groups_[kind].host_bytes,
                         gather_desc.intra_arrive_offset,
                         kMaxRanksPerNode) &&
            (!is_mesh || InHostWindow(col_groups_[kind].host_bytes,
                                      gather_desc.col_arrive_offset,
                                      1)),
        true,
        common::errors::InvalidArgument(
            "Gather entry %d (bucket %d, owner %d): the bucket is out of "
            "range or already has an entry, the owner is not a rank of its "
            "group, or its arrival counters lie outside the host window.",
            static_cast<int>(entry_index),
            gather_desc.bucket,
            gather_desc.owner));
    const Group& group = groups_[kind];
    const bool is_dense = kind == kGinDenseBucket;
    GatherEntry entry;
    entry.gather_desc = gather_desc;
    if (is_mesh) {
      entry.route = BuildGinMesh2DGatherRoute(
          GlobalRank(kind), mesh_layout_[kind], gather_desc.owner);
      ++num_mesh_gathers;
    } else {
      entry.route = BuildGinGatherRoute(is_dense,
                                        group.rank,
                                        group.num_nodes,
                                        group.ranks_per_node,
                                        gather_desc.owner);
      if (entry.route.algo == GinGatherAlgo::kHierarchical) ++num_hier_gathers;
    }
    gather_index_[gather_desc.bucket] = static_cast<int>(entry_index);
    gather_.push_back(entry);
  }
  if (GlobalRank(kGinDenseBucket) == 0 && num_hier_gathers > 0) {
    LOG(INFO) << "[gin_overlap] hierarchical 2D gather enabled for "
              << num_hier_gathers << "/" << gather_.size() << " buckets";
  }
  if (GlobalRank(kGinDenseBucket) == 0 && num_mesh_gathers > 0) {
    LOG(INFO) << "[gin_overlap] mesh2d two-hop 2D gather enabled for "
              << num_mesh_gathers << "/" << gather_.size() << " buckets";
  }

  ready_.assign(num_buckets, 0);
  scale_.assign(num_buckets, 1.f);
  reported_.assign(num_buckets, 0);
  copy_seq_.assign(num_buckets, 0);
  targets_.assign(num_buckets, 0);
  col_targets_.assign(num_buckets, 0);
  published_buckets_.assign(num_buckets, -1);
  published_scale_.assign(num_buckets, 1.f);
  gather_owner_step_.assign(gather_.size(), 0);
  relay_wait_event_.assign(gather_.size(), nullptr);
  // The destructor does not run when the constructor raises, so the streams
  // and events are destroyed here on that path.
  try {
    CreateStreamsAndEvents(config.num_window_marks);

    proxy_ = std::thread([this] { ProxyMain(); });
    std::unique_lock<std::mutex> lock(mutex_);
    cv_main_.wait(lock, [this] { return proxy_started_; });
    if (proxy_device_status_ != 0) {
      const int status = proxy_device_status_;
      lock.unlock();
      proxy_.join();
      PADDLE_THROW(common::errors::External(
          "cudaSetDevice(%d) failed in the proxy thread of "
          "GinGradCommScheduler: %s.",
          device_id_,
          cudaGetErrorString(static_cast<cudaError_t>(status))));
    }
  } catch (...) {
    DestroyStreamsAndEvents();
    throw;
  }
}

GinGradCommScheduler::~GinGradCommScheduler() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stop_ = true;
    abort_ = true;
    cv_proxy_.notify_all();
  }
  if (proxy_.joinable()) proxy_.join();
  DestroyStreamsAndEvents();
}

void GinGradCommScheduler::DestroyStreamsAndEvents() {
  for (cudaStream_t stream : {stream_intra_copy_,
                              stream_intra_sum_,
                              stream_put_,
                              stream_col_put_,
                              stream_final_sum_,
                              stream_gather_put_,
                              stream_gather_gate_}) {
    if (stream) cudaStreamDestroy(stream);
  }
  for (std::vector<cudaEvent_t>* events : {&event_intra_copy_,
                                           &event_intra_sum_,
                                           &event_put_,
                                           &event_row_sum_,
                                           &event_col_put_,
                                           &event_final_sum_,
                                           &ready_event_,
                                           &event_gather_source_,
                                           &event_gather_put_,
                                           &window_marks_}) {
    for (cudaEvent_t event : *events) {
      if (event) cudaEventDestroy(event);
    }
  }
  if (handover_mark_) {
    cudaEventDestroy(handover_mark_);
    handover_mark_ = nullptr;
  }
  if (bwd_end_event_) {
    cudaEventDestroy(bwd_end_event_);
    bwd_end_event_ = nullptr;
  }
  DestroyProfileEvents();
}

void GinGradCommScheduler::LookupGroupWindows(Group* group) {
  phi::distributed::NCCLCommContext* comm_context =
      group->pg->GetOrCreateCommContext(phi::GPUPlace(device_id_));
  // A window not registered on the communicator keeps its size at 0, so
  // CheckTables() rejects every range in it.
  auto lookup = [&](void* window, size_t* bytes) {
    void* window_base = nullptr;
    comm_context->GetWindowRange(window, &window_base, bytes);
    return static_cast<char*>(window_base);
  };
  group->send = lookup(group->windows.send_window, &group->send_bytes);
  group->recv = lookup(group->windows.recv_window, &group->recv_bytes);
  group->host = lookup(group->windows.host_window, &group->host_bytes);
}

void GinGradCommScheduler::InitGroup(int kind,
                                     ProcessGroupNCCL* pg,
                                     const GinGroupWindows& windows) {
  const char* name = kind == kGinDenseBucket ? "sharding" : "moe_sharding";
  Group& group = groups_[kind];
  group.pg = pg;
  group.windows = windows;
  // Raises when the device communicator of the group does not exist.
  const phi::distributed::NCCLDevCommInfo dev_comm_info = pg->GetDevCommInfo();
  LookupGroupWindows(&group);
  const int lsa_size = dev_comm_info.lsa_size;
  PADDLE_ENFORCE_EQ(
      lsa_size >= 1 && lsa_size <= kMaxRanksPerNode &&
          dev_comm_info.nranks % lsa_size == 0 &&
          dev_comm_info.lsa_rank == dev_comm_info.rank % lsa_size,
      true,
      common::errors::PreconditionNotMet(
          "The %s group needs node-major ranks and at most %d ranks per LSA "
          "team, but rank %d of %d has LSA rank %d in a team of %d.",
          name,
          kMaxRanksPerNode,
          dev_comm_info.rank,
          dev_comm_info.nranks,
          dev_comm_info.lsa_rank,
          lsa_size));
  group.size = dev_comm_info.nranks;
  group.rank = dev_comm_info.rank;
  group.ranks_per_node = lsa_size;
  group.rank_in_node = dev_comm_info.lsa_rank;
  group.num_nodes = dev_comm_info.nranks / lsa_size;
  group.node_index = dev_comm_info.rank / lsa_size;
  if (kind == kGinExpertBucket && dev_comm_info.gin_rail_only) {
    PADDLE_ENFORCE_LE(
        group.ranks_per_node,
        1,
        common::errors::InvalidArgument(
            "The moe_sharding group has ranks_per_node=%d (> 1), which is "
            "unsupported under NCCL_GIN_CONNECTION_RAIL (rail_only=true) "
            "because expert puts and credits target all ranks in moe_sharding "
            "including non-rail peers. Ensure the moe_sharding group has at "
            "most 1 member per node or creates its device communicator with "
            "rail_only=false.",
            group.ranks_per_node));
  }
}

void GinGradCommScheduler::InitMeshGroup(
    int kind, const GinMeshGroupConfig& mesh_config) {
  const char* name = kind == kGinDenseBucket ? "sharding" : "moe_sharding";
  const Group& row_group = groups_[kind];
  PADDLE_ENFORCE_EQ(
      mesh_config.mesh_rows >= 2 && mesh_config.mesh_cols >= 2,
      true,
      common::errors::InvalidArgument(
          "The %s mesh2d shape must satisfy R >= 2 and C >= 2, got %dx%d.",
          name,
          mesh_config.mesh_rows,
          mesh_config.mesh_cols));
  PADDLE_ENFORCE_NOT_NULL(
      mesh_config.col_group,
      common::errors::InvalidArgument(
          "The %s mesh2d config requires a non-null col_group.", name));
  PADDLE_ENFORCE_EQ(row_group.num_nodes,
                    mesh_config.mesh_cols,
                    common::errors::InvalidArgument(
                        "The %s row_group has %d nodes, expected mesh_cols=%d.",
                        name,
                        row_group.num_nodes,
                        mesh_config.mesh_cols));
  const bool is_col_major = (kind == kGinExpertBucket);
  if (is_col_major) {
    PADDLE_ENFORCE_EQ(
        row_group.ranks_per_node,
        1,
        common::errors::InvalidArgument(
            "The %s mesh2d config requires ranks_per_node == 1, but got %d.",
            name,
            row_group.ranks_per_node));
  }
  Group& col_group = col_groups_[kind];
  col_group.pg = mesh_config.col_group;
  col_group.windows = mesh_config.col_windows;
  const phi::distributed::NCCLDevCommInfo dev_comm_info =
      mesh_config.col_group->GetDevCommInfo();
  LookupGroupWindows(&col_group);
  PADDLE_ENFORCE_EQ(
      dev_comm_info.nranks == mesh_config.mesh_rows &&
          dev_comm_info.lsa_size == 1 && dev_comm_info.lsa_rank == 0,
      true,
      common::errors::PreconditionNotMet(
          "The %s col_group must have size == mesh_rows (%d) and "
          "lsa_size == 1, but got nranks=%d, lsa_rank=%d, lsa_size=%d.",
          name,
          mesh_config.mesh_rows,
          dev_comm_info.nranks,
          dev_comm_info.lsa_rank,
          dev_comm_info.lsa_size));
  PADDLE_ENFORCE_EQ(
      col_group.send != nullptr && col_group.send == row_group.send &&
          col_group.send_bytes == row_group.send_bytes,
      true,
      common::errors::InvalidArgument(
          "The %s col_group send_window must register the same send buffer "
          "as row_group (row send=%p/%zu B, col send=%p/%zu B).",
          name,
          static_cast<void*>(row_group.send),
          row_group.send_bytes,
          static_cast<void*>(col_group.send),
          col_group.send_bytes));
  col_group.size = dev_comm_info.nranks;
  col_group.num_nodes = dev_comm_info.nranks;
  col_group.rank = dev_comm_info.rank;
  col_group.node_index = dev_comm_info.rank;
  col_group.ranks_per_node = 1;
  col_group.rank_in_node = 0;

  mesh_enabled_[kind] = true;
  mesh_layout_[kind] = is_col_major
                           ? GinMeshLayout::ColMajor(mesh_config.mesh_rows,
                                                     mesh_config.mesh_cols)
                           : GinMeshLayout::RowMajor(mesh_config.mesh_rows,
                                                     mesh_config.mesh_cols,
                                                     row_group.ranks_per_node);
  credit_col_offset_[kind] = mesh_config.credit_col_offset;
  if (GlobalRank(kind) == 0) {
    LOG(INFO) << "[gin_overlap] " << name
              << " mesh2d enabled: " << mesh_layout_[kind].rows << "x"
              << mesh_layout_[kind].cols
              << (mesh_layout_[kind].IsColMajor() ? " col-major" : " row-major")
              << " (row_group size=" << row_group.size
              << ", col_group size=" << col_group.size << ")";
  }
}

void GinGradCommScheduler::CheckTables(
    const std::vector<GinBucketDesc>& buckets,
    const std::vector<int>& expert_order) const {
  const Group& dense = groups_[kGinDenseBucket];
  const Group& expert = groups_[kGinExpertBucket];
  const int64_t ranks_per_node = dense.ranks_per_node;
  const int64_t dense_total_nodes = TotalNumNodes(kGinDenseBucket);
  // the first range that lies outside its window or is misaligned
  std::ostringstream bad_range;
  if (!InHostWindow(dense.host_bytes, credit_intra_offset_, kMaxRanksPerNode) ||
      !InHostWindow(dense.host_bytes,
                    put_credit_offset_[kGinDenseBucket],
                    dense.num_nodes)) {
    bad_range << "The intra-node / inter-node credit area (sharding group host "
                 "window of "
              << dense.host_bytes << " bytes)";
  } else if (!expert_order.empty() &&
             !InHostWindow(expert.host_bytes,
                           put_credit_offset_[kGinExpertBucket],
                           expert.size)) {
    bad_range << "The expert credit area (moe_sharding group host window of "
              << expert.host_bytes << " bytes)";
  }
  for (int kind : {kGinDenseBucket, kGinExpertBucket}) {
    if (bad_range.tellp() != 0 || !mesh_enabled_[kind] ||
        (kind == kGinExpertBucket && expert_order.empty())) {
      continue;
    }
    const Group& col_group = col_groups_[kind];
    if (!InHostWindow(col_group.host_bytes,
                      credit_col_offset_[kind],
                      mesh_layout_[kind].rows)) {
      bad_range << "The " << BucketKindName(kind)
                << " mesh2d col credit area (col_group host window of "
                << col_group.host_bytes << " bytes)";
    }
  }
  auto check_floats =
      [](int64_t offset, int64_t count, int64_t align, size_t window_bytes) {
        return InWindow(offset, count, kFloatBytes, align, window_bytes);
      };
  for (size_t bucket = 0; bad_range.tellp() == 0 && bucket < buckets.size();
       ++bucket) {
    const GinBucketDesc& bucket_desc = buckets[bucket];
    const int kind = bucket_desc.kind;
    const bool is_dense = kind == kGinDenseBucket;
    const Group& group = groups_[kind];
    const int64_t total_size = TotalSize(kind);
    const int64_t numel = bucket_desc.shard_numel;
    const int64_t align = RecvAlignment(kind);
    const int recv_idx = RecvSlot(kind);
    // The intra-node sum reads the dense send and intra-node recv ranges as
    // float4, so those are 16-byte aligned and a dense shard is a multiple
    // of 4.
    bool is_valid_layout =
        numel > 0 && (!is_dense || numel % 4 == 0) &&
        numel <= INT64_MAX / kFloatBytes / total_size &&
        check_floats(bucket_desc.send_offset,
                     numel * total_size,
                     align,
                     group.send_bytes) &&
        InHostWindow(group.host_bytes, bucket_desc.signal_offset, 1);
    if (is_dense) {
      is_valid_layout =
          is_valid_layout &&
          InHostWindow(
              group.host_bytes, bucket_desc.arrive_offset, kMaxRanksPerNode) &&
          (bucket_desc.depth[0] < 0 ||
           check_floats(bucket_desc.recv_offset[0],
                        (ranks_per_node - 1) * dense_total_nodes * numel,
                        align,
                        group.recv_bytes));
    }
    if (!mesh_enabled_[kind]) {
      const int64_t direct_rows = is_dense ? dense.num_nodes : group.size;
      is_valid_layout =
          is_valid_layout && (bucket_desc.depth[recv_idx] < 0 ||
                              check_floats(bucket_desc.recv_offset[recv_idx],
                                           direct_rows * numel,
                                           kFloatBytes,
                                           group.recv_bytes));
    } else {
      const Group& col_group = col_groups_[kind];
      const GinMeshLayout& mesh_layout = mesh_layout_[kind];
      const int64_t mesh_rows = mesh_layout.rows;
      const int64_t mesh_cols = mesh_layout.cols;
      const bool needs_row_send = !mesh_layout.IsColMajor();
      is_valid_layout =
          is_valid_layout &&
          (needs_row_send ? (bucket_desc.row_send_depth >= 1 &&
                             check_floats(bucket_desc.row_send_offset,
                                          mesh_cols * mesh_rows * numel,
                                          align,
                                          group.recv_bytes))
                          : (bucket_desc.row_send_offset == 0 &&
                             bucket_desc.row_send_depth == -1)) &&
          bucket_desc.depth[recv_idx] >= 1 && bucket_desc.col_work_depth >= 1 &&
          bucket_desc.col_recv_depth >= 1 &&
          check_floats(bucket_desc.recv_offset[recv_idx],
                       (mesh_cols - 1) * mesh_rows * numel,
                       align,
                       group.recv_bytes) &&
          check_floats(bucket_desc.col_work_offset,
                       mesh_rows * numel,
                       align,
                       col_group.recv_bytes) &&
          check_floats(bucket_desc.col_recv_offset,
                       (mesh_rows - 1) * numel,
                       align,
                       col_group.recv_bytes) &&
          InHostWindow(col_group.host_bytes, bucket_desc.col_signal_offset, 1);
    }
    if (!is_valid_layout) {
      bad_range << "Bucket " << bucket << " (" << BucketKindName(kind)
                << ", shard of " << numel
                << " elements): the shard size, or one of its ranges (send, "
                   "signal, arrival counters, recv slots)";
    }
  }
  PADDLE_ENFORCE_EQ(
      bad_range.tellp() == 0,
      true,
      common::errors::InvalidArgument(
          "%s lies outside its window or is misaligned.", bad_range.str()));
}

void GinGradCommScheduler::CreateStreamsAndEvents(int num_window_marks) {
  stream_intra_copy_ = CreateStream();
  stream_intra_sum_ = CreateStream();
  stream_put_ = CreateStream();
  stream_col_put_ = CreateStream();
  stream_final_sum_ = CreateStream();
  stream_gather_put_ = CreateStream();
  // Only cudaStreamWaitEvent and cudaEventRecord go on the gate stream.
  stream_gather_gate_ = CreateStream();
  const size_t num_buckets = buckets_.size();
  CreateEvents(num_buckets, &event_intra_copy_);
  CreateEvents(num_buckets, &event_intra_sum_);
  CreateEvents(num_buckets, &event_put_);
  CreateEvents(num_buckets, &event_row_sum_);
  CreateEvents(num_buckets, &event_col_put_);
  CreateEvents(num_buckets, &event_final_sum_);
  CreateEvents(num_buckets, &ready_event_);
  CreateEvents(gather_.size(), &event_gather_source_);
  CreateEvents(gather_.size(), &event_gather_put_);
  CreateEvents(num_window_marks, &window_marks_);
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaEventCreateWithFlags(&handover_mark_, cudaEventDisableTiming));
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaEventCreateWithFlags(&bwd_end_event_, cudaEventDisableTiming));
}

int GinGradCommScheduler::TotalSize(int kind) const {
  return mesh_enabled_[kind] ? mesh_layout_[kind].TotalSize()
                             : groups_[kind].size;
}

int GinGradCommScheduler::TotalNumNodes(int kind) const {
  return mesh_enabled_[kind] ? mesh_layout_[kind].TotalNodes()
                             : groups_[kind].num_nodes;
}

int GinGradCommScheduler::GlobalRank(int kind) const {
  const Group& row_group = groups_[kind];
  if (!mesh_enabled_[kind]) return row_group.rank;
  return mesh_layout_[kind].Rank(
      col_groups_[kind].rank, row_group.node_index, row_group.rank_in_node);
}

int64_t GinGradCommScheduler::BucketTotalBytes(int bucket) const {
  const GinBucketDesc& desc = buckets_[bucket];
  return desc.shard_numel * kFloatBytes *
         static_cast<int64_t>(TotalSize(desc.kind));
}

bool GinGradCommScheduler::BucketExceedsLimit(int bucket) const {
  return max_bucket_bytes_ > 0 && BucketTotalBytes(bucket) > max_bucket_bytes_;
}

bool GinGradCommScheduler::BucketSizeLimitBlocker(int bucket,
                                                  Blocker* blocker) const {
  if (!BucketExceedsLimit(bucket)) return false;
  if (blocker) {
    *blocker = Blocker{kGinProfBlockerBucketSizeLimit,
                       -1,
                       -1,
                       static_cast<uint64_t>(BucketTotalBytes(bucket)),
                       static_cast<uint64_t>(max_bucket_bytes_)};
  }
  return true;
}

cudaEvent_t GinGradCommScheduler::EnsureWindowMark() {
  if (current_mark_ != nullptr) return current_mark_;
  const int slot = window_mark_index_;
  window_mark_index_ = (slot + 1) % static_cast<int>(window_marks_.size());
  const cudaStream_t compute_stream = ComputeStream(device_id_);
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaEventRecord(window_marks_[slot], compute_stream));
  current_mark_ = window_marks_[slot];
  ++window_marks_recorded_;
  return current_mark_;
}

void GinGradCommScheduler::RecordProfWindowMark(int win_id,
                                                cudaStream_t compute_stream) {
  if (step_prof_active_ && win_id >= 0 && win_id < kMaxProfWindows) {
    PADDLE_ENFORCE_GPU_SUCCESS(
        cudaEventRecord(prof_window_mark_events_[win_id], compute_stream));
  }
}

// Acquire load of a u64 counter of this rank's host window, always from
// memory.
uint64_t GinGradCommScheduler::HostCounter(const Group& group,
                                           int64_t byte_offset) const {
  return __atomic_load_n(
      reinterpret_cast<const uint64_t*>(group.host + byte_offset),
      __ATOMIC_ACQUIRE);
}

// Credit target of a recv pool slot. The bucket at `position` of its fixed
// order in step `step_` has sequence number step_ * num_buckets + position;
// the previous holder of its slot has a sequence number smaller by `depth`.
// The peer returns one credit per bucket it is done with, and credits
// accumulate across steps, so target = step_ * num_buckets + position - depth
// + 1 (0 if negative). depth < 0: no slot, nothing to wait for.
uint64_t GinGradCommScheduler::CreditTarget(int num_buckets,
                                            int position,
                                            int64_t depth) const {
  if (depth < 0) return 0;
  const int64_t target = step_ * num_buckets + position - depth + 1;
  return target > 0 ? static_cast<uint64_t>(target) : 0;
}

// Single source of truth for the upstream pipeline stage of `(stage, kind)`.
// Returns nullptr when the stage is gated directly by `ready_[bucket]`.
const int* GinGradCommScheduler::UpstreamPosition(OpStage stage,
                                                  int kind) const {
  switch (stage) {
    case OpStage::kIntraCopy:
      return nullptr;
    case OpStage::kIntraSum:
      return &pos_intra_copy_;
    case OpStage::kPut:
      return kind == kGinDenseBucket ? &pos_intra_sum_ : nullptr;
    case OpStage::kRowSum:
      return &pos_put_[kind];
    case OpStage::kColPut:
      return &pos_row_sum_[kind];
    case OpStage::kFinalSum:
      return mesh_enabled_[kind] ? &pos_col_put_[kind] : &pos_put_[kind];
  }
  return nullptr;
}

// The Blocked* functions are the remote release conditions; they only read
// counters of this rank's host windows. true = cannot be released yet;
// `blocker` (may be null) receives the counter waited for.

GinGradCommScheduler::PeerRing GinGradCommScheduler::IntraPeerRing() const {
  const Group& group = groups_[kGinDenseBucket];
  return {group,
          group.ranks_per_node,
          group.rank_in_node,
          1,
          group.node_index * group.ranks_per_node};
}

GinGradCommScheduler::PeerRing GinGradCommScheduler::PutPeerRing(
    int kind) const {
  const Group& group = groups_[kind];
  if (kind == kGinDenseBucket) {
    return {group,
            group.num_nodes,
            group.node_index,
            group.ranks_per_node,
            group.rank_in_node};
  }
  return {group, group.size, group.rank, 1, 0};
}

GinGradCommScheduler::PeerRing GinGradCommScheduler::ColPeerRing(
    int kind) const {
  const Group& group = col_groups_[kind];
  return {group, group.size, group.rank, 1, 0};
}

bool GinGradCommScheduler::BlockedByCounter(uint64_t value,
                                            uint64_t target,
                                            int counter_kind,
                                            Blocker* blocker) {
  if (value >= target) return false;
  if (blocker) *blocker = Blocker{counter_kind, -1, -1, value, target};
  return true;
}

bool GinGradCommScheduler::BlockedByPeerCredits(const PeerRing& ring,
                                                int64_t credit_base,
                                                uint64_t target,
                                                int counter_kind,
                                                Blocker* blocker) const {
  for (int i = 0; i < ring.count; ++i) {
    if (i == ring.self) continue;
    const uint64_t value =
        HostCounter(ring.group, credit_base + kCounterBytes * i);
    if (value < target) {
      if (blocker) {
        *blocker = Blocker{
            counter_kind, -1, i * ring.stride + ring.offset, value, target};
      }
      return true;
    }
  }
  return false;
}

bool GinGradCommScheduler::BlockedMeshSlotFree(int kind,
                                               int bucket,
                                               bool is_row_send,
                                               Blocker* blocker) const {
  const int num_kind = static_cast<int>(orders_[kind].size());
  const GinBucketDesc& desc = buckets_[bucket];
  const uint64_t target =
      CreditTarget(num_kind,
                   position_[bucket],
                   is_row_send ? desc.row_send_depth : desc.col_work_depth);
  if (BlockedByPeerCredits(
          is_row_send ? PutPeerRing(kind) : ColPeerRing(kind),
          is_row_send ? put_credit_offset_[kind] : credit_col_offset_[kind],
          target,
          is_row_send ? kCounterRowCredit : kCounterColCredit,
          blocker)) {
    return true;
  }
  const int local_pos = is_row_send ? pos_row_sum_[kind] : pos_final_sum_[kind];
  const uint64_t local_done =
      static_cast<uint64_t>(step_) * num_kind + local_pos;
  return BlockedByCounter(
      local_done,
      target,
      is_row_send ? kCounterLocalRowSum : kCounterLocalFinalSum,
      blocker);
}

// INTRA_COPY: the intra-node credits from every other rank of the node have
// reached the target, i.e. this bucket's slot in their intra-node segments is
// free.
bool GinGradCommScheduler::BlockedIntraCopy(int bucket,
                                            Blocker* blocker) const {
  if (BucketSizeLimitBlocker(bucket, blocker)) return true;
  const uint64_t target =
      CreditTarget(static_cast<int>(orders_[kGinDenseBucket].size()),
                   position_[bucket],
                   buckets_[bucket].depth[0]);
  return BlockedByPeerCredits(IntraPeerRing(),
                              credit_intra_offset_,
                              target,
                              kCounterIntraCredit,
                              blocker);
}

// INTRA_SUM: in this bucket's intra-node arrival counters, the counter of
// every other sender of the node has reached `copy_seq_[bucket]` (the number
// of INTRA_COPY releases this rank has issued for this bucket so far; every
// rank in the node executes the same release order, so each peer has added 1
// once per INTRA_COPY).
bool GinGradCommScheduler::BlockedIntraSum(int bucket, Blocker* blocker) const {
  const Group& group = groups_[kGinDenseBucket];
  const uint64_t target = copy_seq_[bucket];
  for (int local_rank = 0; local_rank < group.ranks_per_node; ++local_rank) {
    if (local_rank == group.rank_in_node) continue;
    const uint64_t value = HostCounter(
        group, buckets_[bucket].arrive_offset + kCounterBytes * local_rank);
    if (value < target) {
      if (blocker) {
        *blocker = Blocker{kCounterIntraArrive,
                           local_rank,
                           group.node_index * group.ranks_per_node + local_rank,
                           value,
                           target};
      }
      return true;
    }
  }
  return mesh_enabled_[kGinDenseBucket] &&
         buckets_[bucket].row_send_depth > 0 &&
         BlockedMeshSlotFree(
             kGinDenseBucket, bucket, /*is_row_send=*/true, blocker);
}

// PUT (or mesh2d ROW_PUT): inter-node / expert / row credits from every other
// peer have reached the target.
bool GinGradCommScheduler::BlockedPut(int kind,
                                      int bucket,
                                      Blocker* blocker) const {
  if (BucketSizeLimitBlocker(bucket, blocker)) return true;
  const bool is_dense = kind == kGinDenseBucket;
  const uint64_t target = CreditTarget(static_cast<int>(orders_[kind].size()),
                                       position_[bucket],
                                       buckets_[bucket].depth[RecvSlot(kind)]);
  const int counter_kind =
      mesh_enabled_[kind]
          ? kCounterRowCredit
          : (is_dense ? kCounterInterCredit : kCounterExpertCredit);
  return BlockedByPeerCredits(PutPeerRing(kind),
                              put_credit_offset_[kind],
                              target,
                              counter_kind,
                              blocker);
}

bool GinGradCommScheduler::BlockedRowSum(int kind,
                                         int bucket,
                                         Blocker* blocker) const {
  if (BlockedByCounter(
          HostCounter(groups_[kind], buckets_[bucket].signal_offset),
          targets_[bucket],
          kCounterRowSignal,
          blocker)) {
    return true;
  }
  return BlockedMeshSlotFree(kind, bucket, /*is_row_send=*/false, blocker);
}

bool GinGradCommScheduler::BlockedColPut(int kind,
                                         int bucket,
                                         Blocker* blocker) const {
  if (BucketSizeLimitBlocker(bucket, blocker)) return true;
  const uint64_t target = CreditTarget(static_cast<int>(orders_[kind].size()),
                                       position_[bucket],
                                       buckets_[bucket].col_recv_depth);
  return BlockedByPeerCredits(ColPeerRing(kind),
                              credit_col_offset_[kind],
                              target,
                              kCounterColCredit,
                              blocker);
}

// FINAL_SUM: the bucket's signal counter has reached the number of puts this
// rank issued for it (the ranks are symmetric), i.e. the puts of all other
// ranks have arrived.
bool GinGradCommScheduler::BlockedFinalSum(int kind,
                                           int bucket,
                                           Blocker* blocker) const {
  if (mesh_enabled_[kind]) {
    return BlockedByCounter(
        HostCounter(col_groups_[kind], buckets_[bucket].col_signal_offset),
        col_targets_[bucket],
        kCounterColSignal,
        blocker);
  }
  return BlockedByCounter(
      HostCounter(groups_[kind], buckets_[bucket].signal_offset),
      targets_[bucket],
      kind == kGinDenseBucket ? kCounterInterSignal : kCounterExpertSignal,
      blocker);
}

// The Submit* functions submit one op of one bucket; the remote conditions
// were checked before. Work waits only on current_mark_ and local events.

void GinGradCommScheduler::SendPeerCredits(const PeerRing& ring,
                                           int64_t counter_offset,
                                           cudaStream_t stream) {
  if (ring.count <= 1) return;
  std::vector<IncrementPeerCounterArgs> credits;
  credits.reserve(static_cast<size_t>(ring.count - 1));
  for (int i = 0; i < ring.count; ++i) {
    if (i == ring.self) continue;
    IncrementPeerCounterArgs credit;
    credit.peer = i * ring.stride + ring.offset;
    credit.counter_window = ring.group.windows.host_window;
    credit.counter_offset = static_cast<size_t>(counter_offset);
    credits.push_back(credit);
  }
  ring.group.pg->IncrementPeerCounter(credits, stream);
}

void GinGradCommScheduler::WaitPrevRingSlot(
    const std::vector<int>& order,
    int bucket,
    int64_t depth,
    cudaStream_t stream,
    const std::vector<cudaEvent_t>& prev_put_events,
    const std::vector<cudaEvent_t>& prev_sum_events) const {
  if (depth > 0 && position_[bucket] >= depth) {
    const int prev = order[position_[bucket] - depth];
    PADDLE_ENFORCE_GPU_SUCCESS(
        cudaStreamWaitEvent(stream, prev_put_events[prev], 0));
    PADDLE_ENFORCE_GPU_SUCCESS(
        cudaStreamWaitEvent(stream, prev_sum_events[prev], 0));
  }
}

// Ring-rotated peer Puts shared by direct dense/expert PUT and mesh2d
// ROW_PUT / COL_PUT. Spreads consecutive bucket puts across all GIN contexts.
int GinGradCommScheduler::SubmitRingPuts(int bucket,
                                         const PeerRing& ring,
                                         const RingPutLayout& layout,
                                         int64_t signal_offset,
                                         cudaStream_t stream,
                                         cudaEvent_t prev_event,
                                         cudaEvent_t done_event,
                                         int prof_op) {
  const cudaEvent_t mark = EnsureWindowMark();
  if (prev_event != nullptr) {
    PADDLE_ENFORCE_GPU_SUCCESS(cudaStreamWaitEvent(stream, prev_event, 0));
  }
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaStreamWaitEvent(stream, ready_event_[bucket], 0));
  PADDLE_ENFORCE_GPU_SUCCESS(cudaStreamWaitEvent(stream, mark, 0));
  if (step_prof_active_) {
    RecordOpProfileStart(prof_op, bucket, stream);
  }
  int num_signals = 0;
  if (ring.count > 1) {
    std::vector<PutArgs> puts;
    puts.reserve(static_cast<size_t>(ring.count - 1));
    for (int step = 0; step < ring.count - 1; ++step) {
      const int peer_ring_index = (ring.self + 1 + step) % ring.count;
      const int dst_row =
          layout.dst_row_layout == RecvRowLayout::kSkipSelf
              ? (ring.self - (ring.self > peer_ring_index ? 1 : 0))
              : ring.self;
      PutArgs put;
      put.src_window = layout.src_window;
      put.src_offset = static_cast<size_t>(
          layout.src_base +
          static_cast<int64_t>(peer_ring_index) * layout.src_stride);
      put.dst_window = ring.group.windows.recv_window;
      put.dst_offset = static_cast<size_t>(
          layout.dst_base + static_cast<int64_t>(dst_row) * layout.bytes);
      put.bytes = static_cast<size_t>(layout.bytes);
      put.peer = peer_ring_index * ring.stride + ring.offset;
      put.counter_window = ring.group.windows.host_window;
      put.counter_offset = static_cast<size_t>(signal_offset);
      puts.push_back(put);
    }
    ring.group.pg->Put(puts, stream, position_[bucket]);
    num_signals = ring.count - 1;
  }
  if (step_prof_active_) {
    RecordOpProfileEnd(prof_op, bucket, stream);
  }
  PADDLE_ENFORCE_GPU_SUCCESS(cudaEventRecord(done_event, stream));
  return num_signals;
}

// INTRA_COPY (stream_intra_copy_): wait on the mark -> in ring-rotated peer
// order, write this rank's `num_nodes` blocks of column `local_rank` into row
// `row` of that peer's intra-node segment (single batched CopyToPeers when
// num_nodes == 1, or `ranks_per_node - 1` 2D strided copies via Copy2DToPeers
// when num_nodes > 1) -> this rank's arrival counter of the bucket on each
// local peer is incremented by 1 (after all copies, same stream) -> record
// the event. Nothing is submitted with one rank per node.
void GinGradCommScheduler::SubmitIntraCopy(int bucket) {
  const Group& group = groups_[kGinDenseBucket];
  const GinBucketDesc& bucket_desc = buckets_[bucket];
  const int ranks_per_node = group.ranks_per_node;
  const int num_nodes = TotalNumNodes(kGinDenseBucket);
  const int rank_in_node = group.rank_in_node;
  if (ranks_per_node < 2) return;
  const int64_t block_bytes = bucket_desc.shard_numel * kFloatBytes;
  const cudaEvent_t mark = EnsureWindowMark();
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaStreamWaitEvent(stream_intra_copy_, ready_event_[bucket], 0));
  PADDLE_ENFORCE_GPU_SUCCESS(cudaStreamWaitEvent(stream_intra_copy_, mark, 0));
  if (step_prof_active_) {
    RecordOpProfileStart(kGinProfIntraCopy, bucket, stream_intra_copy_);
  }
  const std::vector<GinIntraCopy2DSpec> specs =
      BuildGinIntraCopy2DSpecs(group.node_index,
                               rank_in_node,
                               ranks_per_node,
                               num_nodes,
                               bucket_desc.send_offset,
                               bucket_desc.recv_offset[0],
                               block_bytes);
  std::vector<IncrementPeerCounterArgs> arrivals;
  arrivals.reserve(specs.size());
  for (const GinIntraCopy2DSpec& spec : specs) {
    IncrementPeerCounterArgs arrival;
    arrival.peer = spec.peer;
    arrival.counter_window = group.windows.host_window;
    arrival.counter_offset = static_cast<size_t>(bucket_desc.arrive_offset +
                                                 kCounterBytes * rank_in_node);
    arrivals.push_back(arrival);
  }
  if (num_nodes > 1) {
    std::vector<Copy2DToPeersArgs> copies;
    copies.reserve(specs.size());
    for (const GinIntraCopy2DSpec& spec : specs) {
      Copy2DToPeersArgs copy;
      copy.src_window = group.windows.send_window;
      copy.src_offset = spec.src_offset;
      copy.src_pitch = spec.src_pitch;
      copy.dst_window = group.windows.recv_window;
      copy.dst_offset = spec.dst_offset;
      copy.dst_pitch = spec.dst_pitch;
      copy.width = spec.width;
      copy.height = spec.height;
      copy.peer = spec.peer;
      copies.push_back(copy);
    }
    group.pg->Copy2DToPeers(copies, stream_intra_copy_);
  } else {
    std::vector<CopyToPeersArgs> copies;
    copies.reserve(specs.size());
    for (const GinIntraCopy2DSpec& spec : specs) {
      CopyToPeersArgs copy;
      copy.src_window = group.windows.send_window;
      copy.src_offset = spec.src_offset;
      copy.dst_window = group.windows.recv_window;
      copy.dst_offset = spec.dst_offset;
      copy.peer = spec.peer;
      copy.bytes = spec.width;
      copies.push_back(copy);
    }
    group.pg->CopyToPeers(copies, stream_intra_copy_);
  }
  group.pg->IncrementPeerCounter(arrivals, stream_intra_copy_);
  if (step_prof_active_) {
    RecordOpProfileEnd(kGinProfIntraCopy, bucket, stream_intra_copy_);
  }
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaEventRecord(event_intra_copy_[bucket], stream_intra_copy_));
}

// INTRA_SUM (stream_intra_sum_, dense only): wait on the mark -> in direct
// mode, sums each block of this rank's column over the node in place; in
// mesh2d mode, writes column-major [C][R][shard] sums into row_send -> returns
// intra-node credits when ranks_per_node > 1 -> records the event.
void GinGradCommScheduler::SubmitIntraSum(int bucket) {
  const Group& group = groups_[kGinDenseBucket];
  const GinBucketDesc& bucket_desc = buckets_[bucket];
  const int ranks_per_node = group.ranks_per_node;
  const int rank_in_node = group.rank_in_node;
  const cudaEvent_t mark = EnsureWindowMark();
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaStreamWaitEvent(stream_intra_sum_, ready_event_[bucket], 0));
  PADDLE_ENFORCE_GPU_SUCCESS(cudaStreamWaitEvent(stream_intra_sum_, mark, 0));
  if (mesh_enabled_[kGinDenseBucket]) {
    WaitPrevRingSlot(orders_[kGinDenseBucket],
                     bucket,
                     bucket_desc.row_send_depth,
                     stream_intra_sum_,
                     event_put_,
                     event_row_sum_);
  }
  if (step_prof_active_) {
    RecordOpProfileStart(kGinProfIntraSum, bucket, stream_intra_sum_);
  }
  if (mesh_enabled_[kGinDenseBucket]) {
    const GinMeshLayout& mesh_layout = mesh_layout_[kGinDenseBucket];
    PADDLE_ENFORCE_GPU_SUCCESS(LaunchMeshIntraSum(
        reinterpret_cast<float*>(group.recv + bucket_desc.row_send_offset),
        reinterpret_cast<const float*>(group.send + bucket_desc.send_offset),
        ranks_per_node > 1 ? reinterpret_cast<const float*>(
                                 group.recv + bucket_desc.recv_offset[0])
                           : nullptr,
        static_cast<size_t>(bucket_desc.shard_numel),
        ranks_per_node,
        mesh_layout.rows,
        mesh_layout.cols,
        rank_in_node,
        intra_sum_blocks_,
        stream_intra_sum_));
  } else {
    PADDLE_ENFORCE_GPU_SUCCESS(LaunchIntraNodeSum(
        reinterpret_cast<float*>(group.send + bucket_desc.send_offset),
        reinterpret_cast<const float*>(group.recv + bucket_desc.recv_offset[0]),
        static_cast<size_t>(bucket_desc.shard_numel),
        ranks_per_node,
        group.num_nodes,
        rank_in_node,
        intra_sum_blocks_,
        stream_intra_sum_));
  }
  SendPeerCredits(IntraPeerRing(),
                  credit_intra_offset_ + kCounterBytes * rank_in_node,
                  stream_intra_sum_);
  if (step_prof_active_) {
    RecordOpProfileEnd(
        kGinProfIntraSum, bucket, stream_intra_sum_, intra_sum_blocks_);
  }
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaEventRecord(event_intra_sum_[bucket], stream_intra_sum_));
}

// PUT / Mesh2D ROW_PUT (stream_put_): sends one block per peer (direct
// dense/expert or mesh2d contiguous R * shard_numel row block; reads row_send
// when row_send_depth > 0 and send_window otherwise) and returns how much the
// peers' signal counters grow.
int GinGradCommScheduler::SubmitPut(int kind, int bucket) {
  const Group& group = groups_[kind];
  const GinBucketDesc& bucket_desc = buckets_[bucket];
  const bool is_dense = kind == kGinDenseBucket;
  const int64_t block_bytes = bucket_desc.shard_numel * kFloatBytes;
  const int64_t recv_base = bucket_desc.recv_offset[RecvSlot(kind)];
  const PeerRing ring = PutPeerRing(kind);
  if (mesh_enabled_[kind]) {
    const bool has_row_send = bucket_desc.row_send_depth > 0;
    const int64_t row_block_bytes =
        static_cast<int64_t>(mesh_layout_[kind].rows) * block_bytes;
    const RingPutLayout put_layout{
        has_row_send ? group.windows.recv_window : group.windows.send_window,
        has_row_send ? bucket_desc.row_send_offset : bucket_desc.send_offset,
        row_block_bytes,
        recv_base,
        RecvRowLayout::kSkipSelf,
        row_block_bytes};
    return SubmitRingPuts(bucket,
                          ring,
                          put_layout,
                          bucket_desc.signal_offset,
                          stream_put_,
                          has_row_send ? event_intra_sum_[bucket] : nullptr,
                          event_put_[bucket],
                          kGinProfPut);
  }
  const RingPutLayout put_layout{
      group.windows.send_window,
      bucket_desc.send_offset + static_cast<int64_t>(ring.offset) * block_bytes,
      static_cast<int64_t>(ring.stride) * block_bytes,
      recv_base,
      RecvRowLayout::kAllRanks,
      block_bytes};
  return SubmitRingPuts(bucket,
                        ring,
                        put_layout,
                        bucket_desc.signal_offset,
                        stream_put_,
                        is_dense ? event_intra_sum_[bucket] : nullptr,
                        event_put_[bucket],
                        kGinProfPut);
}

// Mesh2D ROW_SUM (stream_final_sum_): sums local self column (row_send[col]
// when row_send_depth > 0, send_window[col] otherwise) + (C - 1) received row
// blocks into col_work [R][shard_numel], then returns row_credit to all
// (C - 1) row peers. Shares stream_final_sum_ with FINAL_SUM so the two sum
// kernels never contend for SMs concurrently during backward; all remote waits
// happen on the CPU before submission, and event_row_sum_[prev] is recorded
// earlier on stream_final_sum_ than any col_work wrap wait on
// event_col_put_[prev] / event_final_sum_[prev], keeping the stream DAG
// strictly acyclic.
void GinGradCommScheduler::SubmitMeshRowSum(int kind, int bucket) {
  const Group& row_group = groups_[kind];
  const Group& col_group = col_groups_[kind];
  const GinBucketDesc& bucket_desc = buckets_[bucket];
  const bool has_row_send = bucket_desc.row_send_depth > 0;
  const int mesh_rows = mesh_layout_[kind].rows;
  const int mesh_cols = mesh_layout_[kind].cols;
  const int col = row_group.node_index;
  const int64_t row_block_numel =
      static_cast<int64_t>(mesh_rows) * bucket_desc.shard_numel;
  const int64_t row_block_bytes = row_block_numel * kFloatBytes;
  const int64_t row_recv_offset = bucket_desc.recv_offset[RecvSlot(kind)];
  const cudaEvent_t mark = EnsureWindowMark();
  if (has_row_send) {
    PADDLE_ENFORCE_GPU_SUCCESS(
        cudaStreamWaitEvent(stream_final_sum_, event_intra_sum_[bucket], 0));
  }
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaStreamWaitEvent(stream_final_sum_, ready_event_[bucket], 0));
  PADDLE_ENFORCE_GPU_SUCCESS(cudaStreamWaitEvent(stream_final_sum_, mark, 0));
  WaitPrevRingSlot(orders_[kind],
                   bucket,
                   bucket_desc.col_work_depth,
                   stream_final_sum_,
                   event_col_put_,
                   event_final_sum_);
  if (step_prof_active_) {
    RecordOpProfileStart(kGinProfRowSum, bucket, stream_final_sum_);
  }
  const char* self_row_base =
      has_row_send ? (row_group.recv + bucket_desc.row_send_offset)
                   : (row_group.send + bucket_desc.send_offset);
  PADDLE_ENFORCE_GPU_SUCCESS(LaunchMeshSum</*kScale=*/false>(
      reinterpret_cast<float*>(col_group.recv + bucket_desc.col_work_offset),
      reinterpret_cast<const float*>(self_row_base + col * row_block_bytes),
      reinterpret_cast<const float*>(row_group.recv + row_recv_offset),
      static_cast<size_t>(row_block_numel),
      mesh_cols,
      col,
      /*scale=*/1.f,
      final_sum_blocks_,
      stream_final_sum_));
  SendPeerCredits(PutPeerRing(kind),
                  put_credit_offset_[kind] + kCounterBytes * col,
                  stream_final_sum_);
  if (step_prof_active_) {
    RecordOpProfileEnd(
        kGinProfRowSum, bucket, stream_final_sum_, final_sum_blocks_);
  }
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaEventRecord(event_row_sum_[bucket], stream_final_sum_));
}

// Mesh2D COL_PUT (stream_col_put_): sends one contiguous shard_numel slice per
// col peer row' != row from col_work into peer's col_recv via col_group.
int GinGradCommScheduler::SubmitMeshColPut(int kind, int bucket) {
  const Group& col_group = col_groups_[kind];
  const GinBucketDesc& bucket_desc = buckets_[bucket];
  const int64_t block_bytes = bucket_desc.shard_numel * kFloatBytes;
  const RingPutLayout put_layout{col_group.windows.recv_window,
                                 bucket_desc.col_work_offset,
                                 block_bytes,
                                 bucket_desc.col_recv_offset,
                                 RecvRowLayout::kSkipSelf,
                                 block_bytes};
  return SubmitRingPuts(bucket,
                        ColPeerRing(kind),
                        put_layout,
                        bucket_desc.col_signal_offset,
                        stream_col_put_,
                        event_row_sum_[bucket],
                        event_col_put_[bucket],
                        kGinProfColPut);
}

// FINAL_SUM (stream_final_sum_): direct (sums over nodes / expert ranks with
// scale, returns inter / expert credits) or mesh2d (sums local col_work[row] +
// (R - 1) col_recv shards with scale into grad_storage, returns col credits).
void GinGradCommScheduler::SubmitFinalSum(int kind, int bucket) {
  const Group& group = groups_[kind];
  const GinBucketDesc& bucket_desc = buckets_[bucket];
  const bool is_dense = kind == kGinDenseBucket;
  const bool is_mesh = mesh_enabled_[kind];
  const int64_t block_bytes = bucket_desc.shard_numel * kFloatBytes;
  cudaEvent_t prev_event =
      is_mesh ? event_row_sum_[bucket]
              : (is_dense ? event_intra_sum_[bucket] : nullptr);
  const cudaEvent_t mark = EnsureWindowMark();
  if (prev_event != nullptr) {
    PADDLE_ENFORCE_GPU_SUCCESS(
        cudaStreamWaitEvent(stream_final_sum_, prev_event, 0));
  }
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaStreamWaitEvent(stream_final_sum_, ready_event_[bucket], 0));
  PADDLE_ENFORCE_GPU_SUCCESS(cudaStreamWaitEvent(stream_final_sum_, mark, 0));
  if (step_prof_active_) {
    RecordOpProfileStart(kGinProfFinalSum, bucket, stream_final_sum_);
  }
  float* out_shard = reinterpret_cast<float*>(
      group.send + bucket_desc.send_offset +
      static_cast<int64_t>(GlobalRank(kind)) * block_bytes);
  if (is_mesh) {
    const Group& col_group = col_groups_[kind];
    const int row = col_group.rank;
    PADDLE_ENFORCE_GPU_SUCCESS(LaunchMeshSum</*kScale=*/true>(
        out_shard,
        reinterpret_cast<const float*>(
            col_group.recv + bucket_desc.col_work_offset + row * block_bytes),
        reinterpret_cast<const float*>(col_group.recv +
                                       bucket_desc.col_recv_offset),
        static_cast<size_t>(bucket_desc.shard_numel),
        mesh_layout_[kind].rows,
        row,
        scale_[bucket],
        final_sum_blocks_,
        stream_final_sum_));
    SendPeerCredits(ColPeerRing(kind),
                    credit_col_offset_[kind] + kCounterBytes * row,
                    stream_final_sum_);
  } else {
    const PeerRing ring = PutPeerRing(kind);
    PADDLE_ENFORCE_GPU_SUCCESS(LaunchFinalSum(
        out_shard,
        reinterpret_cast<const float*>(group.recv +
                                       bucket_desc.recv_offset[RecvSlot(kind)]),
        static_cast<size_t>(bucket_desc.shard_numel),
        ring.count,
        ring.self,
        scale_[bucket],
        final_sum_blocks_,
        stream_final_sum_));
    SendPeerCredits(ring,
                    put_credit_offset_[kind] + kCounterBytes * ring.self,
                    stream_final_sum_);
  }
  if (step_prof_active_) {
    RecordOpProfileEnd(
        kGinProfFinalSum, bucket, stream_final_sum_, final_sum_blocks_);
  }
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaEventRecord(event_final_sum_[bucket], stream_final_sum_));
}

// GATHER, sender side (stream_gather_put_): wait on `wait_event` -> this
// rank's shard goes to the same offset of `route.send_target`'s send window
// (within the node: CopyToPeers to owner or node relay, then this rank's
// same-node arrival counter of the bucket on target is incremented by 1;
// across nodes in flat mode: one Put to owner that increments the owner's
// inter-node arrival counter of the bucket by 1) -> record the event.
void GinGradCommScheduler::SubmitGatherPut(int entry, cudaEvent_t wait_event) {
  const GatherEntry& gather = gather_[entry];
  const int bucket = gather.gather_desc.bucket;
  const GinBucketDesc& bucket_desc = buckets_[bucket];
  const int kind = bucket_desc.kind;
  const Group& group = groups_[kind];
  const int64_t shard_bytes = bucket_desc.shard_numel * kFloatBytes;
  const GinGatherTransfer xfer =
      gather.route.algo == GinGatherAlgo::kMesh2D
          ? BuildGinMesh2DGatherTransfer(gather.route,
                                         GlobalRank(kind),
                                         mesh_layout_[kind],
                                         bucket_desc.send_offset,
                                         shard_bytes,
                                         gather.gather_desc.arrive_offset,
                                         gather.gather_desc.col_arrive_offset,
                                         gather.gather_desc.intra_arrive_offset,
                                         kCounterBytes)
          : BuildGinGatherTransfer(gather.route,
                                   group.rank,
                                   group.ranks_per_node,
                                   gather.gather_desc.owner,
                                   bucket_desc.send_offset,
                                   shard_bytes,
                                   gather.gather_desc.arrive_offset,
                                   gather.gather_desc.intra_arrive_offset,
                                   kCounterBytes);
  const Group& xfer_group = xfer.use_col_group ? col_groups_[kind] : group;
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaStreamWaitEvent(stream_gather_put_, wait_event, 0));
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaStreamWaitEvent(stream_gather_put_, ready_event_[bucket], 0));
  if (step_prof_active_) {
    RecordOpProfileStart(kGinProfGather, bucket, stream_gather_put_);
  }
  if (xfer.is_intra) {
    CopyToPeersArgs copy;
    copy.src_window = group.windows.send_window;
    copy.src_offset = static_cast<size_t>(xfer.offset);
    copy.dst_window = group.windows.send_window;
    copy.dst_offset = static_cast<size_t>(xfer.offset);
    copy.peer = xfer.peer;
    copy.bytes = static_cast<size_t>(xfer.bytes);
    group.pg->CopyToPeers({copy}, stream_gather_put_);

    IncrementPeerCounterArgs arrival;
    arrival.peer = xfer.peer;
    arrival.counter_window = group.windows.host_window;
    arrival.counter_offset = static_cast<size_t>(xfer.counter_offset);
    group.pg->IncrementPeerCounter({arrival}, stream_gather_put_);
  } else {
    PutArgs put;
    put.src_window = xfer_group.windows.send_window;
    put.src_offset = static_cast<size_t>(xfer.offset);
    put.dst_window = xfer_group.windows.send_window;
    put.dst_offset = static_cast<size_t>(xfer.offset);
    put.bytes = static_cast<size_t>(xfer.bytes);
    put.peer = xfer.peer;
    put.counter_window = xfer_group.windows.host_window;
    put.counter_offset = static_cast<size_t>(xfer.counter_offset);
    xfer_group.pg->Put(
        {put}, stream_gather_put_, next_gather_put_ctx_offset_++);
  }
  if (step_prof_active_) {
    RecordOpProfileEnd(kGinProfGather, bucket, stream_gather_put_);
  }
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaEventRecord(event_gather_put_[entry], stream_gather_put_));
  gather_put_entries_.push_back(entry);
}

void GinGradCommScheduler::DispatchGather(int entry, cudaEvent_t wait_event) {
  if (gather_[entry].route.WaitsForArrivals()) {
    relay_wait_event_[entry] = wait_event;
    relay_gather_pending_.push_back(entry);
  } else {
    SubmitGatherPut(entry, wait_event);
  }
}

// `stream` waits on the final events of one bucket: INTRA_COPY, PUT and
// FINAL_SUM for a direct dense bucket, PUT and FINAL_SUM for a direct expert
// bucket, plus ROW_SUM and COL_PUT (and INTRA_SUM when row_send is used) for
// mesh2d buckets.
void GinGradCommScheduler::JoinBucket(int bucket, cudaStream_t stream) const {
  const GinBucketDesc& bucket_desc = buckets_[bucket];
  const int kind = bucket_desc.kind;
  if (kind == kGinDenseBucket) {
    PADDLE_ENFORCE_GPU_SUCCESS(
        cudaStreamWaitEvent(stream, event_intra_copy_[bucket], 0));
  }
  if (mesh_enabled_[kind]) {
    if (bucket_desc.row_send_depth > 0) {
      PADDLE_ENFORCE_GPU_SUCCESS(
          cudaStreamWaitEvent(stream, event_intra_sum_[bucket], 0));
    }
    PADDLE_ENFORCE_GPU_SUCCESS(
        cudaStreamWaitEvent(stream, event_row_sum_[bucket], 0));
    PADDLE_ENFORCE_GPU_SUCCESS(
        cudaStreamWaitEvent(stream, event_col_put_[bucket], 0));
  }
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaStreamWaitEvent(stream, event_put_[bucket], 0));
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaStreamWaitEvent(stream, event_final_sum_[bucket], 0));
}

// Runs one submission with activity_ set; on failure records the op, the
// bucket and the reason, and raises with them.
void GinGradCommScheduler::Submit(int op,
                                  int bucket,
                                  const std::function<void()>& submit) {
  activity_ = op * kActivityScale + bucket + 1;
  try {
    submit();
  } catch (const std::exception& e) {
    activity_ = 0;
    Fail(op, bucket, e.what());
    PADDLE_THROW(common::errors::External("gin_overlap scheduler failed: %s",
                                          ErrorText()));
  }
  activity_ = 0;
}

void GinGradCommScheduler::Fail(int op, int bucket, const std::string& what) {
  err_op_ = op;
  err_bucket_ = bucket;
  err_what_ = what;
}

std::string GinGradCommScheduler::ErrorText() const {
  std::ostringstream text;
  text << "step " << step_ + 1 << ": submitting " << OpName(err_op_)
       << " of bucket " << err_bucket_ << " failed: " << err_what_;
  return text.str();
}

// The release functions: starting at the next unreleased bucket of the fixed
// order, release every bucket that can go and stop at the first one that
// cannot. Release() and the proxy thread both call them; they differ only in
// current_mark_ and the block counts.

template <typename BlockedFn, typename SubmitFn>
bool GinGradCommScheduler::ReleaseQueue(const std::vector<int>& order,
                                        int* pos,
                                        const int* upstream_pos,
                                        BlockedFn&& blocked_fn,
                                        SubmitFn&& submit_fn) {
  bool released = false;
  const int num = static_cast<int>(order.size());
  while (*pos < num) {
    const int bucket = order[*pos];
    const bool pred_ready = upstream_pos == nullptr ? (ready_[bucket] != 0)
                                                    : (*pos < *upstream_pos);
    if (!pred_ready || blocked_fn(bucket)) break;
    submit_fn(bucket);
    ++(*pos);
    released = true;
  }
  return released;
}

bool GinGradCommScheduler::ReleaseIntraCopy() {
  return ReleaseQueue(
      orders_[kGinDenseBucket],
      &pos_intra_copy_,
      UpstreamPosition(OpStage::kIntraCopy, kGinDenseBucket),
      [&](int bucket) { return BlockedIntraCopy(bucket, nullptr); },
      [&](int bucket) {
        ++copy_seq_[bucket];
        Submit(kGinOpIntraCopy, bucket, [&] { SubmitIntraCopy(bucket); });
      });
}

void GinGradCommScheduler::MaybeUpgradeTailSumBlocks() {
  if (bwd_end_reached_ || !bwd_end_recorded_.load(std::memory_order_acquire)) {
    return;
  }
  const cudaError_t status = cudaEventQuery(bwd_end_event_);
  if (status == cudaSuccess) {
    bwd_end_reached_ = true;
    intra_sum_blocks_ = std::max(intra_sum_blocks_, full_intra_sum_blocks_);
    final_sum_blocks_ = std::max(final_sum_blocks_, full_final_sum_blocks_);
  } else if (status != cudaErrorNotReady) {
    PADDLE_ENFORCE_GPU_SUCCESS(status);
  }
}

bool GinGradCommScheduler::ReleaseIntraSum(bool in_proxy) {
  return ReleaseQueue(
      orders_[kGinDenseBucket],
      &pos_intra_sum_,
      UpstreamPosition(OpStage::kIntraSum, kGinDenseBucket),
      [&](int bucket) { return BlockedIntraSum(bucket, nullptr); },
      [&](int bucket) {
        Submit(kGinOpIntraSum, bucket, [&] {
          if (in_proxy) MaybeUpgradeTailSumBlocks();
          SubmitIntraSum(bucket);
        });
      });
}

bool GinGradCommScheduler::ReleasePut() {
  bool released = false;
  for (int kind : {kGinDenseBucket, kGinExpertBucket}) {
    released |= ReleaseQueue(
        orders_[kind],
        &pos_put_[kind],
        UpstreamPosition(OpStage::kPut, kind),
        [&](int bucket) { return BlockedPut(kind, bucket, nullptr); },
        [&](int bucket) {
          int num_signals = 0;
          Submit(kGinOpPut, bucket, [&] {
            num_signals = SubmitPut(kind, bucket);
          });
          targets_[bucket] += static_cast<uint64_t>(num_signals);
        });
  }
  return released;
}

bool GinGradCommScheduler::ReleaseRowSum(bool in_proxy) {
  bool released = false;
  for (int kind : {kGinDenseBucket, kGinExpertBucket}) {
    if (!mesh_enabled_[kind]) continue;
    released |= ReleaseQueue(
        orders_[kind],
        &pos_row_sum_[kind],
        UpstreamPosition(OpStage::kRowSum, kind),
        [&](int bucket) { return BlockedRowSum(kind, bucket, nullptr); },
        [&](int bucket) {
          Submit(kGinOpFinalSum, bucket, [&] {
            if (in_proxy) MaybeUpgradeTailSumBlocks();
            SubmitMeshRowSum(kind, bucket);
          });
        });
  }
  return released;
}

bool GinGradCommScheduler::ReleaseColPut() {
  bool released = false;
  for (int kind : {kGinDenseBucket, kGinExpertBucket}) {
    if (!mesh_enabled_[kind]) continue;
    released |= ReleaseQueue(
        orders_[kind],
        &pos_col_put_[kind],
        UpstreamPosition(OpStage::kColPut, kind),
        [&](int bucket) { return BlockedColPut(kind, bucket, nullptr); },
        [&](int bucket) {
          int num_signals = 0;
          Submit(kGinOpPut, bucket, [&] {
            num_signals = SubmitMeshColPut(kind, bucket);
          });
          col_targets_[bucket] += static_cast<uint64_t>(num_signals);
        });
  }
  return released;
}

// in_proxy: the proxy thread sends the gather of a 2D bucket right after its
// FINAL_SUM; otherwise the bucket waits for the next GATHER.
bool GinGradCommScheduler::ReleaseFinalSum(bool in_proxy) {
  bool released = false;
  for (int kind : {kGinDenseBucket, kGinExpertBucket}) {
    released |= ReleaseQueue(
        orders_[kind],
        &pos_final_sum_[kind],
        UpstreamPosition(OpStage::kFinalSum, kind),
        [&](int bucket) { return BlockedFinalSum(kind, bucket, nullptr); },
        [&](int bucket) {
          Submit(kGinOpFinalSum, bucket, [&] {
            if (in_proxy) MaybeUpgradeTailSumBlocks();
            SubmitFinalSum(kind, bucket);
          });
          AfterFinalSum(bucket, in_proxy);
        });
  }
  return released;
}

// After the FINAL_SUM of a 2D bucket. Nothing is sent by the owner. In the
// proxy thread non-relay gathers go out at once and wait only on the FINAL_SUM
// event, while hierarchical relays defer until same-node shards arrive; outside
// the proxy thread the bucket waits in gather_pending_ for ReleaseGather().
void GinGradCommScheduler::AfterFinalSum(int bucket, bool in_proxy) {
  const int entry = gather_index_[bucket];
  if (entry < 0) return;
  if (gather_[entry].route.is_owner) return;
  if (in_proxy) {
    Submit(kGinOpGather, bucket, [&] {
      DispatchGather(entry, event_final_sum_[bucket]);
    });
  } else {
    gather_pending_.push_back(entry);
  }
}

// GATHER: sends the gathers of the 2D buckets queued in gather_pending_, in
// release order. When `use_window_mark` is true, the gate stream waits on
// EnsureWindowMark() (lazily recorded in Release(), or handover_mark_ in
// RunStep()), then per bucket on its final events, and records the bucket's
// source event, which the gather put waits on. For hierarchical relay entries,
// defers the inter-node Put to relay_gather_pending_ until all same-node shards
// arrive.
bool GinGradCommScheduler::ReleaseGather(bool use_window_mark) {
  if (gather_pending_.empty()) return false;
  if (use_window_mark) {
    Submit(
        kGinOpGather, gather_[gather_pending_.front()].gather_desc.bucket, [&] {
          const cudaEvent_t mark = EnsureWindowMark();
          PADDLE_ENFORCE_GPU_SUCCESS(
              cudaStreamWaitEvent(stream_gather_gate_, mark, 0));
        });
  }
  for (const int entry : gather_pending_) {
    const int bucket = gather_[entry].gather_desc.bucket;
    Submit(kGinOpGather, bucket, [&] {
      JoinBucket(bucket, stream_gather_gate_);
      PADDLE_ENFORCE_GPU_SUCCESS(
          cudaEventRecord(event_gather_source_[entry], stream_gather_gate_));
      DispatchGather(entry, event_gather_source_[entry]);
    });
  }
  gather_pending_.clear();
  return true;
}

bool GinGradCommScheduler::BlockedRelayGather(int entry,
                                              Blocker* blocker) const {
  const GatherEntry& gather = gather_[entry];
  const int bucket = gather.gather_desc.bucket;
  const int kind = buckets_[bucket].kind;
  const Group& group = groups_[kind];
  const uint64_t target = static_cast<uint64_t>(step_ + 1);
  const GinIntraArriveCheck check = CheckGinIntraArrivals(
      gather.route.intra_senders, target, [&](int local_rank) {
        return HostCounter(group,
                           gather.gather_desc.intra_arrive_offset +
                               kCounterBytes * local_rank);
      });
  if (check.status != GinArriveStatus::kReady) {
    if (blocker) {
      const int peer =
          group.node_index * group.ranks_per_node + check.local_rank;
      *blocker = Blocker{kCounterIntraArrive,
                         check.local_rank,
                         peer,
                         check.value,
                         check.target};
    }
    return true;
  }
  if (gather.route.num_row_senders > 0) {
    const uint64_t row_target =
        target * static_cast<uint64_t>(gather.route.num_row_senders);
    const uint64_t row_value =
        HostCounter(group, gather.gather_desc.arrive_offset);
    if (row_value != row_target) {
      if (blocker) {
        *blocker =
            Blocker{kCounterRowGatherArrive, -1, -1, row_value, row_target};
      }
      return true;
    }
  }
  if (gather.route.num_col_senders > 0) {
    const uint64_t col_target =
        target * static_cast<uint64_t>(gather.route.num_col_senders);
    const uint64_t col_value =
        HostCounter(col_groups_[kind], gather.gather_desc.col_arrive_offset);
    if (col_value != col_target) {
      if (blocker) {
        *blocker =
            Blocker{kCounterColGatherArrive, -1, -1, col_value, col_target};
      }
      return true;
    }
  }
  return false;
}

// Relay gathers forward shards that have already been finalized locally
// (ordered by relay_wait_event_[entry] and ready_event_[bucket]) and arrived
// from peers (verified by BlockedRelayGather), so they do not depend on a new
// compute-stream window mark.
bool GinGradCommScheduler::ReleaseRelayGathers() {
  if (relay_gather_pending_.empty()) return false;
  bool released = false;
  std::vector<int> still_pending;
  still_pending.reserve(relay_gather_pending_.size());
  for (const int entry : relay_gather_pending_) {
    Blocker blocker;
    if (BlockedRelayGather(entry, &blocker)) {
      if (blocker.value > blocker.target) {
        const int bucket = gather_[entry].gather_desc.bucket;
        Submit(kGinOpGather, bucket, [&] {
          PADDLE_THROW(common::errors::PreconditionNotMet(
              "gin_overlap: relay of 2D bucket %d in step %d: %s (peer %d) "
              "is %d, above its target %d; a gather was sent twice.",
              bucket,
              step_ + 1,
              CounterName(blocker.counter),
              blocker.peer,
              blocker.value,
              blocker.target));
        });
      }
      still_pending.push_back(entry);
      continue;
    }
    const int bucket = gather_[entry].gather_desc.bucket;
    Submit(kGinOpGather, bucket, [&] {
      SubmitGatherPut(entry, relay_wait_event_[entry]);
    });
    released = true;
  }
  relay_gather_pending_.swap(still_pending);
  return released;
}

bool GinGradCommScheduler::IsStepDone() const {
  const int num_dense = static_cast<int>(orders_[kGinDenseBucket].size());
  const int num_expert = static_cast<int>(orders_[kGinExpertBucket].size());
  auto kind_done = [&](int kind, int num) {
    return pos_put_[kind] >= num && pos_final_sum_[kind] >= num &&
           (!mesh_enabled_[kind] ||
            (pos_row_sum_[kind] >= num && pos_col_put_[kind] >= num));
  };
  return pos_intra_copy_ >= num_dense && pos_intra_sum_ >= num_dense &&
         kind_done(kGinDenseBucket, num_dense) &&
         kind_done(kGinExpertBucket, num_expert) && gather_pending_.empty() &&
         relay_gather_pending_.empty();
}

// Hands release over to the proxy thread (mutex_ held, state idle).
void GinGradCommScheduler::StartProxy(int intra_sum_blocks,
                                      int final_sum_blocks) {
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaEventRecord(handover_mark_, ComputeStream(device_id_)));
  current_mark_ = handover_mark_;
  intra_sum_blocks_ = intra_sum_blocks;
  final_sum_blocks_ = final_sum_blocks;
  max_bucket_bytes_ = 0;
  prof_in_proxy_ = true;
  prof_current_window_ = -1;
  abort_ = false;
  state_ = kRun;
  cv_proxy_.notify_all();
}

void GinGradCommScheduler::BucketReady(int bucket, float scale) {
  PADDLE_ENFORCE_EQ(
      bucket >= 0 && bucket < static_cast<int>(buckets_.size()),
      true,
      common::errors::InvalidArgument("Bucket %d is out of range [0, %d).",
                                      bucket,
                                      static_cast<int>(buckets_.size())));
  std::lock_guard<std::mutex> lock(mutex_);
  if (state_ == kErr) {
    PADDLE_THROW(common::errors::External("gin_overlap scheduler failed: %s",
                                          ErrorText()));
  }
  PADDLE_ENFORCE_EQ(
      reported_[bucket] == 0,
      true,
      common::errors::PreconditionNotMet(
          "Bucket %d was reported twice in step %d.", bucket, step_ + 1));
  PADDLE_ENFORCE_EQ(state_ == kIdle || state_ == kRun,
                    true,
                    common::errors::PreconditionNotMet(
                        "Bucket %d was reported in step %d after the whole "
                        "step was released (state %d).",
                        bucket,
                        step_ + 1,
                        state_));
  const cudaStream_t compute_stream = ComputeStream(device_id_);
  if (profile_enabled_ && state_ == kIdle && !step_prof_active_) {
    ActivateStepProfileLocked(compute_stream);
  }
  if (step_prof_active_) {
    PADDLE_ENFORCE_GPU_SUCCESS(
        cudaEventRecord(prof_ready_events_[bucket], compute_stream));
    prof_ready_recorded_[bucket] = 1;
  }
  // Record the per-bucket ready event before exposing the bucket to Release()
  // or the proxy thread so every subsequent stage waits on this exact point.
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaEventRecord(ready_event_[bucket], compute_stream));
  reported_[bucket] = 1;
  ++num_reported_;
  if (state_ == kIdle) {
    // The caller releases: record the bucket for a later Release().
    ready_[bucket] = 1;
    scale_[bucket] = scale;
    return;
  }
  // The proxy thread releases: publish the bucket into the fixed-size queue
  // after ready_event_[bucket] has been recorded.
  PADDLE_ENFORCE_LT(
      publish_tail_,
      static_cast<int>(published_buckets_.size()),
      common::errors::PreconditionNotMet(
          "Publish queue overflow in GinGradCommScheduler::BucketReady: "
          "tail %d reached capacity %d in step %d.",
          publish_tail_,
          static_cast<int>(published_buckets_.size()),
          step_ + 1));
  published_scale_[bucket] = scale;
  published_buckets_[publish_tail_++] = bucket;
  cv_proxy_.notify_all();
}

void GinGradCommScheduler::Release(int ops,
                                   int intra_sum_blocks,
                                   int final_sum_blocks,
                                   int64_t max_bucket_bytes) {
  PADDLE_ENFORCE_EQ(ops != 0 && (ops & ~kAllOps) == 0,
                    true,
                    common::errors::InvalidArgument(
                        "Release() got ops %d; ops is an OR of INTRA_COPY, "
                        "INTRA_SUM, PUT, FINAL_SUM and GATHER.",
                        ops));
  PADDLE_ENFORCE_EQ(
      intra_sum_blocks >= 0 && final_sum_blocks >= 0 &&
          (intra_sum_blocks > 0 || (ops & kGinOpIntraSum) == 0) &&
          (final_sum_blocks > 0 || (ops & kGinOpFinalSum) == 0),
      true,
      common::errors::InvalidArgument(
          "Release() got intra_sum_blocks %d and final_sum_blocks %d; each "
          "must be positive when its op (INTRA_SUM / FINAL_SUM) is selected, "
          "and not negative otherwise.",
          intra_sum_blocks,
          final_sum_blocks));
  PADDLE_ENFORCE_GE(
      max_bucket_bytes,
      0,
      common::errors::InvalidArgument("Release() got max_bucket_bytes %" PRId64
                                      "; it must be non-negative "
                                      "(0 means unlimited).",
                                      max_bucket_bytes));
  std::lock_guard<std::mutex> lock(mutex_);
  if (state_ != kIdle) return;
  current_mark_ = nullptr;
  intra_sum_blocks_ = intra_sum_blocks;
  final_sum_blocks_ = final_sum_blocks;
  max_bucket_bytes_ = max_bucket_bytes;
  struct ReleaseScopeGuard {
    GinGradCommScheduler* self;
    ~ReleaseScopeGuard() {
      self->current_mark_ = nullptr;
      self->max_bucket_bytes_ = 0;
      self->prof_current_window_ = -1;
    }
  } scope_guard{this};
  int win_id = -1;
  // Fixed 7-slot released layout (mesh2d folds COL_PUT into put slots and
  // ROW_SUM into sum slots); see GinWindowProfile::released.
  using ReleasedCounts = decltype(GinWindowProfile::released);
  auto snapshot_released = [&]() -> ReleasedCounts {
    return {pos_intra_copy_,
            pos_intra_sum_,
            pos_put_[kGinDenseBucket] + pos_col_put_[kGinDenseBucket],
            pos_put_[kGinExpertBucket] + pos_col_put_[kGinExpertBucket],
            pos_final_sum_[kGinDenseBucket] + pos_row_sum_[kGinDenseBucket],
            pos_final_sum_[kGinExpertBucket] + pos_row_sum_[kGinExpertBucket],
            static_cast<int>(gather_put_entries_.size())};
  };
  ReleasedCounts before{};
  if (step_prof_active_ || profile_enabled_) {
    if (!step_prof_active_) {
      ActivateStepProfileLocked(ComputeStream(device_id_));
    }
    win_id = static_cast<int>(prof_windows_.size());
    prof_in_proxy_ = false;
    prof_current_window_ = win_id;
    before = snapshot_released();
  }
  // pipeline order (in mesh2d: COMM ops run under PUT, SM sums under
  // INTRA_SUM / FINAL_SUM)
  if (ops & kGinOpIntraCopy) ReleaseIntraCopy();
  if (ops & kGinOpIntraSum) ReleaseIntraSum(/*in_proxy=*/false);
  if (ops & kGinOpPut) ReleasePut();
  if (ops & kGinOpFinalSum) ReleaseRowSum(/*in_proxy=*/false);
  if (ops & kGinOpPut) ReleaseColPut();
  if (ops & kGinOpFinalSum) ReleaseFinalSum(/*in_proxy=*/false);
  if (ops & kGinOpGather) {
    ReleaseGather(/*use_window_mark=*/true);
    ReleaseRelayGathers();
  }

  if (step_prof_active_ && win_id >= 0) {
    // Release() only submits to side streams while holding mutex_, so
    // recording the profiling window mark here observes the exact same point
    // on compute_stream as EnsureWindowMark().
    if (current_mark_ != nullptr) {
      RecordProfWindowMark(win_id, ComputeStream(device_id_));
    }
    GinWindowProfile wrec;
    wrec.window_id = win_id;
    wrec.has_gpu_ms = (current_mark_ != nullptr && win_id < kMaxProfWindows);
    wrec.ops_mask = ops;
    wrec.intra_blocks = intra_sum_blocks;
    wrec.final_blocks = final_sum_blocks;
    wrec.max_bucket_bytes = max_bucket_bytes;
    const ReleasedCounts after = snapshot_released();
    for (size_t i = 0; i < wrec.released.size(); ++i) {
      wrec.released[i] = after[i] - before[i];
    }
    // Fixed 6-slot blocker layout (mesh2d checks ROW_PUT / FINAL_SUM queues);
    // see GinWindowProfile::blockers.
    struct BlockerSpec {
      int op_bit;
      OpQueue queue;
      int position;
    };
    const BlockerSpec specs[] = {
        {kGinOpIntraCopy,
         {OpStage::kIntraCopy, kGinDenseBucket},
         pos_intra_copy_},
        {kGinOpIntraSum, {OpStage::kIntraSum, kGinDenseBucket}, pos_intra_sum_},
        {kGinOpPut,
         {OpStage::kPut, kGinDenseBucket},
         pos_put_[kGinDenseBucket]},
        {kGinOpPut,
         {OpStage::kPut, kGinExpertBucket},
         pos_put_[kGinExpertBucket]},
        {kGinOpFinalSum,
         {OpStage::kFinalSum, kGinDenseBucket},
         pos_final_sum_[kGinDenseBucket]},
        {kGinOpFinalSum,
         {OpStage::kFinalSum, kGinExpertBucket},
         pos_final_sum_[kGinExpertBucket]},
    };
    static_assert(
        std::size(specs) == std::tuple_size<decltype(wrec.blockers)>::value,
        "BlockerSpec count must match GinWindowProfile::blockers");
    for (size_t i = 0; i < std::size(specs); ++i) {
      const BlockerSpec& spec = specs[i];
      OpQueue queue = spec.queue;
      int position = spec.position;
      const int kind = queue.kind;
      const int num_kind = static_cast<int>(orders_[kind].size());
      // Fixed 6-slot blocker layout has no separate COL_PUT slot: report
      // ROW_PUT while ROW_PUT has pending buckets, and fall back to COL_PUT
      // once ROW_PUT completes so COL_PUT blockers (e.g. col credit or
      // bucket size limit) remain observable.
      if (queue.stage == OpStage::kPut && mesh_enabled_[kind] &&
          position >= num_kind && pos_col_put_[kind] < num_kind) {
        queue.stage = OpStage::kColPut;
        position = pos_col_put_[kind];
      }
      const int* upstream_pos = UpstreamPosition(queue.stage, kind);
      if ((ops & spec.op_bit) == 0) {
        wrec.blockers[i] = kGinProfBlockerOpNotSelected;
      } else if (position >= num_kind) {
        wrec.blockers[i] = kGinProfBlockerDone;
      } else if (upstream_pos == nullptr ? !ready_[orders_[kind][position]]
                                         : position >= *upstream_pos) {
        wrec.blockers[i] = upstream_pos == nullptr
                               ? kGinProfBlockerNotReady
                               : kGinProfBlockerPrevOpPending;
      } else {
        Blocker blocker;
        wrec.blockers[i] =
            CheckOpQueueBlocker(queue, orders_[kind][position], &blocker)
                ? blocker.counter
                : kGinProfBlockerDone;
      }
    }
    prof_windows_.push_back(wrec);
  }
}

void GinGradCommScheduler::ReleaseAsync(int intra_sum_blocks,
                                        int final_sum_blocks) {
  PADDLE_ENFORCE_EQ(intra_sum_blocks > 0 && final_sum_blocks > 0,
                    true,
                    common::errors::InvalidArgument(
                        "ReleaseAsync() got intra_sum_blocks %d and "
                        "final_sum_blocks %d; both must be positive.",
                        intra_sum_blocks,
                        final_sum_blocks));
  std::lock_guard<std::mutex> lock(mutex_);
  if (state_ != kIdle) return;
  if (profile_enabled_ && !step_prof_active_) {
    ActivateStepProfileLocked(ComputeStream(device_id_));
  }
  StartProxy(intra_sum_blocks, final_sum_blocks);
}

// Proxy thread, mutex_ held: drains all buckets published by BucketReady()
// since the last check. current_mark_ stays fixed at handover_mark_, while
// each bucket waits on its own ready_event_[bucket].
bool GinGradCommScheduler::ConsumePublished() {
  bool consumed = false;
  while (publish_head_ < publish_tail_) {
    const int bucket = published_buckets_[publish_head_++];
    ready_[bucket] = 1;
    scale_[bucket] = published_scale_[bucket];
    consumed = true;
  }
  return consumed;
}

// One step of the proxy thread (in kRun only this thread changes the release
// state): drain published reports -> run passes until none makes progress ->
// return kDone once everything is released. With neither a report nor
// progress, wait on the condition variable for at most kPollIntervalUs. A pass
// tries FINAL_SUM first, since it frees recv pool slots. CUDA calls are made
// outside the lock.
int GinGradCommScheduler::RunStep() {
  // Drain any 2D gathers queued during Release() before hand-over so
  // hierarchical relay peers do not wait until FinishStep().
  ReleaseGather(/*use_window_mark=*/true);
  for (;;) {
    bool took_published = false;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (abort_) return kAborted;
      took_published = ConsumePublished();
    }
    bool released = false;
    for (;;) {
      bool released_in_pass = ReleaseFinalSum(/*in_proxy=*/true);
      released_in_pass |= ReleaseRelayGathers();
      released_in_pass |= ReleaseColPut();
      released_in_pass |= ReleaseRowSum(/*in_proxy=*/true);
      released_in_pass |= ReleasePut();
      released_in_pass |= ReleaseIntraSum(/*in_proxy=*/true);
      released_in_pass |= ReleaseIntraCopy();
      if (!released_in_pass) break;
      released = true;
    }
    if (IsStepDone()) return kDone;
    if (took_published || released) continue;
    std::unique_lock<std::mutex> lock(mutex_);
    if (publish_head_ >= publish_tail_ && !abort_) {
      cv_proxy_.wait_for(lock, std::chrono::microseconds(kPollIntervalUs));
    }
  }
}

void GinGradCommScheduler::ProxyMain() {
  // same device (primary context) as the caller
  const cudaError_t status = cudaSetDevice(device_id_);
  // timer slack of 1 us, so that the short waits wake up on time
  prctl(PR_SET_TIMERSLACK, 1000UL, 0UL, 0UL, 0UL);
  std::unique_lock<std::mutex> lock(mutex_);
  proxy_device_status_ = static_cast<int>(status);
  proxy_started_ = true;
  cv_main_.notify_all();
  if (status != cudaSuccess) return;
  for (;;) {
    cv_proxy_.wait(lock, [this] { return state_ == kRun || stop_; });
    if (stop_) return;
    lock.unlock();
    int state = kErr;
    try {
      state = RunStep();
    } catch (const std::exception& e) {
      // Submit() recorded the failure; anything else is recorded here.
      if (err_what_.empty()) Fail(0, -1, e.what());
    }
    lock.lock();
    state_ = state;
    cv_main_.notify_all();
  }
}

void GinGradCommScheduler::FinishStep(double timeout_s) {
  const auto t_finish_enter = std::chrono::steady_clock::now();
  std::unique_lock<std::mutex> lock(mutex_);
  if (state_ == kErr) {
    const std::string text = ErrorText();
    state_ = kIdle;
    PADDLE_THROW(
        common::errors::External("gin_overlap scheduler failed: %s", text));
  }
  const int num_buckets = static_cast<int>(buckets_.size());
  if (num_reported_ != num_buckets) {
    std::ostringstream missing;
    int listed = 0;
    for (int bucket = 0; bucket < num_buckets && listed < kStuckMaxItems;
         ++bucket) {
      if (reported_[bucket]) continue;
      missing << (listed++ ? ", " : "") << bucket;
    }
    PADDLE_THROW(common::errors::PreconditionNotMet(
        "gin_overlap: %d of %d buckets were not reported in step %d (e.g. "
        "%s). Every bucket must be reported every step; a bucket whose "
        "parameters are all frozen is never reported. The cause may also be "
        "that FusedCommBuffer._comm_grads was replaced (for example by "
        "PaddleFleet's accuracy_compatible patch, use_dsv4_accuracy), so the "
        "buckets never reach the scheduler.",
        num_buckets - num_reported_,
        num_buckets,
        step_ + 1,
        missing.str()));
  }
  // Record bwd_end_event_ on the compute stream before waking/waiting on the
  // proxy thread so tail sum kernels can upgrade to full-SM block counts once
  // GPU backward finishes.
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaEventRecord(bwd_end_event_, ComputeStream(device_id_)));
  bwd_end_recorded_.store(true, std::memory_order_release);
  // Hand over here when the step never called ReleaseAsync() and the caller
  // has not released everything.
  if (state_ == kIdle && !IsStepDone()) {
    StartProxy(kFallbackIntraSumBlocks, kFallbackFinalSumBlocks);
  } else if (state_ == kRun) {
    cv_proxy_.notify_all();
  }
  if (state_ == kRun) {
    const auto left_run = [this] { return state_ != kRun; };
    cv_main_.wait_for(lock, std::chrono::duration<double>(timeout_s), left_run);
    if (state_ == kRun) {
      // The proxy thread checks abort_ between passes; stuck in a CUDA call
      // it cannot stop.
      abort_ = true;
      cv_proxy_.notify_all();
      cv_main_.wait_for(
          lock, std::chrono::duration<double>(kAbortWaitSeconds), left_run);
      if (state_ == kRun) {
        const int activity = activity_.load();
        std::ostringstream activity_text;
        if (activity) {
          activity_text << "submitting " << OpName(activity / kActivityScale)
                        << " of bucket " << activity % kActivityScale - 1;
        } else {
          activity_text << "not in a CUDA call";
        }
        std::ostringstream text;
        text << "step " << step_ + 1 << " was not released within " << timeout_s
             << " s, and the proxy thread did not stop within "
             << kAbortWaitSeconds << " s (" << activity_text.str()
             << "), so there is no per-op report.";
        LOG(ERROR) << "gin_overlap scheduler timed out: " << text.str();
        PADDLE_THROW(common::errors::ExecutionTimeout(
            "gin_overlap scheduler timed out: %s", text.str()));
      }
      state_ = kIdle;
      abort_ = false;
      std::ostringstream text;
      text << "step " << step_ + 1 << " was not released within " << timeout_s
           << " s: " << StuckReportLocked();
      LOG(ERROR) << "gin_overlap scheduler timed out: " << text.str();
      PADDLE_THROW(common::errors::ExecutionTimeout(
          "gin_overlap scheduler timed out: %s", text.str()));
    }
  }
  if (state_ == kErr) {
    const std::string text = ErrorText();
    state_ = kIdle;
    PADDLE_THROW(
        common::errors::External("gin_overlap scheduler failed: %s", text));
  }
  state_ = kIdle;
  abort_ = false;
  prof_in_proxy_ = false;
  prof_current_window_ = -1;
  lock.unlock();
  const auto t_proxy_done = std::chrono::steady_clock::now();

  // The release state is the caller's again. Gathers of 2D buckets whose
  // FINAL_SUM the caller released but no later GATHER sent go out now,
  // without a mark.
  ReleaseGather(/*use_window_mark=*/false);
  const cudaStream_t compute_stream = ComputeStream(device_id_);
  for (int bucket = 0; bucket < num_buckets; ++bucket) {
    JoinBucket(bucket, compute_stream);
  }
  const auto t_gathers_start = std::chrono::steady_clock::now();
  WaitOwnedGathers(timeout_s);
  const auto t_gathers_end = std::chrono::steady_clock::now();
  for (const int entry : gather_put_entries_) {
    PADDLE_ENFORCE_GPU_SUCCESS(
        cudaStreamWaitEvent(compute_stream, event_gather_put_[entry], 0));
  }
  // The send window must not be reused by the next step before this flush.
  for (int kind : {kGinDenseBucket, kGinExpertBucket}) {
    if (kind == kGinExpertBucket && orders_[kind].empty()) continue;
    groups_[kind].pg->Flush(compute_stream);
    if (mesh_enabled_[kind]) {
      col_groups_[kind].pg->Flush(compute_stream);
    }
  }
  if (step_prof_active_) {
    PADDLE_ENFORCE_GPU_SUCCESS(
        cudaEventRecord(prof_finish_end_event_, compute_stream));
  }
  const auto t_finish_end = std::chrono::steady_clock::now();
  lock.lock();
  if (step_prof_active_) {
    auto ms = [](std::chrono::steady_clock::time_point a,
                 std::chrono::steady_clock::time_point b) {
      return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const double proxy_wait_ms = ms(t_finish_enter, t_proxy_done);
    const double wait_gathers_ms = ms(t_gathers_start, t_gathers_end);
    const double finish_total_ms = ms(t_finish_enter, t_finish_end);
    const double join_flush_ms =
        std::max(0.0, finish_total_ms - proxy_wait_ms - wait_gathers_ms);
    SnapshotProfileLocked(
        proxy_wait_ms, wait_gathers_ms, join_flush_ms, finish_total_ms);
  } else {
    last_prof_.valid = false;
  }
  ResetStep();
  ++step_;
}

// Owner side of GATHER: waits until every 2D bucket this rank owns has all of
// its shards, reading the arrival counters of the host window. Every gather
// adds 1 to one counter of the owner, and each sender sends each bucket once
// per step. The inter-node counter of a bucket is shared by all senders on
// other nodes, so after s steps it is s * (senders on other nodes); the
// same-node counter of node-local rank `local_rank` has one sender, that rank,
// so it is s. A larger value means a gather was sent twice and raises.
void GinGradCommScheduler::WaitOwnedGathers(double timeout_s) {
  std::vector<int> pending;
  for (size_t entry = 0; entry < gather_.size(); ++entry) {
    if (!gather_[entry].route.is_owner) continue;
    ++gather_owner_step_[entry];
    pending.push_back(static_cast<int>(entry));
  }
  const auto deadline =
      std::chrono::steady_clock::now() +
      std::chrono::duration_cast<std::chrono::steady_clock::duration>(
          std::chrono::duration<double>(timeout_s));
  std::string why;
  while (!pending.empty()) {
    std::vector<int> still_pending;
    for (const int entry : pending) {
      if (OwnedGatherPending(entry, nullptr)) still_pending.push_back(entry);
    }
    const bool some_complete = still_pending.size() != pending.size();
    pending.swap(still_pending);
    if (pending.empty() || some_complete) continue;
    if (std::chrono::steady_clock::now() > deadline) {
      std::ostringstream text;
      text << "step " << step_ + 1 << ": the gather of " << pending.size()
           << " 2D buckets owned by this rank did not "
           << "complete within " << timeout_s << " s:";
      for (size_t pending_index = 0;
           pending_index < pending.size() &&
           pending_index < static_cast<size_t>(kStuckMaxItems);
           ++pending_index) {
        OwnedGatherPending(pending[pending_index], &why);
        text << " " << why << ";";
      }
      LOG(ERROR) << "gin_overlap scheduler timed out: " << text.str();
      PADDLE_THROW(common::errors::ExecutionTimeout(
          "gin_overlap scheduler timed out: %s", text.str()));
    }
    std::this_thread::sleep_for(std::chrono::microseconds(kGatherPollUs));
  }
}

// Whether the owner still waits for shards of the 2D bucket of `entry`; `why`
// (may be null) receives the counter it waits for.
bool GinGradCommScheduler::OwnedGatherPending(int entry,
                                              std::string* why) const {
  const GatherEntry& gather = gather_[entry];
  const int bucket = gather.gather_desc.bucket;
  const int kind = buckets_[bucket].kind;
  const Group& group = groups_[kind];
  const uint64_t steps = static_cast<uint64_t>(gather_owner_step_[entry]);
  // Whether `value` is still below `target`. A value above its target means
  // a gather was sent twice. `label` names the counter for diagnostics.
  const auto below_target =
      [&](uint64_t value, uint64_t target, const std::string& label) {
        if (value <= target && (value == target || !why)) return value < target;
        PADDLE_ENFORCE_LE(
            value,
            target,
            common::errors::PreconditionNotMet(
                "gin_overlap: owner of 2D bucket %d in step %d: the %s is %d, "
                "above its target %d; a gather was sent twice.",
                bucket,
                steps,
                label,
                value,
                target));
        std::ostringstream text;
        text << "bucket " << bucket << " waits for the " << label
             << ": current " << value << " / target " << target;
        *why = text.str();
        return true;
      };
  if (gather.route.algo == GinGatherAlgo::kMesh2D) {
    const uint64_t row_target =
        steps * static_cast<uint64_t>(gather.route.num_row_senders);
    if (below_target(HostCounter(group, gather.gather_desc.arrive_offset),
                     row_target,
                     "mesh2d row gather arrival counter")) {
      return true;
    }
    const uint64_t col_target =
        steps * static_cast<uint64_t>(gather.route.num_col_senders);
    if (below_target(HostCounter(col_groups_[kind],
                                 gather.gather_desc.col_arrive_offset),
                     col_target,
                     "mesh2d col gather arrival counter")) {
      return true;
    }
  } else {
    const uint64_t inter_target =
        steps * static_cast<uint64_t>(gather.route.num_inter_senders);
    if (below_target(
            HostCounter(group, gather.gather_desc.arrive_offset),
            inter_target,
            "inter-node arrival counter (sum of all senders on other nodes)")) {
      return true;
    }
  }
  const GinIntraArriveCheck intra = CheckGinIntraArrivals(
      gather.route.intra_senders, steps, [&](int local_rank) {
        return HostCounter(group,
                           gather.gather_desc.intra_arrive_offset +
                               kCounterBytes * local_rank);
      });
  if (intra.status != GinArriveStatus::kReady) {
    std::ostringstream label;
    label << "same-node arrival counter of group rank "
          << (group.node_index * group.ranks_per_node + intra.local_rank);
    return below_target(intra.value, intra.target, label.str());
  }
  return false;
}

void GinGradCommScheduler::ResetStep() {
  pos_intra_copy_ = 0;
  pos_intra_sum_ = 0;
  for (int kind : {kGinDenseBucket, kGinExpertBucket}) {
    pos_put_[kind] = 0;
    pos_row_sum_[kind] = 0;
    pos_col_put_[kind] = 0;
    pos_final_sum_[kind] = 0;
  }
  std::fill(ready_.begin(), ready_.end(), 0);
  std::fill(reported_.begin(), reported_.end(), 0);
  std::fill(published_buckets_.begin(), published_buckets_.end(), -1);
  gather_pending_.clear();
  gather_put_entries_.clear();
  relay_gather_pending_.clear();
  std::fill(relay_wait_event_.begin(), relay_wait_event_.end(), nullptr);
  next_gather_put_ctx_offset_ = 0;
  num_reported_ = 0;
  publish_head_ = 0;
  publish_tail_ = 0;
  bwd_end_recorded_.store(false, std::memory_order_relaxed);
  bwd_end_reached_ = false;
  current_mark_ = nullptr;
  max_bucket_bytes_ = 0;
  window_marks_recorded_ = 0;
  err_op_ = 0;
  err_bucket_ = -1;
  err_what_.clear();
  step_prof_active_ = false;
  prof_anchor_recorded_ = false;
  prof_bwd_end_recorded_ = false;
  prof_in_proxy_ = false;
  prof_current_window_ = -1;
  if (prof_events_initialized_) {
    std::fill(prof_ready_recorded_.begin(), prof_ready_recorded_.end(), 0);
    for (int op = 0; op < kGinProfNumOps; ++op) {
      std::fill(prof_op_recorded_[op].begin(), prof_op_recorded_[op].end(), 0);
    }
    prof_windows_.clear();
  }
}

int64_t GinGradCommScheduler::CompletedSteps() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return step_;
}

void GinGradCommScheduler::ReconfigureOrder(
    const std::vector<GinBucketDesc>& buckets,
    const std::vector<int>& dense_order,
    const std::vector<int>& expert_order) {
  std::lock_guard<std::mutex> lock(mutex_);
  PADDLE_ENFORCE_EQ(
      state_ == kIdle && num_reported_ == 0,
      true,
      common::errors::PreconditionNotMet(
          "ReconfigureOrder() can only be called between steps while idle "
          "(state=%d, num_reported=%d).",
          state_,
          num_reported_));
  const int num_buckets = static_cast<int>(buckets_.size());
  PADDLE_ENFORCE_EQ(static_cast<int>(buckets.size()),
                    num_buckets,
                    common::errors::InvalidArgument(
                        "ReconfigureOrder() got %d buckets, expected %d.",
                        static_cast<int>(buckets.size()),
                        num_buckets));
  const int num_dense = static_cast<int>(orders_[kGinDenseBucket].size());
  const int num_expert = static_cast<int>(orders_[kGinExpertBucket].size());
  for (int b = 0; b < num_buckets; ++b) {
    const GinBucketDesc& cur = buckets_[b];
    const GinBucketDesc& nxt = buckets[b];
    const int kind_count = cur.kind == kGinDenseBucket ? num_dense : num_expert;
    const bool is_mesh = mesh_enabled_[cur.kind];
    const bool valid_depths =
        ((cur.depth[0] < 0) == (nxt.depth[0] < 0)) &&
        ((cur.depth[1] < 0) == (nxt.depth[1] < 0)) &&
        (nxt.depth[0] < 0 ||
         (nxt.depth[0] >= 1 && nxt.depth[0] <= kind_count)) &&
        (nxt.depth[1] < 0 || (nxt.depth[1] >= 1 && nxt.depth[1] <= kind_count));
    const bool has_row_send = cur.row_send_depth > 0;
    const bool valid_mesh_fields =
        cur.col_signal_offset == nxt.col_signal_offset &&
        (!is_mesh
             ? (nxt.row_send_depth == cur.row_send_depth &&
                nxt.col_work_depth == cur.col_work_depth &&
                nxt.col_recv_depth == cur.col_recv_depth)
             : ((has_row_send ? (nxt.row_send_depth >= 1 &&
                                 nxt.row_send_depth <= kind_count)
                              : (nxt.row_send_offset == cur.row_send_offset &&
                                 nxt.row_send_depth == cur.row_send_depth)) &&
                nxt.col_work_depth >= 1 && nxt.col_work_depth <= kind_count &&
                nxt.col_recv_depth >= 1 && nxt.col_recv_depth <= kind_count));
    PADDLE_ENFORCE_EQ(
        cur.kind == nxt.kind && cur.send_offset == nxt.send_offset &&
            cur.signal_offset == nxt.signal_offset &&
            cur.shard_numel == nxt.shard_numel &&
            cur.arrive_offset == nxt.arrive_offset && valid_depths &&
            valid_mesh_fields,
        true,
        common::errors::InvalidArgument(
            "ReconfigureOrder() changed immutable descriptor fields or "
            "provided out-of-range depths for bucket %d.",
            b));
  }

  std::vector<int> new_position(num_buckets, -1);
  const std::vector<int>* new_orders[2] = {&dense_order, &expert_order};
  const int kind_counts[2] = {num_dense, num_expert};
  for (int kind : {kGinDenseBucket, kGinExpertBucket}) {
    ValidateReleaseOrder(buckets,
                         *new_orders[kind],
                         kind,
                         kind_counts[kind],
                         /*is_reconfigure=*/true,
                         &new_position);
  }
  CheckTables(buckets, expert_order);

  buckets_ = buckets;
  orders_[kGinDenseBucket] = dense_order;
  orders_[kGinExpertBucket] = expert_order;
  position_ = std::move(new_position);
}

void GinGradCommScheduler::InitProfileEventsLocked() {
  if (prof_events_initialized_) return;
  const size_t num_buckets = buckets_.size();
  try {
    PADDLE_ENFORCE_GPU_SUCCESS(cudaEventCreate(&prof_anchor_event_));
    PADDLE_ENFORCE_GPU_SUCCESS(cudaEventCreate(&prof_bwd_end_event_));
    PADDLE_ENFORCE_GPU_SUCCESS(cudaEventCreate(&prof_finish_end_event_));
    CreateEvents(num_buckets, &prof_ready_events_, /*flags=*/0);
    CreateEvents(kMaxProfWindows, &prof_window_mark_events_, /*flags=*/0);
    prof_ready_recorded_.assign(num_buckets, 0);
    for (int op = 0; op < kGinProfNumOps; ++op) {
      CreateEvents(num_buckets, &prof_op_start_events_[op], /*flags=*/0);
      CreateEvents(num_buckets, &prof_op_end_events_[op], /*flags=*/0);
      prof_op_recorded_[op].assign(num_buckets, 0);
      prof_op_in_proxy_[op].assign(num_buckets, 0);
      prof_op_window_[op].assign(num_buckets, -1);
      prof_op_blocks_[op].assign(num_buckets, 0);
    }
    prof_windows_.reserve(128);
    prof_events_initialized_ = true;
  } catch (...) {
    DestroyProfileEvents();
    throw;
  }
}

void GinGradCommScheduler::DestroyProfileEvents() {
  for (cudaEvent_t ev :
       {prof_anchor_event_, prof_bwd_end_event_, prof_finish_end_event_}) {
    if (ev) cudaEventDestroy(ev);
  }
  prof_anchor_event_ = nullptr;
  prof_bwd_end_event_ = nullptr;
  prof_finish_end_event_ = nullptr;
  for (cudaEvent_t ev : prof_ready_events_) {
    if (ev) cudaEventDestroy(ev);
  }
  for (cudaEvent_t ev : prof_window_mark_events_) {
    if (ev) cudaEventDestroy(ev);
  }
  for (int op = 0; op < kGinProfNumOps; ++op) {
    for (cudaEvent_t ev : prof_op_start_events_[op]) {
      if (ev) cudaEventDestroy(ev);
    }
    for (cudaEvent_t ev : prof_op_end_events_[op]) {
      if (ev) cudaEventDestroy(ev);
    }
  }
  prof_ready_events_.clear();
  prof_window_mark_events_.clear();
  prof_ready_recorded_.clear();
  prof_windows_.clear();
  for (int op = 0; op < kGinProfNumOps; ++op) {
    prof_op_start_events_[op].clear();
    prof_op_end_events_[op].clear();
    prof_op_recorded_[op].clear();
    prof_op_in_proxy_[op].clear();
    prof_op_window_[op].clear();
    prof_op_blocks_[op].clear();
  }
  prof_events_initialized_ = false;
}

void GinGradCommScheduler::ActivateStepProfileLocked(
    cudaStream_t compute_stream, bool record_anchor) {
  if (!prof_events_initialized_) {
    InitProfileEventsLocked();
  }
  // Invalidate any previous step snapshot before overwriting live GPU events.
  last_prof_.valid = false;
  step_prof_active_ = true;
  if (record_anchor && !prof_anchor_recorded_) {
    PADDLE_ENFORCE_GPU_SUCCESS(
        cudaEventRecord(prof_anchor_event_, compute_stream));
    prof_anchor_recorded_ = true;
  }
}

void GinGradCommScheduler::RecordOpProfileStart(int op_idx,
                                                int bucket,
                                                cudaStream_t stream) {
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaEventRecord(prof_op_start_events_[op_idx][bucket], stream));
}

void GinGradCommScheduler::RecordOpProfileEnd(int op_idx,
                                              int bucket,
                                              cudaStream_t stream,
                                              int blocks) {
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaEventRecord(prof_op_end_events_[op_idx][bucket], stream));
  prof_op_recorded_[op_idx][bucket] = 1;
  prof_op_in_proxy_[op_idx][bucket] = prof_in_proxy_ ? 1 : 0;
  prof_op_window_[op_idx][bucket] = prof_current_window_;
  prof_op_blocks_[op_idx][bucket] = blocks;
}

void GinGradCommScheduler::SnapshotProfileLocked(
    double proxy_wait_cpu_ms,
    double wait_owned_gathers_cpu_ms,
    double join_flush_cpu_ms,
    double finish_total_cpu_ms) {
  last_prof_.valid = prof_anchor_recorded_;
  last_prof_.step = step_ + 1;
  last_prof_.window_marks_recorded = window_marks_recorded_;
  last_prof_.bwd_end_recorded = prof_bwd_end_recorded_;
  last_prof_.proxy_wait_cpu_ms = proxy_wait_cpu_ms;
  last_prof_.wait_owned_gathers_cpu_ms = wait_owned_gathers_cpu_ms;
  last_prof_.join_flush_cpu_ms = join_flush_cpu_ms;
  last_prof_.finish_total_cpu_ms = finish_total_cpu_ms;
  last_prof_.ready_recorded = prof_ready_recorded_;
  for (int op = 0; op < kGinProfNumOps; ++op) {
    last_prof_.op_recorded[op] = prof_op_recorded_[op];
    last_prof_.op_in_proxy[op] = prof_op_in_proxy_[op];
    last_prof_.op_window[op] = prof_op_window_[op];
    last_prof_.op_blocks[op] = prof_op_blocks_[op];
  }
  last_prof_.windows = prof_windows_;
}

void GinGradCommScheduler::SetProfiling(bool enabled) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (enabled && state_ == kIdle && !prof_events_initialized_) {
    InitProfileEventsLocked();
  }
  profile_enabled_ = enabled;
}

bool GinGradCommScheduler::IsProfiling() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return profile_enabled_;
}

void GinGradCommScheduler::RecordProfileAnchor() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!profile_enabled_ || state_ != kIdle) return;
  const cudaStream_t compute_stream = ComputeStream(device_id_);
  ActivateStepProfileLocked(compute_stream, /*record_anchor=*/false);
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaEventRecord(prof_anchor_event_, compute_stream));
  prof_anchor_recorded_ = true;
}

void GinGradCommScheduler::RecordProfileBwdEnd() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!step_prof_active_ || !prof_events_initialized_) return;
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaEventRecord(prof_bwd_end_event_, ComputeStream(device_id_)));
  prof_bwd_end_recorded_ = true;
}

GinStepProfile GinGradCommScheduler::GetStepProfile() {
  std::lock_guard<std::mutex> lock(mutex_);
  GinStepProfile out;
  if (!last_prof_.valid || !prof_events_initialized_ || step_prof_active_) {
    return out;
  }

  // Ensure all step events on compute & side streams have completed.
  PADDLE_ENFORCE_GPU_SUCCESS(cudaEventSynchronize(prof_finish_end_event_));

  auto elapsed_from_anchor = [&](cudaEvent_t ev) -> float {
    float ms = 0.f;
    PADDLE_ENFORCE_GPU_SUCCESS(
        cudaEventElapsedTime(&ms, prof_anchor_event_, ev));
    return ms;
  };

  out.valid = true;
  out.step = last_prof_.step;
  const int num_buckets = static_cast<int>(buckets_.size());
  out.num_buckets = num_buckets;
  out.num_dense = static_cast<int>(orders_[kGinDenseBucket].size());
  out.num_expert = static_cast<int>(orders_[kGinExpertBucket].size());
  out.dense_ranks_per_node = groups_[kGinDenseBucket].ranks_per_node;
  out.dense_num_nodes = TotalNumNodes(kGinDenseBucket);
  out.expert_size = out.num_expert > 0 ? TotalSize(kGinExpertBucket) : 0;
  out.window_marks_recorded = last_prof_.window_marks_recorded;
  out.has_bwd_end = last_prof_.bwd_end_recorded;
  if (out.has_bwd_end) {
    out.bwd_end_ms = elapsed_from_anchor(prof_bwd_end_event_);
  }
  out.finish_end_ms = elapsed_from_anchor(prof_finish_end_event_);
  out.proxy_wait_cpu_ms = last_prof_.proxy_wait_cpu_ms;
  out.wait_owned_gathers_cpu_ms = last_prof_.wait_owned_gathers_cpu_ms;
  out.join_flush_cpu_ms = last_prof_.join_flush_cpu_ms;
  out.finish_total_cpu_ms = last_prof_.finish_total_cpu_ms;

  out.buckets.resize(num_buckets);
  for (int b = 0; b < num_buckets; ++b) {
    GinBucketProfile& bp = out.buckets[b];
    const GinBucketDesc& desc = buckets_[b];
    bp.bucket = b;
    bp.kind = desc.kind;
    bp.shard_bytes = desc.shard_numel * kFloatBytes;
    bp.total_bytes = BucketTotalBytes(b);
    const int gidx = gather_index_[b];
    bp.is_2d = (gidx >= 0);
    bp.is_owner = (gidx >= 0 && gather_[gidx].route.is_owner);
    bp.has_ready = (last_prof_.ready_recorded[b] != 0);
    if (bp.has_ready) {
      bp.ready_ms = elapsed_from_anchor(prof_ready_events_[b]);
    }
    for (int op = 0; op < kGinProfNumOps; ++op) {
      if (last_prof_.op_recorded[op][b] != 0) {
        GinOpProfile& opp = bp.ops[op];
        opp.recorded = true;
        opp.start_ms = elapsed_from_anchor(prof_op_start_events_[op][b]);
        opp.end_ms = elapsed_from_anchor(prof_op_end_events_[op][b]);
        opp.in_proxy = (last_prof_.op_in_proxy[op][b] != 0);
        opp.window_id = last_prof_.op_window[op][b];
        opp.blocks = last_prof_.op_blocks[op][b];
      }
    }
  }

  out.windows = last_prof_.windows;
  for (GinWindowProfile& wp : out.windows) {
    if (wp.has_gpu_ms && wp.window_id < kMaxProfWindows) {
      wp.gpu_ms = elapsed_from_anchor(prof_window_mark_events_[wp.window_id]);
    }
  }
  return out;
}
bool GinGradCommScheduler::CheckOpQueueBlocker(OpQueue queue,
                                               int bucket,
                                               Blocker* blocker) const {
  switch (queue.stage) {
    case OpStage::kIntraCopy:
      return BlockedIntraCopy(bucket, blocker);
    case OpStage::kIntraSum:
      return BlockedIntraSum(bucket, blocker);
    case OpStage::kPut:
      return BlockedPut(queue.kind, bucket, blocker);
    case OpStage::kRowSum:
      return BlockedRowSum(queue.kind, bucket, blocker);
    case OpStage::kColPut:
      return BlockedColPut(queue.kind, bucket, blocker);
    case OpStage::kFinalSum:
      return BlockedFinalSum(queue.kind, bucket, blocker);
  }
  return false;
}

// Per op: "released/buckets", the next bucket of the fixed order when it has
// not reached the op, and what each bucket that reached the op but is not
// released waits for (at most kStuckMaxItems per op). Reads the host windows
// only.
std::string GinGradCommScheduler::StuckReportLocked() const {
  struct OpRow {
    OpQueue queue;
    const char* stage_name;
    int position;
    const char* not_reached_text;
  };
  std::vector<OpRow> rows = {
      {{OpStage::kIntraCopy, kGinDenseBucket},
       "intra copy",
       pos_intra_copy_,
       "is not ready yet"},
      {{OpStage::kIntraSum, kGinDenseBucket},
       "intra sum",
       pos_intra_sum_,
       "has not had its intra copy released"},
  };
  for (int kind : {kGinDenseBucket, kGinExpertBucket}) {
    const bool is_mesh = mesh_enabled_[kind];
    rows.push_back({{OpStage::kPut, kind},
                    is_mesh ? "row put" : "put",
                    pos_put_[kind],
                    kind == kGinDenseBucket
                        ? "has not had its intra sum released"
                        : "is not ready yet"});
    if (is_mesh) {
      rows.push_back({{OpStage::kRowSum, kind},
                      "row sum",
                      pos_row_sum_[kind],
                      "has not had its row put released"});
      rows.push_back({{OpStage::kColPut, kind},
                      "col put",
                      pos_col_put_[kind],
                      "has not had its row sum released"});
    }
    rows.push_back({{OpStage::kFinalSum, kind},
                    "final sum",
                    pos_final_sum_[kind],
                    is_mesh ? "has not had its col put released"
                            : "has not had its put released"});
  }

  std::ostringstream text;
  auto append_blocked = [&](const std::vector<int>& items,
                            const auto& bucket_of,
                            const auto& check_fn,
                            const char* ready_msg) {
    const int listed = std::min(static_cast<int>(items.size()), kStuckMaxItems);
    for (int i = 0; i < listed; ++i) {
      Blocker blocker;
      check_fn(items[i], &blocker);
      text << (i == 0 ? ": " : ", ") << "bucket " << bucket_of(items[i]);
      if (blocker.counter == 0) {
        text << ready_msg;
      } else {
        text << " waits for " << CounterName(blocker.counter);
        if (blocker.sender >= 0) {
          text << " (node-local sender " << blocker.sender << ")";
        }
        if (blocker.peer >= 0) {
          text << " of peer group rank " << blocker.peer;
        } else {
          text << " (sum of all senders)";
        }
        text << ": current " << blocker.value << " / target " << blocker.target;
      }
    }
    if (static_cast<int>(items.size()) > listed) {
      text << ", ... " << static_cast<int>(items.size()) - listed << " more";
    }
  };
  bool first_row = true;
  for (const OpRow& row : rows) {
    const int kind = row.queue.kind;
    const std::vector<int>& order = orders_[kind];
    const int num_buckets = static_cast<int>(order.size());
    const int* upstream_pos = UpstreamPosition(row.queue.stage, kind);
    text << (first_row ? "" : "; ") << BucketKindName(kind) << " "
         << row.stage_name << " " << row.position << "/" << num_buckets;
    first_row = false;
    if (row.position >= num_buckets) {
      text << " all released";
      continue;
    }
    std::vector<int> reached_buckets;
    for (int position = row.position; position < num_buckets; ++position) {
      const bool arrived = upstream_pos == nullptr
                               ? ready_[order[position]] != 0
                               : position < *upstream_pos;
      if (arrived) reached_buckets.push_back(order[position]);
    }
    if (reached_buckets.empty() || reached_buckets[0] != order[row.position]) {
      text << ", next bucket " << order[row.position] << " "
           << row.not_reached_text;
    }
    append_blocked(
        reached_buckets,
        [](int bucket) { return bucket; },
        [&](int bucket, Blocker* blocker) {
          CheckOpQueueBlocker(row.queue, bucket, blocker);
        },
        " is ready, queued behind the previous bucket of the order");
  }
  if (!relay_gather_pending_.empty()) {
    text << "; relay gather pending " << relay_gather_pending_.size();
    append_blocked(
        relay_gather_pending_,
        [&](int entry) { return gather_[entry].gather_desc.bucket; },
        [&](int entry, Blocker* blocker) {
          BlockedRelayGather(entry, blocker);
        },
        " is ready");
  }
  return text.str();
}

}  // namespace distributed
}  // namespace paddle
