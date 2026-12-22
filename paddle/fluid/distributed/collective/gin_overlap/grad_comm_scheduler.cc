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
#include <sstream>

#include "glog/logging.h"
#include "paddle/common/errors.h"
#include "paddle/fluid/distributed/collective/gin_overlap/kernels/sum.h"
#include "paddle/fluid/distributed/collective/gin_overlap/rail_validation.h"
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
// slot_bucket_ entries that are not a bucket id.
constexpr int kSlotUnused = -2;
constexpr int kSlotMarkOnly = -1;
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
    default:
      return "?";
  }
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
bool InWindow(
    int64_t offset, int64_t count, int64_t unit, int64_t align, size_t bytes) {
  if (offset < 0 || count < 0 || offset % align != 0) return false;
  if (static_cast<size_t>(offset) > bytes) return false;
  return static_cast<size_t>(count) <=
         (bytes - static_cast<size_t>(offset)) / static_cast<size_t>(unit);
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
  dense_order_ = config.dense_order;
  expert_order_ = config.expert_order;
  credit_intra_offset_ = config.credit_intra_offset;
  credit_inter_offset_ = config.credit_inter_offset;
  credit_expert_offset_ = config.credit_expert_offset;

  // Each order must be a permutation of the bucket ids of its kind.
  position_.assign(num_buckets, -1);
  auto set_positions = [&](const std::vector<int>& order,
                           int kind,
                           int count,
                           const char* name) {
    bool is_permutation = static_cast<int>(order.size()) == count;
    for (int position = 0; is_permutation && position < count; ++position) {
      const int bucket = order[position];
      is_permutation = bucket >= 0 && bucket < num_buckets &&
                       buckets_[bucket].kind == kind && position_[bucket] < 0;
      if (is_permutation) position_[bucket] = position;
    }
    PADDLE_ENFORCE_EQ(is_permutation,
                      true,
                      common::errors::InvalidArgument(
                          "The %s release order is not a permutation of the "
                          "ids of the %d %s buckets.",
                          name,
                          count,
                          name));
  };
  set_positions(dense_order_, kGinDenseBucket, num_dense, "dense");
  set_positions(expert_order_, kGinExpertBucket, num_expert, "expert");
  CheckTables(buckets_, expert_order_);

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
    const bool col_arrive_ok =
        !is_mesh || InWindow(gather_desc.col_arrive_offset,
                             1,
                             kCounterBytes,
                             kCounterBytes,
                             col_groups_[kind].host_bytes);
    PADDLE_ENFORCE_EQ(
        is_new_bucket && gather_desc.owner >= 0 &&
            gather_desc.owner < TotalSize(kind) &&
            InWindow(gather_desc.arrive_offset,
                     1,
                     kCounterBytes,
                     kCounterBytes,
                     groups_[kind].host_bytes) &&
            InWindow(gather_desc.intra_arrive_offset,
                     kMaxRanksPerNode,
                     kCounterBytes,
                     kCounterBytes,
                     groups_[kind].host_bytes) &&
            col_arrive_ok,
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
      entry.route = BuildGinMesh2DGatherRoute(GlobalRank(kind),
                                              mesh_rows_[kind],
                                              mesh_cols_[kind],
                                              group.ranks_per_node,
                                              gather_desc.owner);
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
  published_scale_.assign(num_buckets, 1.f);
  gather_owner_step_.assign(gather_.size(), 0);
  relay_wait_event_.assign(gather_.size(), nullptr);
  // The destructor does not run when the constructor raises, so the streams
  // and events are destroyed here on that path.
  try {
    CreateStreamsAndEvents(config.num_window_marks, config.num_tail_marks);
    slot_bucket_.assign(tail_marks_.size(), kSlotUnused);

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
                                           &event_gather_source_,
                                           &event_gather_put_,
                                           &window_marks_,
                                           &tail_marks_}) {
    for (cudaEvent_t event : *events) {
      if (event) cudaEventDestroy(event);
    }
  }
  DestroyProfileEvents();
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
  phi::distributed::NCCLCommContext* comm_context =
      pg->GetOrCreateCommContext(phi::GPUPlace(device_id_));
  // A window not registered on the communicator keeps its size at 0, so
  // CheckTables() rejects every range in it.
  auto lookup = [&](void* window, size_t* bytes) {
    void* window_base = nullptr;
    comm_context->GetWindowRange(window, &window_base, bytes);
    return static_cast<char*>(window_base);
  };
  group.send = lookup(windows.send_window, &group.send_bytes);
  group.recv = lookup(windows.recv_window, &group.recv_bytes);
  group.host = lookup(windows.host_window, &group.host_bytes);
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
  if (const std::string rail_err =
          ValidateGinGroupRailTopology(kind == kGinExpertBucket,
                                       group.ranks_per_node,
                                       dev_comm_info.gin_rail_only);
      !rail_err.empty()) {
    PADDLE_THROW(common::errors::InvalidArgument("%s", rail_err));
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
  if (kind == kGinExpertBucket) {
    PADDLE_ENFORCE_EQ(
        row_group.ranks_per_node,
        1,
        common::errors::InvalidArgument(
            "Expert mesh2d requires ranks_per_node == 1 on moe_sharding, "
            "but got %d.",
            row_group.ranks_per_node));
  }
  Group& col_group = col_groups_[kind];
  col_group.pg = mesh_config.col_group;
  col_group.windows = mesh_config.col_windows;
  const phi::distributed::NCCLDevCommInfo dev_comm_info =
      mesh_config.col_group->GetDevCommInfo();
  phi::distributed::NCCLCommContext* comm_context =
      mesh_config.col_group->GetOrCreateCommContext(phi::GPUPlace(device_id_));
  auto lookup = [&](void* window, size_t* bytes) {
    void* window_base = nullptr;
    comm_context->GetWindowRange(window, &window_base, bytes);
    return static_cast<char*>(window_base);
  };
  col_group.send =
      lookup(mesh_config.col_windows.send_window, &col_group.send_bytes);
  col_group.recv =
      lookup(mesh_config.col_windows.recv_window, &col_group.recv_bytes);
  col_group.host =
      lookup(mesh_config.col_windows.host_window, &col_group.host_bytes);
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
  col_group.rank = dev_comm_info.rank;
  col_group.ranks_per_node = 1;
  col_group.rank_in_node = 0;
  col_group.num_nodes = dev_comm_info.nranks;
  col_group.node_index = dev_comm_info.rank;

  mesh_enabled_[kind] = true;
  mesh_rows_[kind] = mesh_config.mesh_rows;
  mesh_cols_[kind] = mesh_config.mesh_cols;
  credit_col_offset_[kind] = mesh_config.credit_col_offset;
  if (GlobalRank(kind) == 0) {
    LOG(INFO) << "[gin_overlap] " << name
              << " mesh2d enabled: " << mesh_rows_[kind] << "x"
              << mesh_cols_[kind] << " (row_group size=" << row_group.size
              << ", col_group size=" << col_group.size << ")";
  }
}

void GinGradCommScheduler::CheckTables(
    const std::vector<GinBucketDesc>& buckets,
    const std::vector<int>& expert_order) const {
  const Group& dense = groups_[kGinDenseBucket];
  const Group& expert = groups_[kGinExpertBucket];
  const bool dense_mesh = mesh_enabled_[kGinDenseBucket];
  const bool expert_mesh = mesh_enabled_[kGinExpertBucket];
  const int64_t ranks_per_node = dense.ranks_per_node;
  const int64_t dense_total_nodes = TotalNumNodes(kGinDenseBucket);
  // the first range that lies outside its window or is misaligned
  std::ostringstream bad_range;
  if (!InWindow(credit_intra_offset_,
                kMaxRanksPerNode,
                kCounterBytes,
                kCounterBytes,
                dense.host_bytes) ||
      !InWindow(credit_inter_offset_,
                dense.num_nodes,
                kCounterBytes,
                kCounterBytes,
                dense.host_bytes)) {
    bad_range << "The intra-node / inter-node credit area (sharding group host "
                 "window of "
              << dense.host_bytes << " bytes)";
  } else if (dense_mesh && !InWindow(credit_col_offset_[kGinDenseBucket],
                                     mesh_rows_[kGinDenseBucket],
                                     kCounterBytes,
                                     kCounterBytes,
                                     col_groups_[kGinDenseBucket].host_bytes)) {
    bad_range << "The dense mesh2d col credit area (col_group host window of "
              << col_groups_[kGinDenseBucket].host_bytes << " bytes)";
  } else if (!expert_order.empty() && !InWindow(credit_expert_offset_,
                                                expert.size,
                                                kCounterBytes,
                                                kCounterBytes,
                                                expert.host_bytes)) {
    bad_range << "The expert credit area (moe_sharding group host window of "
              << expert.host_bytes << " bytes)";
  } else if (!expert_order.empty() && expert_mesh &&
             !InWindow(credit_col_offset_[kGinExpertBucket],
                       mesh_rows_[kGinExpertBucket],
                       kCounterBytes,
                       kCounterBytes,
                       col_groups_[kGinExpertBucket].host_bytes)) {
    bad_range << "The expert mesh2d col credit area (col_group host window of "
              << col_groups_[kGinExpertBucket].host_bytes << " bytes)";
  }
  for (size_t bucket = 0; bad_range.tellp() == 0 && bucket < buckets.size();
       ++bucket) {
    const GinBucketDesc& bucket_desc = buckets[bucket];
    const int kind = bucket_desc.kind;
    const bool is_dense = kind == kGinDenseBucket;
    const bool is_mesh = mesh_enabled_[kind];
    const Group& group = is_dense ? dense : expert;
    const int64_t total_size = TotalSize(kind);
    const int64_t numel = bucket_desc.shard_numel;
    const int64_t align = is_dense ? 16 : kFloatBytes;
    // The intra-node sum reads the dense send and intra-node recv ranges as
    // float4, so those are 16-byte aligned and a dense shard is a multiple
    // of 4.
    bool is_valid_layout = numel > 0 && (!is_dense || numel % 4 == 0) &&
                           numel <= INT64_MAX / kFloatBytes / total_size;
    is_valid_layout = is_valid_layout && InWindow(bucket_desc.send_offset,
                                                  numel * total_size,
                                                  kFloatBytes,
                                                  align,
                                                  group.send_bytes);
    is_valid_layout = is_valid_layout && InWindow(bucket_desc.signal_offset,
                                                  1,
                                                  kCounterBytes,
                                                  kCounterBytes,
                                                  group.host_bytes);
    if (is_dense) {
      is_valid_layout = is_valid_layout && InWindow(bucket_desc.arrive_offset,
                                                    kMaxRanksPerNode,
                                                    kCounterBytes,
                                                    kCounterBytes,
                                                    group.host_bytes);
      is_valid_layout =
          is_valid_layout &&
          (bucket_desc.depth[0] < 0 ||
           InWindow(bucket_desc.recv_offset[0],
                    (ranks_per_node - 1) * dense_total_nodes * numel,
                    kFloatBytes,
                    16,
                    group.recv_bytes));
      if (!is_mesh) {
        is_valid_layout =
            is_valid_layout &&
            (bucket_desc.depth[1] < 0 || InWindow(bucket_desc.recv_offset[1],
                                                  dense.num_nodes * numel,
                                                  kFloatBytes,
                                                  kFloatBytes,
                                                  group.recv_bytes));
      } else {
        const Group& col_group = col_groups_[kGinDenseBucket];
        const int64_t R = mesh_rows_[kGinDenseBucket];
        const int64_t C = mesh_cols_[kGinDenseBucket];
        is_valid_layout = is_valid_layout && bucket_desc.row_send_depth >= 1 &&
                          bucket_desc.depth[1] >= 1 &&
                          bucket_desc.col_work_depth >= 1 &&
                          bucket_desc.col_recv_depth >= 1 &&
                          InWindow(bucket_desc.row_send_offset,
                                   C * R * numel,
                                   kFloatBytes,
                                   16,
                                   group.recv_bytes) &&
                          InWindow(bucket_desc.recv_offset[1],
                                   (C - 1) * R * numel,
                                   kFloatBytes,
                                   16,
                                   group.recv_bytes) &&
                          InWindow(bucket_desc.col_work_offset,
                                   R * numel,
                                   kFloatBytes,
                                   16,
                                   col_group.recv_bytes) &&
                          InWindow(bucket_desc.col_recv_offset,
                                   (R - 1) * numel,
                                   kFloatBytes,
                                   16,
                                   col_group.recv_bytes) &&
                          InWindow(bucket_desc.col_signal_offset,
                                   1,
                                   kCounterBytes,
                                   kCounterBytes,
                                   col_group.host_bytes);
      }
    } else {
      if (!is_mesh) {
        is_valid_layout =
            is_valid_layout &&
            (bucket_desc.depth[0] < 0 || InWindow(bucket_desc.recv_offset[0],
                                                  group.size * numel,
                                                  kFloatBytes,
                                                  kFloatBytes,
                                                  group.recv_bytes));
      } else {
        const Group& col_group = col_groups_[kGinExpertBucket];
        const int64_t R = mesh_rows_[kGinExpertBucket];
        const int64_t C = mesh_cols_[kGinExpertBucket];
        is_valid_layout = is_valid_layout && bucket_desc.row_send_depth >= 1 &&
                          bucket_desc.depth[0] >= 1 &&
                          bucket_desc.col_work_depth >= 1 &&
                          bucket_desc.col_recv_depth >= 1 &&
                          InWindow(bucket_desc.row_send_offset,
                                   C * R * numel,
                                   kFloatBytes,
                                   kFloatBytes,
                                   group.recv_bytes) &&
                          InWindow(bucket_desc.recv_offset[0],
                                   (C - 1) * R * numel,
                                   kFloatBytes,
                                   kFloatBytes,
                                   group.recv_bytes) &&
                          InWindow(bucket_desc.col_work_offset,
                                   R * numel,
                                   kFloatBytes,
                                   kFloatBytes,
                                   col_group.recv_bytes) &&
                          InWindow(bucket_desc.col_recv_offset,
                                   (R - 1) * numel,
                                   kFloatBytes,
                                   kFloatBytes,
                                   col_group.recv_bytes) &&
                          InWindow(bucket_desc.col_signal_offset,
                                   1,
                                   kCounterBytes,
                                   kCounterBytes,
                                   col_group.host_bytes);
      }
    }
    if (!is_valid_layout) {
      bad_range << "Bucket " << bucket << " ("
                << (is_dense ? "dense" : "expert") << ", shard of " << numel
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

void GinGradCommScheduler::CreateStreamsAndEvents(int num_window_marks,
                                                  int num_tail_marks) {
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
  CreateEvents(gather_.size(), &event_gather_source_);
  CreateEvents(gather_.size(), &event_gather_put_);
  CreateEvents(num_window_marks, &window_marks_);
  CreateEvents(num_tail_marks, &tail_marks_);
}

const GinGradCommScheduler::Group& GinGradCommScheduler::GroupOf(
    int bucket) const {
  return groups_[buckets_[bucket].kind];
}

int GinGradCommScheduler::TotalSize(int kind) const {
  if (!mesh_enabled_[kind]) return groups_[kind].size;
  return mesh_rows_[kind] * mesh_cols_[kind] * groups_[kind].ranks_per_node;
}

int GinGradCommScheduler::TotalNumNodes(int kind) const {
  if (!mesh_enabled_[kind]) return groups_[kind].num_nodes;
  return mesh_rows_[kind] * mesh_cols_[kind];
}

int GinGradCommScheduler::GlobalRank(int kind) const {
  const Group& row_group = groups_[kind];
  if (!mesh_enabled_[kind]) return row_group.rank;
  const int row = col_groups_[kind].rank;
  const int col = row_group.node_index;
  return (row * mesh_cols_[kind] + col) * row_group.ranks_per_node +
         row_group.rank_in_node;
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

// The Blocked* functions are the remote release conditions; they only read
// counters of this rank's host windows. true = cannot be released yet;
// `blocker` (may be null) receives the counter waited for.

// INTRA_COPY: the intra-node credits from every other rank of the node have
// reached the target, i.e. this bucket's slot in their intra-node segments is
// free.
bool GinGradCommScheduler::BlockedIntraCopy(int bucket,
                                            Blocker* blocker) const {
  const Group& group = groups_[kGinDenseBucket];
  const uint64_t target = CreditTarget(static_cast<int>(dense_order_.size()),
                                       position_[bucket],
                                       buckets_[bucket].depth[0]);
  for (int local_rank = 0; local_rank < group.ranks_per_node; ++local_rank) {
    if (local_rank == group.rank_in_node) continue;
    const uint64_t value =
        HostCounter(group, credit_intra_offset_ + kCounterBytes * local_rank);
    if (value < target) {
      if (blocker) {
        *blocker = Blocker{kCounterIntraCredit,
                           -1,
                           group.node_index * group.ranks_per_node + local_rank,
                           value,
                           target};
      }
      return true;
    }
  }
  return false;
}

// INTRA_SUM: in this bucket's intra-node arrival counters, the counter of
// every other sender of the node has reached this rank's INTRA_COPY count of
// the bucket. The counter of node-local rank `local_rank` has one sender,
// that rank, which adds 1 to it
// per INTRA_COPY of the bucket, i.e. once per step, like this rank's own
// count copy_seq_[bucket]; so after the INTRA_COPY of step s the target is s.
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
  if (mesh_enabled_[kGinDenseBucket]) {
    const int num_dense = static_cast<int>(dense_order_.size());
    const uint64_t rs_target = CreditTarget(
        num_dense, position_[bucket], buckets_[bucket].row_send_depth);
    for (int col = 0; col < group.num_nodes; ++col) {
      if (col == group.node_index) continue;
      const uint64_t value =
          HostCounter(group, credit_inter_offset_ + kCounterBytes * col);
      if (value < rs_target) {
        if (blocker) {
          *blocker = Blocker{kCounterRowCredit,
                             -1,
                             col * group.ranks_per_node + group.rank_in_node,
                             value,
                             rs_target};
        }
        return true;
      }
    }
    const uint64_t local_row_sum =
        static_cast<uint64_t>(step_) * num_dense + pos_dense_row_sum_;
    if (local_row_sum < rs_target) {
      if (blocker) {
        *blocker =
            Blocker{kCounterLocalRowSum, -1, -1, local_row_sum, rs_target};
      }
      return true;
    }
  }
  return false;
}

bool GinGradCommScheduler::BlockedExpertPrep(int bucket,
                                             Blocker* blocker) const {
  const Group& group = groups_[kGinExpertBucket];
  const int num_expert = static_cast<int>(expert_order_.size());
  const uint64_t rs_target = CreditTarget(
      num_expert, position_[bucket], buckets_[bucket].row_send_depth);
  for (int col = 0; col < group.size; ++col) {
    if (col == group.rank) continue;
    const uint64_t value =
        HostCounter(group, credit_expert_offset_ + kCounterBytes * col);
    if (value < rs_target) {
      if (blocker) {
        *blocker = Blocker{kCounterRowCredit, -1, col, value, rs_target};
      }
      return true;
    }
  }
  const uint64_t local_row_sum =
      static_cast<uint64_t>(step_) * num_expert + pos_expert_row_sum_;
  if (local_row_sum < rs_target) {
    if (blocker) {
      *blocker = Blocker{kCounterLocalRowSum, -1, -1, local_row_sum, rs_target};
    }
    return true;
  }
  return false;
}

// Dense PUT (or mesh2d ROW_PUT): the inter-node / row credits from every other
// node / row peer have reached the target.
bool GinGradCommScheduler::BlockedDensePut(int bucket, Blocker* blocker) const {
  const Group& group = groups_[kGinDenseBucket];
  const uint64_t target = CreditTarget(static_cast<int>(dense_order_.size()),
                                       position_[bucket],
                                       buckets_[bucket].depth[1]);
  const int counter_kind =
      mesh_enabled_[kGinDenseBucket] ? kCounterRowCredit : kCounterInterCredit;
  for (int node = 0; node < group.num_nodes; ++node) {
    if (node == group.node_index) continue;
    const uint64_t value =
        HostCounter(group, credit_inter_offset_ + kCounterBytes * node);
    if (value < target) {
      if (blocker) {
        *blocker = Blocker{counter_kind,
                           -1,
                           node * group.ranks_per_node + group.rank_in_node,
                           value,
                           target};
      }
      return true;
    }
  }
  return false;
}

// Expert PUT (or mesh2d ROW_PUT): the expert / row credits from every other
// rank of the expert group / expert row_group have reached the target.
bool GinGradCommScheduler::BlockedExpertPut(int bucket,
                                            Blocker* blocker) const {
  const Group& group = groups_[kGinExpertBucket];
  const uint64_t target = CreditTarget(static_cast<int>(expert_order_.size()),
                                       position_[bucket],
                                       buckets_[bucket].depth[0]);
  const int counter_kind = mesh_enabled_[kGinExpertBucket]
                               ? kCounterRowCredit
                               : kCounterExpertCredit;
  for (int group_rank = 0; group_rank < group.size; ++group_rank) {
    if (group_rank == group.rank) continue;
    const uint64_t value =
        HostCounter(group, credit_expert_offset_ + kCounterBytes * group_rank);
    if (value < target) {
      if (blocker)
        *blocker = Blocker{counter_kind, -1, group_rank, value, target};
      return true;
    }
  }
  return false;
}

bool GinGradCommScheduler::BlockedRowSum(int kind,
                                         int bucket,
                                         Blocker* blocker) const {
  const Group& row_group = groups_[kind];
  const uint64_t signal_val =
      HostCounter(row_group, buckets_[bucket].signal_offset);
  if (signal_val < targets_[bucket]) {
    if (blocker) {
      *blocker =
          Blocker{kCounterRowSignal, -1, -1, signal_val, targets_[bucket]};
    }
    return true;
  }
  const Group& col_group = col_groups_[kind];
  const int num_kind = static_cast<int>(
      (kind == kGinDenseBucket ? dense_order_ : expert_order_).size());
  const uint64_t cw_target = CreditTarget(
      num_kind, position_[bucket], buckets_[bucket].col_work_depth);
  for (int row = 0; row < col_group.size; ++row) {
    if (row == col_group.rank) continue;
    const uint64_t value =
        HostCounter(col_group, credit_col_offset_[kind] + kCounterBytes * row);
    if (value < cw_target) {
      if (blocker) {
        *blocker = Blocker{kCounterColCredit, -1, row, value, cw_target};
      }
      return true;
    }
  }
  const int pos_final =
      kind == kGinDenseBucket ? pos_dense_final_sum_ : pos_expert_final_sum_;
  const uint64_t local_final_sum =
      static_cast<uint64_t>(step_) * num_kind + pos_final;
  if (local_final_sum < cw_target) {
    if (blocker) {
      *blocker =
          Blocker{kCounterLocalFinalSum, -1, -1, local_final_sum, cw_target};
    }
    return true;
  }
  return false;
}

bool GinGradCommScheduler::BlockedColPut(int kind,
                                         int bucket,
                                         Blocker* blocker) const {
  const Group& col_group = col_groups_[kind];
  const int num_kind = static_cast<int>(
      (kind == kGinDenseBucket ? dense_order_ : expert_order_).size());
  const uint64_t target = CreditTarget(
      num_kind, position_[bucket], buckets_[bucket].col_recv_depth);
  for (int row = 0; row < col_group.size; ++row) {
    if (row == col_group.rank) continue;
    const uint64_t value =
        HostCounter(col_group, credit_col_offset_[kind] + kCounterBytes * row);
    if (value < target) {
      if (blocker) {
        *blocker = Blocker{kCounterColCredit, -1, row, value, target};
      }
      return true;
    }
  }
  return false;
}

// FINAL_SUM: the bucket's signal counter has reached the number of puts this
// rank issued for it (the ranks are symmetric), i.e. the puts of all other
// ranks have arrived.
bool GinGradCommScheduler::BlockedDenseFinalSum(int bucket,
                                                Blocker* blocker) const {
  if (mesh_enabled_[kGinDenseBucket]) {
    const uint64_t value = HostCounter(col_groups_[kGinDenseBucket],
                                       buckets_[bucket].col_signal_offset);
    if (value >= col_targets_[bucket]) return false;
    if (blocker) {
      *blocker =
          Blocker{kCounterColSignal, -1, -1, value, col_targets_[bucket]};
    }
    return true;
  }
  const uint64_t value =
      HostCounter(groups_[kGinDenseBucket], buckets_[bucket].signal_offset);
  if (value >= targets_[bucket]) return false;
  if (blocker) {
    *blocker = Blocker{kCounterInterSignal, -1, -1, value, targets_[bucket]};
  }
  return true;
}

bool GinGradCommScheduler::BlockedExpertFinalSum(int bucket,
                                                 Blocker* blocker) const {
  if (mesh_enabled_[kGinExpertBucket]) {
    const uint64_t value = HostCounter(col_groups_[kGinExpertBucket],
                                       buckets_[bucket].col_signal_offset);
    if (value >= col_targets_[bucket]) return false;
    if (blocker) {
      *blocker =
          Blocker{kCounterColSignal, -1, -1, value, col_targets_[bucket]};
    }
    return true;
  }
  const uint64_t value =
      HostCounter(groups_[kGinExpertBucket], buckets_[bucket].signal_offset);
  if (value >= targets_[bucket]) return false;
  if (blocker) {
    *blocker = Blocker{kCounterExpertSignal, -1, -1, value, targets_[bucket]};
  }
  return true;
}

// The Submit* functions submit one op of one bucket; the remote conditions
// were checked before. Work waits only on current_mark_ and local events.

// INTRA_COPY (stream_intra_copy_): wait on the mark -> this rank's blocks of
// column `local_rank` go to row `row` of the intra-node segment of node-local
// rank `local_rank` -> this rank's arrival counter of the bucket on
// `local_rank` is incremented by 1 (after
// the copies, same stream) -> record the event. Nothing is submitted with one
// rank per node.
void GinGradCommScheduler::SubmitIntraCopy(int bucket) {
  const Group& group = groups_[kGinDenseBucket];
  const GinBucketDesc& bucket_desc = buckets_[bucket];
  const int ranks_per_node = group.ranks_per_node;
  const int num_nodes = TotalNumNodes(kGinDenseBucket);
  const int rank_in_node = group.rank_in_node;
  if (ranks_per_node < 2) return;
  const int64_t block_bytes = bucket_desc.shard_numel * kFloatBytes;
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaStreamWaitEvent(stream_intra_copy_, current_mark_, 0));
  if (step_prof_active_) {
    RecordOpProfileStart(kGinProfIntraCopy, bucket, stream_intra_copy_);
  }
  std::vector<CopyToPeersArgs> copies;
  std::vector<IncrementPeerCounterArgs> arrivals;
  copies.reserve(static_cast<size_t>(ranks_per_node - 1) * num_nodes);
  arrivals.reserve(static_cast<size_t>(ranks_per_node - 1));
  for (int local_rank = 0; local_rank < ranks_per_node; ++local_rank) {
    if (local_rank == rank_in_node) continue;
    const int peer = group.node_index * ranks_per_node + local_rank;
    // this rank's row on receiver local_rank
    const int row = local_rank > rank_in_node ? rank_in_node : rank_in_node - 1;
    for (int node = 0; node < num_nodes; ++node) {
      CopyToPeersArgs copy;
      copy.src_window = group.windows.send_window;
      copy.src_offset = static_cast<size_t>(
          bucket_desc.send_offset +
          (static_cast<int64_t>(node) * ranks_per_node + local_rank) *
              block_bytes);
      copy.dst_window = group.windows.recv_window;
      copy.dst_offset = static_cast<size_t>(
          bucket_desc.recv_offset[0] +
          (static_cast<int64_t>(row) * num_nodes + node) * block_bytes);
      copy.peer = peer;
      copy.bytes = static_cast<size_t>(block_bytes);
      copies.push_back(copy);
    }
    IncrementPeerCounterArgs arrival;
    arrival.peer = peer;
    arrival.counter_window = group.windows.host_window;
    arrival.counter_offset = static_cast<size_t>(bucket_desc.arrive_offset +
                                                 kCounterBytes * rank_in_node);
    arrivals.push_back(arrival);
  }
  group.pg->CopyToPeers(copies, stream_intra_copy_);
  group.pg->IncrementPeerCounter(arrivals, stream_intra_copy_);
  if (step_prof_active_) {
    RecordOpProfileEnd(kGinProfIntraCopy, bucket, stream_intra_copy_);
  }
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaEventRecord(event_intra_copy_[bucket], stream_intra_copy_));
}

// INTRA_SUM (stream_intra_sum_): wait on the mark -> in direct mode, each
// block of this rank's column becomes the sum over the node in place; in
// mesh2d mode, writes the column-major [C][R][shard] sums into row_send -> an
// intra-node credit goes to every other rank of the node -> record the event.
void GinGradCommScheduler::SubmitIntraSum(int bucket) {
  const Group& group = groups_[kGinDenseBucket];
  const GinBucketDesc& bucket_desc = buckets_[bucket];
  const int ranks_per_node = group.ranks_per_node;
  const int rank_in_node = group.rank_in_node;
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaStreamWaitEvent(stream_intra_sum_, current_mark_, 0));
  if (mesh_enabled_[kGinDenseBucket] && bucket_desc.row_send_depth > 0 &&
      position_[bucket] >= bucket_desc.row_send_depth) {
    const int prev =
        dense_order_[position_[bucket] - bucket_desc.row_send_depth];
    PADDLE_ENFORCE_GPU_SUCCESS(
        cudaStreamWaitEvent(stream_intra_sum_, event_put_[prev], 0));
    PADDLE_ENFORCE_GPU_SUCCESS(
        cudaStreamWaitEvent(stream_intra_sum_, event_row_sum_[prev], 0));
  }
  if (step_prof_active_) {
    RecordOpProfileStart(kGinProfIntraSum, bucket, stream_intra_sum_);
  }
  if (mesh_enabled_[kGinDenseBucket]) {
    PADDLE_ENFORCE_GPU_SUCCESS(LaunchMeshIntraSum(
        reinterpret_cast<float*>(group.recv + bucket_desc.row_send_offset),
        reinterpret_cast<const float*>(group.send + bucket_desc.send_offset),
        ranks_per_node > 1 ? reinterpret_cast<const float*>(
                                 group.recv + bucket_desc.recv_offset[0])
                           : nullptr,
        static_cast<size_t>(bucket_desc.shard_numel),
        ranks_per_node,
        mesh_rows_[kGinDenseBucket],
        mesh_cols_[kGinDenseBucket],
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
  if (ranks_per_node > 1) {
    std::vector<IncrementPeerCounterArgs> credits;
    credits.reserve(static_cast<size_t>(ranks_per_node - 1));
    for (int local_rank = 0; local_rank < ranks_per_node; ++local_rank) {
      if (local_rank == rank_in_node) continue;
      IncrementPeerCounterArgs credit;
      credit.peer = group.node_index * ranks_per_node + local_rank;
      credit.counter_window = group.windows.host_window;
      credit.counter_offset = static_cast<size_t>(credit_intra_offset_ +
                                                  kCounterBytes * rank_in_node);
      credits.push_back(credit);
    }
    group.pg->IncrementPeerCounter(credits, stream_intra_sum_);
  }
  if (step_prof_active_) {
    RecordOpProfileEnd(
        kGinProfIntraSum, bucket, stream_intra_sum_, intra_sum_blocks_);
  }
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaEventRecord(event_intra_sum_[bucket], stream_intra_sum_));
}

// Expert mesh2d PREP (stream_intra_sum_): transposes expert_send [R][C][shard]
// into column-major expert_row_send [C][R][shard] for single-Put ROW_PUT.
void GinGradCommScheduler::SubmitExpertPrep(int bucket) {
  const Group& group = groups_[kGinExpertBucket];
  const GinBucketDesc& bucket_desc = buckets_[bucket];
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaStreamWaitEvent(stream_intra_sum_, current_mark_, 0));
  if (bucket_desc.row_send_depth > 0 &&
      position_[bucket] >= bucket_desc.row_send_depth) {
    const int prev =
        expert_order_[position_[bucket] - bucket_desc.row_send_depth];
    PADDLE_ENFORCE_GPU_SUCCESS(
        cudaStreamWaitEvent(stream_intra_sum_, event_put_[prev], 0));
    PADDLE_ENFORCE_GPU_SUCCESS(
        cudaStreamWaitEvent(stream_intra_sum_, event_row_sum_[prev], 0));
  }
  if (step_prof_active_) {
    RecordOpProfileStart(kGinProfIntraSum, bucket, stream_intra_sum_);
  }
  PADDLE_ENFORCE_GPU_SUCCESS(LaunchMeshIntraSum(
      reinterpret_cast<float*>(group.recv + bucket_desc.row_send_offset),
      reinterpret_cast<const float*>(group.send + bucket_desc.send_offset),
      nullptr,
      static_cast<size_t>(bucket_desc.shard_numel),
      /*ranks_per_node=*/1,
      mesh_rows_[kGinExpertBucket],
      mesh_cols_[kGinExpertBucket],
      /*rank_in_node=*/0,
      intra_sum_blocks_,
      stream_intra_sum_));
  if (step_prof_active_) {
    RecordOpProfileEnd(
        kGinProfIntraSum, bucket, stream_intra_sum_, intra_sum_blocks_);
  }
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaEventRecord(event_intra_sum_[bucket], stream_intra_sum_));
}

// Mesh2D ROW_PUT (stream_put_): sends one contiguous R * shard_numel block per
// row peer col' != col from row_send into peer's row_recv via row_group.
int GinGradCommScheduler::SubmitMeshRowPut(int kind, int bucket) {
  const Group& row_group = groups_[kind];
  const GinBucketDesc& bucket_desc = buckets_[bucket];
  const int R = mesh_rows_[kind];
  const int C = mesh_cols_[kind];
  const int L = row_group.ranks_per_node;
  const int col = row_group.node_index;
  const int local = row_group.rank_in_node;
  const int64_t row_block_bytes =
      static_cast<int64_t>(R) * bucket_desc.shard_numel * kFloatBytes;
  const int64_t row_recv_offset = kind == kGinDenseBucket
                                      ? bucket_desc.recv_offset[1]
                                      : bucket_desc.recv_offset[0];
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaStreamWaitEvent(stream_put_, event_intra_sum_[bucket], 0));
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaStreamWaitEvent(stream_put_, current_mark_, 0));
  if (step_prof_active_) {
    RecordOpProfileStart(kGinProfPut, bucket, stream_put_);
  }
  std::vector<PutArgs> puts;
  puts.reserve(static_cast<size_t>(C - 1));
  for (int peer_index = 0; peer_index < C - 1; ++peer_index) {
    const int peer_col = (col + 1 + peer_index) % C;
    const int sender_row_in_peer = col - (col > peer_col ? 1 : 0);
    PutArgs put;
    put.src_window = row_group.windows.recv_window;
    put.src_offset = static_cast<size_t>(bucket_desc.row_send_offset +
                                         peer_col * row_block_bytes);
    put.dst_window = row_group.windows.recv_window;
    put.dst_offset = static_cast<size_t>(row_recv_offset +
                                         sender_row_in_peer * row_block_bytes);
    put.bytes = static_cast<size_t>(row_block_bytes);
    put.peer = peer_col * L + local;
    put.counter_window = row_group.windows.host_window;
    put.counter_offset = static_cast<size_t>(bucket_desc.signal_offset);
    puts.push_back(put);
  }
  // Spread consecutive bucket puts across all GIN contexts.
  row_group.pg->Put(puts, stream_put_, 0, position_[bucket]);
  if (step_prof_active_) {
    RecordOpProfileEnd(kGinProfPut, bucket, stream_put_);
  }
  PADDLE_ENFORCE_GPU_SUCCESS(cudaEventRecord(event_put_[bucket], stream_put_));
  return C - 1;
}

// Mesh2D ROW_SUM (stream_final_sum_): sums local row_send[col] + (C - 1)
// received row blocks into col_work [R][shard_numel], then returns row_credit
// to all (C - 1) row peers. Shares stream_final_sum_ with FINAL_SUM so the
// two sum kernels never contend for SMs concurrently during backward; all
// remote waits happen on the CPU before submission, and event_row_sum_[prev]
// is recorded earlier on stream_final_sum_ than any col_work wrap wait on
// event_col_put_[prev] / event_final_sum_[prev], keeping the stream DAG
// strictly acyclic.
void GinGradCommScheduler::SubmitMeshRowSum(int kind, int bucket) {
  const Group& row_group = groups_[kind];
  const Group& col_group = col_groups_[kind];
  const GinBucketDesc& bucket_desc = buckets_[bucket];
  const int R = mesh_rows_[kind];
  const int C = mesh_cols_[kind];
  const int L = row_group.ranks_per_node;
  const int col = row_group.node_index;
  const int local = row_group.rank_in_node;
  const int64_t row_block_numel =
      static_cast<int64_t>(R) * bucket_desc.shard_numel;
  const int64_t row_block_bytes = row_block_numel * kFloatBytes;
  const int64_t row_recv_offset = kind == kGinDenseBucket
                                      ? bucket_desc.recv_offset[1]
                                      : bucket_desc.recv_offset[0];
  const int64_t credit_row_base =
      kind == kGinDenseBucket ? credit_inter_offset_ : credit_expert_offset_;
  const auto& order = kind == kGinDenseBucket ? dense_order_ : expert_order_;
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaStreamWaitEvent(stream_final_sum_, event_intra_sum_[bucket], 0));
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaStreamWaitEvent(stream_final_sum_, current_mark_, 0));
  if (bucket_desc.col_work_depth > 0 &&
      position_[bucket] >= bucket_desc.col_work_depth) {
    const int prev = order[position_[bucket] - bucket_desc.col_work_depth];
    PADDLE_ENFORCE_GPU_SUCCESS(
        cudaStreamWaitEvent(stream_final_sum_, event_col_put_[prev], 0));
    PADDLE_ENFORCE_GPU_SUCCESS(
        cudaStreamWaitEvent(stream_final_sum_, event_final_sum_[prev], 0));
  }
  if (step_prof_active_) {
    RecordOpProfileStart(kGinProfRowSum, bucket, stream_final_sum_);
  }
  PADDLE_ENFORCE_GPU_SUCCESS(LaunchMeshRowSum(
      reinterpret_cast<float*>(col_group.recv + bucket_desc.col_work_offset),
      reinterpret_cast<const float*>(
          row_group.recv + bucket_desc.row_send_offset + col * row_block_bytes),
      reinterpret_cast<const float*>(row_group.recv + row_recv_offset),
      static_cast<size_t>(row_block_numel),
      C,
      col,
      final_sum_blocks_,
      stream_final_sum_));
  std::vector<IncrementPeerCounterArgs> credits;
  credits.reserve(static_cast<size_t>(C - 1));
  for (int peer_col = 0; peer_col < C; ++peer_col) {
    if (peer_col == col) continue;
    IncrementPeerCounterArgs credit;
    credit.peer = peer_col * L + local;
    credit.counter_window = row_group.windows.host_window;
    credit.counter_offset =
        static_cast<size_t>(credit_row_base + kCounterBytes * col);
    credits.push_back(credit);
  }
  row_group.pg->IncrementPeerCounter(credits, stream_final_sum_);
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
  const int R = mesh_rows_[kind];
  const int row = col_group.rank;
  const int64_t block_bytes = bucket_desc.shard_numel * kFloatBytes;
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaStreamWaitEvent(stream_col_put_, event_row_sum_[bucket], 0));
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaStreamWaitEvent(stream_col_put_, current_mark_, 0));
  if (step_prof_active_) {
    RecordOpProfileStart(kGinProfColPut, bucket, stream_col_put_);
  }
  std::vector<PutArgs> puts;
  puts.reserve(static_cast<size_t>(R - 1));
  for (int peer_index = 0; peer_index < R - 1; ++peer_index) {
    const int peer_row = (row + 1 + peer_index) % R;
    const int sender_row_in_peer = row - (row > peer_row ? 1 : 0);
    PutArgs put;
    put.src_window = col_group.windows.recv_window;
    put.src_offset = static_cast<size_t>(bucket_desc.col_work_offset +
                                         peer_row * block_bytes);
    put.dst_window = col_group.windows.recv_window;
    put.dst_offset = static_cast<size_t>(bucket_desc.col_recv_offset +
                                         sender_row_in_peer * block_bytes);
    put.bytes = static_cast<size_t>(block_bytes);
    put.peer = peer_row;
    put.counter_window = col_group.windows.host_window;
    put.counter_offset = static_cast<size_t>(bucket_desc.col_signal_offset);
    puts.push_back(put);
  }
  // Spread consecutive bucket puts across all GIN contexts.
  col_group.pg->Put(puts, stream_col_put_, 0, position_[bucket]);
  if (step_prof_active_) {
    RecordOpProfileEnd(kGinProfColPut, bucket, stream_col_put_);
  }
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaEventRecord(event_col_put_[bucket], stream_col_put_));
  return R - 1;
}

// Mesh2D FINAL_SUM (stream_final_sum_): sums local col_work[row] + (R - 1)
// received col shards with scale, writes directly to this rank's final shard
// in grad_storage, and returns col_credit to all (R - 1) col peers.
void GinGradCommScheduler::SubmitMeshFinalSum(int kind, int bucket) {
  const Group& row_group = groups_[kind];
  const Group& col_group = col_groups_[kind];
  const GinBucketDesc& bucket_desc = buckets_[bucket];
  const int R = mesh_rows_[kind];
  const int row = col_group.rank;
  const int64_t block_bytes = bucket_desc.shard_numel * kFloatBytes;
  const int64_t my_global_rank = GlobalRank(kind);
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaStreamWaitEvent(stream_final_sum_, event_row_sum_[bucket], 0));
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaStreamWaitEvent(stream_final_sum_, current_mark_, 0));
  if (step_prof_active_) {
    RecordOpProfileStart(kGinProfFinalSum, bucket, stream_final_sum_);
  }
  PADDLE_ENFORCE_GPU_SUCCESS(LaunchMeshFinalSum(
      reinterpret_cast<float*>(row_group.send + bucket_desc.send_offset +
                               my_global_rank * block_bytes),
      reinterpret_cast<const float*>(
          col_group.recv + bucket_desc.col_work_offset + row * block_bytes),
      reinterpret_cast<const float*>(col_group.recv +
                                     bucket_desc.col_recv_offset),
      static_cast<size_t>(bucket_desc.shard_numel),
      R,
      row,
      scale_[bucket],
      final_sum_blocks_,
      stream_final_sum_));
  std::vector<IncrementPeerCounterArgs> credits;
  credits.reserve(static_cast<size_t>(R - 1));
  for (int peer_row = 0; peer_row < R; ++peer_row) {
    if (peer_row == row) continue;
    IncrementPeerCounterArgs credit;
    credit.peer = peer_row;
    credit.counter_window = col_group.windows.host_window;
    credit.counter_offset =
        static_cast<size_t>(credit_col_offset_[kind] + kCounterBytes * row);
    credits.push_back(credit);
  }
  col_group.pg->IncrementPeerCounter(credits, stream_final_sum_);
  if (step_prof_active_) {
    RecordOpProfileEnd(
        kGinProfFinalSum, bucket, stream_final_sum_, final_sum_blocks_);
  }
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaEventRecord(event_final_sum_[bucket], stream_final_sum_));
}

// Dense PUT (stream_put_): wait on the bucket's INTRA_SUM event and on the
// mark -> block peer_node of this column goes to the rank with the same
// rank_in_node on node peer_node, into row node_index of its inter-node
// segment, incrementing its signal counter of the bucket -> record the event.
// Returns how much the peers' signal counters grow.
int GinGradCommScheduler::SubmitDensePut(int bucket) {
  if (mesh_enabled_[kGinDenseBucket]) {
    return SubmitMeshRowPut(kGinDenseBucket, bucket);
  }
  const Group& group = groups_[kGinDenseBucket];
  const GinBucketDesc& bucket_desc = buckets_[bucket];
  const int ranks_per_node = group.ranks_per_node;
  const int num_nodes = group.num_nodes;
  const int64_t block_bytes = bucket_desc.shard_numel * kFloatBytes;
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaStreamWaitEvent(stream_put_, event_intra_sum_[bucket], 0));
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaStreamWaitEvent(stream_put_, current_mark_, 0));
  if (step_prof_active_) {
    RecordOpProfileStart(kGinProfPut, bucket, stream_put_);
  }
  int num_signals = 0;
  if (num_nodes > 1) {
    std::vector<PutArgs> puts;
    puts.reserve(static_cast<size_t>(num_nodes - 1));
    for (int peer_index = 0; peer_index < num_nodes - 1; ++peer_index) {
      const int peer_node = (group.node_index + 1 + peer_index) % num_nodes;
      PutArgs put;
      put.src_window = group.windows.send_window;
      put.src_offset = static_cast<size_t>(
          bucket_desc.send_offset +
          (static_cast<int64_t>(peer_node) * ranks_per_node +
           group.rank_in_node) *
              block_bytes);
      put.dst_window = group.windows.recv_window;
      put.dst_offset = static_cast<size_t>(bucket_desc.recv_offset[1] +
                                           group.node_index * block_bytes);
      put.bytes = static_cast<size_t>(block_bytes);
      put.peer = peer_node * ranks_per_node + group.rank_in_node;
      put.counter_window = group.windows.host_window;
      put.counter_offset = static_cast<size_t>(bucket_desc.signal_offset);
      puts.push_back(put);
    }
    // Spread consecutive bucket puts across all GIN contexts.
    group.pg->Put(puts, stream_put_, 0, position_[bucket]);
    num_signals = num_nodes - 1;
  }
  if (step_prof_active_) {
    RecordOpProfileEnd(kGinProfPut, bucket, stream_put_);
  }
  PADDLE_ENFORCE_GPU_SUCCESS(cudaEventRecord(event_put_[bucket], stream_put_));
  return num_signals;
}

// Expert PUT (stream_put_): wait on the mark -> this rank's block for group
// rank `peer` goes to row `rank` of the peer's expert segment, incrementing its
// signal counter of the bucket -> record the event. Returns how much the peers'
// signal counters grow.
int GinGradCommScheduler::SubmitExpertPut(int bucket) {
  if (mesh_enabled_[kGinExpertBucket]) {
    return SubmitMeshRowPut(kGinExpertBucket, bucket);
  }
  const Group& group = groups_[kGinExpertBucket];
  const GinBucketDesc& bucket_desc = buckets_[bucket];
  const int64_t block_bytes = bucket_desc.shard_numel * kFloatBytes;
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaStreamWaitEvent(stream_put_, current_mark_, 0));
  if (step_prof_active_) {
    RecordOpProfileStart(kGinProfPut, bucket, stream_put_);
  }
  int num_signals = 0;
  if (group.size > 1) {
    std::vector<PutArgs> puts;
    puts.reserve(static_cast<size_t>(group.size - 1));
    for (int peer_index = 0; peer_index < group.size - 1; ++peer_index) {
      const int peer = (group.rank + 1 + peer_index) % group.size;
      PutArgs put;
      put.src_window = group.windows.send_window;
      put.src_offset =
          static_cast<size_t>(bucket_desc.send_offset + peer * block_bytes);
      put.dst_window = group.windows.recv_window;
      put.dst_offset = static_cast<size_t>(bucket_desc.recv_offset[0] +
                                           group.rank * block_bytes);
      put.bytes = static_cast<size_t>(block_bytes);
      put.peer = peer;
      put.counter_window = group.windows.host_window;
      put.counter_offset = static_cast<size_t>(bucket_desc.signal_offset);
      puts.push_back(put);
    }
    // Spread consecutive bucket puts across all GIN contexts.
    group.pg->Put(puts, stream_put_, 0, position_[bucket]);
    num_signals = group.size - 1;
  }
  if (step_prof_active_) {
    RecordOpProfileEnd(kGinProfPut, bucket, stream_put_);
  }
  PADDLE_ENFORCE_GPU_SUCCESS(cudaEventRecord(event_put_[bucket], stream_put_));
  return num_signals;
}

// Dense FINAL_SUM (stream_final_sum_): wait on the bucket's INTRA_SUM event
// and on the mark -> this rank's shard = sum over nodes of the partial sums *
// scale -> an inter-node credit goes to the ranks with the same rank_in_node
// on the other nodes -> record the event.
void GinGradCommScheduler::SubmitDenseFinalSum(int bucket) {
  if (mesh_enabled_[kGinDenseBucket]) {
    SubmitMeshFinalSum(kGinDenseBucket, bucket);
    return;
  }
  const Group& group = groups_[kGinDenseBucket];
  const GinBucketDesc& bucket_desc = buckets_[bucket];
  const int64_t block_bytes = bucket_desc.shard_numel * kFloatBytes;
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaStreamWaitEvent(stream_final_sum_, event_intra_sum_[bucket], 0));
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaStreamWaitEvent(stream_final_sum_, current_mark_, 0));
  if (step_prof_active_) {
    RecordOpProfileStart(kGinProfFinalSum, bucket, stream_final_sum_);
  }
  const int64_t shard_index =
      static_cast<int64_t>(group.node_index) * group.ranks_per_node +
      group.rank_in_node;
  PADDLE_ENFORCE_GPU_SUCCESS(LaunchFinalSum(
      reinterpret_cast<float*>(group.send + bucket_desc.send_offset +
                               shard_index * block_bytes),
      reinterpret_cast<const float*>(group.recv + bucket_desc.recv_offset[1]),
      static_cast<size_t>(bucket_desc.shard_numel),
      group.num_nodes,
      group.node_index,
      scale_[bucket],
      final_sum_blocks_,
      stream_final_sum_));
  if (group.num_nodes > 1) {
    std::vector<IncrementPeerCounterArgs> credits;
    credits.reserve(static_cast<size_t>(group.num_nodes - 1));
    for (int node = 0; node < group.num_nodes; ++node) {
      if (node == group.node_index) continue;
      IncrementPeerCounterArgs credit;
      credit.peer = node * group.ranks_per_node + group.rank_in_node;
      credit.counter_window = group.windows.host_window;
      credit.counter_offset = static_cast<size_t>(
          credit_inter_offset_ + kCounterBytes * group.node_index);
      credits.push_back(credit);
    }
    group.pg->IncrementPeerCounter(credits, stream_final_sum_);
  }
  if (step_prof_active_) {
    RecordOpProfileEnd(
        kGinProfFinalSum, bucket, stream_final_sum_, final_sum_blocks_);
  }
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaEventRecord(event_final_sum_[bucket], stream_final_sum_));
}

// Expert FINAL_SUM (stream_final_sum_): wait on the mark -> this rank's shard
// = sum over the expert group * scale -> an expert credit goes to every other
// rank of the group -> record the event.
void GinGradCommScheduler::SubmitExpertFinalSum(int bucket) {
  if (mesh_enabled_[kGinExpertBucket]) {
    SubmitMeshFinalSum(kGinExpertBucket, bucket);
    return;
  }
  const Group& group = groups_[kGinExpertBucket];
  const GinBucketDesc& bucket_desc = buckets_[bucket];
  const int64_t block_bytes = bucket_desc.shard_numel * kFloatBytes;
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaStreamWaitEvent(stream_final_sum_, current_mark_, 0));
  if (step_prof_active_) {
    RecordOpProfileStart(kGinProfFinalSum, bucket, stream_final_sum_);
  }
  PADDLE_ENFORCE_GPU_SUCCESS(LaunchFinalSum(
      reinterpret_cast<float*>(group.send + bucket_desc.send_offset +
                               group.rank * block_bytes),
      reinterpret_cast<const float*>(group.recv + bucket_desc.recv_offset[0]),
      static_cast<size_t>(bucket_desc.shard_numel),
      group.size,
      group.rank,
      scale_[bucket],
      final_sum_blocks_,
      stream_final_sum_));
  if (group.size > 1) {
    std::vector<IncrementPeerCounterArgs> credits;
    credits.reserve(static_cast<size_t>(group.size - 1));
    for (int group_rank = 0; group_rank < group.size; ++group_rank) {
      if (group_rank == group.rank) continue;
      IncrementPeerCounterArgs credit;
      credit.peer = group_rank;
      credit.counter_window = group.windows.host_window;
      credit.counter_offset = static_cast<size_t>(credit_expert_offset_ +
                                                  kCounterBytes * group.rank);
      credits.push_back(credit);
    }
    group.pg->IncrementPeerCounter(credits, stream_final_sum_);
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
      mesh_enabled_[kind]
          ? BuildGinMesh2DGatherTransfer(gather.route,
                                         GlobalRank(kind),
                                         mesh_rows_[kind],
                                         mesh_cols_[kind],
                                         group.ranks_per_node,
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
        {put}, stream_gather_put_, 0, next_gather_put_ctx_offset_++);
  }
  if (step_prof_active_) {
    RecordOpProfileEnd(kGinProfGather, bucket, stream_gather_put_);
  }
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaEventRecord(event_gather_put_[entry], stream_gather_put_));
  gather_put_entries_.push_back(entry);
}

void GinGradCommScheduler::DispatchGather(int entry, cudaEvent_t wait_event) {
  if (gather_[entry].route.is_relay) {
    relay_wait_event_[entry] = wait_event;
    relay_gather_pending_.push_back(entry);
  } else {
    SubmitGatherPut(entry, wait_event);
  }
}

// `stream` waits on the final events of one bucket: INTRA_COPY, PUT and
// FINAL_SUM for a direct dense bucket, PUT and FINAL_SUM for a direct expert
// bucket, plus INTRA_SUM/ROW_SUM/COL_PUT for mesh2d buckets.
void GinGradCommScheduler::JoinBucket(int bucket, cudaStream_t stream) const {
  const int kind = buckets_[bucket].kind;
  if (kind == kGinDenseBucket) {
    PADDLE_ENFORCE_GPU_SUCCESS(
        cudaStreamWaitEvent(stream, event_intra_copy_[bucket], 0));
  }
  if (mesh_enabled_[kind]) {
    PADDLE_ENFORCE_GPU_SUCCESS(
        cudaStreamWaitEvent(stream, event_intra_sum_[bucket], 0));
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

bool GinGradCommScheduler::ReleaseIntraCopy() {
  bool released = false;
  const int num_dense = static_cast<int>(dense_order_.size());
  while (pos_intra_copy_ < num_dense) {
    const int bucket = dense_order_[pos_intra_copy_];
    // gradients not complete yet, or the receivers' slot is not free
    if (!ready_[bucket] || BlockedIntraCopy(bucket, nullptr)) break;
    // the INTRA_SUM target of this bucket (see BlockedIntraSum)
    ++copy_seq_[bucket];
    Submit(kGinOpIntraCopy, bucket, [&] { SubmitIntraCopy(bucket); });
    ++pos_intra_copy_;
    released = true;
  }
  return released;
}

bool GinGradCommScheduler::ReleaseIntraSum() {
  bool released = false;
  const int num_dense = static_cast<int>(dense_order_.size());
  while (pos_intra_sum_ < num_dense) {
    const int bucket = dense_order_[pos_intra_sum_];
    // the bucket's INTRA_COPY is released and the rows of the other ranks of
    // the node have arrived (plus row_send slot is free in mesh2d)
    if (pos_intra_sum_ >= pos_intra_copy_ || BlockedIntraSum(bucket, nullptr)) {
      break;
    }
    Submit(kGinOpIntraSum, bucket, [&] { SubmitIntraSum(bucket); });
    ++pos_intra_sum_;
    released = true;
  }
  if (mesh_enabled_[kGinExpertBucket]) {
    const int num_expert = static_cast<int>(expert_order_.size());
    while (pos_expert_prep_ < num_expert) {
      const int bucket = expert_order_[pos_expert_prep_];
      if (!ready_[bucket] || BlockedExpertPrep(bucket, nullptr)) break;
      Submit(kGinOpIntraSum, bucket, [&] { SubmitExpertPrep(bucket); });
      ++pos_expert_prep_;
      released = true;
    }
  }
  return released;
}

bool GinGradCommScheduler::ReleasePut() {
  bool released = false;
  const int num_dense = static_cast<int>(dense_order_.size());
  while (pos_dense_put_ < num_dense) {
    const int bucket = dense_order_[pos_dense_put_];
    // the bucket's INTRA_SUM is released and its slot in the peers'
    // inter-node / row_recv segment is free
    if (pos_dense_put_ >= pos_intra_sum_ || BlockedDensePut(bucket, nullptr)) {
      break;
    }
    int num_signals = 0;
    Submit(kGinOpPut, bucket, [&] { num_signals = SubmitDensePut(bucket); });
    targets_[bucket] += static_cast<uint64_t>(num_signals);
    ++pos_dense_put_;
    released = true;
  }
  const int num_expert = static_cast<int>(expert_order_.size());
  while (pos_expert_put_ < num_expert) {
    const int bucket = expert_order_[pos_expert_put_];
    // gradients ready (or EXPERT_PREP released in mesh2d), and peers' slot free
    const bool ready_for_put = mesh_enabled_[kGinExpertBucket]
                                   ? (pos_expert_put_ < pos_expert_prep_)
                                   : (ready_[bucket] != 0);
    if (!ready_for_put || BlockedExpertPut(bucket, nullptr)) break;
    int num_signals = 0;
    Submit(kGinOpPut, bucket, [&] { num_signals = SubmitExpertPut(bucket); });
    targets_[bucket] += static_cast<uint64_t>(num_signals);
    ++pos_expert_put_;
    released = true;
  }
  return released;
}

bool GinGradCommScheduler::ReleaseRowSum() {
  bool released = false;
  if (mesh_enabled_[kGinDenseBucket]) {
    const int num_dense = static_cast<int>(dense_order_.size());
    while (pos_dense_row_sum_ < num_dense) {
      const int bucket = dense_order_[pos_dense_row_sum_];
      if (pos_dense_row_sum_ >= pos_dense_put_ ||
          BlockedRowSum(kGinDenseBucket, bucket, nullptr)) {
        break;
      }
      Submit(kGinOpFinalSum, bucket, [&] {
        SubmitMeshRowSum(kGinDenseBucket, bucket);
      });
      ++pos_dense_row_sum_;
      released = true;
    }
  }
  if (mesh_enabled_[kGinExpertBucket]) {
    const int num_expert = static_cast<int>(expert_order_.size());
    while (pos_expert_row_sum_ < num_expert) {
      const int bucket = expert_order_[pos_expert_row_sum_];
      if (pos_expert_row_sum_ >= pos_expert_put_ ||
          BlockedRowSum(kGinExpertBucket, bucket, nullptr)) {
        break;
      }
      Submit(kGinOpFinalSum, bucket, [&] {
        SubmitMeshRowSum(kGinExpertBucket, bucket);
      });
      ++pos_expert_row_sum_;
      released = true;
    }
  }
  return released;
}

bool GinGradCommScheduler::ReleaseColPut() {
  bool released = false;
  if (mesh_enabled_[kGinDenseBucket]) {
    const int num_dense = static_cast<int>(dense_order_.size());
    while (pos_dense_col_put_ < num_dense) {
      const int bucket = dense_order_[pos_dense_col_put_];
      if (pos_dense_col_put_ >= pos_dense_row_sum_ ||
          BlockedColPut(kGinDenseBucket, bucket, nullptr)) {
        break;
      }
      int num_signals = 0;
      Submit(kGinOpPut, bucket, [&] {
        num_signals = SubmitMeshColPut(kGinDenseBucket, bucket);
      });
      col_targets_[bucket] += static_cast<uint64_t>(num_signals);
      ++pos_dense_col_put_;
      released = true;
    }
  }
  if (mesh_enabled_[kGinExpertBucket]) {
    const int num_expert = static_cast<int>(expert_order_.size());
    while (pos_expert_col_put_ < num_expert) {
      const int bucket = expert_order_[pos_expert_col_put_];
      if (pos_expert_col_put_ >= pos_expert_row_sum_ ||
          BlockedColPut(kGinExpertBucket, bucket, nullptr)) {
        break;
      }
      int num_signals = 0;
      Submit(kGinOpPut, bucket, [&] {
        num_signals = SubmitMeshColPut(kGinExpertBucket, bucket);
      });
      col_targets_[bucket] += static_cast<uint64_t>(num_signals);
      ++pos_expert_col_put_;
      released = true;
    }
  }
  return released;
}

// in_proxy: the proxy thread sends the gather of a 2D bucket right after its
// FINAL_SUM; otherwise the bucket waits for the next GATHER.
bool GinGradCommScheduler::ReleaseFinalSum(bool in_proxy) {
  bool released = false;
  const int num_dense = static_cast<int>(dense_order_.size());
  const int dense_prev =
      mesh_enabled_[kGinDenseBucket] ? pos_dense_col_put_ : pos_dense_put_;
  while (pos_dense_final_sum_ < num_dense) {
    const int bucket = dense_order_[pos_dense_final_sum_];
    // the bucket's PUT (or COL_PUT in mesh2d) is released and peers' puts
    // arrived
    if (pos_dense_final_sum_ >= dense_prev ||
        BlockedDenseFinalSum(bucket, nullptr)) {
      break;
    }
    Submit(kGinOpFinalSum, bucket, [&] { SubmitDenseFinalSum(bucket); });
    ++pos_dense_final_sum_;
    AfterFinalSum(bucket, in_proxy);
    released = true;
  }
  const int num_expert = static_cast<int>(expert_order_.size());
  const int expert_prev =
      mesh_enabled_[kGinExpertBucket] ? pos_expert_col_put_ : pos_expert_put_;
  while (pos_expert_final_sum_ < num_expert) {
    const int bucket = expert_order_[pos_expert_final_sum_];
    if (pos_expert_final_sum_ >= expert_prev ||
        BlockedExpertFinalSum(bucket, nullptr)) {
      break;
    }
    Submit(kGinOpFinalSum, bucket, [&] { SubmitExpertFinalSum(bucket); });
    ++pos_expert_final_sum_;
    AfterFinalSum(bucket, in_proxy);
    released = true;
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
// release order. The gate stream waits on `mark` (none when null), then per
// bucket on its final events, and records the bucket's source event, which the
// gather put waits on. For hierarchical relay entries, defers the inter-node
// Put to relay_gather_pending_ until all same-node shards arrive.
bool GinGradCommScheduler::ReleaseGather(cudaEvent_t mark) {
  if (gather_pending_.empty()) return false;
  if (mark != nullptr) {
    Submit(
        kGinOpGather, gather_[gather_pending_.front()].gather_desc.bucket, [&] {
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
  const Group& group = GroupOf(bucket);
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
  if (gather.route.role == GinGatherRole::kMeshColRelay) {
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
  return false;
}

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
  const int num_dense = static_cast<int>(dense_order_.size());
  const int num_expert = static_cast<int>(expert_order_.size());
  const bool dense_mesh_done =
      !mesh_enabled_[kGinDenseBucket] ||
      (pos_dense_row_sum_ >= num_dense && pos_dense_col_put_ >= num_dense);
  const bool expert_mesh_done =
      !mesh_enabled_[kGinExpertBucket] ||
      (pos_expert_prep_ >= num_expert && pos_expert_row_sum_ >= num_expert &&
       pos_expert_col_put_ >= num_expert);
  return pos_intra_copy_ >= num_dense && pos_intra_sum_ >= num_dense &&
         pos_dense_put_ >= num_dense && dense_mesh_done &&
         pos_dense_final_sum_ >= num_dense && pos_expert_put_ >= num_expert &&
         expert_mesh_done && pos_expert_final_sum_ >= num_expert &&
         gather_pending_.empty() && relay_gather_pending_.empty();
}

// Records the next tail mark of this step on the compute stream and returns
// its slot. The slots of a step are used in order from 0, each once.
int GinGradCommScheduler::RecordTailMark() {
  PADDLE_ENFORCE_LT(
      tail_mark_index_,
      static_cast<int>(tail_marks_.size()),
      common::errors::ResourceExhausted(
          "Step %d used all %d tail marks (one per hand-over, per bucket "
          "reported after it and per ReleaseAsync() after it). Raise "
          "num_tail_marks.",
          step_ + 1,
          static_cast<int>(tail_marks_.size())));
  const int slot = tail_mark_index_;
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaEventRecord(tail_marks_[slot], ComputeStream(device_id_)));
  ++tail_mark_index_;
  return slot;
}

// Hands release over to the proxy thread (mutex_ held, state idle).
void GinGradCommScheduler::StartProxy(int slot,
                                      int intra_sum_blocks,
                                      int final_sum_blocks) {
  current_mark_ = tail_marks_[slot];
  slot_bucket_[slot] = kSlotMarkOnly;
  consumed_slot_ = slot;
  intra_sum_blocks_ = intra_sum_blocks;
  final_sum_blocks_ = final_sum_blocks;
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
  if (profile_enabled_ && state_ == kIdle && !step_prof_active_) {
    ActivateStepProfileLocked(ComputeStream(device_id_));
  }
  if (step_prof_active_) {
    const cudaStream_t compute_stream = ComputeStream(device_id_);
    PADDLE_ENFORCE_GPU_SUCCESS(
        cudaEventRecord(prof_ready_events_[bucket], compute_stream));
    prof_ready_recorded_[bucket] = 1;
  }
  if (state_ == kIdle) {
    // The caller releases: record the bucket for a later Release().
    reported_[bucket] = 1;
    ++num_reported_;
    ready_[bucket] = 1;
    scale_[bucket] = scale;
    return;
  }
  PADDLE_ENFORCE_EQ(state_ == kRun,
                    true,
                    common::errors::PreconditionNotMet(
                        "Bucket %d was reported in step %d after the whole "
                        "step was released (state %d).",
                        bucket,
                        step_ + 1,
                        state_));
  // The proxy thread releases: publish the bucket under a tail mark recorded
  // now; the slot entry, which makes the bucket ready, is written last.
  const int slot = RecordTailMark();
  reported_[bucket] = 1;
  ++num_reported_;
  published_scale_[bucket] = scale;
  slot_bucket_[slot] = bucket;
  cv_proxy_.notify_all();
}

void GinGradCommScheduler::Release(int ops,
                                   int intra_sum_blocks,
                                   int final_sum_blocks) {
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
  std::lock_guard<std::mutex> lock(mutex_);
  if (state_ != kIdle) return;
  const int slot = window_mark_index_;
  window_mark_index_ = (slot + 1) % static_cast<int>(window_marks_.size());
  const cudaStream_t compute_stream = ComputeStream(device_id_);
  PADDLE_ENFORCE_GPU_SUCCESS(
      cudaEventRecord(window_marks_[slot], compute_stream));
  current_mark_ = window_marks_[slot];
  intra_sum_blocks_ = intra_sum_blocks;
  final_sum_blocks_ = final_sum_blocks;
  int win_id = -1;
  int b_ic = 0;
  int b_is = 0;
  int b_eprep = 0;
  int b_dput = 0;
  int b_drsum = 0;
  int b_dcput = 0;
  int b_eput = 0;
  int b_ersum = 0;
  int b_ecput = 0;
  int b_dfsum = 0;
  int b_efsum = 0;
  size_t b_gather_put = 0;
  if (step_prof_active_ || profile_enabled_) {
    if (!step_prof_active_) {
      ActivateStepProfileLocked(compute_stream);
    }
    win_id = static_cast<int>(prof_windows_.size());
    if (win_id < kMaxProfWindows) {
      PADDLE_ENFORCE_GPU_SUCCESS(
          cudaEventRecord(prof_window_mark_events_[win_id], compute_stream));
    }
    prof_in_proxy_ = false;
    prof_current_window_ = win_id;
    b_ic = pos_intra_copy_;
    b_is = pos_intra_sum_;
    b_eprep = pos_expert_prep_;
    b_dput = pos_dense_put_;
    b_drsum = pos_dense_row_sum_;
    b_dcput = pos_dense_col_put_;
    b_eput = pos_expert_put_;
    b_ersum = pos_expert_row_sum_;
    b_ecput = pos_expert_col_put_;
    b_dfsum = pos_dense_final_sum_;
    b_efsum = pos_expert_final_sum_;
    b_gather_put = gather_put_entries_.size();
  }
  // pipeline order (in mesh2d: COMM ops run under PUT, SM sums under
  // INTRA_SUM / FINAL_SUM)
  if (ops & kGinOpIntraCopy) ReleaseIntraCopy();
  if (ops & kGinOpIntraSum) ReleaseIntraSum();
  if (ops & kGinOpPut) ReleasePut();
  if (ops & kGinOpFinalSum) ReleaseRowSum();
  if (ops & kGinOpPut) ReleaseColPut();
  if (ops & kGinOpFinalSum) ReleaseFinalSum(/*in_proxy=*/false);
  if (ops & kGinOpGather) {
    ReleaseGather(current_mark_);
    ReleaseRelayGathers();
  }

  if (step_prof_active_ && win_id >= 0) {
    GinWindowProfile wrec;
    wrec.window_id = win_id;
    wrec.has_gpu_ms = (win_id < kMaxProfWindows);
    wrec.ops_mask = ops;
    wrec.intra_blocks = intra_sum_blocks;
    wrec.final_blocks = final_sum_blocks;
    wrec.released = {
        pos_intra_copy_ - b_ic,
        (pos_intra_sum_ - b_is) + (pos_expert_prep_ - b_eprep),
        (pos_dense_put_ - b_dput) + (pos_dense_col_put_ - b_dcput),
        (pos_expert_put_ - b_eput) + (pos_expert_col_put_ - b_ecput),
        (pos_dense_final_sum_ - b_dfsum) + (pos_dense_row_sum_ - b_drsum),
        (pos_expert_final_sum_ - b_efsum) + (pos_expert_row_sum_ - b_ersum),
        static_cast<int>(gather_put_entries_.size() - b_gather_put),
    };
    auto inspect_blocker =
        [&](int op_bit, bool expert, int pos, int prev_pos, OpQueue q) -> int {
      if ((ops & op_bit) == 0) return kGinProfBlockerOpNotSelected;
      const auto& order = expert ? expert_order_ : dense_order_;
      const int n = static_cast<int>(order.size());
      if (pos >= n) return kGinProfBlockerDone;
      const int bucket = order[pos];
      if (prev_pos < 0) {
        if (!ready_[bucket]) return kGinProfBlockerNotReady;
      } else {
        if (pos >= prev_pos) return kGinProfBlockerPrevOpPending;
      }
      Blocker blocker;
      const bool blocked = CheckOpQueueBlocker(q, bucket, &blocker);
      return blocked ? blocker.counter : kGinProfBlockerDone;
    };
    wrec.blockers = {
        inspect_blocker(
            kGinOpIntraCopy, false, pos_intra_copy_, -1, OpQueue::kIntraCopy),
        inspect_blocker(kGinOpIntraSum,
                        false,
                        pos_intra_sum_,
                        pos_intra_copy_,
                        OpQueue::kIntraSum),
        inspect_blocker(kGinOpPut,
                        false,
                        pos_dense_put_,
                        pos_intra_sum_,
                        OpQueue::kDensePut),
        inspect_blocker(kGinOpPut,
                        true,
                        pos_expert_put_,
                        mesh_enabled_[kGinExpertBucket] ? pos_expert_prep_ : -1,
                        OpQueue::kExpertPut),
        inspect_blocker(kGinOpFinalSum,
                        false,
                        pos_dense_final_sum_,
                        mesh_enabled_[kGinDenseBucket] ? pos_dense_col_put_
                                                       : pos_dense_put_,
                        OpQueue::kDenseFinalSum),
        inspect_blocker(kGinOpFinalSum,
                        true,
                        pos_expert_final_sum_,
                        mesh_enabled_[kGinExpertBucket] ? pos_expert_col_put_
                                                        : pos_expert_put_,
                        OpQueue::kExpertFinalSum),
    };
    prof_windows_.push_back(wrec);
    prof_current_window_ = -1;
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
  if (state_ == kIdle) {
    if (profile_enabled_ && !step_prof_active_) {
      ActivateStepProfileLocked(ComputeStream(device_id_));
    }
    StartProxy(RecordTailMark(), intra_sum_blocks, final_sum_blocks);
  } else if (state_ == kRun) {
    // a later point of the compute stream for the proxy thread's next
    // submissions
    slot_bucket_[RecordTailMark()] = kSlotMarkOnly;
    cv_proxy_.notify_all();
  }
}

// Proxy thread, mutex_ held: takes the next tail mark slot after the last
// one taken, in the order the slots were recorded. A slot of BucketReady()
// makes its bucket ready with its scale; every slot becomes the mark of the
// following submissions. Returns whether it took one.
bool GinGradCommScheduler::ConsumePublished() {
  const int next_slot = consumed_slot_ + 1;
  if (next_slot >= tail_mark_index_) return false;
  const int bucket = slot_bucket_[next_slot];
  if (bucket >= 0) {
    ready_[bucket] = 1;
    scale_[bucket] = published_scale_[bucket];
  }
  current_mark_ = tail_marks_[next_slot];
  consumed_slot_ = next_slot;
  return true;
}

// One step of the proxy thread (in kRun only this thread changes the release
// state): take one report -> run passes until none makes progress -> return
// kDone once everything is released. With neither a report nor progress, wait
// on the condition variable for at most kPollIntervalUs. A pass tries
// FINAL_SUM first, since it frees recv pool slots. CUDA calls are made outside
// the lock.
int GinGradCommScheduler::RunStep() {
  // Drain any 2D gathers queued during Release() before hand-over so
  // hierarchical relay peers do not wait until FinishStep().
  ReleaseGather(current_mark_);
  for (;;) {
    bool took_mark = false;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (abort_) return kAborted;
      took_mark = ConsumePublished();
    }
    bool released = false;
    for (;;) {
      bool released_in_pass = ReleaseFinalSum(/*in_proxy=*/true);
      released_in_pass |= ReleaseRelayGathers();
      released_in_pass |= ReleaseColPut();
      released_in_pass |= ReleaseRowSum();
      released_in_pass |= ReleasePut();
      released_in_pass |= ReleaseIntraSum();
      released_in_pass |= ReleaseIntraCopy();
      if (!released_in_pass) break;
      released = true;
    }
    if (IsStepDone()) return kDone;
    if (took_mark || released) continue;
    std::unique_lock<std::mutex> lock(mutex_);
    if (consumed_slot_ + 1 >= tail_mark_index_ && !abort_) {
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
  // Hand over here when the step never called ReleaseAsync() and the caller
  // has not released everything.
  if (state_ == kIdle && !IsStepDone()) {
    StartProxy(
        RecordTailMark(), kFallbackIntraSumBlocks, kFallbackFinalSumBlocks);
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
  ReleaseGather(nullptr);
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
  groups_[kGinDenseBucket].pg->Flush(compute_stream);
  if (mesh_enabled_[kGinDenseBucket]) {
    col_groups_[kGinDenseBucket].pg->Flush(compute_stream);
  }
  if (!expert_order_.empty()) {
    groups_[kGinExpertBucket].pg->Flush(compute_stream);
    if (mesh_enabled_[kGinExpertBucket]) {
      col_groups_[kGinExpertBucket].pg->Flush(compute_stream);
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
    if (below_target(
            HostCounter(group, gather.gather_desc.arrive_offset),
            row_target,
            "mesh2d row gather arrival counter (same-row Hop-1 senders)")) {
      return true;
    }
    const uint64_t col_target =
        steps * static_cast<uint64_t>(gather.route.num_col_senders);
    if (below_target(HostCounter(col_groups_[kind],
                                 gather.gather_desc.col_arrive_offset),
                     col_target,
                     "mesh2d col gather arrival counter (other-row Hop-2 "
                     "relays)")) {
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
  pos_dense_put_ = 0;
  pos_dense_row_sum_ = 0;
  pos_dense_col_put_ = 0;
  pos_dense_final_sum_ = 0;
  pos_expert_prep_ = 0;
  pos_expert_put_ = 0;
  pos_expert_row_sum_ = 0;
  pos_expert_col_put_ = 0;
  pos_expert_final_sum_ = 0;
  std::fill(ready_.begin(), ready_.end(), 0);
  std::fill(reported_.begin(), reported_.end(), 0);
  std::fill(slot_bucket_.begin(), slot_bucket_.end(), kSlotUnused);
  gather_pending_.clear();
  gather_put_entries_.clear();
  relay_gather_pending_.clear();
  std::fill(relay_wait_event_.begin(), relay_wait_event_.end(), nullptr);
  next_gather_put_ctx_offset_ = 0;
  num_reported_ = 0;
  consumed_slot_ = -1;
  tail_mark_index_ = 0;
  current_mark_ = nullptr;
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
  const int num_dense = static_cast<int>(dense_order_.size());
  const int num_expert = static_cast<int>(expert_order_.size());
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
    const bool valid_mesh_fields =
        cur.col_signal_offset == nxt.col_signal_offset &&
        (!is_mesh
             ? (nxt.row_send_depth == cur.row_send_depth &&
                nxt.col_work_depth == cur.col_work_depth &&
                nxt.col_recv_depth == cur.col_recv_depth)
             : (nxt.row_send_depth >= 1 && nxt.row_send_depth <= kind_count &&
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
  auto set_positions = [&](const std::vector<int>& order,
                           int kind,
                           int count,
                           const char* name) {
    bool is_permutation = static_cast<int>(order.size()) == count;
    for (int position = 0; is_permutation && position < count; ++position) {
      const int bucket = order[position];
      is_permutation = bucket >= 0 && bucket < num_buckets &&
                       buckets[bucket].kind == kind && new_position[bucket] < 0;
      if (is_permutation) new_position[bucket] = position;
    }
    PADDLE_ENFORCE_EQ(is_permutation,
                      true,
                      common::errors::InvalidArgument(
                          "ReconfigureOrder(): the %s release order is not a "
                          "permutation of the ids of the %d %s buckets.",
                          name,
                          count,
                          name));
  };
  set_positions(dense_order, kGinDenseBucket, num_dense, "dense");
  set_positions(expert_order, kGinExpertBucket, num_expert, "expert");
  CheckTables(buckets, expert_order);

  buckets_ = buckets;
  dense_order_ = dense_order;
  expert_order_ = expert_order;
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
  out.num_dense = static_cast<int>(dense_order_.size());
  out.num_expert = static_cast<int>(expert_order_.size());
  out.dense_ranks_per_node = groups_[kGinDenseBucket].ranks_per_node;
  out.dense_num_nodes = TotalNumNodes(kGinDenseBucket);
  out.expert_size = out.num_expert > 0 ? TotalSize(kGinExpertBucket) : 0;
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
    bp.total_bytes = bp.shard_bytes * TotalSize(desc.kind);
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
  switch (queue) {
    case OpQueue::kIntraCopy:
      return BlockedIntraCopy(bucket, blocker);
    case OpQueue::kIntraSum:
      return BlockedIntraSum(bucket, blocker);
    case OpQueue::kDensePut:
      return BlockedDensePut(bucket, blocker);
    case OpQueue::kDenseFinalSum:
      return BlockedDenseFinalSum(bucket, blocker);
    case OpQueue::kExpertPut:
      return BlockedExpertPut(bucket, blocker);
    case OpQueue::kExpertFinalSum:
      return BlockedExpertFinalSum(bucket, blocker);
    case OpQueue::kDenseRowSum:
      return BlockedRowSum(kGinDenseBucket, bucket, blocker);
    case OpQueue::kDenseColPut:
      return BlockedColPut(kGinDenseBucket, bucket, blocker);
    case OpQueue::kExpertPrep:
      return BlockedExpertPrep(bucket, blocker);
    case OpQueue::kExpertRowSum:
      return BlockedRowSum(kGinExpertBucket, bucket, blocker);
    case OpQueue::kExpertColPut:
      return BlockedColPut(kGinExpertBucket, bucket, blocker);
  }
  return false;
}

// Per op: "released/buckets", the next bucket of the fixed order when it has
// not reached the op, and what each bucket that reached the op but is not
// released waits for (at most kStuckMaxItems per op). Reads the host windows
// only.
std::string GinGradCommScheduler::StuckReportLocked() const {
  struct OpRow {
    const char* name;
    bool expert;
    int position;
    int previous;  // position of the previous op, -1 = use ready_
    const char* not_reached;
    OpQueue queue;
  };
  std::vector<OpRow> rows;
  rows.push_back({"dense intra copy",
                  false,
                  pos_intra_copy_,
                  -1,
                  "is not ready yet",
                  OpQueue::kIntraCopy});
  rows.push_back({"dense intra sum",
                  false,
                  pos_intra_sum_,
                  pos_intra_copy_,
                  "has not had its intra copy released",
                  OpQueue::kIntraSum});
  if (mesh_enabled_[kGinDenseBucket]) {
    rows.push_back({"dense row put",
                    false,
                    pos_dense_put_,
                    pos_intra_sum_,
                    "has not had its intra sum released",
                    OpQueue::kDensePut});
    rows.push_back({"dense row sum",
                    false,
                    pos_dense_row_sum_,
                    pos_dense_put_,
                    "has not had its row put released",
                    OpQueue::kDenseRowSum});
    rows.push_back({"dense col put",
                    false,
                    pos_dense_col_put_,
                    pos_dense_row_sum_,
                    "has not had its row sum released",
                    OpQueue::kDenseColPut});
    rows.push_back({"dense final sum",
                    false,
                    pos_dense_final_sum_,
                    pos_dense_col_put_,
                    "has not had its col put released",
                    OpQueue::kDenseFinalSum});
  } else {
    rows.push_back({"dense put",
                    false,
                    pos_dense_put_,
                    pos_intra_sum_,
                    "has not had its intra sum released",
                    OpQueue::kDensePut});
    rows.push_back({"dense final sum",
                    false,
                    pos_dense_final_sum_,
                    pos_dense_put_,
                    "has not had its put released",
                    OpQueue::kDenseFinalSum});
  }
  if (mesh_enabled_[kGinExpertBucket]) {
    rows.push_back({"expert prep",
                    true,
                    pos_expert_prep_,
                    -1,
                    "is not ready yet",
                    OpQueue::kExpertPrep});
    rows.push_back({"expert row put",
                    true,
                    pos_expert_put_,
                    pos_expert_prep_,
                    "has not had its prep released",
                    OpQueue::kExpertPut});
    rows.push_back({"expert row sum",
                    true,
                    pos_expert_row_sum_,
                    pos_expert_put_,
                    "has not had its row put released",
                    OpQueue::kExpertRowSum});
    rows.push_back({"expert col put",
                    true,
                    pos_expert_col_put_,
                    pos_expert_row_sum_,
                    "has not had its row sum released",
                    OpQueue::kExpertColPut});
    rows.push_back({"expert final sum",
                    true,
                    pos_expert_final_sum_,
                    pos_expert_col_put_,
                    "has not had its col put released",
                    OpQueue::kExpertFinalSum});
  } else {
    rows.push_back({"expert put",
                    true,
                    pos_expert_put_,
                    -1,
                    "is not ready yet",
                    OpQueue::kExpertPut});
    rows.push_back({"expert final sum",
                    true,
                    pos_expert_final_sum_,
                    pos_expert_put_,
                    "has not had its put released",
                    OpQueue::kExpertFinalSum});
  }
  std::ostringstream text;
  bool first_row = true;
  for (const OpRow& row : rows) {
    const std::vector<int>& order = row.expert ? expert_order_ : dense_order_;
    const int num_buckets = static_cast<int>(order.size());
    text << (first_row ? "" : "; ") << row.name << " " << row.position << "/"
         << num_buckets;
    first_row = false;
    if (row.position >= num_buckets) {
      text << " all released";
      continue;
    }
    std::vector<int> reached_buckets;
    for (int position = row.position; position < num_buckets; ++position) {
      const bool arrived = row.previous < 0 ? ready_[order[position]] != 0
                                            : position < row.previous;
      if (arrived) reached_buckets.push_back(order[position]);
    }
    if (reached_buckets.empty() || reached_buckets[0] != order[row.position]) {
      text << ", next bucket " << order[row.position] << " " << row.not_reached;
    }
    const int listed =
        std::min(static_cast<int>(reached_buckets.size()), kStuckMaxItems);
    for (int item_index = 0; item_index < listed; ++item_index) {
      const int bucket = reached_buckets[item_index];
      Blocker blocker;
      CheckOpQueueBlocker(row.queue, bucket, &blocker);
      text << (item_index == 0 ? ": " : ", ") << "bucket " << bucket;
      if (blocker.counter == 0) {
        // remote condition met, it only queues behind the previous bucket
        text << " is ready, queued behind the previous bucket of the order";
        continue;
      }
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
    if (static_cast<int>(reached_buckets.size()) > listed) {
      text << ", ... " << static_cast<int>(reached_buckets.size()) - listed
           << " more";
    }
  }
  if (!relay_gather_pending_.empty()) {
    text << "; relay gather pending " << relay_gather_pending_.size();
    const int listed = std::min(static_cast<int>(relay_gather_pending_.size()),
                                kStuckMaxItems);
    for (int i = 0; i < listed; ++i) {
      const int entry = relay_gather_pending_[i];
      const int bucket = gather_[entry].gather_desc.bucket;
      Blocker blocker;
      BlockedRelayGather(entry, &blocker);
      text << (i == 0 ? ": " : ", ") << "bucket " << bucket;
      if (blocker.counter == 0) {
        text << " is ready";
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
    if (static_cast<int>(relay_gather_pending_.size()) > listed) {
      text << ", ... "
           << static_cast<int>(relay_gather_pending_.size()) - listed
           << " more";
    }
  }
  return text.str();
}

}  // namespace distributed
}  // namespace paddle
