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

#include "paddle/fluid/pybind/gin_overlap_api.h"

#include <cstdint>
#include <memory>
#include <tuple>
#include <vector>

#include "paddle/common/errors.h"
#include "paddle/fluid/distributed/collective/gin_overlap/grad_comm_scheduler.h"
#include "paddle/fluid/distributed/collective/process_group_nccl.h"
#include "paddle/phi/core/enforce.h"
#include "pybind11/stl.h"

namespace py = pybind11;

namespace paddle {
namespace pybind {

namespace {

using distributed::GinBucketDesc;
using distributed::GinBucketProfile;
using distributed::GinGatherDesc;
using distributed::GinGradCommScheduler;
using distributed::GinGradCommSchedulerConfig;
using distributed::GinGroupWindows;
using distributed::GinOpProfile;
using distributed::GinStepProfile;
using distributed::GinWindowProfile;
using distributed::kGinProfFinalSum;
using distributed::kGinProfIntraSum;
using distributed::kGinProfNumOps;
using distributed::kGinProfRowSum;
using distributed::ProcessGroupNCCL;

py::object StepProfileToPy(const GinStepProfile& prof) {
  if (!prof.valid) return py::none();
  static const char* kOpNames[kGinProfNumOps] = {"intra_copy",
                                                 "intra_sum",
                                                 "put",
                                                 "final_sum",
                                                 "gather",
                                                 "row_sum",
                                                 "col_put"};
  py::dict d;
  d["step"] = prof.step;
  d["num_buckets"] = prof.num_buckets;
  d["num_dense"] = prof.num_dense;
  d["num_expert"] = prof.num_expert;
  d["dense_ranks_per_node"] = prof.dense_ranks_per_node;
  d["dense_num_nodes"] = prof.dense_num_nodes;
  d["expert_size"] = prof.expert_size;
  d["bwd_end_ms"] = prof.has_bwd_end ? py::cast(prof.bwd_end_ms) : py::none();
  d["finish_end_ms"] = prof.finish_end_ms;

  py::dict finish_cpu;
  finish_cpu["proxy_wait_ms"] = prof.proxy_wait_cpu_ms;
  finish_cpu["wait_owned_gathers_ms"] = prof.wait_owned_gathers_cpu_ms;
  finish_cpu["join_flush_ms"] = prof.join_flush_cpu_ms;
  finish_cpu["total_ms"] = prof.finish_total_cpu_ms;
  d["finish_cpu_ms"] = finish_cpu;

  py::list buckets_list;
  for (const GinBucketProfile& bp : prof.buckets) {
    py::dict bd;
    bd["b"] = bp.bucket;
    bd["kind"] = bp.kind;
    bd["shard_bytes"] = bp.shard_bytes;
    bd["total_bytes"] = bp.total_bytes;
    bd["is_2d"] = bp.is_2d;
    bd["is_owner"] = bp.is_owner;
    bd["ready_ms"] = bp.has_ready ? py::cast(bp.ready_ms) : py::none();
    py::dict ops_d;
    for (int op = 0; op < kGinProfNumOps; ++op) {
      const GinOpProfile& opp = bp.ops[op];
      if (!opp.recorded) continue;
      if (op == kGinProfIntraSum || op == kGinProfFinalSum ||
          op == kGinProfRowSum) {
        ops_d[kOpNames[op]] = py::make_tuple(opp.start_ms,
                                             opp.end_ms,
                                             opp.in_proxy ? 1 : 0,
                                             opp.window_id,
                                             opp.blocks);
      } else {
        ops_d[kOpNames[op]] = py::make_tuple(
            opp.start_ms, opp.end_ms, opp.in_proxy ? 1 : 0, opp.window_id);
      }
    }
    bd["ops"] = ops_d;
    buckets_list.append(bd);
  }
  d["buckets"] = buckets_list;

  py::list windows_list;
  for (const GinWindowProfile& wp : prof.windows) {
    py::dict wd;
    wd["w"] = wp.window_id;
    wd["gpu_ms"] = wp.has_gpu_ms ? py::cast(wp.gpu_ms) : py::none();
    wd["ops_mask"] = wp.ops_mask;
    wd["intra_blocks"] = wp.intra_blocks;
    wd["final_blocks"] = wp.final_blocks;
    py::list rel;
    for (int v : wp.released) rel.append(v);
    wd["released"] = rel;
    py::list blk;
    for (int v : wp.blockers) blk.append(v);
    wd["blockers"] = blk;
    windows_list.append(wd);
  }
  d["windows"] = windows_list;
  return d;
}

// (send_window, recv_window, host_window) handles as ints.
using WindowsTuple = std::tuple<uint64_t, uint64_t, uint64_t>;

GinGroupWindows ToWindows(const WindowsTuple& windows) {
  GinGroupWindows result;
  result.send_window = reinterpret_cast<void*>(std::get<0>(windows));
  result.recv_window = reinterpret_cast<void*>(std::get<1>(windows));
  result.host_window = reinterpret_cast<void*>(std::get<2>(windows));
  return result;
}

// Accepts either 9-element direct bucket tuples:
//   (kind, send_offset, signal_offset, shard_numel, arrive_offset,
//    recv_offset_0, recv_offset_1, depth_0, depth_1)
// or 16-element mesh2d bucket tuples adding:
//   (row_send_offset, row_send_depth, col_work_offset, col_work_depth,
//    col_recv_offset, col_recv_depth, col_signal_offset)
std::vector<GinBucketDesc> ParseBuckets(const py::sequence& buckets) {
  std::vector<GinBucketDesc> parsed;
  parsed.reserve(py::len(buckets));
  for (size_t i = 0; i < py::len(buckets); ++i) {
    py::sequence row = py::reinterpret_borrow<py::sequence>(buckets[i]);
    const size_t n = py::len(row);
    PADDLE_ENFORCE_EQ(
        n == 9 || n == 16,
        true,
        common::errors::InvalidArgument(
            "Bucket descriptor %d must have 9 (direct) or 16 (mesh2d) "
            "elements, but got %d.",
            static_cast<int>(i),
            static_cast<int>(n)));
    GinBucketDesc bucket_desc;
    bucket_desc.kind = row[0].cast<int>();
    bucket_desc.send_offset = row[1].cast<int64_t>();
    bucket_desc.signal_offset = row[2].cast<int64_t>();
    bucket_desc.shard_numel = row[3].cast<int64_t>();
    bucket_desc.arrive_offset = row[4].cast<int64_t>();
    bucket_desc.recv_offset[0] = row[5].cast<int64_t>();
    bucket_desc.recv_offset[1] = row[6].cast<int64_t>();
    bucket_desc.depth[0] = row[7].cast<int64_t>();
    bucket_desc.depth[1] = row[8].cast<int64_t>();
    if (n == 16) {
      bucket_desc.row_send_offset = row[9].cast<int64_t>();
      bucket_desc.row_send_depth = row[10].cast<int64_t>();
      bucket_desc.col_work_offset = row[11].cast<int64_t>();
      bucket_desc.col_work_depth = row[12].cast<int64_t>();
      bucket_desc.col_recv_offset = row[13].cast<int64_t>();
      bucket_desc.col_recv_depth = row[14].cast<int64_t>();
      bucket_desc.col_signal_offset = row[15].cast<int64_t>();
    }
    parsed.push_back(bucket_desc);
  }
  return parsed;
}

// Accepts either 4-element direct gather tuples:
//   (bucket, owner, arrive_offset, intra_arrive_offset)
// or 5-element mesh2d gather tuples adding col_arrive_offset.
std::vector<GinGatherDesc> ParseGathers(const py::sequence& gather) {
  std::vector<GinGatherDesc> parsed;
  parsed.reserve(py::len(gather));
  for (size_t i = 0; i < py::len(gather); ++i) {
    py::sequence row = py::reinterpret_borrow<py::sequence>(gather[i]);
    const size_t n = py::len(row);
    PADDLE_ENFORCE_EQ(
        n == 4 || n == 5,
        true,
        common::errors::InvalidArgument(
            "Gather descriptor %d must have 4 (direct) or 5 (mesh2d) "
            "elements, but got %d.",
            static_cast<int>(i),
            static_cast<int>(n)));
    GinGatherDesc gather_desc;
    gather_desc.bucket = row[0].cast<int>();
    gather_desc.owner = row[1].cast<int>();
    gather_desc.arrive_offset = row[2].cast<int64_t>();
    gather_desc.intra_arrive_offset = row[3].cast<int64_t>();
    if (n == 5) {
      gather_desc.col_arrive_offset = row[4].cast<int64_t>();
    }
    parsed.push_back(gather_desc);
  }
  return parsed;
}
std::unique_ptr<GinGradCommScheduler> CreateScheduler(
    ProcessGroupNCCL* dense_group,
    ProcessGroupNCCL* expert_group,
    const WindowsTuple& dense_windows,
    const WindowsTuple& expert_windows,
    const py::sequence& buckets,
    const std::vector<int>& dense_order,
    const std::vector<int>& expert_order,
    int64_t credit_intra_offset,
    int64_t credit_inter_offset,
    int64_t credit_expert_offset,
    const py::sequence& gather,
    int num_window_marks,
    int num_tail_marks,
    int dense_mesh_rows,
    int dense_mesh_cols,
    ProcessGroupNCCL* dense_col_group,
    const WindowsTuple& dense_col_windows,
    int64_t credit_dense_col_offset,
    int expert_mesh_rows,
    int expert_mesh_cols,
    ProcessGroupNCCL* expert_col_group,
    const WindowsTuple& expert_col_windows,
    int64_t credit_expert_col_offset,
    bool dense_mesh_col_major,
    bool expert_mesh_col_major) {
  GinGradCommSchedulerConfig config;
  config.dense_group = dense_group;
  config.expert_group = expert_group;
  config.dense_windows = ToWindows(dense_windows);
  config.expert_windows = ToWindows(expert_windows);
  config.buckets = ParseBuckets(buckets);
  config.dense_order = dense_order;
  config.expert_order = expert_order;
  config.credit_intra_offset = credit_intra_offset;
  config.credit_inter_offset = credit_inter_offset;
  config.credit_expert_offset = credit_expert_offset;
  config.gather = ParseGathers(gather);
  config.num_window_marks = num_window_marks;
  config.num_tail_marks = num_tail_marks;
  if (dense_mesh_rows > 1 || dense_mesh_cols > 1 ||
      dense_col_group != nullptr) {
    config.dense_mesh.enabled = true;
    config.dense_mesh.mesh_rows = dense_mesh_rows;
    config.dense_mesh.mesh_cols = dense_mesh_cols;
    config.dense_mesh.col_major = dense_mesh_col_major;
    config.dense_mesh.col_group = dense_col_group;
    config.dense_mesh.col_windows = ToWindows(dense_col_windows);
    config.dense_mesh.credit_col_offset = credit_dense_col_offset;
  }
  if (expert_mesh_rows > 1 || expert_mesh_cols > 1 ||
      expert_col_group != nullptr) {
    config.expert_mesh.enabled = true;
    config.expert_mesh.mesh_rows = expert_mesh_rows;
    config.expert_mesh.mesh_cols = expert_mesh_cols;
    config.expert_mesh.col_major = expert_mesh_col_major;
    config.expert_mesh.col_group = expert_col_group;
    config.expert_mesh.col_windows = ToWindows(expert_col_windows);
    config.expert_mesh.credit_col_offset = credit_expert_col_offset;
  }
  py::gil_scoped_release release;
  return std::make_unique<GinGradCommScheduler>(config);
}

}  // namespace

void BindGinOverlapApi(py::module* m) {
  py::module gin = m->def_submodule(
      "gin_overlap",
      "Staged sharding-stage1 gradient reduce_scatter on NCCL GIN "
      "one-sided puts.");
  gin.attr("INTRA_COPY") = static_cast<int>(distributed::kGinOpIntraCopy);
  gin.attr("INTRA_SUM") = static_cast<int>(distributed::kGinOpIntraSum);
  gin.attr("PUT") = static_cast<int>(distributed::kGinOpPut);
  gin.attr("FINAL_SUM") = static_cast<int>(distributed::kGinOpFinalSum);
  gin.attr("GATHER") = static_cast<int>(distributed::kGinOpGather);
  gin.attr("DENSE_BUCKET") = static_cast<int>(distributed::kGinDenseBucket);
  gin.attr("EXPERT_BUCKET") = static_cast<int>(distributed::kGinExpertBucket);
  gin.attr("PROF_BLOCKER_DONE") =
      static_cast<int>(distributed::kGinProfBlockerDone);
  gin.attr("PROF_BLOCKER_NOT_READY") =
      static_cast<int>(distributed::kGinProfBlockerNotReady);
  gin.attr("PROF_BLOCKER_PREV_OP_PENDING") =
      static_cast<int>(distributed::kGinProfBlockerPrevOpPending);
  gin.attr("PROF_BLOCKER_OP_NOT_SELECTED") =
      static_cast<int>(distributed::kGinProfBlockerOpNotSelected);

  py::class_<GinGradCommScheduler>(gin, "GinGradCommScheduler", R"DOC(
      Releases the stages of the gradient buckets of a sharding-stage1
      optimizer. See gin_overlap/grad_comm_scheduler.h.
      )DOC")
      .def(py::init(&CreateScheduler),
           py::arg("dense_group"),
           py::arg("expert_group"),
           py::arg("dense_windows"),
           py::arg("expert_windows"),
           py::arg("buckets"),
           py::arg("dense_order"),
           py::arg("expert_order"),
           py::arg("credit_intra_offset"),
           py::arg("credit_inter_offset"),
           py::arg("credit_expert_offset"),
           py::arg("gather"),
           py::arg("num_window_marks"),
           py::arg("num_tail_marks"),
           py::arg("dense_mesh_rows") = 1,
           py::arg("dense_mesh_cols") = 1,
           py::arg("dense_col_group") = nullptr,
           py::arg("dense_col_windows") = WindowsTuple{0, 0, 0},
           py::arg("credit_dense_col_offset") = 0,
           py::arg("expert_mesh_rows") = 1,
           py::arg("expert_mesh_cols") = 1,
           py::arg("expert_col_group") = nullptr,
           py::arg("expert_col_windows") = WindowsTuple{0, 0, 0},
           py::arg("credit_expert_col_offset") = 0,
           py::arg("dense_mesh_col_major") = false,
           py::arg("expert_mesh_col_major") = false,
           py::keep_alive<1, 2>(),
           py::keep_alive<1, 3>(),
           py::keep_alive<1, 17>(),
           py::keep_alive<1, 22>(),
           R"DOC(
           Builds the scheduler from plain data. dense_group / expert_group
           are ProcessGroupNCCL objects (expert_group may be None without
           expert buckets) whose device communicators exist; *_windows are
           (send, recv, host) window handles of each group; buckets holds one
           9-tuple (direct) or 16-tuple (mesh2d) per bucket id; gather holds
           one 4-tuple (direct) or 5-tuple (mesh2d) per Muon 2D bucket.
           Optional *_mesh_* arguments enable inter-node 2D-mesh two-hop
           reduce_scatter and two-hop 2D gather without a full-cluster device
           communicator.
           )DOC")
      .def("bucket_ready",
           &GinGradCommScheduler::BucketReady,
           py::arg("bucket"),
           py::arg("scale"))
      .def("release",
           &GinGradCommScheduler::Release,
           py::arg("ops"),
           py::arg("intra_sum_blocks"),
           py::arg("final_sum_blocks"),
           py::call_guard<py::gil_scoped_release>())
      .def("release_async",
           &GinGradCommScheduler::ReleaseAsync,
           py::arg("intra_sum_blocks"),
           py::arg("final_sum_blocks"),
           py::call_guard<py::gil_scoped_release>())
      .def("finish_step",
           &GinGradCommScheduler::FinishStep,
           py::arg("timeout_s"),
           py::call_guard<py::gil_scoped_release>())
      .def("completed_steps", &GinGradCommScheduler::CompletedSteps)
      .def(
          "reconfigure_order",
          [](GinGradCommScheduler& self,
             const py::sequence& buckets,
             const std::vector<int>& dense_order,
             const std::vector<int>& expert_order) {
            std::vector<GinBucketDesc> parsed = ParseBuckets(buckets);
            py::gil_scoped_release release;
            self.ReconfigureOrder(parsed, dense_order, expert_order);
          },
          py::arg("buckets"),
          py::arg("dense_order"),
          py::arg("expert_order"))
      .def("set_profiling",
           &GinGradCommScheduler::SetProfiling,
           py::arg("enabled"))
      .def("is_profiling", &GinGradCommScheduler::IsProfiling)
      .def("record_profile_anchor", &GinGradCommScheduler::RecordProfileAnchor)
      .def("record_profile_bwd_end", &GinGradCommScheduler::RecordProfileBwdEnd)
      .def("get_step_profile", [](GinGradCommScheduler& self) {
        GinStepProfile prof;
        {
          py::gil_scoped_release release;
          prof = self.GetStepProfile();
        }
        return StepProfileToPy(prof);
      });
}

}  // namespace pybind
}  // namespace paddle
