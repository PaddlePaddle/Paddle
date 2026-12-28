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

#include <cstddef>
#include <cstdint>
#include <memory>
#include <tuple>
#include <vector>

#include "paddle/fluid/distributed/collective/gin_overlap/grad_comm_scheduler.h"
#include "paddle/fluid/distributed/collective/process_group_nccl.h"
#include "paddle/phi/api/include/context_pool.h"
#include "paddle/phi/backends/gpu/gpu_context.h"
#include "paddle/phi/backends/gpu/gpu_info.h"
#include "paddle/phi/common/place.h"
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
using distributed::ProcessGroupNCCL;

py::object StepProfileToPy(const GinStepProfile& prof) {
  if (!prof.valid) return py::none();
  static const char* kOpNames[kGinProfNumOps] = {
      "intra_copy", "intra_sum", "put", "final_sum", "gather"};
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
      if (op == kGinProfIntraSum || op == kGinProfFinalSum) {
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
// (kind, send_offset, signal_offset, shard_numel, arrive_offset,
//  recv_offset_0, recv_offset_1, depth_0, depth_1)
using BucketTuple = std::tuple<int,
                               int64_t,
                               int64_t,
                               int64_t,
                               int64_t,
                               int64_t,
                               int64_t,
                               int64_t,
                               int64_t>;
// (bucket, owner, arrive_offset, intra_arrive_offset)
using GatherTuple = std::tuple<int, int, int64_t, int64_t>;

GinGroupWindows ToWindows(const WindowsTuple& windows) {
  GinGroupWindows result;
  result.send_window = reinterpret_cast<void*>(std::get<0>(windows));
  result.recv_window = reinterpret_cast<void*>(std::get<1>(windows));
  result.host_window = reinterpret_cast<void*>(std::get<2>(windows));
  return result;
}

std::vector<GinBucketDesc> ParseBuckets(
    const std::vector<BucketTuple>& buckets) {
  std::vector<GinBucketDesc> parsed;
  parsed.reserve(buckets.size());
  for (const auto& [kind, send, sig, numel, arr, r0, r1, d0, d1] : buckets) {
    parsed.push_back({kind, send, sig, numel, arr, {r0, r1}, {d0, d1}});
  }
  return parsed;
}

std::unique_ptr<GinGradCommScheduler> CreateScheduler(
    ProcessGroupNCCL* dense_group,
    ProcessGroupNCCL* expert_group,
    const WindowsTuple& dense_windows,
    const WindowsTuple& expert_windows,
    const std::vector<BucketTuple>& buckets,
    const std::vector<int>& dense_order,
    const std::vector<int>& expert_order,
    int64_t credit_intra_offset,
    int64_t credit_inter_offset,
    int64_t credit_expert_offset,
    const std::vector<GatherTuple>& gather,
    int num_window_marks,
    int num_tail_marks) {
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
  config.gather.reserve(gather.size());
  for (const GatherTuple& gather_tuple : gather) {
    GinGatherDesc gather_desc;
    gather_desc.bucket = std::get<0>(gather_tuple);
    gather_desc.owner = std::get<1>(gather_tuple);
    gather_desc.arrive_offset = std::get<2>(gather_tuple);
    gather_desc.intra_arrive_offset = std::get<3>(gather_tuple);
    config.gather.push_back(gather_desc);
  }
  config.num_window_marks = num_window_marks;
  config.num_tail_marks = num_tail_marks;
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
           py::keep_alive<1, 2>(),
           py::keep_alive<1, 3>(),
           R"DOC(
           Builds the scheduler from plain data. dense_group / expert_group
           are ProcessGroupNCCL objects (expert_group may be None without
           expert buckets) whose device communicators exist; *_windows are
           (send, recv, host) window handles of each group; buckets holds one
           (kind, send_offset, signal_offset, shard_numel, arrive_offset,
           recv_offset_0, recv_offset_1, depth_0, depth_1) per bucket id;
           gather holds one (bucket, owner, arrive_offset,
           intra_arrive_offset) per Muon 2D bucket.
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
             const std::vector<BucketTuple>& buckets,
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

  // Internal test helper exposing ProcessGroupNCCL::Copy2DToPeers directly so
  // multi-GPU tests can exercise strided 2D LSA copies (cudaMemcpy2DAsync) and
  // their bounds/argument checks on real GPUs.
  // Each copy tuple is:
  //   (src_window, src_offset, src_pitch,
  //    dst_window, dst_offset, dst_pitch,
  //    width, height, peer).
  using Copy2DTuple = std::tuple<uint64_t,
                                 size_t,
                                 size_t,
                                 uint64_t,
                                 size_t,
                                 size_t,
                                 size_t,
                                 size_t,
                                 int>;
  gin.def(
      "_copy_2d_to_peers",
      [](ProcessGroupNCCL& pg, const std::vector<Copy2DTuple>& copies) {
        std::vector<distributed::Copy2DToPeersArgs> args;
        args.reserve(copies.size());
        for (const auto& [src_win,
                          src_off,
                          src_pitch,
                          dst_win,
                          dst_off,
                          dst_pitch,
                          width,
                          height,
                          peer] : copies) {
          distributed::Copy2DToPeersArgs item;
          item.src_window = reinterpret_cast<void*>(src_win);
          item.src_offset = src_off;
          item.src_pitch = src_pitch;
          item.dst_window = reinterpret_cast<void*>(dst_win);
          item.dst_offset = dst_off;
          item.dst_pitch = dst_pitch;
          item.width = width;
          item.height = height;
          item.peer = peer;
          args.push_back(item);
        }
        const auto place =
            phi::GPUPlace(phi::backends::gpu::GetCurrentDeviceId());
        auto* dev_ctx = static_cast<phi::GPUContext*>(
            phi::DeviceContextPool::Instance().Get(place));
        py::gil_scoped_release release;
        pg.Copy2DToPeers(args, dev_ctx->stream());
      },
      py::arg("pg"),
      py::arg("copies"));
}

}  // namespace pybind
}  // namespace paddle
