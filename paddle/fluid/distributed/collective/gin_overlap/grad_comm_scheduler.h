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

// GinGradCommScheduler: the reduce_scatter of the sharding-stage1 gradient
// buckets, split into stages built on the GIN primitives of ProcessGroupNCCL
// and released in the overlap windows of the backward pass.
//
// Terms
//   - bucket: a FusedCommBuffer; its grad_storage is a range of the send
//     window of its group. Buckets are numbered by one index across dense and
//     expert buckets (the bucket table).
//   - shard: the part of a bucket this rank owns after the reduce.
//   - window: memory registered on the communicator of a group. Each group
//     has a send window (the grad_storage of its buckets), a recv window (the
//     recv pool) and a host window (pinned host memory holding the u64
//     counters, read by the CPU).
//   - mark: a cudaEvent recorded on the compute stream. Work submitted to a
//     side stream waits on a mark first, so it never starts before the
//     gradients it reads are written.
//   - release: deciding that one op of one bucket may run now and submitting
//     it to the GPU.
//   - credit: after a receiver is done with a slot of its recv pool it adds 1
//     to a counter of the sender; the sender writes that slot again only once
//     the counter reaches its target.
//   - owner: the rank a Muon 2D bucket finally belongs to.
//   - proxy thread: the thread that releases everything left after
//     ReleaseAsync() (or the fallback of FinishStep()).
//
// Groups
//   - Dense buckets use the sharding group, expert buckets the moe_sharding
//     group. Both must be laid out node-major: the LSA team of the device
//     communicator is the node, rank_in_node = rank % ranks_per_node and
//     node_index = rank / ranks_per_node.
//
// Ops of a dense bucket (rank (node_index, rank_in_node) owns column
// rank_in_node, i.e. blocks {n * ranks_per_node + rank_in_node}):
//   1. INTRA_COPY: writes this rank's blocks of column l into this rank's row
//      of the intra-node segment of node-local rank l in ring-rotated peer
//      order (via CopyToPeers when num_nodes == 1, or Copy2DToPeers when
//      num_nodes > 1), then IncrementPeerCounter adds 1 to this rank's
//      intra-node arrival counter of the bucket on l.
//   2. INTRA_SUM: each block of this rank's column becomes the sum over the
//      node (LaunchIntraNodeSum, in place), then IncrementPeerCounter returns
//      an intra-node credit to the other ranks of the node.
//   3. PUT: block n of this column goes to the rank with the same
//      rank_in_node on node n, into row node_index of its inter-node segment,
//      incrementing its signal counter of the bucket.
//   4. FINAL_SUM: shard = sum over nodes * scale (LaunchFinalSum), then
//      IncrementPeerCounter returns an inter-node credit.
// An expert bucket has PUT (to every other rank of the expert group) and
// FINAL_SUM (with an expert credit). A Muon 2D bucket also has GATHER: after
// FINAL_SUM this rank's shard is written to the same offset of the owner's
// send window. For multi-node, multi-rank-per-node dense 2D buckets, each
// non-owner node first copies its shards intra-node to the local rank
// matching the owner's rank_in_node (the relay), which then sends one
// contiguous same-rail Put of ranks_per_node shards to the owner; otherwise
// each rank writes directly to the owner (CopyToPeers within the node, Put
// across nodes). Each arrival adds 1 to a counter, and the owner waits for all
// shards in FinishStep().
//
// Rules
//   - Each op starts at the next unreleased bucket of the fixed release order
//     of its kind and releases every bucket it can; it stops at the first one
//     that cannot go. The orders must be the same on all ranks.
//   - Counters accumulate across steps and only grow by increments of 1; the
//     CPU never writes them. A receiver's target is the number of increments
//     the counter has received once the awaited writes have arrived.
//   - GPU work waits only on local events (marks, side-stream events); remote
//     counters are read on the CPU before release.
//   - Every bucket goes through all of its ops every step.
//   - The release state has one writer: the caller of Release() while the
//     scheduler is idle, the proxy thread while it runs.
#pragma once

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "paddle/common/macros.h"
#include "paddle/fluid/distributed/collective/gin_overlap/gather_route.h"

namespace paddle {
namespace distributed {

class ProcessGroupNCCL;

// Ops of Release(), OR-ed together. The values are exported to Python.
enum GinGradCommOp : int {
  kGinOpIntraCopy = 1,
  kGinOpIntraSum = 2,
  kGinOpPut = 4,
  kGinOpFinalSum = 8,
  kGinOpGather = 16,
};

// Kind of a bucket of the bucket table.
enum GinBucketKind : int {
  kGinDenseBucket = 0,
  kGinExpertBucket = 1,
};

// Window handles of one group, as returned by register_comm_buffer() /
// alloc_host_window() of its ProcessGroupNCCL.
struct GinGroupWindows {
  void* send_window{nullptr};
  void* recv_window{nullptr};
  void* host_window{nullptr};
};

// One bucket of the bucket table. Offsets are bytes.
struct GinBucketDesc {
  int kind{kGinDenseBucket};
  // Range of the bucket in the send window of its group.
  int64_t send_offset{0};
  // u64 signal counter of the bucket in the host window, incremented by the
  // puts of the other ranks.
  int64_t signal_offset{0};
  // Elements of this rank's shard (bucket numel / group size).
  int64_t shard_numel{0};
  // Start of the 16 intra-node arrival counters of a dense bucket in the host
  // window; counter l gets 1 added by node-local rank l per INTRA_COPY of the
  // bucket (once per step). Unused for experts.
  int64_t arrive_offset{0};
  // Slot of the bucket in the recv window: dense = [intra-node segment,
  // inter-node (or row-recv in mesh2d) segment], expert = [expert (or
  // row-recv in mesh2d) segment, unused].
  int64_t recv_offset[2]{0, 0};
  // Predecessor distance of each slot: how much smaller the release sequence
  // number of the previous holder of the slot is (1..n, n = the bucket itself
  // one step earlier); -1 = no slot, no credit to wait for.
  int64_t depth[2]{-1, -1};
  // Mesh2D-only fields (ignored when mesh2d is inactive for this bucket's
  // kind):
  //   row_send_offset: [C][R][shard_numel] slot in row_group recv window when
  //     row_send_depth >= 1; 0 with row_send_depth == -1 when absent (e.g.
  //     column-major mesh2d reading directly from send_window).
  //   col_work_offset: [R][shard_numel] slot in col_group recv window.
  //   col_recv_offset: [R - 1][shard_numel] slot in col_group recv window.
  //   col_signal_offset: u64 signal counter in col_group host window.
  int64_t row_send_offset{0};
  int64_t row_send_depth{-1};
  int64_t col_work_offset{0};
  int64_t col_work_depth{-1};
  int64_t col_recv_offset{0};
  int64_t col_recv_depth{-1};
  int64_t col_signal_offset{0};
};

// One Muon 2D bucket.
struct GinGatherDesc {
  int bucket{0};
  // Owner, a group rank of the bucket's full group (0..R*C*L-1 in mesh2d).
  int owner{0};
  // Inter-node arrival counter in the group / row_group host window (direct:
  // each gather put from another node adds 1 on owner; mesh2d: each put along
  // row_group adds 1 — Hop-1 in row-major or Hop-2 in column-major).
  int64_t arrive_offset{0};
  // Start of the 16 same-node arrival counters of the bucket in the host
  // window (node-local sender l adds 1 to counter l per gather).
  int64_t intra_arrive_offset{0};
  // Mesh2D-only: arrival counter in col_group host window (each put along
  // col_group adds 1 — Hop-2 in row-major or Hop-1 in column-major).
  int64_t col_arrive_offset{0};
};

// Optional 2D-mesh inter-node decomposition (R rows x C cols of nodes) for one
// bucket kind (dense or expert). When enabled, dense_group/expert_group holds
// the row_group (size C * L) and col_group holds the same-rail column group
// (size R, ranks_per_node == 1); no full-cluster device communicator is needed.
struct GinMeshGroupConfig {
  bool enabled{false};
  int mesh_rows{1};
  int mesh_cols{1};
  ProcessGroupNCCL* col_group{nullptr};
  GinGroupWindows col_windows;
  int64_t credit_col_offset{0};
};

struct GinGradCommSchedulerConfig {
  // Sharding group (or row_group in mesh2d) of the dense buckets and
  // moe_sharding group (or expert row_group in mesh2d) of the expert buckets
  // (nullptr without expert buckets). Their device communicators must exist.
  ProcessGroupNCCL* dense_group{nullptr};
  ProcessGroupNCCL* expert_group{nullptr};
  GinGroupWindows dense_windows;
  GinGroupWindows expert_windows;
  // Optional 2D-mesh decomposition configs (disabled by default -> direct).
  GinMeshGroupConfig dense_mesh;
  GinMeshGroupConfig expert_mesh;
  // Indexed by bucket id.
  std::vector<GinBucketDesc> buckets;
  // Fixed release orders: permutations of the dense / expert bucket ids.
  std::vector<int> dense_order;
  std::vector<int> expert_order;
  // Counter areas in the host windows: 16 intra-node credits (dense), one
  // inter-node (or row in mesh2d) credit per node/col (dense), one expert (or
  // expert row in mesh2d) credit per expert/col rank (expert).
  int64_t credit_intra_offset{0};
  int64_t credit_inter_offset{0};
  int64_t credit_expert_offset{0};
  // Muon 2D buckets; empty without Muon.
  std::vector<GinGatherDesc> gather;
  // Size of the mark ring of Release().
  int num_window_marks{1024};
};

// Op index ordering across profiling arrays returned by GetStepProfile().
enum GinProfOp : int {
  kGinProfIntraCopy = 0,
  kGinProfIntraSum = 1,
  kGinProfPut = 2,
  kGinProfFinalSum = 3,
  kGinProfGather = 4,
  kGinProfRowSum = 5,
  kGinProfColPut = 6,
  kGinProfNumOps = 7,
};

struct GinOpProfile {
  bool recorded{false};
  float start_ms{0.f};
  float end_ms{0.f};
  bool in_proxy{false};
  int window_id{-1};
  int blocks{0};
};

struct GinBucketProfile {
  int bucket{0};
  int kind{kGinDenseBucket};
  int64_t shard_bytes{0};
  int64_t total_bytes{0};
  bool is_2d{false};
  bool is_owner{false};
  bool has_ready{false};
  float ready_ms{0.f};
  std::array<GinOpProfile, kGinProfNumOps> ops;
};

// Blocker codes shared by GinWindowProfile::blockers and StuckReportLocked()
// (1..6 and 9..16 match remote/mesh2d counter kinds: intra_credit,
// intra_arrive, inter_credit, expert_credit, inter_signal, expert_signal, and
// mesh2d reduce-scatter/gather counters).
enum GinProfBlocker : int {
  kGinProfBlockerDone = -1,
  kGinProfBlockerNotReady = 0,
  kGinProfBlockerIntraCredit = 1,
  kGinProfBlockerIntraArrive = 2,
  kGinProfBlockerInterCredit = 3,
  kGinProfBlockerExpertCredit = 4,
  kGinProfBlockerInterSignal = 5,
  kGinProfBlockerExpertSignal = 6,
  kGinProfBlockerPrevOpPending = 7,
  kGinProfBlockerOpNotSelected = 8,
  kGinProfBlockerRowCredit = 9,
  kGinProfBlockerColCredit = 10,
  kGinProfBlockerRowSignal = 11,
  kGinProfBlockerColSignal = 12,
  kGinProfBlockerLocalRowSum = 13,
  kGinProfBlockerLocalFinalSum = 14,
  kGinProfBlockerRowGatherArrive = 15,
  kGinProfBlockerColGatherArrive = 16,
  // Pseudo-blocker: COMM queue stopped because BucketTotalBytes exceeds
  // max_bucket_bytes. In Blocker, value = bucket total bytes, target =
  // max_bucket_bytes, and sender / peer are -1 (not applicable).
  kGinProfBlockerBucketSizeLimit = 17,
};

struct GinWindowProfile {
  int window_id{0};
  bool has_gpu_ms{false};
  float gpu_ms{0.f};
  int ops_mask{0};
  int intra_blocks{0};
  int final_blocks{0};
  int64_t max_bucket_bytes{0};
  // Per-window released op counts (fixed 7-slot layout):
  //   [0] intra_copy
  //   [1] intra_sum
  //   [2] dense put (direct: PUT; mesh2d: ROW_PUT + COL_PUT)
  //   [3] expert put (direct: PUT; mesh2d: ROW_PUT + COL_PUT)
  //   [4] dense sum (direct: FINAL_SUM; mesh2d: ROW_SUM + FINAL_SUM)
  //   [5] expert sum (direct: FINAL_SUM; mesh2d: ROW_SUM + FINAL_SUM)
  //   [6] gather (submitted gather puts/copies)
  std::array<int, 7> released{};
  // First GinProfBlocker code per queue (fixed 6-slot layout):
  //   [0] intra_copy, [1] intra_sum,
  //   [2] dense put (mesh2d: ROW_PUT while pending, falling back to COL_PUT
  //       once ROW_PUT finishes; COL_PUT has no separate slot),
  //   [3] expert put (mesh2d: ROW_PUT while pending, falling back to COL_PUT
  //       once ROW_PUT finishes; COL_PUT has no separate slot),
  //   [4] dense final_sum (mesh2d: FINAL_SUM; ROW_SUM has no separate slot),
  //   [5] expert final_sum (mesh2d: FINAL_SUM; ROW_SUM has no separate slot).
  // Mesh2D ROW_SUM / COL_PUT per-bucket timings are recorded separately in
  // GinBucketProfile::ops under kGinProfRowSum / kGinProfColPut.
  std::array<int, 6> blockers{};
};

struct GinStepProfile {
  bool valid{false};
  int64_t step{0};
  int num_buckets{0};
  int num_dense{0};
  int num_expert{0};
  int dense_ranks_per_node{1};
  int dense_num_nodes{1};
  int expert_size{0};
  int window_marks_recorded{0};
  bool has_bwd_end{false};
  float bwd_end_ms{0.f};
  float finish_end_ms{0.f};
  double proxy_wait_cpu_ms{0.0};
  double wait_owned_gathers_cpu_ms{0.0};
  double join_flush_cpu_ms{0.0};
  double finish_total_cpu_ms{0.0};
  std::vector<GinBucketProfile> buckets;
  std::vector<GinWindowProfile> windows;
};

class GinGradCommScheduler {
 public:
  explicit GinGradCommScheduler(const GinGradCommSchedulerConfig& config);
  ~GinGradCommScheduler();

  // Bucket `bucket` is complete. `scale` is the factor of the reduce op (1/N
  // for AVG, 1 for SUM), applied in its FINAL_SUM. Raises on a second report
  // of the same bucket in this step. Records `ready_event_[bucket]` on the
  // compute stream in both idle and running states so every op of the bucket
  // waits on its own ready event; while the proxy thread runs it also
  // publishes the bucket and wakes the proxy thread.
  void BucketReady(int bucket, float scale);

  // Tries the selected ops once each in pipeline order (INTRA_COPY, INTRA_SUM,
  // PUT, FINAL_SUM, GATHER; in mesh2d, PUT covers ROW_PUT / COL_PUT and
  // FINAL_SUM covers ROW_SUM / FINAL_SUM) without waiting on remote counters,
  // lazily recording a mark on the compute stream only when at least one op
  // actually submits GPU work. intra_sum_blocks / final_sum_blocks are the
  // grid sizes of the INTRA_SUM / FINAL_SUM (and mesh2d ROW_SUM) kernels
  // released by this call; a count must be positive when its op is selected.
  // When max_bucket_bytes > 0, COMM queues (INTRA_COPY, PUT, and mesh2d
  // COL_PUT) stop before releasing a bucket whose total size exceeds
  // max_bucket_bytes (0 means unlimited; SM sum ops and GATHER are unaffected).
  // Does nothing unless idle. Raises with the op and bucket when a submission
  // fails.
  void Release(int ops,
               int intra_sum_blocks,
               int final_sum_blocks,
               int64_t max_bucket_bytes = 0);

  // Hands release over to the proxy thread under a fixed handover mark
  // recorded on the compute stream; the proxy thread loops over the ops until
  // the step is released, using intra_sum_blocks / final_sum_blocks for
  // INTRA_SUM / FINAL_SUM (and mesh2d ROW_SUM) until FinishStep() signals that
  // GPU backward has completed. Does nothing unless idle.
  void ReleaseAsync(int intra_sum_blocks, int final_sum_blocks);

  // Ends the step: checks that every bucket was reported, records
  // `bwd_end_event_` on the compute stream so the proxy thread can upgrade
  // tail sum kernels to full-SM block counts once GPU backward completes,
  // hands over to the proxy thread if that has not happened (its sums start
  // at 16 / 64 blocks before upgrading once `bwd_end_event_` completes), and
  // waits for the step to be released (raises with a per-op report after
  // timeout_s seconds). Then the owner waits for its 2D buckets, the compute
  // stream waits on the final events of every bucket and on this step's
  // gathers, the GIN contexts of all active groups (including col_group in
  // mesh2d) are flushed on the compute stream, and the next step begins. When
  // FinishStep() raises, the per-step state is not reset and the scheduler
  // cannot be used again: the caller must stop training instead of calling
  // BucketReady() / FinishStep() for another step.
  void FinishStep(double timeout_s);

  // Number of steps finished by FinishStep().
  int64_t CompletedSteps() const;

  // Reconfigures the release orders and per-bucket recv-pool slots / depths
  // between steps (must be called while idle after FinishStep() and after a
  // global device sync + barrier over each affected group so no peer is still
  // reading old recv slots). Only recv-pool slot offset and depth fields
  // (recv_offset, depth, and in mesh2d mode row_send_*, col_work_*,
  // col_recv_*) of `buckets` may change; monotonic host-window counters and
  // step_ are preserved.
  void ReconfigureOrder(const std::vector<GinBucketDesc>& buckets,
                        const std::vector<int>& dense_order,
                        const std::vector<int>& expert_order);

  // Dynamic per-step GPU-event profiling API (disabled by default; events are
  // lazily allocated on first enable).
  void SetProfiling(bool enabled);
  bool IsProfiling() const;
  void RecordProfileAnchor();
  void RecordProfileBwdEnd();
  GinStepProfile GetStepProfile();

 private:
  DISABLE_COPY_AND_ASSIGN(GinGradCommScheduler);

  struct Group {
    ProcessGroupNCCL* pg{nullptr};
    GinGroupWindows windows;
    char* send{nullptr};
    size_t send_bytes{0};
    char* recv{nullptr};
    size_t recv_bytes{0};
    const char* host{nullptr};
    size_t host_bytes{0};
    int size{0};
    int rank{0};
    int ranks_per_node{1};
    int rank_in_node{0};
    int num_nodes{1};
    int node_index{0};
  };

  // What a blocked op waits for. For counter-based blockers (1..6, 9..16),
  // value / target are u64 counter counts and sender / peer identify the rank
  // when applicable (-1 otherwise). For kGinProfBlockerBucketSizeLimit (17),
  // value / target are byte counts (bucket total bytes / max_bucket_bytes)
  // and sender / peer are -1.
  struct Blocker {
    int counter{0};
    int sender{-1};
    int peer{-1};
    uint64_t value{0};
    uint64_t target{0};
  };

  // Peer ring indexing: peer(i) = i * stride + offset for i in [0, count).
  struct PeerRing {
    const Group& group;
    int count;
    int self;
    int stride;
    int offset;
  };

  struct GatherEntry {
    GinGatherDesc gather_desc;
    GinGatherRoute route;
  };

  enum class RecvRowLayout {
    // Receiver has one row per rank in the ring (direct mode).
    kAllRanks,
    // Receiver omits its own row (mesh2d mode, compact C - 1 or R - 1 rows).
    kSkipSelf,
  };

  struct RingPutLayout {
    void* src_window{nullptr};
    int64_t src_base{0};
    int64_t src_stride{0};
    int64_t dst_base{0};
    RecvRowLayout dst_row_layout{RecvRowLayout::kAllRanks};
    int64_t bytes{0};
  };

  enum class OpStage : int {
    kIntraCopy = 0,
    kIntraSum = 1,
    kPut = 2,
    kRowSum = 3,
    kColPut = 4,
    kFinalSum = 5,
  };

  struct OpQueue {
    OpStage stage;
    int kind;
  };

  PeerRing IntraPeerRing() const;
  PeerRing PutPeerRing(int kind) const;
  PeerRing ColPeerRing(int kind) const;

  void LookupGroupWindows(Group* group);
  void InitGroup(int kind,
                 ProcessGroupNCCL* pg,
                 const GinGroupWindows& windows);
  void InitMeshGroup(int kind, const GinMeshGroupConfig& mesh_config);
  void CheckTables(const std::vector<GinBucketDesc>& buckets,
                   const std::vector<int>& expert_order) const;
  void CreateStreamsAndEvents(int num_window_marks);
  void DestroyStreamsAndEvents();

  int TotalSize(int kind) const;
  int TotalNumNodes(int kind) const;
  int GlobalRank(int kind) const;
  int64_t BucketTotalBytes(int bucket) const;
  bool BucketExceedsLimit(int bucket) const;
  bool BucketSizeLimitBlocker(int bucket, Blocker* blocker) const;
  cudaEvent_t EnsureWindowMark();
  void RecordProfWindowMark(int win_id, cudaStream_t compute_stream);
  uint64_t HostCounter(const Group& group, int64_t byte_offset) const;
  uint64_t CreditTarget(int num_buckets, int position, int64_t depth) const;
  const int* UpstreamPosition(OpStage stage, int kind) const;

  static bool BlockedByCounter(uint64_t value,
                               uint64_t target,
                               int counter_kind,
                               Blocker* blocker);
  bool BlockedByPeerCredits(const PeerRing& ring,
                            int64_t credit_base,
                            uint64_t target,
                            int counter_kind,
                            Blocker* blocker) const;
  bool BlockedMeshSlotFree(int kind,
                           int bucket,
                           bool is_row_send,
                           Blocker* blocker) const;
  bool BlockedIntraCopy(int bucket, Blocker* blocker) const;
  bool BlockedIntraSum(int bucket, Blocker* blocker) const;
  bool BlockedPut(int kind, int bucket, Blocker* blocker) const;
  bool BlockedRowSum(int kind, int bucket, Blocker* blocker) const;
  bool BlockedColPut(int kind, int bucket, Blocker* blocker) const;
  bool BlockedFinalSum(int kind, int bucket, Blocker* blocker) const;

  void SendPeerCredits(const PeerRing& ring,
                       int64_t counter_offset,
                       cudaStream_t stream);
  void WaitPrevRingSlot(const std::vector<int>& order,
                        int bucket,
                        int64_t depth,
                        cudaStream_t stream,
                        const std::vector<cudaEvent_t>& prev_put_events,
                        const std::vector<cudaEvent_t>& prev_sum_events) const;
  int SubmitRingPuts(int bucket,
                     const PeerRing& ring,
                     const RingPutLayout& layout,
                     int64_t signal_offset,
                     cudaStream_t stream,
                     cudaEvent_t prev_event,
                     cudaEvent_t done_event,
                     int prof_op);
  void SubmitIntraCopy(int bucket);
  void SubmitIntraSum(int bucket);
  int SubmitPut(int kind, int bucket);
  void SubmitMeshRowSum(int kind, int bucket);
  int SubmitMeshColPut(int kind, int bucket);
  void SubmitFinalSum(int kind, int bucket);
  void SubmitGatherPut(int entry, cudaEvent_t wait_event);
  void DispatchGather(int entry, cudaEvent_t wait_event);
  void JoinBucket(int bucket, cudaStream_t stream) const;
  void Submit(int op, int bucket, const std::function<void()>& submit);

  template <typename BlockedFn, typename SubmitFn>
  bool ReleaseQueue(const std::vector<int>& order,
                    int* pos,
                    const int* upstream_pos,
                    BlockedFn&& blocked_fn,
                    SubmitFn&& submit_fn);
  // The per-op release functions; upstream dependencies come from
  // UpstreamPosition(). Each returns whether it released anything.
  bool ReleaseIntraCopy();
  bool ReleaseIntraSum(bool in_proxy);
  bool ReleasePut();
  bool ReleaseRowSum(bool in_proxy);
  bool ReleaseColPut();
  bool ReleaseFinalSum(bool in_proxy);
  bool ReleaseGather(bool use_window_mark);
  bool BlockedRelayGather(int entry, Blocker* blocker) const;
  bool ReleaseRelayGathers();
  void AfterFinalSum(int bucket, bool in_proxy);
  void MaybeUpgradeTailSumBlocks();

  bool IsStepDone() const;
  void StartProxy(int intra_sum_blocks, int final_sum_blocks);
  bool ConsumePublished();
  int RunStep();
  void ProxyMain();
  void WaitOwnedGathers(double timeout_s);
  bool OwnedGatherPending(int entry, std::string* why) const;
  void ResetStep();
  void Fail(int op, int bucket, const std::string& what);
  std::string ErrorText() const;

  bool CheckOpQueueBlocker(OpQueue queue, int bucket, Blocker* blocker) const;
  std::string StuckReportLocked() const;
  void InitProfileEventsLocked();
  void DestroyProfileEvents();
  void ActivateStepProfileLocked(cudaStream_t compute_stream,
                                 bool record_anchor = true);
  void RecordOpProfileStart(int op_idx, int bucket, cudaStream_t stream);
  void RecordOpProfileEnd(int op_idx,
                          int bucket,
                          cudaStream_t stream,
                          int blocks = 0);
  void SnapshotProfileLocked(double proxy_wait_cpu_ms,
                             double wait_owned_gathers_cpu_ms,
                             double join_flush_cpu_ms,
                             double finish_total_cpu_ms);

  int device_id_{0};
  int sm_count_{0};
  int full_intra_sum_blocks_{0};
  int full_final_sum_blocks_{0};
  Group groups_[2];
  Group col_groups_[2];
  bool mesh_enabled_[2]{false, false};
  GinMeshLayout mesh_layout_[2];
  int64_t credit_col_offset_[2]{0, 0};
  int64_t credit_intra_offset_{0};
  int64_t put_credit_offset_[2]{0, 0};

  std::vector<GinBucketDesc> buckets_;
  std::vector<int> orders_[2];
  // Position of each bucket in the order of its kind.
  std::vector<int> position_;
  // Gather entry of each bucket, -1 for a bucket that is not 2D.
  std::vector<int> gather_index_;
  std::vector<GatherEntry> gather_;

  cudaStream_t stream_intra_copy_{nullptr};
  cudaStream_t stream_intra_sum_{nullptr};
  cudaStream_t stream_put_{nullptr};
  cudaStream_t stream_col_put_{nullptr};
  // Runs both FINAL_SUM and mesh2d ROW_SUM so they never contend for SMs
  // concurrently during backward.
  cudaStream_t stream_final_sum_{nullptr};
  cudaStream_t stream_gather_put_{nullptr};
  cudaStream_t stream_gather_gate_{nullptr};
  // Per bucket, recorded by its last submission of each op.
  std::vector<cudaEvent_t> event_intra_copy_;
  std::vector<cudaEvent_t> event_intra_sum_;
  std::vector<cudaEvent_t> event_put_;
  std::vector<cudaEvent_t> event_row_sum_;
  std::vector<cudaEvent_t> event_col_put_;
  std::vector<cudaEvent_t> event_final_sum_;
  // Per bucket, recorded on the compute stream by BucketReady().
  std::vector<cudaEvent_t> ready_event_;
  // Per gather entry.
  std::vector<cudaEvent_t> event_gather_source_;
  std::vector<cudaEvent_t> event_gather_put_;
  std::vector<cudaEvent_t> window_marks_;
  int window_mark_index_{0};
  // Recorded once on the compute stream at StartProxy() and kept fixed for the
  // entire kRun tail.
  cudaEvent_t handover_mark_{nullptr};
  // Recorded on the compute stream at FinishStep() entry; once completed on
  // the GPU, the proxy thread upgrades tail sum kernels to full-SM blocks.
  cudaEvent_t bwd_end_event_{nullptr};

  // ---- accumulate across steps
  int64_t step_{0};
  // Per bucket: INTRA_COPY releases so far, the INTRA_SUM target.
  std::vector<uint64_t> copy_seq_;
  // Per bucket: puts this rank issued for it so far (direct PUT or mesh2d
  // ROW_PUT), the direct FINAL_SUM / mesh2d ROW_SUM target.
  std::vector<uint64_t> targets_;
  // Per bucket: mesh2d COL_PUTs this rank issued for it so far, the mesh2d
  // FINAL_SUM target.
  std::vector<uint64_t> col_targets_;
  // Per gather entry, owner only: steps waited for, the arrival target unit.
  std::vector<int64_t> gather_owner_step_;

  // ---- per-step release state (one writer, see the file header)
  // Position in the fixed order each op is released up to; indexed by bucket
  // kind into orders_[kind].
  int pos_intra_copy_{0};
  int pos_intra_sum_{0};
  int pos_put_[2]{0, 0};
  int pos_row_sum_[2]{0, 0};
  int pos_col_put_[2]{0, 0};
  int pos_final_sum_[2]{0, 0};
  std::vector<unsigned char> ready_;
  std::vector<float> scale_;
  cudaEvent_t current_mark_{nullptr};
  int intra_sum_blocks_{0};
  int final_sum_blocks_{0};
  int64_t max_bucket_bytes_{0};
  int window_marks_recorded_{0};
  bool bwd_end_reached_{false};
  std::vector<int> gather_pending_;
  std::vector<int> gather_put_entries_;
  int next_gather_put_ctx_offset_{0};
  std::vector<cudaEvent_t> relay_wait_event_;
  std::vector<int> relay_gather_pending_;
  // ---- per-step, caller thread only
  std::vector<unsigned char> reported_;
  int num_reported_{0};

  // ---- shared with the proxy thread, under mutex_
  mutable std::mutex mutex_;
  std::condition_variable cv_proxy_;
  std::condition_variable cv_main_;
  int state_{0};
  bool abort_{false};
  bool stop_{false};
  bool proxy_started_{false};
  int proxy_device_status_{0};
  // Fixed-size publish queue (length == buckets_.size()) for buckets reported
  // while the proxy thread runs. Main thread writes at publish_tail_; proxy
  // reads from publish_head_.
  std::vector<int> published_buckets_;
  int publish_head_{0};
  int publish_tail_{0};
  // Scale of a bucket reported while the proxy thread runs.
  std::vector<float> published_scale_;
  // Set with release semantics after FinishStep() records bwd_end_event_;
  // read with acquire semantics by the proxy thread before querying it.
  std::atomic<bool> bwd_end_recorded_{false};
  // Failure recorded by a release function.
  int err_op_{0};
  int err_bucket_{-1};
  std::string err_what_;
  // Submission in progress: op * activity scale + bucket + 1, 0 = none.
  std::atomic<int> activity_{0};

  // ---- dynamic GPU-event profiling state (lazily allocated on first enable)
  static constexpr int kMaxProfWindows = 512;
  bool profile_enabled_{false};
  bool step_prof_active_{false};
  bool prof_events_initialized_{false};
  bool prof_anchor_recorded_{false};
  bool prof_bwd_end_recorded_{false};
  bool prof_in_proxy_{false};
  int prof_current_window_{-1};

  cudaEvent_t prof_anchor_event_{nullptr};
  cudaEvent_t prof_bwd_end_event_{nullptr};
  cudaEvent_t prof_finish_end_event_{nullptr};
  std::vector<cudaEvent_t> prof_ready_events_;
  std::array<std::vector<cudaEvent_t>, kGinProfNumOps> prof_op_start_events_;
  std::array<std::vector<cudaEvent_t>, kGinProfNumOps> prof_op_end_events_;
  std::vector<cudaEvent_t> prof_window_mark_events_;

  // Live per-step profiling metadata (single writer while proxy runs).
  std::vector<unsigned char> prof_ready_recorded_;
  std::array<std::vector<unsigned char>, kGinProfNumOps> prof_op_recorded_;
  std::array<std::vector<unsigned char>, kGinProfNumOps> prof_op_in_proxy_;
  std::array<std::vector<int>, kGinProfNumOps> prof_op_window_;
  std::array<std::vector<int>, kGinProfNumOps> prof_op_blocks_;
  std::vector<GinWindowProfile> prof_windows_;

  // Snapshot saved at end of FinishStep() for GetStepProfile() to read.
  struct ProfSnapshot {
    bool valid{false};
    int64_t step{0};
    int window_marks_recorded{0};
    bool bwd_end_recorded{false};
    double proxy_wait_cpu_ms{0.0};
    double wait_owned_gathers_cpu_ms{0.0};
    double join_flush_cpu_ms{0.0};
    double finish_total_cpu_ms{0.0};
    std::vector<unsigned char> ready_recorded;
    std::array<std::vector<unsigned char>, kGinProfNumOps> op_recorded;
    std::array<std::vector<unsigned char>, kGinProfNumOps> op_in_proxy;
    std::array<std::vector<int>, kGinProfNumOps> op_window;
    std::array<std::vector<int>, kGinProfNumOps> op_blocks;
    std::vector<GinWindowProfile> windows;
  } last_prof_;

  std::thread proxy_;
};

}  // namespace distributed
}  // namespace paddle
