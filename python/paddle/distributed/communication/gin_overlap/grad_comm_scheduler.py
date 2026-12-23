# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Builds the GinGradCommScheduler of a sharding-stage1 optimizer: picks and checks the buckets, lays out the windows,
the recv pool and the host windows, moves each bucket's grad_storage into its send window, and hands the tables to
the C++ scheduler (paddle/fluid/distributed/collective/gin_overlap/grad_comm_scheduler.h).

Layout
  - Each group (sharding group for dense buckets, moe_sharding group for expert buckets) has a send window (the
    grad_storage of its buckets, 256 B aligned each), a recv window (the recv pool) and a host window (the u64
    counters).
  - Recv pool: dense = [intra-node segment][inter-node segment], expert = [expert segment]. Each segment is a ring:
    buckets take one slot each in the release order and wrap to the start when the rest does not fit. The
    predecessor distance d of a slot (1..n, n = the bucket itself one step earlier) gives the credit target.
    Step 1 starts with an estimated release order from parameter positions and records the actual bucket completion
    order; after Step 1 finishes, the scheduler reconfigures the release order and recv-pool ring layout in place
    without reallocating windows.
  - Host window, dense group: one signal counter per dense bucket; 16 intra-node credits; one inter-node credit per
    node; 16 intra-node arrival counters per dense bucket; the dense 2D-gather arrival counters. Expert group: one
    signal counter per expert bucket; one expert credit per group rank; the expert 2D-gather arrival counters.
  - The layout must be identical on all ranks (dense over the sharding group, expert over the moe_sharding group);
    init checks it with a crc.
Buckets have one index across both kinds: dense buckets 0..nd-1, expert buckets nd..nd+ne-1
(``bucket._gin_bucket_index``). The layout uses the index within the kind.

Environment Variables
  - ``PADDLE_GIN_CONNECTION_TYPE`` (compatibility alias ``GIN_CONNECTION_TYPE`` with lower precedence): GIN connection
    topology for device communicators. When unset (default), ``sharding`` (dense) uses ``'rail'``
    (``NCCL_GIN_CONNECTION_RAIL``) and ``moe_sharding`` (expert) uses ``'rail'`` when ``ranks_per_node == 1``
    (identical QP count to ``'full'`` and compatible with rail-only fabrics) or automatically switches to ``'full'``
    (``NCCL_GIN_CONNECTION_FULL``) when ``ranks_per_node > 1``. Explicitly setting ``'full'`` uses
    ``NCCL_GIN_CONNECTION_FULL`` for all groups; explicitly setting ``'rail'`` requires ``NCCL_GIN_CONNECTION_RAIL``
    for all groups (raising if ``moe_sharding`` has ``ranks_per_node > 1``). Rail-only mode requires runtime
    NCCL >= 2.31.0.
  - ``PADDLE_GIN_CONTEXTS`` (compatibility alias ``GIN_CONTEXTS`` with lower precedence): positive integer hint (>= 1)
    for GIN contexts requested per device communicator; default ``2`` (reduced from ``8`` to lower per-GPU GDAKI QP
    usage).
  - ``PADDLE_GIN_INTER_ALGO`` (compatibility alias ``GIN_INTER_ALGO`` with lower precedence): inter-node strategy,
    ``'auto'`` (default), ``'direct'``, or ``'mesh2d'``. Under ``'auto'``, groups with more than
    ``PADDLE_GIN_MESH_THRESHOLD`` (alias ``GIN_MESH_THRESHOLD``, default ``64``) nodes switch to two-hop 2D mesh
    (``R x C``). ``PADDLE_GIN_MESH_SHAPE`` (alias ``GIN_MESH_SHAPE``, format ``'RxC'``) optionally overrides the
    ``sharding`` (dense) group mesh shape when ``inter_algo != 'direct'``.
"""

import copy
import math
import os
import statistics
import zlib
from collections import Counter

import paddle
import paddle.distributed as dist
from paddle.base import core
from paddle.distributed.fleet.utils.log_util import logger
from paddle.utils import strtobool

_LIB = getattr(core, "gin_overlap", None)

INTRA_COPY = _LIB.INTRA_COPY if _LIB is not None else None
INTRA_SUM = _LIB.INTRA_SUM if _LIB is not None else None
PUT = _LIB.PUT if _LIB is not None else None
FINAL_SUM = _LIB.FINAL_SUM if _LIB is not None else None
GATHER = _LIB.GATHER if _LIB is not None else None
GinGradCommScheduler = _LIB.GinGradCommScheduler if _LIB is not None else None

_BUILD_HINT = (
    "this Paddle was built without gin_overlap (WITH_GIN_OVERLAP): it needs WITH_DISTRIBUTE, WITH_GPU and WITH_NCCL, "
    "CUDA >= 13.0, NCCL >= 2.30.7 with nccl_device.h (runtime NCCL >= 2.31.0 for default rail mode), "
    "and a CUDA arch >= 9.0"
)

# Default GIN contexts requested for each device communicator (a hint; reduced from 8 to 2).
# Overridden by PADDLE_GIN_CONTEXTS (compatibility alias GIN_CONTEXTS).
GIN_CONTEXTS = 2
# Default node-count threshold above which inter_algo="auto" switches from
# direct inter-node puts to two-hop 2D mesh (RxC). Overridden by
# PADDLE_GIN_MESH_THRESHOLD (fallback GIN_MESH_THRESHOLD).
GIN_MESH_THRESHOLD = 64
# Size of the mark ring of release().
NUM_WINDOW_MARKS = 1024
# Tail marks per step = number of buckets + TAIL_EXTRA_MARKS: one for the hand-over, one per bucket reported after
# it, one per release_async() after it.
TAIL_EXTRA_MARKS = 1024
# Intra-node arrival counters per dense bucket (ranks per node <= 16).
_MAX_RANKS_PER_NODE = 16

# The GinGradCommScheduler of this process, None when gin_overlap is off. Set once by build_grad_comm_scheduler (one
# sharding optimizer per process). Read it on this module each time (grad_comm_scheduler.scheduler): a
# ``from ... import scheduler`` copies the value at import time, which is None.
scheduler = None


def _sharding_configs():
    from paddle.distributed import fleet

    return fleet.fleet._user_defined_strategy.hybrid_configs["sharding_configs"]


def _align(n, a=256):
    """n rounded up to a multiple of a. The actual requirements: dense send ranges and intra-node recv slots 16 B
    (float4 loads / stores of the sum kernels), counters 8 B (u64 atomics), window base and size 4096 B
    (kNCCLWindowAlignment; ncclMemAlloc and AllocHostWindow already pad the size). 256 is only a convenient
    multiple of the first two."""
    return (n + a - 1) // a * a


def _all_ranks_same(checks, world):
    """Collective: whether every (obj, group) of checks is identical on all ranks of its group (crc32 of repr(obj),
    one all_reduce MAX per group), combined with an all_reduce MIN over world."""
    all_same = True
    for obj, group in checks:
        crc = zlib.crc32(repr(obj).encode()) & 0x7FFFFFFF
        crc_max_and_neg_min = paddle.to_tensor([crc, -crc], dtype="int64")
        dist.all_reduce(crc_max_and_neg_min, op=dist.ReduceOp.MAX, group=group)
        all_same = (
            int(crc_max_and_neg_min[0]) == -int(crc_max_and_neg_min[1])
            and all_same
        )
    all_same_flag = paddle.to_tensor([int(all_same)], dtype="int32")
    dist.all_reduce(all_same_flag, op=dist.ReduceOp.MIN, group=world)
    return int(all_same_flag[0]) == 1


# ============================================================ unsupported configurations (raise at init)
_NO_HOOK_COLORS = ("dense_weight_no_hook", "moe_weight_no_hook")


def _check_compat(opt, where):
    """Configurations that raise for every sharding optimizer."""
    if strtobool(os.getenv("FLAGS_pp_check_naninf", "0")):
        raise RuntimeError(
            f"gin_overlap ({where}) does not support FLAGS_pp_check_naninf=1: the check scans a whole bucket before "
            "its communication, but gin_overlap already sends buckets during the backward pass, so it would read "
            "partial sums written by the side streams and may report a false inf/nan"
        )
    if dist.in_auto_parallel_align_mode():
        raise RuntimeError(
            f"gin_overlap ({where}) does not support align mode (FLAGS_enable_auto_parallel_align_mode=True): "
            "align mode already divides the loss, and the native path switches the gradient reduce to SUM, but "
            "gin_overlap would divide by the group size again"
        )
    hcg = opt._hcg
    if hcg.get_data_parallel_world_size() > 1:
        raise RuntimeError(
            f"gin_overlap ({where}) does not support dp_degree > 1 (got {hcg.get_data_parallel_world_size()}): "
            "the gradients would still need a data-parallel all_reduce after the sharding reduce"
        )
    if getattr(opt, "comm_overlap", False) or getattr(opt, "pp_overlap", False):
        raise RuntimeError(
            f"gin_overlap ({where}) cannot be combined with sharding_configs.comm_overlap or "
            "pp_configs.sharding_comm_overlap: both move the gradient communication of the same buckets"
        )
    if getattr(opt, "sd_release_grads", False):
        raise RuntimeError(
            f"gin_overlap ({where}) does not support release_gradients: grad_storage is reallocated every step, "
            "but a bucket's grad_storage is its range of a send window registered once at init"
        )


def _reject_reason(b, act):
    """Why bucket b makes this build fail; None = it does not. These are buckets the scheduler cannot take over
    *and* cannot leave to its own collective either, because reduce_gradients hands the whole step to the scheduler
    (it calls _comm_grads once per bucket and no longer runs the bucket's own grad_storage bookkeeping)."""
    if b._act != act:
        return f"act={b._act} (only {act} is supported for this kind of bucket)"
    if b._release_grads or b._free_grads_in_comm:
        return (
            f"release_grads={b._release_grads} free_grads_in_comm={b._free_grads_in_comm}: the gradient storage is "
            "freed or moved around the communication"
        )
    if b.grad_storage is None:
        return "grad_storage is None"
    if b.grad_storage.dtype != paddle.float32 or not b.use_main_grad:
        return f"gradients are not fp32 main_grad (dtype={b.grad_storage.dtype} use_main_grad={b.use_main_grad})"
    return None


def _fallback_reason(b, sync_ids=()):
    """Why bucket b keeps its own collective instead of being taken over; None = it can be taken over. These
    buckets stay on the original reduce_scatter / reduce path (FusedCommBuffer._comm_grads with _gin_scheduler
    None), which is correct, just not overlapped."""
    if id(b) in sync_ids:
        return "shared-parameter bucket (no-hook color, in _sync_only_buffer_ids), reduced synchronously by design"
    if b._comm_group is None or getattr(b._comm_group, "nranks", 1) <= 1:
        return (
            f"the communication group has {getattr(b._comm_group, 'nranks', 1)} rank: there is nothing to overlap "
            "(e.g. expert parallelism covers every GPU, so experts are not sharded)"
        )
    no_hook_colors = [
        p.color["color"]
        for p in b._params
        if isinstance(getattr(p, "color", None), dict)
        and p.color.get("color") in _NO_HOOK_COLORS
    ]
    if no_hook_colors:
        return (
            f'parameters with the no-hook color "{no_hook_colors[0]}" (e.g. the MTP-shared last layer): they get no '
            "per-parameter backward hook, so the bucket never reports itself as full"
        )
    if not b.need_reduce_scale_sync():
        return "all parameters of the bucket are frozen (need_reduce_scale_sync() is False), it is never sent"
    if not b._scale_after_comm and not b._use_reduce_avg:
        return (
            f"scale_after_comm={b._scale_after_comm} use_reduce_avg={b._use_reduce_avg}: the bucket is scaled in "
            "place before every _comm_grads call"
        )
    return None


def _release_order(opt, buckets):
    """Fixed release order (bucket indices within the kind), an estimate of the order in which buckets fill up in
    the backward pass: descending by the smallest index of the bucket's parameters in opt._parameter_list, ties
    broken by the larger bucket index. Affects only performance; all ranks get the same order. Raises on an empty
    bucket or a bucket parameter that is not in opt._parameter_list."""
    position = {p.name: i for i, p in enumerate(opt._parameter_list)}
    first_position = []
    for bucket in buckets:
        if not bucket._params:
            raise RuntimeError(
                "gin_overlap: a bucket has no parameters, so it has no place in the release order"
            )
        missing = [p.name for p in bucket._params if p.name not in position]
        if missing:
            raise RuntimeError(
                f"gin_overlap: {len(missing)} parameters of the bucket of {bucket._params[0].name} are not in the "
                f"optimizer's _parameter_list (e.g. {missing[:3]}), so the bucket has no place in the release order"
            )
        first_position.append(min(position[p.name] for p in bucket._params))
    return sorted(range(len(buckets)), key=lambda i: (-first_position[i], -i))


def _split_buckets(buckets, act, world, moe_group, sync_ids, where):
    """Splits buckets into (expert, dense) by the group each one reduces over: the moe_sharding group (expert) or
    the sharding group (dense). What a bucket holds does not matter, only its group does: with an expert parallel
    size of 1 a sub-model's experts are reduced over the sharding group like any other parameter, and a bucket may
    mix both kinds. A bucket the scheduler cannot take over keeps its own collective (_fallback_reason, logged once
    per sharding group), including one in a group of its own from its parameters' color["group"], for which there is
    no window. Raises only on a bucket that cannot be left alone either (_reject_reason)."""
    expert, dense, fallback, unsupported = [], [], [], []
    for bucket in buckets:
        reason = _reject_reason(bucket, act)
        if reason is not None:
            unsupported.append((bucket, reason))
            continue
        reason = _fallback_reason(bucket, sync_ids)
        if reason is None:
            if bucket._comm_group.id == world.id:
                dense.append(bucket)
                continue
            if moe_group is not None and bucket._comm_group.id == moe_group.id:
                expert.append(bucket)
                continue
            reason = (
                "the bucket is in neither the sharding nor the moe_sharding group (its parameters carry their own "
                "color['group']), so there is no window for it"
                + (
                    "; there is no moe_sharding group (no expert parallelism)"
                    if moe_group is None
                    else ""
                )
            )
        fallback.append((bucket, reason))
    if unsupported:
        raise RuntimeError(
            f"gin_overlap ({where}): {len(unsupported)}/{len(buckets)} buckets cannot be used with gin_overlap.\n  "
            + "\n  ".join(_by_reason(unsupported))
        )
    # the first rank of this sharding group, not global rank 0: with pipeline parallelism every stage has its own
    # buckets (the MTP-shared no-hook layer, for instance, is in the last stage only), so a warning from global
    # rank 0 alone would hide the fallback buckets of every other stage
    if fallback and world.rank == 0:
        logger.warning(
            f"[gin_overlap] {where} (global rank {dist.get_rank()}): {len(fallback)}/{len(buckets)} buckets keep "
            "their own reduce_scatter / reduce (not overlapped, numerically unchanged).\n  "
            + "\n  ".join(_by_reason(fallback))
        )
    return expert, dense


def _by_reason(buckets_with_reason):
    """One line per reason: how many buckets and the first parameter name of two of them."""
    names_by_reason = {}
    for bucket, reason in buckets_with_reason:
        names_by_reason.setdefault(reason, []).append(bucket._params[0].name)
    return [
        f"{len(names)}: {reason} (e.g. {names[:2]})"
        for reason, names in names_by_reason.items()
    ]


# ============================================================ layout
def _topology(group, what):
    """(group members per node, GPUs per node). GPUs per node = PADDLE_LOCAL_SIZE, or the number of visible devices
    when it is unset or not positive. The rank list must be ascending and every node must hold the same number of
    members."""
    ranks = list(group.ranks)
    local_size_env = os.getenv("PADDLE_LOCAL_SIZE", "").strip()
    try:
        local_size = int(local_size_env) if local_size_env else 0
    except ValueError:
        local_size = 0
    if local_size <= 0:
        local_size = max(1, paddle.device.cuda.device_count())
    if ranks != sorted(ranks):
        raise RuntimeError(
            f"gin_overlap: the rank list of the {what} group is not ascending ({ranks[:16]}...), so the node layout "
            "cannot be derived"
        )
    per_node = Counter(r // local_size for r in ranks)
    sizes = set(per_node.values())
    if len(sizes) != 1:
        raise RuntimeError(
            f"gin_overlap: the {what} group has a different number of members on different nodes (GPUs per node "
            f"PADDLE_LOCAL_SIZE={local_size}, members per node {dict(per_node)})"
        )
    ranks_per_node = sizes.pop()
    if (
        ranks_per_node < 1
        or ranks_per_node > _MAX_RANKS_PER_NODE
        or group.nranks % ranks_per_node
    ):
        raise RuntimeError(
            f"gin_overlap: the {what} group of {group.nranks} ranks has {ranks_per_node} members per node; it must "
            f"divide the group size and be at most {_MAX_RANKS_PER_NODE}"
        )
    return ranks_per_node, local_size


class _GroupLayout:
    """Node layout of one group: size, rank, ranks_per_node, rank_in_node, num_nodes, node_index."""

    def __init__(self, group, what):
        self.group, self.what = group, what
        self.size, self.rank = group.nranks, group.rank
        self.ranks_per_node, self.local_size = _topology(group, what)
        self.num_nodes = self.size // self.ranks_per_node
        self.rank_in_node = self.rank % self.ranks_per_node
        self.node_index = self.rank // self.ranks_per_node


def _send_layout(numels):
    """One 256 B aligned range per bucket (the sum kernels need 16 B, see _align). Returns (byte offsets, total
    bytes)."""
    offsets, total = [], 0
    for nbytes in [n * 4 for n in numels]:
        offsets.append(total)
        total += _align(nbytes)
    return offsets, total


def _recv_pool_ring(order, slot_bytes, size):
    """Ring layout of one recv pool segment: buckets take contiguous ranges in `order`; one that does not fit
    (cursor + slot > size) wraps to 0. Predecessor = among the earlier holders of the range of this bucket's slot,
    the one with the largest sequence number (step * n + position); the predecessor distance d is taken in step 2
    (1..n). Returns ({bucket: offset}, {bucket: d}); buckets with a slot of 0 bytes are absent."""
    num_buckets, offset, cursor = len(order), {}, 0
    for bucket in order:
        nbytes = slot_bytes[bucket]
        if nbytes <= 0:
            continue
        if nbytes > size:
            raise RuntimeError(
                f"gin_overlap: the slot of bucket {bucket} is {nbytes} B, larger than its segment ({size} B)"
            )
        if cursor + nbytes > size:
            cursor = 0
        offset[bucket] = cursor
        cursor += nbytes
    # occupied: sorted (begin, end, sequence number of the holder) ranges of the segment
    occupied, distance = [], {}
    for step in (0, 1):
        for position, bucket in enumerate(order):
            if bucket not in offset:
                continue
            begin = offset[bucket]
            end = begin + slot_bytes[bucket]
            sequence = step * num_buckets + position
            remaining, predecessor = [], -1
            for held_begin, held_end, holder in occupied:
                if held_end <= begin or held_begin >= end:
                    remaining.append((held_begin, held_end, holder))
                    continue
                predecessor = max(predecessor, holder)
                if held_begin < begin:
                    remaining.append((held_begin, begin, holder))
                if held_end > end:
                    remaining.append((end, held_end, holder))
            remaining.append((begin, end, sequence))
            occupied = sorted(remaining)
            if step == 1:
                if predecessor < 0:
                    raise RuntimeError(
                        f"gin_overlap: no predecessor found for bucket {bucket} (internal error)"
                    )
                distance[bucket] = sequence - predecessor
    return offset, distance


def _auto_pool_bytes(largest_bucket_bytes):
    """Recv pool of a kind when its size is not set: 2 x the largest bucket, rounded up to a whole GiB. A segment
    slot is at most one bucket ((L - 1) / L of it intra-node, 1 / L inter-node, all of it for experts), so this
    holds at least two of the largest slots."""
    return -(-2 * largest_bucket_bytes // 2**30) * 2**30


def _recv_pool_sizes(
    lower_bounds, bound_texts, dense_gb, expert_gb, largest_bucket_bytes
):
    """Sizes (bytes, multiples of 4 KB) of the three segments. dense_gb / expert_gb <= 0 = auto (_auto_pool_bytes of
    largest_bucket_bytes = (largest dense bucket, largest expert bucket) in bytes). The dense pool is split between
    the intra-node and inter-node segments in proportion to their lower bounds."""
    sizes = list(lower_bounds)
    dense_bound = lower_bounds[0] + lower_bounds[1]
    dense_text = f"gin_overlap_dense_recv_pool_gb={dense_gb:g}" + (
        " (auto)" if dense_gb <= 0 else ""
    )
    if dense_bound > 0:
        dense_pool = (
            int(dense_gb * 2**30)
            if dense_gb > 0
            else _auto_pool_bytes(largest_bucket_bytes[0])
        )
        if dense_pool < dense_bound:
            raise RuntimeError(
                f"{dense_text}: the pool of {dense_pool / 2**30:.3f} GiB is too small: the lower bounds of the "
                f"intra-node and inter-node segments add up to {dense_bound / 2**30:.3f} GiB ({dense_bound} B); "
                f"{bound_texts[0]}; {bound_texts[1]}"
            )
        sizes[0] = (lower_bounds[0] * dense_pool // dense_bound) // 4096 * 4096
        sizes[1] = (lower_bounds[1] * dense_pool // dense_bound) // 4096 * 4096
        for i in (0, 1):
            if sizes[i] < lower_bounds[i]:
                raise RuntimeError(
                    f"{dense_text}: after the split, {bound_texts[i]} is not met (got {sizes[i] / 2**30:.3f} GiB)"
                )
    if lower_bounds[2] > 0:
        expert_text = f"gin_overlap_expert_recv_pool_gb={expert_gb:g}" + (
            " (auto)" if expert_gb <= 0 else ""
        )
        expert_pool = (
            int(expert_gb * 2**30) // 4096 * 4096
            if expert_gb > 0
            else _auto_pool_bytes(largest_bucket_bytes[1])
        )
        if expert_pool < lower_bounds[2]:
            raise RuntimeError(
                f"{expert_text}: the pool of {expert_pool / 2**30:.3f} GiB is too small: {bound_texts[2]}"
            )
        sizes[2] = expert_pool
    return sizes


def _split_mesh_pool_segments(
    bounds, bound_texts, pool_gb, largest_bucket_bytes, pool_name
):
    """Splits a row_group recv pool proportionally across len(bounds) segments
    (each rounded down to 4 KB), ensuring every segment meets its lower bound.

    Note on mesh2d memory budget: ``pool_gb`` (``gin_overlap_dense_recv_pool_gb``
    or ``gin_overlap_expert_recv_pool_gb``) budgets only the ``row_group`` recv
    window (``intra + row_send + row_recv`` for dense; ``row_send + row_recv``
    for expert). The ``col_group`` recv window (``col_work + col_recv``, sized
    via :func:`_proportional_col_segment`) is allocated separately on
    ``col_group`` in addition to this pool budget (not deducted from it).

    When ``pool_gb <= 0`` (auto mode), sizes the pool with
    ``_auto_pool_bytes(max(largest_bucket_bytes, total_bound))`` so that
    ``pool >= 2 * total_bound`` (rounded up to a whole GiB). Because every
    segment lower bound is 4 KB-aligned, each mesh segment (and the
    proportionally sized col_group segments) holds at least two maximum-sized
    slots, matching the ``direct`` auto-pool guarantee even when mesh segment
    bounds sum to more than one bucket (e.g. ``row_send + row_recv``)."""
    total_bound = sum(bounds)
    if total_bound <= 0:
        return [0] * len(bounds)
    pool_text = f"{pool_name}={pool_gb:g}" + (" (auto)" if pool_gb <= 0 else "")
    pool = (
        int(pool_gb * 2**30)
        if pool_gb > 0
        else _auto_pool_bytes(max(largest_bucket_bytes, total_bound))
    )
    if pool < total_bound:
        raise RuntimeError(
            f"{pool_text}: the pool of {pool / 2**30:.3f} GiB is too small: "
            f"the segment lower bounds add up to {total_bound / 2**30:.3f} GiB "
            f"({total_bound} B); " + "; ".join(bound_texts)
        )
    sizes = [(b * pool // total_bound) // 4096 * 4096 for b in bounds]
    for size, bound, text in zip(sizes, bounds, bound_texts):
        if size < bound:
            raise RuntimeError(
                f"{pool_text}: after the split, {text} is not met "
                f"(got {size / 2**30:.3f} GiB)"
            )
    return sizes


def _proportional_col_segment(row_seg, row_bound, col_bound):
    """Sizes a mesh2d col_group recv segment (col_work or col_recv) so it
    holds at least as many ring slots as the corresponding row_group segment
    while staying >= col_bound and 4 KB aligned.

    Allocated in ``col_group``'s separate recv window in addition to
    ``gin_overlap_dense_recv_pool_gb`` / ``gin_overlap_expert_recv_pool_gb``
    (not deducted from the row_group pool budget)."""
    if col_bound <= 0:
        return 0
    if row_bound <= 0:
        return _align(col_bound, 4096)
    scaled = (row_seg * col_bound + row_bound - 1) // row_bound
    return _align(max(col_bound, scaled), 4096)


class _Layout:
    """Window, recv pool and host window layout of both groups (see the module docstring). Collective: computes
    lower bounds with all_reduce and checks with a crc that every rank has the same layout."""

    def __init__(
        self,
        dense,
        expert,
        dense_numels,
        expert_numels,
        order,
        cfg,
        dense_mesh=None,
        expert_mesh=None,
    ):
        self.dense, self.expert = dense, expert
        self.dense_mesh = tuple(dense_mesh) if dense_mesh is not None else None
        self.expert_mesh = (
            tuple(expert_mesh) if expert_mesh is not None else None
        )
        self.dense_numels, self.expert_numels = (
            list(dense_numels),
            list(expert_numels),
        )
        self.dense_order = [int(i) for i in order[0]]
        self.expert_order = [int(i) for i in order[1]]
        num_dense, num_expert = len(self.dense_numels), len(self.expert_numels)
        if sorted(self.dense_order) != list(range(num_dense)) or sorted(
            self.expert_order
        ) != list(range(num_expert)):
            raise RuntimeError(
                f"gin_overlap: the release order is not a permutation of the bucket ids ({num_dense} dense / "
                f"{num_expert} expert)"
            )
        for numel in self.dense_numels:
            if numel % dense.size or (numel // dense.size) % 4:
                raise RuntimeError(
                    f"gin_overlap: dense bucket size {numel} must be a multiple of 4 x the sharding group size "
                    f"{dense.size}"
                )
        for numel in self.expert_numels:
            if numel % expert.size:
                raise RuntimeError(
                    f"gin_overlap: expert bucket size {numel} is not divisible by the moe_sharding group size "
                    f"{expert.size}"
                )
        if self.dense_mesh is not None:
            r, c = self.dense_mesh
            if r < 2 or c < 2 or r * c != dense.num_nodes:
                raise ValueError(
                    f"gin_overlap: invalid dense mesh2d shape {r}x{c} for "
                    f"num_nodes={dense.num_nodes}"
                )
        if self.expert_mesh is not None:
            if expert is None or not self.expert_numels:
                self.expert_mesh = None
            else:
                r_e, c_e = self.expert_mesh
                if (
                    expert.ranks_per_node != 1
                    or r_e < 2
                    or c_e < 2
                    or r_e * c_e != expert.num_nodes
                ):
                    raise ValueError(
                        f"gin_overlap: invalid expert mesh2d shape {r_e}x{c_e} "
                        f"for moe_sharding num_nodes={expert.num_nodes}, "
                        f"ranks_per_node={expert.ranks_per_node}"
                    )
        self.dense_send, self.dense_send_bytes = _send_layout(self.dense_numels)
        self.expert_send, self.expert_send_bytes = _send_layout(
            self.expert_numels
        )
        self._recv_pool(cfg)
        self._host_windows()

    def _recv_pool(self, cfg):
        if self.dense_mesh is None and self.expert_mesh is None:
            self._recv_pool_direct(cfg)
        else:
            self._recv_pool_mesh(cfg)

    def _recv_pool_direct(self, cfg):
        dense, expert = self.dense, self.expert
        ranks_per_node, num_nodes = dense.ranks_per_node, dense.num_nodes
        expert_size = max(expert.size, 1) if self.expert_numels else 1
        dense_shard_numels = [n // dense.size for n in self.dense_numels]
        expert_shard_numels = [n // expert_size for n in self.expert_numels]
        slot_bytes = [
            # intra-node segment: the rows pushed by the other ranks_per_node - 1 ranks
            [
                _align((ranks_per_node - 1) * num_nodes * shard_numel * 4)
                if ranks_per_node > 1
                else 0
                for shard_numel in dense_shard_numels
            ],
            # inter-node segment: num_nodes rows, this rank's row stays empty
            [
                _align(num_nodes * shard_numel * 4) if num_nodes > 1 else 0
                for shard_numel in dense_shard_numels
            ],
            # expert segment: expert_size rows, this rank's row stays empty
            [
                _align(expert_size * shard_numel * 4) if expert_size > 1 else 0
                for shard_numel in expert_shard_numels
            ],
        ]
        largest_bucket = [
            max(range(len(slots)), key=lambda i: slots[i]) if slots else -1
            for slots in slot_bytes
        ]
        local_bounds = [
            _align(max(slots, default=0), 4096) for slots in slot_bytes
        ]
        # [intra bound, inter bound, largest dense bucket bytes] and [expert bound, largest expert bucket bytes]
        dense_bounds = paddle.to_tensor(
            [*local_bounds[:2], 4 * max(self.dense_numels, default=0)],
            dtype="int64",
        )
        dist.all_reduce(dense_bounds, op=dist.ReduceOp.MAX, group=dense.group)
        expert_bounds = paddle.to_tensor(
            [local_bounds[2], 4 * max(self.expert_numels, default=0)],
            dtype="int64",
        )
        if self.expert_numels:
            dist.all_reduce(
                expert_bounds, op=dist.ReduceOp.MAX, group=expert.group
            )
        lower_bounds = [
            int(dense_bounds[0]),
            int(dense_bounds[1]),
            int(expert_bounds[0]),
        ]
        names = (
            "dense intra-node segment",
            "dense inter-node segment",
            "expert segment",
        )
        bound_texts = [
            f"{names[i]} lower bound {lower_bounds[i] / 2**30:.3f} GiB (largest bucket on this rank "
            f"{'dense' if i < 2 else 'expert'}#{largest_bucket[i]}, slot {local_bounds[i] / 2**30:.3f} GiB)"
            for i in range(3)
        ]
        segment_bytes = _recv_pool_sizes(
            lower_bounds,
            bound_texts,
            cfg.gin_overlap_dense_recv_pool_gb,
            cfg.gin_overlap_expert_recv_pool_gb,
            (int(dense_bounds[2]), int(expert_bounds[1])),
        )
        # whether each segment was auto-sized (pool size <= 0), for the init log
        dense_auto = cfg.gin_overlap_dense_recv_pool_gb <= 0
        self.auto_sized = (
            dense_auto,
            dense_auto,
            cfg.gin_overlap_expert_recv_pool_gb <= 0,
        )
        intra_offsets, intra_distance = _recv_pool_ring(
            self.dense_order, slot_bytes[0], segment_bytes[0]
        )
        inter_offsets, inter_distance = _recv_pool_ring(
            self.dense_order, slot_bytes[1], segment_bytes[1]
        )
        expert_offsets, expert_distance = _recv_pool_ring(
            self.expert_order, slot_bytes[2], segment_bytes[2]
        )
        # Senders compute the write offsets on their peers from their own table, so it must match on all ranks.
        dense_table = (
            segment_bytes[0], segment_bytes[1], ranks_per_node, num_nodes, self.dense_order, slot_bytes[0],
            slot_bytes[1], intra_offsets, intra_distance, inter_offsets, inter_distance,
        )  # fmt: skip
        checks = [(dense_table, dense.group)]
        if self.expert_numels:
            expert_table = (
                segment_bytes[2], expert_size, self.expert_order, slot_bytes[2], expert_offsets, expert_distance,
            )  # fmt: skip
            checks.append((expert_table, expert.group))
        if not _all_ranks_same(checks, dense.group):
            raise RuntimeError(
                "gin_overlap: the recv pool layout (segment sizes / release order / offsets / predecessors) differs "
                "between ranks (dense must match over the sharding group, expert over the moe_sharding group); "
                "check the recv pool sizes and the bucket split on every rank"
            )
        self.segment_bytes = segment_bytes
        self.lower_bounds = lower_bounds
        self.segment_slots = slot_bytes
        # start of each segment: intra-node / inter-node in the dense recv window, expert in the expert recv window
        self.base = [0, segment_bytes[0], 0]
        self.offsets = (intra_offsets, inter_offsets, expert_offsets)
        self.distance = (intra_distance, inter_distance, expert_distance)
        self.dense_recv_bytes = segment_bytes[0] + segment_bytes[1]
        self.expert_recv_bytes = segment_bytes[2]
        self.dense_col_recv_bytes = 0
        self.expert_col_recv_bytes = 0
        self.dense_mesh_rings = None
        self.expert_mesh_rings = None

    def _recv_pool_mesh(self, cfg):
        dense, expert = self.dense, self.expert
        ranks_per_node, num_nodes = dense.ranks_per_node, dense.num_nodes
        expert_size = max(expert.size, 1) if self.expert_numels else 1
        dense_shard_numels = [n // dense.size for n in self.dense_numels]
        expert_shard_numels = [n // expert_size for n in self.expert_numels]
        dense_auto = cfg.gin_overlap_dense_recv_pool_gb <= 0
        expert_auto = cfg.gin_overlap_expert_recv_pool_gb <= 0
        self.auto_sized = (dense_auto, dense_auto, expert_auto)

        checks = []
        # ---- Dense recv pool (mesh2d or direct)
        intra_slots = [
            _align((ranks_per_node - 1) * num_nodes * s * 4)
            if ranks_per_node > 1
            else 0
            for s in dense_shard_numels
        ]
        if self.dense_mesh is not None:
            r_d, c_d = self.dense_mesh
            row_send_slots = [
                _align(c_d * r_d * s * 4) for s in dense_shard_numels
            ]
            row_recv_slots = [
                _align((c_d - 1) * r_d * s * 4) for s in dense_shard_numels
            ]
            col_work_slots = [_align(r_d * s * 4) for s in dense_shard_numels]
            col_recv_slots = [
                _align((r_d - 1) * s * 4) for s in dense_shard_numels
            ]
            local_dense = [
                _align(max(sl, default=0), 4096)
                for sl in (
                    intra_slots,
                    row_send_slots,
                    row_recv_slots,
                    col_work_slots,
                    col_recv_slots,
                )
            ]
            dense_bounds_t = paddle.to_tensor(
                [*local_dense, 4 * max(self.dense_numels, default=0)],
                dtype="int64",
            )
            dist.all_reduce(
                dense_bounds_t, op=dist.ReduceOp.MAX, group=dense.group
            )
            d_bounds = [int(dense_bounds_t[i]) for i in range(5)]
            d_largest = int(dense_bounds_t[5])
            d_names = (
                "dense intra-node segment",
                "dense mesh2d row_send segment",
                "dense mesh2d row_recv segment",
            )
            d_texts = [
                f"{d_names[i]} lower bound {d_bounds[i] / 2**30:.3f} GiB"
                for i in range(3)
            ]
            intra_seg, row_send_seg, row_recv_seg = _split_mesh_pool_segments(
                d_bounds[:3],
                d_texts,
                cfg.gin_overlap_dense_recv_pool_gb,
                d_largest,
                "gin_overlap_dense_recv_pool_gb",
            )
            col_work_seg = _proportional_col_segment(
                row_send_seg, d_bounds[1], d_bounds[3]
            )
            col_recv_seg = _proportional_col_segment(
                row_recv_seg, d_bounds[2], d_bounds[4]
            )
            intra_off, intra_dist = _recv_pool_ring(
                self.dense_order, intra_slots, intra_seg
            )
            row_send_off, row_send_dist = _recv_pool_ring(
                self.dense_order, row_send_slots, row_send_seg
            )
            row_recv_off, row_recv_dist = _recv_pool_ring(
                self.dense_order, row_recv_slots, row_recv_seg
            )
            col_work_off, col_work_dist = _recv_pool_ring(
                self.dense_order, col_work_slots, col_work_seg
            )
            col_recv_off, col_recv_dist = _recv_pool_ring(
                self.dense_order, col_recv_slots, col_recv_seg
            )
            self.dense_recv_bytes = intra_seg + row_send_seg + row_recv_seg
            self.dense_col_recv_bytes = col_work_seg + col_recv_seg
            dense_intra_seg = intra_seg
            dense_inter_seg = row_send_seg + row_recv_seg
            dense_intra_bound = d_bounds[0]
            dense_inter_bound = d_bounds[1] + d_bounds[2]
            dense_inter_slots = row_recv_slots
            dense_inter_off = row_recv_off
            dense_inter_dist = row_recv_dist
            dense_row_recv_base = intra_seg + row_send_seg
            self.dense_mesh_rings = {
                "row_send_base": intra_seg,
                "row_send_seg": row_send_seg,
                "row_send_slots": row_send_slots,
                "row_send_off": row_send_off,
                "row_send_dist": row_send_dist,
                "row_recv_base": dense_row_recv_base,
                "row_recv_seg": row_recv_seg,
                "row_recv_slots": row_recv_slots,
                "row_recv_off": row_recv_off,
                "row_recv_dist": row_recv_dist,
                "col_work_base": 0,
                "col_work_seg": col_work_seg,
                "col_work_slots": col_work_slots,
                "col_work_off": col_work_off,
                "col_work_dist": col_work_dist,
                "col_recv_base": col_work_seg,
                "col_recv_seg": col_recv_seg,
                "col_recv_slots": col_recv_slots,
                "col_recv_off": col_recv_off,
                "col_recv_dist": col_recv_dist,
            }
            dense_table = (
                "mesh2d", r_d, c_d, ranks_per_node, self.dense_order,
                intra_seg, row_send_seg, row_recv_seg, col_work_seg, col_recv_seg,
                intra_off, intra_dist, row_send_off, row_send_dist,
                row_recv_off, row_recv_dist, col_work_off, col_work_dist,
                col_recv_off, col_recv_dist,
            )  # fmt: skip
            checks.append((dense_table, dense.group))
        else:
            inter_slots = [
                _align(num_nodes * s * 4) if num_nodes > 1 else 0
                for s in dense_shard_numels
            ]
            local_d = [
                _align(max(intra_slots, default=0), 4096),
                _align(max(inter_slots, default=0), 4096),
            ]
            dense_bounds_t = paddle.to_tensor(
                [*local_d, 4 * max(self.dense_numels, default=0)], dtype="int64"
            )
            dist.all_reduce(
                dense_bounds_t, op=dist.ReduceOp.MAX, group=dense.group
            )
            d_b = [int(dense_bounds_t[0]), int(dense_bounds_t[1])]
            dense_intra_seg, dense_inter_seg = _split_mesh_pool_segments(
                d_b,
                (
                    f"dense intra-node segment lower bound {d_b[0] / 2**30:.3f} GiB",
                    f"dense inter-node segment lower bound {d_b[1] / 2**30:.3f} GiB",
                ),
                cfg.gin_overlap_dense_recv_pool_gb,
                int(dense_bounds_t[2]),
                "gin_overlap_dense_recv_pool_gb",
            )
            intra_off, intra_dist = _recv_pool_ring(
                self.dense_order, intra_slots, dense_intra_seg
            )
            dense_inter_off, dense_inter_dist = _recv_pool_ring(
                self.dense_order, inter_slots, dense_inter_seg
            )
            self.dense_recv_bytes = dense_intra_seg + dense_inter_seg
            self.dense_col_recv_bytes = 0
            dense_intra_bound, dense_inter_bound = d_b[0], d_b[1]
            dense_inter_slots = inter_slots
            dense_row_recv_base = dense_intra_seg
            self.dense_mesh_rings = None
            dense_table = (
                "direct", dense_intra_seg, dense_inter_seg, ranks_per_node,
                num_nodes, self.dense_order, intra_slots, inter_slots,
                intra_off, intra_dist, dense_inter_off, dense_inter_dist,
            )  # fmt: skip
            checks.append((dense_table, dense.group))

        # ---- Expert recv pool (mesh2d or direct)
        if self.expert_mesh is not None:
            r_e, c_e = self.expert_mesh
            e_row_send_slots = [
                _align(c_e * r_e * s * 4) for s in expert_shard_numels
            ]
            e_row_recv_slots = [
                _align((c_e - 1) * r_e * s * 4) for s in expert_shard_numels
            ]
            e_col_work_slots = [
                _align(r_e * s * 4) for s in expert_shard_numels
            ]
            e_col_recv_slots = [
                _align((r_e - 1) * s * 4) for s in expert_shard_numels
            ]
            local_e = [
                _align(max(sl, default=0), 4096)
                for sl in (
                    e_row_send_slots,
                    e_row_recv_slots,
                    e_col_work_slots,
                    e_col_recv_slots,
                )
            ]
            exp_bounds_t = paddle.to_tensor(
                [*local_e, 4 * max(self.expert_numels, default=0)],
                dtype="int64",
            )
            dist.all_reduce(
                exp_bounds_t, op=dist.ReduceOp.MAX, group=expert.group
            )
            e_bounds = [int(exp_bounds_t[i]) for i in range(4)]
            e_largest = int(exp_bounds_t[4])
            e_row_send_seg, e_row_recv_seg = _split_mesh_pool_segments(
                e_bounds[:2],
                (
                    f"expert mesh2d row_send segment lower bound {e_bounds[0] / 2**30:.3f} GiB",
                    f"expert mesh2d row_recv segment lower bound {e_bounds[1] / 2**30:.3f} GiB",
                ),
                cfg.gin_overlap_expert_recv_pool_gb,
                e_largest,
                "gin_overlap_expert_recv_pool_gb",
            )
            e_col_work_seg = _proportional_col_segment(
                e_row_send_seg, e_bounds[0], e_bounds[2]
            )
            e_col_recv_seg = _proportional_col_segment(
                e_row_recv_seg, e_bounds[1], e_bounds[3]
            )
            e_rs_off, e_rs_dist = _recv_pool_ring(
                self.expert_order, e_row_send_slots, e_row_send_seg
            )
            e_rr_off, e_rr_dist = _recv_pool_ring(
                self.expert_order, e_row_recv_slots, e_row_recv_seg
            )
            e_cw_off, e_cw_dist = _recv_pool_ring(
                self.expert_order, e_col_work_slots, e_col_work_seg
            )
            e_cr_off, e_cr_dist = _recv_pool_ring(
                self.expert_order, e_col_recv_slots, e_col_recv_seg
            )
            self.expert_recv_bytes = e_row_send_seg + e_row_recv_seg
            self.expert_col_recv_bytes = e_col_work_seg + e_col_recv_seg
            expert_seg = self.expert_recv_bytes
            expert_bound = e_bounds[0] + e_bounds[1]
            expert_slots = e_row_recv_slots
            expert_off, expert_dist = e_rr_off, e_rr_dist
            expert_recv_base = e_row_send_seg
            self.expert_mesh_rings = {
                "row_send_base": 0,
                "row_send_seg": e_row_send_seg,
                "row_send_slots": e_row_send_slots,
                "row_send_off": e_rs_off,
                "row_send_dist": e_rs_dist,
                "row_recv_base": expert_recv_base,
                "row_recv_seg": e_row_recv_seg,
                "row_recv_slots": e_row_recv_slots,
                "row_recv_off": e_rr_off,
                "row_recv_dist": e_rr_dist,
                "col_work_base": 0,
                "col_work_seg": e_col_work_seg,
                "col_work_slots": e_col_work_slots,
                "col_work_off": e_cw_off,
                "col_work_dist": e_cw_dist,
                "col_recv_base": e_col_work_seg,
                "col_recv_seg": e_col_recv_seg,
                "col_recv_slots": e_col_recv_slots,
                "col_recv_off": e_cr_off,
                "col_recv_dist": e_cr_dist,
            }
            expert_table = (
                "mesh2d", r_e, c_e, self.expert_order,
                e_row_send_seg, e_row_recv_seg, e_col_work_seg, e_col_recv_seg,
                e_rs_off, e_rs_dist, e_rr_off, e_rr_dist,
                e_cw_off, e_cw_dist, e_cr_off, e_cr_dist,
            )  # fmt: skip
            checks.append((expert_table, expert.group))
        else:
            expert_slots = [
                _align(expert_size * s * 4) if expert_size > 1 else 0
                for s in expert_shard_numels
            ]
            local_e_bound = _align(max(expert_slots, default=0), 4096)
            exp_bounds_t = paddle.to_tensor(
                [local_e_bound, 4 * max(self.expert_numels, default=0)],
                dtype="int64",
            )
            if self.expert_numels:
                dist.all_reduce(
                    exp_bounds_t, op=dist.ReduceOp.MAX, group=expert.group
                )
            expert_bound = int(exp_bounds_t[0])
            expert_seg = _split_mesh_pool_segments(
                [expert_bound],
                (f"expert segment lower bound {expert_bound / 2**30:.3f} GiB",),
                cfg.gin_overlap_expert_recv_pool_gb,
                int(exp_bounds_t[1]),
                "gin_overlap_expert_recv_pool_gb",
            )[0]
            expert_off, expert_dist = _recv_pool_ring(
                self.expert_order, expert_slots, expert_seg
            )
            self.expert_recv_bytes = expert_seg
            self.expert_col_recv_bytes = 0
            expert_recv_base = 0
            self.expert_mesh_rings = None
            if self.expert_numels:
                expert_table = (
                    "direct", expert_seg, expert_size, self.expert_order,
                    expert_slots, expert_off, expert_dist,
                )  # fmt: skip
                checks.append((expert_table, expert.group))

        if not _all_ranks_same(checks, dense.group):
            raise RuntimeError(
                "gin_overlap: the recv pool layout (segment sizes / release order / offsets / predecessors) differs "
                "between ranks (dense must match over the sharding group, expert over the moe_sharding group); "
                "check the recv pool sizes and the bucket split on every rank"
            )
        self.segment_bytes = [dense_intra_seg, dense_inter_seg, expert_seg]
        self.lower_bounds = [dense_intra_bound, dense_inter_bound, expert_bound]
        self.segment_slots = [intra_slots, dense_inter_slots, expert_slots]
        self.base = [0, dense_row_recv_base, expert_recv_base]
        self.offsets = (intra_off, dense_inter_off, expert_off)
        self.distance = (intra_dist, dense_inter_dist, expert_dist)

    def with_order(self, dense_order, expert_order):
        """Returns a copy of this layout with updated release orders and
        recomputed recv-pool ring offsets/predecessor distances, reusing the
        existing send/recv/host window sizes and offsets without collectives."""
        new_dense_order = [int(i) for i in dense_order]
        new_expert_order = [int(i) for i in expert_order]
        intra_offsets, intra_distance = _recv_pool_ring(
            new_dense_order, self.segment_slots[0], self.segment_bytes[0]
        )

        def _recompute_mesh_rings(order, mr):
            rs_off, rs_dist = _recv_pool_ring(
                order, mr["row_send_slots"], mr["row_send_seg"]
            )
            rr_off, rr_dist = _recv_pool_ring(
                order, mr["row_recv_slots"], mr["row_recv_seg"]
            )
            cw_off, cw_dist = _recv_pool_ring(
                order, mr["col_work_slots"], mr["col_work_seg"]
            )
            cr_off, cr_dist = _recv_pool_ring(
                order, mr["col_recv_slots"], mr["col_recv_seg"]
            )
            updated = dict(mr)
            updated["row_send_off"] = rs_off
            updated["row_send_dist"] = rs_dist
            updated["row_recv_off"] = rr_off
            updated["row_recv_dist"] = rr_dist
            updated["col_work_off"] = cw_off
            updated["col_work_dist"] = cw_dist
            updated["col_recv_off"] = cr_off
            updated["col_recv_dist"] = cr_dist
            return updated, rr_off, rr_dist

        if self.dense_mesh_rings is not None:
            new_dense_mesh_rings, inter_offsets, inter_distance = (
                _recompute_mesh_rings(new_dense_order, self.dense_mesh_rings)
            )
        else:
            new_dense_mesh_rings = None
            inter_offsets, inter_distance = _recv_pool_ring(
                new_dense_order, self.segment_slots[1], self.segment_bytes[1]
            )

        if self.expert_mesh_rings is not None:
            new_expert_mesh_rings, expert_offsets, expert_distance = (
                _recompute_mesh_rings(new_expert_order, self.expert_mesh_rings)
            )
        else:
            new_expert_mesh_rings = None
            expert_offsets, expert_distance = _recv_pool_ring(
                new_expert_order, self.segment_slots[2], self.segment_bytes[2]
            )

        reordered = copy.copy(self)
        reordered.dense_order = new_dense_order
        reordered.expert_order = new_expert_order
        reordered.offsets = (intra_offsets, inter_offsets, expert_offsets)
        reordered.distance = (intra_distance, inter_distance, expert_distance)
        reordered.dense_mesh_rings = new_dense_mesh_rings
        reordered.expert_mesh_rings = new_expert_mesh_rings
        return reordered

    def _host_windows(self):
        """Host window layout of both groups, each from 0, every area 256 B aligned (the counters need 8 B for the
        u64 atomics; the window size is padded to 4096 B, kNCCLWindowAlignment, which AllocHostWindow also pads to).
        dense group (or row_group in mesh2d): signal (one counter per dense bucket at 8*idx) | credit_intra (16
        counters) | credit_inter (one counter per node, or per col C in mesh2d) | intra_arrive (16 counters per
        dense bucket) | gather arrive (8 B per dense bucket) | gather intra (16 counters per dense bucket).
        dense col_group (mesh2d only): col_signal (8*idx) | credit_col (R counters) | gather_col_arrive (8*idx).
        expert group (or expert row_group in mesh2d): signal (8*idx) | credit_expert (one counter per rank, or per
        col C_e in mesh2d) | gather arrive | gather intra.
        expert col_group (mesh2d only): col_signal (8*idx) | credit_expert_col (R_e counters) | gather_col_arrive."""
        num_dense, num_expert = len(self.dense_numels), len(self.expert_numels)
        dense_inter_credits = (
            self.dense_mesh[1]
            if self.dense_mesh is not None
            else max(self.dense.num_nodes, 1)
        )
        credit_intra = _align(8 * num_dense, 256)
        credit_inter = _align(credit_intra + 8 * 16, 256)
        dense_credit_end = credit_inter + 8 * dense_inter_credits
        intra_arrive = _align(dense_credit_end, 256)
        gather_arrive = _align(intra_arrive + 8 * 16 * num_dense, 256)
        gather_intra = _align(gather_arrive + 8 * max(num_dense, 1), 256)
        self.intra_arrive = intra_arrive
        self.gather_dense = (gather_arrive, gather_intra)
        self.dense_host_bytes = _align(
            gather_intra + 8 * 16 * max(num_dense, 1), 4096
        )
        if self.dense_mesh is not None:
            r_d = self.dense_mesh[0]
            credit_dense_col = _align(8 * num_dense, 256)
            gather_dense_col = _align(credit_dense_col + 8 * r_d, 256)
            self.credit_dense_col = credit_dense_col
            self.gather_dense_col = gather_dense_col
            self.dense_col_host_bytes = _align(
                gather_dense_col + 8 * max(num_dense, 1), 4096
            )
        else:
            self.credit_dense_col = 0
            self.gather_dense_col = 0
            self.dense_col_host_bytes = 0

        expert_credit_count = (
            self.expert_mesh[1]
            if self.expert_mesh is not None
            else (self.expert.size if num_expert else 0)
        )
        credit_expert = _align(8 * num_expert, 256)
        expert_credit_end = credit_expert + 8 * max(expert_credit_count, 1)
        expert_gather_arrive = _align(expert_credit_end, 256)
        expert_gather_intra = _align(
            expert_gather_arrive + 8 * max(num_expert, 1), 256
        )
        self.gather_expert = (expert_gather_arrive, expert_gather_intra)
        self.expert_host_bytes = _align(
            expert_gather_intra + 8 * 16 * max(num_expert, 1), 4096
        )
        if self.expert_mesh is not None:
            r_e = self.expert_mesh[0]
            credit_expert_col = _align(8 * num_expert, 256)
            gather_expert_col = _align(credit_expert_col + 8 * r_e, 256)
            self.credit_expert_col = credit_expert_col
            self.gather_expert_col = gather_expert_col
            self.expert_col_host_bytes = _align(
                gather_expert_col + 8 * max(num_expert, 1), 4096
            )
        else:
            self.credit_expert_col = 0
            self.gather_expert_col = 0
            self.expert_col_host_bytes = 0
        self.credit = (credit_intra, credit_inter, credit_expert)

    def bucket_table(self):
        """One 9-tuple (direct) or 16-tuple (when mesh2d is enabled for dense
        or expert) per bucket, dense buckets first. depth -1 = no slot in that
        segment."""
        use_mesh_tuple = (
            self.dense_mesh is not None or self.expert_mesh is not None
        )
        rows = []
        for i, numel in enumerate(self.dense_numels):
            intra_distance = self.distance[0].get(i)
            inter_distance = self.distance[1].get(i)
            base_row = (
                _LIB.DENSE_BUCKET,
                self.dense_send[i],
                8 * i,
                numel // self.dense.size,
                self.intra_arrive + i * 16 * 8,
                self.base[0] + self.offsets[0].get(i, 0),
                self.base[1] + self.offsets[1].get(i, 0),
                -1 if intra_distance is None else intra_distance,
                -1 if inter_distance is None else inter_distance,
            )
            if not use_mesh_tuple:
                rows.append(base_row)
            elif self.dense_mesh is not None:
                mr = self.dense_mesh_rings
                rs_d = mr["row_send_dist"].get(i)
                cw_d = mr["col_work_dist"].get(i)
                cr_d = mr["col_recv_dist"].get(i)
                rows.append(
                    (
                        *base_row,
                        mr["row_send_base"] + mr["row_send_off"].get(i, 0),
                        -1 if rs_d is None else rs_d,
                        mr["col_work_base"] + mr["col_work_off"].get(i, 0),
                        -1 if cw_d is None else cw_d,
                        mr["col_recv_base"] + mr["col_recv_off"].get(i, 0),
                        -1 if cr_d is None else cr_d,
                        8 * i,
                    )
                )
            else:
                rows.append((*base_row, 0, -1, 0, -1, 0, -1, 0))
        for i, numel in enumerate(self.expert_numels):
            expert_distance = self.distance[2].get(i)
            base_row = (
                _LIB.EXPERT_BUCKET,
                self.expert_send[i],
                8 * i,
                numel // self.expert.size,
                0,
                self.base[2] + self.offsets[2].get(i, 0),
                0,
                -1 if expert_distance is None else expert_distance,
                -1,
            )
            if not use_mesh_tuple:
                rows.append(base_row)
            elif self.expert_mesh is not None:
                mr = self.expert_mesh_rings
                rs_d = mr["row_send_dist"].get(i)
                cw_d = mr["col_work_dist"].get(i)
                cr_d = mr["col_recv_dist"].get(i)
                rows.append(
                    (
                        *base_row,
                        mr["row_send_base"] + mr["row_send_off"].get(i, 0),
                        -1 if rs_d is None else rs_d,
                        mr["col_work_base"] + mr["col_work_off"].get(i, 0),
                        -1 if cw_d is None else cw_d,
                        mr["col_recv_base"] + mr["col_recv_off"].get(i, 0),
                        -1 if cr_d is None else cr_d,
                        8 * i,
                    )
                )
            else:
                rows.append((*base_row, 0, -1, 0, -1, 0, -1, 0))
        return rows

    def log(self, windows):
        names = (
            "dense intra-node segment",
            "dense inter-node segment",
            "expert segment",
        )
        mesh_rings_by_seg = (
            None,
            self.dense_mesh_rings,
            self.expert_mesh_rings,
        )
        segment_texts = []
        for i in range(3):
            mr = mesh_rings_by_seg[i]
            if mr is not None:
                row_send_slots = [x for x in mr["row_send_slots"] if x > 0]
                row_recv_slots = [x for x in mr["row_recv_slots"] if x > 0]
                row_send_median = (
                    statistics.median(row_send_slots) if row_send_slots else 0
                )
                row_recv_median = (
                    statistics.median(row_recv_slots) if row_recv_slots else 0
                )
                row_send_holds = (
                    int(mr["row_send_seg"] // row_send_median)
                    if row_send_median
                    else 0
                )
                row_recv_holds = (
                    int(mr["row_recv_seg"] // row_recv_median)
                    if row_recv_median
                    else 0
                )
                segment_texts.append(
                    f"{names[i]} {self.segment_bytes[i] / 2**30:.3f} GiB "
                    f"({'auto' if self.auto_sized[i] else 'set'}, lower bound "
                    f"{self.lower_bounds[i] / 2**30:.3f}, "
                    f"row_send {mr['row_send_seg'] / 2**30:.3f} GiB "
                    f"(median slot {row_send_median / 2**20:.1f} MiB, holds {row_send_holds}), "
                    f"row_recv {mr['row_recv_seg'] / 2**30:.3f} GiB "
                    f"(median slot {row_recv_median / 2**20:.1f} MiB, holds {row_recv_holds}))"
                )
            else:
                slots = [x for x in self.segment_slots[i] if x > 0]
                median_slot = statistics.median(slots) if slots else 0
                slots_held = (
                    int(self.segment_bytes[i] // median_slot)
                    if median_slot
                    else 0
                )
                segment_texts.append(
                    f"{names[i]} {self.segment_bytes[i] / 2**30:.3f} GiB ({'auto' if self.auto_sized[i] else 'set'}, lower bound "
                    f"{self.lower_bounds[i] / 2**30:.3f}, median slot {median_slot / 2**20:.1f} MiB, holds {slots_held})"
                )
        same_step_predecessors = [
            count
            for count, _ in (
                _same_step_ring_stats(self.dense_order, self.distance[0]),
                _same_step_ring_stats(self.dense_order, self.distance[1]),
                _same_step_ring_stats(self.expert_order, self.distance[2]),
            )
        ]
        col_pool_texts = []
        if self.dense_col_recv_bytes > 0:
            col_pool_texts.append(
                f"dense col_group recv {self.dense_col_recv_bytes / 2**30:.3f} GiB "
                "(separate col_group window, additional to gin_overlap_dense_recv_pool_gb; "
                f"total dense recv {(self.dense_recv_bytes + self.dense_col_recv_bytes) / 2**30:.3f} GiB)"
            )
        if self.expert_col_recv_bytes > 0:
            col_pool_texts.append(
                f"expert col_group recv {self.expert_col_recv_bytes / 2**30:.3f} GiB "
                "(separate col_group window, additional to gin_overlap_expert_recv_pool_gb; "
                f"total expert recv {(self.expert_recv_bytes + self.expert_col_recv_bytes) / 2**30:.3f} GiB)"
            )
        col_pool_suffix = (
            "; extra col_group recv pools: " + "; ".join(col_pool_texts)
            if col_pool_texts
            else ""
        )
        if dist.get_rank() == 0:
            logger.info(
                f"[gin_overlap] init: {len(self.dense_numels)} dense buckets (sharding group {self.dense.num_nodes} "
                f"nodes x {self.dense.ranks_per_node}), {len(self.expert_numels)} expert buckets; recv pool: "
                + "; ".join(segment_texts)
                + col_pool_suffix
                + f"; predecessors in the same step: intra-node {same_step_predecessors[0]} / inter-node "
                f"{same_step_predecessors[1]} / expert {same_step_predecessors[2]}; windows {windows}"
            )  # fmt: skip


def _gin_contexts():
    """GIN context count hint requested for each device communicator
    (controlled by PADDLE_GIN_CONTEXTS, falling back to compatibility alias
    GIN_CONTEXTS, default GIN_CONTEXTS=2). Must be an integer >= 1."""
    raw = os.getenv("PADDLE_GIN_CONTEXTS")
    env_name = "PADDLE_GIN_CONTEXTS"
    if raw is None or raw.strip() == "":
        raw = os.getenv("GIN_CONTEXTS")
        env_name = "GIN_CONTEXTS"
    if raw is None or raw.strip() == "":
        return GIN_CONTEXTS
    try:
        value = int(raw.strip())
    except ValueError as e:
        raise ValueError(
            f"gin_overlap: {env_name} must be an integer >= 1, got {raw!r}"
        ) from e
    if value < 1:
        raise ValueError(f"gin_overlap: {env_name} must be >= 1, got {value}")
    return value


def _gin_connection_type():
    """Explicit GIN connection topology override for device communicators
    (controlled by PADDLE_GIN_CONNECTION_TYPE, falling back to compatibility
    alias GIN_CONNECTION_TYPE). Returns 'rail' (NCCL_GIN_CONNECTION_RAIL),
    'full' (NCCL_GIN_CONNECTION_FULL), or None when unset (default per-group
    selection: dense uses 'rail'; expert uses 'rail' when ranks_per_node == 1
    and automatically switches to 'full' when ranks_per_node > 1)."""
    raw = os.getenv("PADDLE_GIN_CONNECTION_TYPE")
    env_name = "PADDLE_GIN_CONNECTION_TYPE"
    if raw is None or raw.strip() == "":
        raw = os.getenv("GIN_CONNECTION_TYPE")
        env_name = "GIN_CONNECTION_TYPE"
    if raw is None or raw.strip() == "":
        return None
    value = raw.strip().lower()
    if value not in ("rail", "full"):
        raise ValueError(
            f"gin_overlap: {env_name} must be 'rail' or 'full', got {raw!r}"
        )
    return value


def _gin_inter_algo():
    """Inter-node reduce_scatter / gather strategy: 'auto' (default), 'direct',
    or 'mesh2d'. Controlled by PADDLE_GIN_INTER_ALGO (fallback GIN_INTER_ALGO)."""
    raw = os.getenv("PADDLE_GIN_INTER_ALGO")
    env_name = "PADDLE_GIN_INTER_ALGO"
    if raw is None or raw.strip() == "":
        raw = os.getenv("GIN_INTER_ALGO")
        env_name = "GIN_INTER_ALGO"
    if raw is None or raw.strip() == "":
        return "auto"
    value = raw.strip().lower()
    if value not in ("auto", "direct", "mesh2d"):
        raise ValueError(
            f"gin_overlap: {env_name} must be 'auto', 'direct', or 'mesh2d', "
            f"got {raw!r}"
        )
    return value


def _gin_mesh_threshold():
    """Node-count threshold above which inter_algo='auto' activates mesh2d.
    Controlled by PADDLE_GIN_MESH_THRESHOLD (fallback GIN_MESH_THRESHOLD,
    default GIN_MESH_THRESHOLD=64)."""
    raw = os.getenv("PADDLE_GIN_MESH_THRESHOLD")
    env_name = "PADDLE_GIN_MESH_THRESHOLD"
    if raw is None or raw.strip() == "":
        raw = os.getenv("GIN_MESH_THRESHOLD")
        env_name = "GIN_MESH_THRESHOLD"
    if raw is None or raw.strip() == "":
        return GIN_MESH_THRESHOLD
    try:
        value = int(raw.strip())
    except ValueError as e:
        raise ValueError(
            f"gin_overlap: {env_name} must be a non-negative integer, "
            f"got {raw!r}"
        ) from e
    if value < 0:
        raise ValueError(f"gin_overlap: {env_name} must be >= 0, got {value}")
    return value


def _gin_mesh_shape():
    """Optional explicit RxC 2D-mesh shape override for the sharding (dense)
    group. Controlled by PADDLE_GIN_MESH_SHAPE (fallback GIN_MESH_SHAPE,
    default None). Ignored when inter_algo='direct'; moe_sharding always uses
    automatic 2D mesh factorization."""
    raw = os.getenv("PADDLE_GIN_MESH_SHAPE")
    env_name = "PADDLE_GIN_MESH_SHAPE"
    if raw is None or raw.strip() == "":
        raw = os.getenv("GIN_MESH_SHAPE")
        env_name = "GIN_MESH_SHAPE"
    if raw is None or raw.strip() == "":
        return None
    parts = raw.strip().lower().split("x")
    if len(parts) != 2:
        raise ValueError(
            f"gin_overlap: {env_name} must be in 'RxC' format (e.g. '2x4'), "
            f"got {raw!r}"
        )
    try:
        rows, cols = int(parts[0].strip()), int(parts[1].strip())
    except ValueError as e:
        raise ValueError(
            f"gin_overlap: {env_name} must contain integer dimensions 'RxC', "
            f"got {raw!r}"
        ) from e
    if rows < 2 or cols < 2:
        raise ValueError(
            f"gin_overlap: {env_name} requires R >= 2 and C >= 2, "
            f"got {rows}x{cols}"
        )
    return (rows, cols)


def _factor_mesh2d(num_nodes):
    """Factors num_nodes into (R, C) with R * C == num_nodes and R >= 2,
    C >= 2, picking a pair close to sqrt(num_nodes) while preferring C
    divisible by 32 or 16 when within 5% of the minimum R + C (so contiguous
    16/32-node blocks land in the same row; allows R > C when needed to align
    C, breaking ties in favor of R <= C). Returns None if num_nodes < 4 or
    prime."""
    if num_nodes < 4:
        return None
    pairs = []
    for r in range(2, math.isqrt(num_nodes) + 1):
        if num_nodes % r == 0:
            c = num_nodes // r
            pairs.append((r, c))
            if r != c:
                pairs.append((c, r))
    if not pairs:
        return None
    best_sum = min(r + c for r, c in pairs)
    candidates = [p for p in pairs if p[0] + p[1] <= best_sum * 1.05]

    def _score(pair):
        r, c = pair
        align_tier = 0 if c % 32 == 0 else (1 if c % 16 == 0 else 2)
        return (align_tier, r + c, abs(c - r), 0 if r <= c else 1)

    return min(candidates, key=_score)


def _resolve_inter_strategy(
    num_nodes,
    ranks_per_node,
    what,
    inter_algo,
    threshold,
    mesh_shape=None,
    is_expert=False,
):
    """Resolves ('direct', None) or ('mesh2d', (R, C)) for one group."""
    if inter_algo == "direct":
        if mesh_shape is not None and not is_expert and dist.get_rank() == 0:
            logger.warning(
                f"[gin_overlap] PADDLE_GIN_MESH_SHAPE={mesh_shape[0]}x{mesh_shape[1]} "
                "is ignored when inter_algo='direct'"
            )
        return "direct", None
    if is_expert:
        if inter_algo == "auto" and num_nodes <= threshold:
            return "direct", None
        if ranks_per_node > 1:
            if dist.get_rank() == 0:
                logger.warning(
                    f"[gin_overlap] {what} has ranks_per_node={ranks_per_node} "
                    "(> 1), which is unsupported by inter_algo=mesh2d; "
                    "falling back to inter_algo=direct"
                )
            return "direct", None
        shape = _factor_mesh2d(num_nodes)
        if shape is None:
            if dist.get_rank() == 0:
                logger.warning(
                    f"[gin_overlap] {what} num_nodes={num_nodes} cannot be "
                    "factored into a 2D mesh R x C (R >= 2, C >= 2); falling "
                    "back to inter_algo=direct, which incurs O(N) QPs and "
                    "connection memory growth at large node counts. Consider "
                    "adjusting the node count to a composite number to enable "
                    "mesh2d."
                )
            return "direct", None
        return "mesh2d", shape

    if mesh_shape is not None:
        r, c = mesh_shape
        if r * c != num_nodes:
            raise ValueError(
                f"gin_overlap: PADDLE_GIN_MESH_SHAPE={r}x{c} expects "
                f"{r * c} nodes, but {what} group has {num_nodes} nodes"
            )
        return "mesh2d", (r, c)
    if inter_algo == "mesh2d":
        shape = _factor_mesh2d(num_nodes)
        if shape is None:
            raise ValueError(
                f"gin_overlap: inter_algo='mesh2d' cannot factor "
                f"{what} num_nodes={num_nodes} into R x C (R >= 2, C >= 2)"
            )
        return "mesh2d", shape
    # inter_algo == "auto"
    if num_nodes <= threshold:
        return "direct", None
    shape = _factor_mesh2d(num_nodes)
    if shape is None:
        if dist.get_rank() == 0:
            logger.warning(
                f"[gin_overlap] {what} num_nodes={num_nodes} (> threshold "
                f"{threshold}) cannot be factored into a 2D mesh R x C "
                "(R >= 2, C >= 2); falling back to inter_algo=direct, which "
                "incurs O(N) QPs and connection memory growth at large node "
                "counts. Consider adjusting the node count to a composite "
                "number to enable mesh2d."
            )
        return "direct", None
    return "mesh2d", shape


def _mesh2d_subgroup_rank_tuples(rank_lists, mesh_shape, ranks_per_node, what):
    """Returns ``(sorted_row_tuples, sorted_col_tuples)`` across all unique
    sibling groups in ``rank_lists`` for an ``R x C`` mesh with
    ``ranks_per_node`` members per node."""
    rows, cols = mesh_shape
    expected_len = rows * cols * ranks_per_node
    unique_rank_lists = sorted({tuple(r) for r in rank_lists})
    row_rank_tuples = set()
    col_rank_tuples = set()
    for ranks in unique_rank_lists:
        if len(ranks) != expected_len:
            raise RuntimeError(
                f"gin_overlap: sibling {what} group has "
                f"{len(ranks)} ranks, expected {expected_len} for "
                f"mesh {rows}x{cols} x {ranks_per_node}"
            )
        for r in range(rows):
            row_rank_tuples.add(
                tuple(
                    ranks[
                        r * cols * ranks_per_node : (r + 1)
                        * cols
                        * ranks_per_node
                    ]
                )
            )
        for c in range(cols):
            for l_idx in range(ranks_per_node):
                col_rank_tuples.add(
                    tuple(
                        ranks[(r * cols + c) * ranks_per_node + l_idx]
                        for r in range(rows)
                    )
                )
    return sorted(row_rank_tuples), sorted(col_rank_tuples)


def _make_mesh2d_nccl_config():
    """Creates an ``NCCLConfig`` with ``num_rma_ctx=0`` for GIN-only mesh2d
    subgroups so NCCL skips Host RMA proxy thread and RMA QP setup on these
    subgroups without affecting other communicators.

    Returns ``None`` when the default backend is not NCCL (handled by
    ``dist.create_nccl_config``). Any error from ``dist.create_nccl_config``
    propagates directly instead of silently falling back to default
    ``num_rma_ctx``."""
    return dist.create_nccl_config({"num_rma_ctx": 0})


def _create_mesh2d_new_groups(rank_lists, mesh_shape, ranks_per_node, what):
    """Creates all unique row subgroups in wave 1 and all unique column
    subgroups in wave 2 via ``dist.new_group()`` in deterministic global order.

    Wave 1 creates all ``R`` row groups in parallel and wave 2 creates all
    ``C * L`` column groups in parallel under
    ``FLAGS_eager_communication_connection=1``, avoiding extra serialization
    waves from lexicographically interleaving column groups ahead of row groups
    and skipping any column tuple already created in wave 1.

    Passes ``nccl_config`` with ``num_rma_ctx=0`` when supported so these
    GIN-only subgroups do not spawn Host RMA proxy threads or full-mesh RMA QPs."""
    row_tuples, col_tuples = _mesh2d_subgroup_rank_tuples(
        rank_lists, mesh_shape, ranks_per_node, what
    )
    nccl_config = _make_mesh2d_nccl_config()
    new_group_kwargs = (
        {"nccl_config": nccl_config} if nccl_config is not None else {}
    )
    built = {}
    for sub_ranks in row_tuples:
        built[sub_ranks] = dist.new_group(list(sub_ranks), **new_group_kwargs)
    for sub_ranks in col_tuples:
        if sub_ranks not in built:
            built[sub_ranks] = dist.new_group(
                list(sub_ranks), **new_group_kwargs
            )
    return built


def _gather_mesh2d_world_siblings(
    dense_layout, dense_mesh, expert_layout, expert_mesh, world_size
):
    """Symmetrically collects ``(dense_ranks, dense_mesh, expert_ranks,
    expert_mesh)`` from every rank in the default world group via a single
    ``dist.all_gather_object()`` call.

    Must be invoked by ALL ranks in the world. Returns
    ``(dense_by_mesh, expert_by_mesh)``, each mapping a ``(rows, cols)`` mesh
    shape to its sorted unique list of sibling rank lists."""
    local_info = (
        list(dense_layout.group.ranks),
        dense_mesh,
        list(expert_layout.group.ranks) if expert_mesh is not None else None,
        expert_mesh,
    )
    gathered = []
    try:
        dist.all_gather_object(gathered, local_info)
    except Exception as exc:
        raise RuntimeError(
            "gin_overlap: failed to gather mesh2d sibling groups via "
            f"dist.all_gather_object() ({exc})"
        ) from exc
    if not gathered or not all(
        isinstance(item, (list, tuple)) and len(item) == 4 for item in gathered
    ):
        raise RuntimeError(
            "gin_overlap: dist.all_gather_object() did not return valid "
            "4-tuple mesh2d sibling metadata across the world"
        )

    dense_by_mesh = {}
    expert_by_mesh = {}
    covered_dense_ranks = set()
    for d_ranks, d_mesh, e_ranks, e_mesh in gathered:
        if not isinstance(d_ranks, (list, tuple)) or not d_ranks:
            raise RuntimeError(
                "gin_overlap: dist.all_gather_object() returned invalid "
                f"dense rank list {d_ranks!r}"
            )
        d_tuple = tuple(d_ranks)
        covered_dense_ranks.update(d_tuple)
        if d_mesh is not None:
            dense_by_mesh.setdefault(tuple(d_mesh), set()).add(d_tuple)
        if e_mesh is not None:
            if not isinstance(e_ranks, (list, tuple)) or not e_ranks:
                raise RuntimeError(
                    "gin_overlap: dist.all_gather_object() returned invalid "
                    f"expert rank list {e_ranks!r} for mesh {e_mesh!r}"
                )
            expert_by_mesh.setdefault(tuple(e_mesh), set()).add(tuple(e_ranks))

    if len(covered_dense_ranks) < world_size:
        raise RuntimeError(
            "gin_overlap: dist.all_gather_object() returned incomplete "
            f"sibling rank lists covering {len(covered_dense_ranks)}/"
            f"{world_size} ranks; creating mesh2d subgroups from incomplete "
            "sibling groups would misalign dist.new_group() global group IDs"
        )

    return (
        {
            mesh: [list(r) for r in sorted(rank_sets)]
            for mesh, rank_sets in sorted(dense_by_mesh.items())
        },
        {
            mesh: [list(r) for r in sorted(rank_sets)]
            for mesh, rank_sets in sorted(expert_by_mesh.items())
        },
    )


def _build_mesh2d_subgroups(
    group_layout,
    mesh_shape,
    hcg,
    is_expert=False,
    sibling_rank_lists=None,
):
    """Partitions ``group_layout`` into ``(row_layout, col_layout)`` for an
    ``R x C`` 2D node mesh without creating a device communicator on the full
    group.

    Uses pure 2-wave ``dist.new_group()`` creation across all sibling groups in
    identical global order so TCPStore group IDs never collide under TP / EP /
    PP: Wave 1 creates all unique row subgroups in parallel and Wave 2 creates
    all unique column subgroups in parallel.

    This helper never initiates an implicit world-level collective such as
    ``dist.all_gather_object()``. Callers must either pass
    ``sibling_rank_lists`` (collected symmetrically across the world) or supply
    an ``hcg`` implementing ``_fsdp_comm_lists(is_expert=...)``; otherwise
    single-global-group layouts use ``[list(my_ranks)]`` and partial groups
    (``len(my_ranks) < world_size``) fail fast with ``RuntimeError``."""
    rows, cols = mesh_shape
    ranks_per_node = group_layout.ranks_per_node
    my_ranks = tuple(group_layout.group.ranks)
    my_row = group_layout.node_index // cols
    my_col = group_layout.node_index % cols
    my_local = group_layout.rank_in_node
    my_row_ranks = tuple(
        my_ranks[
            my_row * cols * ranks_per_node : (my_row + 1)
            * cols
            * ranks_per_node
        ]
    )
    my_col_ranks = tuple(
        my_ranks[(r * cols + my_col) * ranks_per_node + my_local]
        for r in range(rows)
    )

    if sibling_rank_lists is not None:
        all_rank_lists = sibling_rank_lists
    elif hcg is not None and hasattr(hcg, "_fsdp_comm_lists"):
        all_rank_lists = hcg._fsdp_comm_lists(is_expert=is_expert)
    else:
        all_rank_lists = None

    if not all_rank_lists or my_ranks not in {tuple(r) for r in all_rank_lists}:
        world_size = dist.get_world_size()
        if len(my_ranks) < world_size:
            source = (
                "sibling_rank_lists"
                if sibling_rank_lists is not None
                else "hcg._fsdp_comm_lists"
            )
            raise RuntimeError(
                f"gin_overlap: cannot build mesh2d subgroups for "
                f"{group_layout.what} because {source} did not provide "
                f"sibling rank lists containing this group (group "
                f"size={len(my_ranks)} < world_size={world_size}); creating "
                "subgroups from only local ranks would misalign "
                "dist.new_group() global group IDs across sibling groups"
            )
        all_rank_lists = [list(my_ranks)]

    built = _create_mesh2d_new_groups(
        all_rank_lists, mesh_shape, ranks_per_node, group_layout.what
    )
    row_group = built[my_row_ranks]
    col_group = built[my_col_ranks]

    row_layout = _GroupLayout(row_group, f"{group_layout.what}_row")
    col_layout = _GroupLayout(col_group, f"{group_layout.what}_col")
    if (
        row_layout.size != cols * ranks_per_node
        or row_layout.ranks_per_node != ranks_per_node
        or row_layout.node_index != my_col
        or row_layout.rank_in_node != my_local
        or col_layout.size != rows
        or col_layout.ranks_per_node != 1
        or col_layout.node_index != my_row
        or col_layout.rank_in_node != 0
    ):
        raise RuntimeError(
            f"gin_overlap: mesh2d subgroup topology mismatch for "
            f"{group_layout.what} ({rows}x{cols}): "
            f"row_group=(size={row_layout.size}, rpn={row_layout.ranks_per_node}, "
            f"node={row_layout.node_index}, local={row_layout.rank_in_node}), "
            f"col_group=(size={col_layout.size}, rpn={col_layout.ranks_per_node}, "
            f"node={col_layout.node_index}, local={col_layout.rank_in_node})"
        )
    return row_layout, col_layout


def _validate_gin_connection_topology(layout, rail_only):
    """Rejects communication group topologies that require cross-rail GIN puts
    under rail-only mode:
    - moe_sharding / moe_sharding_row: requires ranks_per_node == 1 (expert
      puts and credits target all ranks in the group, including same-node
      peers).
    Matches C++ ValidateGinGroupRailTopology and NCCL ncclTeamRail semantics
    (communicator-local ranks_per_node / lsa_size).
    """
    if layout is None or not rail_only:
        return
    if (
        layout.what in ("moe_sharding", "moe_sharding_row")
        and layout.ranks_per_node > 1
    ):
        raise RuntimeError(
            f"gin_overlap: moe_sharding group has ranks_per_node={layout.ranks_per_node} "
            f"(> 1, GPUs per node={layout.local_size}), which is unsupported under "
            "NCCL_GIN_CONNECTION_RAIL (rail_only=True) because expert puts and credits "
            "target all ranks in moe_sharding including non-rail peers. Ensure the "
            "moe_sharding group has at most 1 member per node (ranks_per_node == 1), "
            "unset PADDLE_GIN_CONNECTION_TYPE to use default per-group selection, "
            "or set PADDLE_GIN_CONNECTION_TYPE=full (or GIN_CONNECTION_TYPE=full)."
        )


def _resolve_group_rail_only(layout, connection_type, validate=True):
    """Resolves whether a group uses NCCL_GIN_CONNECTION_RAIL (True) or
    NCCL_GIN_CONNECTION_FULL (False). Returns None if layout is None."""
    if layout is None:
        return None
    if connection_type == "full":
        rail_only = False
    elif connection_type == "rail":
        rail_only = True
    elif connection_type is None:
        rail_only = not (
            layout.what in ("moe_sharding", "moe_sharding_row")
            and layout.ranks_per_node > 1
        )
    else:
        raise ValueError(
            f"gin_overlap: invalid connection_type {connection_type!r}"
        )
    if validate:
        _validate_gin_connection_topology(layout, rail_only)
    return rail_only


def _check_gin_config_consistent(
    dense_layout,
    expert_layout,
    gin_contexts,
    connection_type,
    dense_rail_only,
    expert_rail_only,
    inter_algo="auto",
    mesh_threshold=GIN_MESH_THRESHOLD,
    mesh_shape=None,
):
    """Collective: verifies all ranks agree on GIN communicator and inter-node
    strategy settings before _resolve_inter_strategy(), _Layout collectives, or
    any ncclDevCommCreate call (mismatched gin_contexts deadlocks inside NCCL
    GDAKI context creation; mismatched rail_only causes inconsistent
    rankStride / barrier allocation; mismatched inter_algo / mesh_threshold /
    mesh_shape causes local ValueError divergence or mismatched-shape
    all_reduce deadlocks inside _Layout)."""
    checks = [
        (
            (
                gin_contexts,
                connection_type,
                dense_rail_only,
                inter_algo,
                mesh_threshold,
                mesh_shape,
            ),
            dense_layout.group,
        )
    ]
    if expert_layout is not None:
        checks.append(
            (
                (
                    gin_contexts,
                    connection_type,
                    expert_rail_only,
                    inter_algo,
                    mesh_threshold,
                ),
                expert_layout.group,
            )
        )
    if not _all_ranks_same(checks, dense_layout.group):
        raise RuntimeError(
            "gin_overlap: GIN communicator settings "
            f"(gin_contexts={gin_contexts}, "
            f"connection_type={connection_type!r}, "
            f"dense_rail_only={dense_rail_only}, "
            f"expert_rail_only={expert_rail_only}, "
            f"inter_algo={inter_algo!r}, "
            f"mesh_threshold={mesh_threshold}, "
            f"mesh_shape={mesh_shape!r}) differ between ranks "
            "(dense must match over the sharding group, expert over the "
            "moe_sharding group); ensure PADDLE_GIN_CONTEXTS / GIN_CONTEXTS, "
            "PADDLE_GIN_CONNECTION_TYPE / GIN_CONNECTION_TYPE, "
            "PADDLE_GIN_INTER_ALGO / GIN_INTER_ALGO, "
            "PADDLE_GIN_MESH_THRESHOLD / GIN_MESH_THRESHOLD, and "
            "PADDLE_GIN_MESH_SHAPE / GIN_MESH_SHAPE are set identically on "
            "every rank"
        )


class _GroupWindows:
    """Windows of one group (collective over the group): send and recv windows from ncclMemAlloc, registered with
    register_comm_buffer and zeroed; the host window from alloc_host_window; then the device communicator, whose LSA
    team must match the node layout. When `shared_send` is provided, reuses that already-allocated send tensor and
    registers it on this group without allocating a second send buffer. When `verify_group` is provided, runs the
    12-byte verification all_reduce on `verify_group` instead of `layout.group` so that GIN-only subgroups never run a
    standard NCCL collective."""

    def __init__(
        self,
        layout,
        send_bytes,
        recv_bytes,
        host_bytes,
        gin_contexts=None,
        rail_only=None,
        shared_send=None,
        verify_group=None,
    ):
        from paddle.distributed.collective import _nccl_symmetric_empty

        if gin_contexts is None:
            gin_contexts = _gin_contexts()
        if rail_only is None:
            rail_only = _resolve_group_rail_only(layout, _gin_connection_type())
        else:
            _validate_gin_connection_topology(layout, rail_only)

        pg = layout.group.process_group
        self.layout = layout
        if shared_send is not None:
            self.send = shared_send
        else:
            self.send = _nccl_symmetric_empty(
                [max(send_bytes, 4096) // 4], paddle.float32
            )
            self.send.zero_()
        self.send_window = pg.register_comm_buffer(self.send)
        self.recv = _nccl_symmetric_empty(
            [max(recv_bytes, 4096) // 4], paddle.float32
        )
        self.recv.zero_()
        self.recv_window = pg.register_comm_buffer(self.recv)
        paddle.device.synchronize()
        self.host_window, _, self.host_bytes = pg.alloc_host_window(host_bytes)
        if not (self.send_window and self.recv_window and self.host_window):
            raise RuntimeError(
                f"gin_overlap: window registration of the {layout.what} group returned no window (the loaded NCCL "
                "has no window API)"
            )
        dev_comm = pg.get_or_create_dev_comm(gin_contexts, rail_only=rail_only)
        actual_rail_only = bool(dev_comm.get("gin_rail_only", rail_only))
        dev_comm_usable = int(
            dev_comm["gin_context_count"] >= 1
            and dev_comm["lsa_size"] == layout.ranks_per_node
            and dev_comm["lsa_rank"] == layout.rank_in_node
            and actual_rail_only == rail_only
        )
        # MIN of [usable, -ranks_per_node, ranks_per_node]: all usable, and the max and min of ranks_per_node agree.
        # In mesh2d mode, run this check on the parent group (verify_group) rather than the newly created row/col
        # subgroup so that GIN-only subgroups never execute a standard NCCL collective and therefore avoid activating
        # lazy NCCL_RUNTIME_CONNECT collective channel buffers.
        reduce_group = (
            verify_group if verify_group is not None else layout.group
        )
        usable_and_ranks_per_node = paddle.to_tensor(
            [dev_comm_usable, -layout.ranks_per_node, layout.ranks_per_node],
            dtype="int32",
        )
        dist.all_reduce(
            usable_and_ranks_per_node,
            op=dist.ReduceOp.MIN,
            group=reduce_group,
        )
        if int(usable_and_ranks_per_node[0]) != 1 or int(
            -usable_and_ranks_per_node[1]
        ) != int(usable_and_ranks_per_node[2]):
            raise RuntimeError(
                f"gin_overlap: the device communicator of the {layout.what} group is unusable, or its LSA team "
                f"differs from the node layout (GIN contexts {dev_comm['gin_context_count']}, gin_rail_only "
                f"{actual_rail_only}, lsa_rank {dev_comm['lsa_rank']}, lsa_size {dev_comm['lsa_size']}; from the "
                f"rank list rank_in_node {layout.rank_in_node}, ranks_per_node {layout.ranks_per_node}; GPUs per "
                f"node {layout.local_size})"
            )
        self.gin_contexts = dev_comm["gin_context_count"]
        self.gin_rail_only = actual_rail_only
        self.connected_peers = (
            layout.num_nodes if self.gin_rail_only else layout.size
        )
        # Each GIN context allocates one QP per connected peer plus one
        # loopback QP for self.
        self.est_gdaki_qps = (self.connected_peers + 1) * self.gin_contexts

    def handles(self):
        return (self.send_window, self.recv_window, self.host_window)


# ============================================================ grad_storage -> send window
def _alias_1d(b, window, offset):
    """Replaces grad_storage of a 1D bucket with its range of the send window and re-links each parameter's
    main_grad / _slice_grad. The old grad_storage is copied over, then released."""
    numel = b.grad_storage._numel()
    begin = offset // 4
    new = window.send._slice(begin, begin + numel)
    new.copy_(b.grad_storage, False)
    b.grad_storage = new
    for p in b._params:
        grad_view = b._sharding_param_grad_view[p.name]
        grad_view._grad_buffer = new
        grad_view._link_grad_to_buffer()
    b._record_addr()
    return new.data_ptr()


def _alias_2d(b, window, offset, padded_numel):
    """Moves a Muon 2D bucket into the send window: the range holds padded_numel fp32, the first numel copied from
    the old grad_storage and [numel, padded_numel) zero; each parameter's main_grad is re-sliced at its element
    offset; grad_storage becomes the whole padded_numel range."""
    old = b.grad_storage
    numel = old._numel()
    if numel > padded_numel:
        raise RuntimeError(
            f"gin_overlap: 2D bucket of {b._params[0].name}: {numel} elements, more than its padded size {padded_numel}"
        )
    begin = offset // 4
    new = window.send._slice(begin, begin + padded_numel)
    src = (
        old
        if padded_numel == numel
        else paddle.concat(
            [old, paddle.zeros([padded_numel - numel], dtype=paddle.float32)]
        )
    )
    new.copy_(src, False)
    del src
    for p in b._params:
        main_grad = p.main_grad
        if main_grad is None or main_grad._numel() != p._numel():
            raise RuntimeError(
                f"gin_overlap: 2D bucket: main_grad of {p.name} is missing or does not have {p._numel()} elements"
            )
        eoff = (main_grad.data_ptr() - old.data_ptr()) // 4
        if eoff < 0 or eoff + p._numel() > numel:
            raise RuntimeError(
                f"gin_overlap: 2D bucket: main_grad of {p.name} starts at element {eoff}, outside the bucket's "
                f"{numel} elements"
            )
        new_main_grad = new._slice(eoff, eoff + p._numel())
        new_main_grad.get_tensor()._set_dims(p.shape)
        p.main_grad = new_main_grad
    b.grad_storage = new
    b._record_addr()
    return new.data_ptr()


# ============================================================ Muon 2D gather table
def _gather_table(layout, dense_2d, expert_2d, dense_index, expert_index):
    """One 4-tuple (direct: unified bucket index, owner group rank,
    arrive_offset, intra_arrive_offset) or 5-tuple (mesh2d: adds
    col_arrive_offset) per Muon 2D bucket. Collective: the table must match
    over each group (crc)."""
    num_dense = len(layout.dense_numels)
    use_mesh_tuple = (
        layout.dense_mesh is not None or layout.expert_mesh is not None
    )
    rows, bucket_tables = [], {"dense": [], "expert": []}
    for (
        kind,
        buckets,
        index,
        group_layout,
        (gather_arrive, gather_intra),
        gather_col_arrive,
        is_mesh,
    ) in (
        (
            "dense",
            dense_2d,
            dense_index,
            layout.dense,
            layout.gather_dense,
            layout.gather_dense_col,
            layout.dense_mesh is not None,
        ),
        (
            "expert",
            expert_2d,
            expert_index,
            layout.expert,
            layout.gather_expert,
            layout.gather_expert_col,
            layout.expert_mesh is not None,
        ),
    ):
        for bucket in buckets:
            kind_index = index[id(bucket)]
            _, padded_numel, owner = bucket._gin_owner_bucket
            want = (layout.dense_numels if kind == "dense" else layout.expert_numels)[kind_index]  # fmt: skip
            if padded_numel != want:
                raise RuntimeError(
                    f"gin_overlap: 2D {kind} bucket {kind_index} has padded size {padded_numel}, the layout has {want}"
                )
            send = (layout.dense_send if kind == "dense" else layout.expert_send)[kind_index]  # fmt: skip
            unified = kind_index if kind == "dense" else num_dense + kind_index
            base_row = (
                unified,
                owner,
                gather_arrive + 8 * kind_index,
                gather_intra + kind_index * 16 * 8,
            )
            if use_mesh_tuple:
                col_arrive = (
                    gather_col_arrive + 8 * kind_index if is_mesh else 0
                )
                rows.append((*base_row, col_arrive))
            else:
                rows.append(base_row)
            bucket_tables[kind].append(
                (kind_index, send, padded_numel // group_layout.size, owner)
            )
    checks = [
        (
            (
                layout.gather_dense,
                layout.gather_dense_col,
                num_dense,
                layout.dense.ranks_per_node,
                sorted(bucket_tables["dense"]),
            ),
            layout.dense.group,
        )
    ]
    if layout.expert_numels:
        checks.append(
            (
                (
                    layout.gather_expert,
                    layout.gather_expert_col,
                    len(layout.expert_numels),
                    layout.expert.ranks_per_node,
                    sorted(bucket_tables["expert"]),
                ),
                layout.expert.group,
            )
        )
    if not _all_ranks_same(checks, layout.dense.group):
        raise RuntimeError(
            "gin_overlap: the 2D-bucket table (bucket / send offset / shard size / owner) or the gather counter "
            "offsets differ between ranks (dense over the sharding group, expert over the moe_sharding group)"
        )
    return rows


# ============================================================ build
def _select_v2(opt, world, moe_group, where):
    expert, dense = _split_buckets(
        opt._comm_buffer_list,
        _hook_action().REDUCE_SCATTER,
        world,
        moe_group,
        (),
        where,
    )
    return expert, dense, [], []


def _select_1d_2d(opt, world, moe_group, where):
    """The optimizers with both kinds of bucket, MuonShardingOptimizer and MixedShardingOptimizer: 1D buckets
    (reduce_scatter) in _comm_buffer_list and 2D buckets (reduce to the owner) in comm_buffer_2d, under the same
    attribute names on both. build_grad_comm_scheduler checks the type, so a new optimizer does not reach this by
    accident."""
    if not opt._use_fuse_gradients:
        raise RuntimeError(
            f"gin_overlap ({where}) needs comm_buffer_size_MB > 0: 2D parameters must be in fused buckets"
        )
    if opt.use_group_call_opt:
        raise RuntimeError(
            f"gin_overlap ({where}) cannot be combined with sharding_configs.comm_group_call_opt"
        )
    act = _hook_action()
    sync_ids = opt._sync_only_buffer_ids
    expert_1d, dense_1d = _split_buckets(
        opt._comm_buffer_list, act.REDUCE_SCATTER, world, moe_group, sync_ids, f"{where} / 1D buckets"
    )  # fmt: skip
    expert_2d, dense_2d = _split_buckets(
        opt.comm_buffer_2d, act.REDUCE, world, moe_group, sync_ids, f"{where} / 2D buckets"
    )  # fmt: skip
    dense_size = world.nranks
    expert_size = moe_group.nranks if (expert_1d or expert_2d) else 1
    for bucket in dense_2d:
        numel = bucket.grad_storage._numel()
        # (numel, numel padded to a multiple of 4 x group size, owner's group rank)
        bucket._gin_owner_bucket = (
            numel,
            _align(numel, 4 * dense_size),
            world.ranks.index(bucket._dst),
        )
    for bucket in expert_2d:
        numel = bucket.grad_storage._numel()
        bucket._gin_owner_bucket = (
            numel,
            _align(numel, 4 * expert_size),
            moe_group.ranks.index(bucket._dst),
        )
    return expert_1d + expert_2d, dense_1d + dense_2d, expert_2d, dense_2d


def _hook_action():
    from paddle.distributed.fleet.utils.tensor_fusion_helper import HOOK_ACTION

    return HOOK_ACTION


def build_grad_comm_scheduler(opt):
    """Builds the GinGradCommScheduler of a DygraphShardingOptimizerV2, MuonShardingOptimizer or
    MixedShardingOptimizer, after its buckets are built, and sets it as the module variable ``scheduler``.
    Collective over the sharding group and, with expert buckets, the moe_sharding group. Raises on an unsupported
    configuration or bucket.
      - A bucket is taken over by the group it reduces over: the moe_sharding group (expert buckets) or the
        sharding group (dense buckets). Every other bucket keeps its own collective (logged once); 2D buckets
        (Muon / Mixed) are padded to a multiple of 4 x group size and gathered to their owner after the reduce.
      - grad_storage of each taken-over bucket becomes its range of the send window; main_grad is re-linked.
      - Each taken-over bucket gets ``_gin_bucket_index`` (unified index) and ``_gin_scheduler``; each of its
        parameters gets a backward hook that reports its bucket once the bucket is full, i.e. after
        sharding_configs.accumulate_steps gradients per parameter (the bucket's _acc_steps, set when the sharding
        optimizer creates the bucket). The trainer must set sharding_configs.accumulate_steps to its gradient
        accumulation steps; with pipeline parallelism it must equal pipeline_configs.accumulate_steps (raises
        otherwise)."""
    global scheduler
    from paddle.distributed.fleet.meta_optimizers.dygraph_optimizer.dygraph_sharding_optimizer import (
        DygraphShardingOptimizerV2,
    )
    from paddle.distributed.fleet.meta_optimizers.mixed_sharding_optimizer import (
        MixedShardingOptimizer,
    )
    from paddle.distributed.fleet.meta_optimizers.muon_sharding_optimizer import (
        MuonShardingOptimizer,
    )

    if _LIB is None:
        raise RuntimeError(
            f"sharding_configs.gin_overlap is on, but {_BUILD_HINT}"
        )
    if scheduler is not None:
        raise RuntimeError(
            "gin_overlap: a GinGradCommScheduler is already built in this process (one sharding optimizer per "
            "process)"
        )
    is_v2 = isinstance(opt, DygraphShardingOptimizerV2)
    where = type(opt).__name__
    # the two shapes of optimizer state the scheduler knows, named explicitly: everything else would silently be
    # read as if it were a Muon / Mixed optimizer
    if not is_v2 and not isinstance(
        opt, (MuonShardingOptimizer, MixedShardingOptimizer)
    ):
        raise RuntimeError(
            f"gin_overlap: {where} is not supported; it takes over the gradient buckets of "
            "DygraphShardingOptimizerV2 (sharding stage1 with split_param), MuonShardingOptimizer or "
            "MixedShardingOptimizer"
        )
    _check_compat(opt, where)
    cfg = _sharding_configs()
    if not cfg.gin_overlap_timeout > 0:
        raise ValueError(
            f"sharding_configs.gin_overlap_timeout must be positive, got {cfg.gin_overlap_timeout}"
        )
    gin_contexts = _gin_contexts()
    connection_type = _gin_connection_type()
    inter_algo = _gin_inter_algo()
    mesh_threshold = _gin_mesh_threshold()
    mesh_shape = _gin_mesh_shape()
    hcg = opt._hcg
    pp_degree = hcg.get_pipe_parallel_world_size()
    if pp_degree > 1:
        from paddle.distributed import fleet

        pipeline_steps = fleet.fleet._user_defined_strategy.pipeline_configs[
            "accumulate_steps"
        ]
        if pipeline_steps != cfg.accumulate_steps:
            raise ValueError(
                f"gin_overlap ({where}): with pp_degree={pp_degree} a bucket is full after "
                f"sharding_configs.accumulate_steps={cfg.accumulate_steps} gradients per parameter, but the pipeline "
                f"runs pipeline_configs.accumulate_steps={pipeline_steps} micro-steps per step; set both to the "
                "gradient accumulation steps"
            )
    world = hcg.get_sharding_parallel_group()
    # only the hcg of expert parallelism (EPHybridCommunicateGroup) has a moe_sharding group
    moe_group = (
        hcg.get_moe_sharding_parallel_group()
        if hasattr(hcg, "get_moe_sharding_parallel_group")
        else None
    )
    select = _select_v2 if is_v2 else _select_1d_2d
    expert, dense, expert_2d, dense_2d = select(opt, world, moe_group, where)
    if not dense:
        raise RuntimeError(
            f"gin_overlap ({where}): there is no dense bucket; check comm_buffer_size_MB > 0 and split_param"
        )
    dense_layout = _GroupLayout(world, "sharding")
    expert_layout = _GroupLayout(moe_group, "moe_sharding") if expert else None
    dense_rail_only = _resolve_group_rail_only(
        dense_layout, connection_type, validate=False
    )
    expert_rail_only = _resolve_group_rail_only(
        expert_layout, connection_type, validate=False
    )
    _check_gin_config_consistent(
        dense_layout,
        expert_layout,
        gin_contexts,
        connection_type,
        dense_rail_only,
        expert_rail_only,
        inter_algo=inter_algo,
        mesh_threshold=mesh_threshold,
        mesh_shape=mesh_shape,
    )
    _validate_gin_connection_topology(dense_layout, dense_rail_only)
    _validate_gin_connection_topology(expert_layout, expert_rail_only)
    dense_algo, dense_mesh = _resolve_inter_strategy(
        dense_layout.num_nodes,
        dense_layout.ranks_per_node,
        "sharding",
        inter_algo,
        mesh_threshold,
        mesh_shape=mesh_shape,
        is_expert=False,
    )
    expert_algo, expert_mesh = (
        _resolve_inter_strategy(
            expert_layout.num_nodes,
            expert_layout.ranks_per_node,
            "moe_sharding",
            inter_algo,
            mesh_threshold,
            mesh_shape=None,
            is_expert=True,
        )
        if expert
        else ("direct", None)
    )
    if (
        mesh_shape is not None
        and inter_algo != "direct"
        and (
            expert
            or (moe_group is not None and getattr(moe_group, "nranks", 1) > 1)
        )
        and dist.get_rank() == 0
    ):
        logger.info(
            f"[gin_overlap] PADDLE_GIN_MESH_SHAPE={mesh_shape[0]}x{mesh_shape[1]} "
            "applies only to the sharding (dense) group; moe_sharding uses "
            "automatic 2D mesh factorization"
        )
    order = (_release_order(opt, dense), _release_order(opt, expert))
    layout = _Layout(
        dense_layout,
        expert_layout,
        [
            b._gin_owner_bucket[1]
            if getattr(b, "_gin_owner_bucket", None) is not None
            else b.grad_storage._numel()
            for b in dense
        ],
        [
            b._gin_owner_bucket[1]
            if getattr(b, "_gin_owner_bucket", None) is not None
            else b.grad_storage._numel()
            for b in expert
        ],
        order,
        cfg,
        dense_mesh=dense_mesh,
        expert_mesh=expert_mesh,
    )

    # Symmetric sibling discovery across the world before any mesh2d
    # dist.new_group() calls:
    # - Standard hcg with _fsdp_comm_lists requires no world all_gather_object.
    #   For heterogeneous PP stages where only some stages carry expert buckets,
    #   a 4-byte PP-group MAX all_reduce lets non-expert stages align global
    #   dist.new_group() IDs without creating devComms or windows.
    # - Custom/simplified hcg without _fsdp_comm_lists runs ONE world-symmetric
    #   dist.all_gather_object() when mesh2d is possible on partial groups,
    #   collecting both dense and expert sibling lists for every rank.
    has_hcg_comm_lists = hcg is not None and hasattr(hcg, "_fsdp_comm_lists")
    dense_by_mesh = None
    expert_by_mesh = None
    sync_expert_mesh_for_pp = None
    if inter_algo != "direct":
        if not has_hcg_comm_lists:
            if hasattr(dist, "all_gather_object"):
                world_size = dist.get_world_size()
                world_nodes = (
                    world_size // dense_layout.local_size
                    if world_size % dense_layout.local_size == 0
                    else world_size
                )
                mesh2d_possible = world_nodes >= 4 and (
                    inter_algo == "mesh2d"
                    or mesh_shape is not None
                    or world_nodes > mesh_threshold
                )
                has_partial_group = dense_layout.size < world_size or (
                    moe_group is not None
                    and 4 <= getattr(moe_group, "nranks", 0) < world_size
                )
                if mesh2d_possible and has_partial_group:
                    dense_by_mesh, expert_by_mesh = (
                        _gather_mesh2d_world_siblings(
                            dense_layout,
                            dense_mesh,
                            expert_layout,
                            expert_mesh,
                            world_size,
                        )
                    )
        elif (
            pp_degree > 1
            and moe_group is not None
            and getattr(moe_group, "nranks", 1) >= 4
        ):
            probe_expert_layout = (
                expert_layout
                if expert_layout is not None
                else _GroupLayout(moe_group, "moe_sharding")
            )
            probe_expert_mesh = (
                expert_mesh
                if expert_mesh is not None
                else (
                    _factor_mesh2d(probe_expert_layout.num_nodes)
                    if probe_expert_layout.ranks_per_node == 1
                    and (
                        inter_algo == "mesh2d"
                        or probe_expert_layout.num_nodes > mesh_threshold
                    )
                    else None
                )
            )
            if probe_expert_mesh is not None:
                any_expert_mesh = paddle.to_tensor(
                    [int(expert_mesh is not None)], dtype="int32"
                )
                pp_group = (
                    hcg.get_pipe_parallel_group()
                    if hasattr(hcg, "get_pipe_parallel_group")
                    else None
                )
                dist.all_reduce(
                    any_expert_mesh, op=dist.ReduceOp.MAX, group=pp_group
                )
                if int(any_expert_mesh[0]) == 1 and expert_mesh is None:
                    sync_expert_mesh_for_pp = probe_expert_mesh

    dense_row_layout = None
    dense_col_layout = None
    if dense_by_mesh is not None:
        for mesh_key, rank_lists in dense_by_mesh.items():
            if dense_mesh is not None and mesh_key == dense_mesh:
                dense_row_layout, dense_col_layout = _build_mesh2d_subgroups(
                    dense_layout,
                    dense_mesh,
                    hcg,
                    is_expert=False,
                    sibling_rank_lists=rank_lists,
                )
            else:
                _create_mesh2d_new_groups(
                    rank_lists,
                    mesh_key,
                    dense_layout.ranks_per_node,
                    "sharding",
                )
        if dense_mesh is not None and dense_row_layout is None:
            dense_row_layout, dense_col_layout = _build_mesh2d_subgroups(
                dense_layout,
                dense_mesh,
                hcg,
                is_expert=False,
                sibling_rank_lists=[],
            )
    elif dense_mesh is not None:
        dense_row_layout, dense_col_layout = _build_mesh2d_subgroups(
            dense_layout, dense_mesh, hcg, is_expert=False
        )

    dense_col_windows = None
    if dense_mesh is not None:
        dense_windows = _GroupWindows(
            dense_row_layout,
            layout.dense_send_bytes,
            layout.dense_recv_bytes,
            layout.dense_host_bytes,
            gin_contexts=gin_contexts,
            rail_only=dense_rail_only,
            verify_group=dense_layout.group,
        )
        dense_col_windows = _GroupWindows(
            dense_col_layout,
            layout.dense_send_bytes,
            layout.dense_col_recv_bytes,
            layout.dense_col_host_bytes,
            gin_contexts=gin_contexts,
            rail_only=dense_rail_only,
            shared_send=dense_windows.send,
            verify_group=dense_layout.group,
        )
        dense_sched_pg = dense_row_layout.group.process_group
    else:
        dense_windows = _GroupWindows(
            dense_layout,
            layout.dense_send_bytes,
            layout.dense_recv_bytes,
            layout.dense_host_bytes,
            gin_contexts=gin_contexts,
            rail_only=dense_rail_only,
        )
        dense_sched_pg = world.process_group

    expert_row_layout = None
    expert_col_layout = None
    if expert_by_mesh is not None:
        for mesh_key, rank_lists in expert_by_mesh.items():
            if expert_mesh is not None and mesh_key == expert_mesh:
                expert_row_layout, expert_col_layout = _build_mesh2d_subgroups(
                    expert_layout,
                    expert_mesh,
                    hcg,
                    is_expert=True,
                    sibling_rank_lists=rank_lists,
                )
            else:
                # Non-expert PP stage: symmetrically invoke the same 2-wave
                # dist.new_group() sequence solely to keep global group IDs
                # aligned (no devComm or windows are allocated on this stage).
                _create_mesh2d_new_groups(
                    rank_lists, mesh_key, 1, "moe_sharding"
                )
        if expert_mesh is not None and expert_row_layout is None:
            expert_row_layout, expert_col_layout = _build_mesh2d_subgroups(
                expert_layout,
                expert_mesh,
                hcg,
                is_expert=True,
                sibling_rank_lists=[],
            )
    elif expert_mesh is not None:
        expert_row_layout, expert_col_layout = _build_mesh2d_subgroups(
            expert_layout, expert_mesh, hcg, is_expert=True
        )
    elif sync_expert_mesh_for_pp is not None:
        expert_comm_lists = hcg._fsdp_comm_lists(is_expert=True)
        if not expert_comm_lists:
            raise RuntimeError(
                "gin_overlap: cannot align moe_sharding mesh2d subgroups on "
                "non-expert PP stage because hcg._fsdp_comm_lists(is_expert=True) "
                "returned no sibling rank lists"
            )
        _create_mesh2d_new_groups(
            expert_comm_lists, sync_expert_mesh_for_pp, 1, "moe_sharding"
        )

    expert_windows = None
    expert_col_windows = None
    expert_sched_pg = None
    if expert:
        if expert_mesh is not None:
            expert_windows = _GroupWindows(
                expert_row_layout,
                layout.expert_send_bytes,
                layout.expert_recv_bytes,
                layout.expert_host_bytes,
                gin_contexts=gin_contexts,
                rail_only=expert_rail_only,
                verify_group=expert_layout.group,
            )
            expert_col_windows = _GroupWindows(
                expert_col_layout,
                layout.expert_send_bytes,
                layout.expert_col_recv_bytes,
                layout.expert_col_host_bytes,
                gin_contexts=gin_contexts,
                rail_only=expert_rail_only,
                shared_send=expert_windows.send,
                verify_group=expert_layout.group,
            )
            expert_sched_pg = expert_row_layout.group.process_group
        else:
            expert_windows = _GroupWindows(
                expert_layout,
                layout.expert_send_bytes,
                layout.expert_recv_bytes,
                layout.expert_host_bytes,
                gin_contexts=gin_contexts,
                rail_only=expert_rail_only,
            )
            expert_sched_pg = moe_group.process_group

    dense_index = {id(b): i for i, b in enumerate(dense)}
    expert_index = {id(b): i for i, b in enumerate(expert)}
    gather = _gather_table(
        layout, dense_2d, expert_2d, dense_index, expert_index
    )

    # grad_storage -> send window, before the first backward pass
    num_dense = len(dense)
    for kind, buckets, windows, offsets in (
        ("dense", dense, dense_windows, layout.dense_send),
        ("expert", expert, expert_windows, layout.expert_send),
    ):
        for i, b in enumerate(buckets):
            if getattr(b, "_gin_owner_bucket", None) is not None:
                ptr = _alias_2d(b, windows, offsets[i], b._gin_owner_bucket[1])
            else:
                ptr = _alias_1d(b, windows, offsets[i])
            b._gin_bucket_index = i if kind == "dense" else num_dense + i
            b._gin_grad_ptr = ptr
    paddle.device.synchronize()

    credit_intra, credit_inter, credit_expert = layout.credit
    sched_kwargs = {
        "dense_group": dense_sched_pg,
        "expert_group": expert_sched_pg,
        "dense_windows": dense_windows.handles(),
        "expert_windows": expert_windows.handles() if expert else (0, 0, 0),
        "buckets": layout.bucket_table(),
        "dense_order": layout.dense_order,
        "expert_order": [num_dense + i for i in layout.expert_order],
        "credit_intra_offset": credit_intra,
        "credit_inter_offset": credit_inter,
        "credit_expert_offset": credit_expert,
        "gather": gather,
        "num_window_marks": NUM_WINDOW_MARKS,
        "num_tail_marks": num_dense + len(expert) + TAIL_EXTRA_MARKS,
    }
    if dense_mesh is not None:
        sched_kwargs.update(
            {
                "dense_mesh_rows": dense_mesh[0],
                "dense_mesh_cols": dense_mesh[1],
                "dense_col_group": dense_col_windows.layout.group.process_group,
                "dense_col_windows": dense_col_windows.handles(),
                "credit_dense_col_offset": layout.credit_dense_col,
            }
        )
    if expert_mesh is not None:
        sched_kwargs.update(
            {
                "expert_mesh_rows": expert_mesh[0],
                "expert_mesh_cols": expert_mesh[1],
                "expert_col_group": expert_col_windows.layout.group.process_group,
                "expert_col_windows": expert_col_windows.handles(),
                "credit_expert_col_offset": layout.credit_expert_col,
            }
        )
    new_scheduler = GinGradCommScheduler(**sched_kwargs)
    # keep the windows and sub-groups alive as long as the scheduler
    scheduler_state = (layout, dense_windows, expert_windows)
    mesh_state = (dense_col_windows, expert_col_windows)
    order_recorder = []

    hook_kw = {"use_comm": True} if is_v2 else {}
    for b in dense + expert:
        b._gin_scheduler = new_scheduler
        b._gin_reported = False
        b._gin_extra_grad_scale = None
        b._gin_order_recorder = order_recorder
        for param in b._params:
            param._register_backward_hook(
                opt._create_backward_hook(b, param, **hook_kw)
            )
    opt._gin_scheduler = new_scheduler
    opt._gin_scheduler_state = scheduler_state
    opt._gin_mesh_state = mesh_state
    opt._gin_buckets = dense + expert
    opt._gin_dynamic_order_state = {
        "recorder": order_recorder,
        "world": world,
        "moe_group": moe_group if expert else None,
        "num_dense": num_dense,
        "num_expert": len(expert),
    }
    dist.barrier(group=world)
    active_windows = [
        group_windows
        for group_windows in (
            dense_windows,
            dense_col_windows,
            expert_windows,
            expert_col_windows,
        )
        if group_windows is not None
    ]
    total_est_qps = sum(gw.est_gdaki_qps for gw in active_windows)
    windows = (
        "; ".join(
            f"{gw.layout.what} group send {gw.send._numel() * 4 / 2**30:.3f} + recv "
            f"{gw.recv._numel() * 4 / 2**30:.3f} GiB, host {gw.host_bytes} B, "
            f"connection={'RAIL' if gw.gin_rail_only else 'FULL'}, GIN contexts "
            f"{gw.gin_contexts}, peers={gw.connected_peers}, "
            f"est_gdaki_qps={gw.est_gdaki_qps}"
            for gw in active_windows
        )
        + f"; total est_gdaki_qps_per_gpu={total_est_qps}"
    )
    layout.log(windows)
    if (
        dense_mesh is not None or expert_mesh is not None
    ) and dist.get_rank() == 0:
        parts = []
        if dense_mesh is not None:
            dense_qps = (
                dense_windows.est_gdaki_qps + dense_col_windows.est_gdaki_qps
            )
            parts.append(
                f"dense inter_algo=mesh2d ({dense_mesh[0]}x{dense_mesh[1]}), "
                f"row_group size={dense_windows.layout.size}, "
                f"col_group size={dense_col_windows.layout.size}, "
                f"gin_contexts={dense_windows.gin_contexts}, "
                f"est_gdaki_qps={dense_qps}, "
                f"row_recv={layout.dense_recv_bytes / 2**30:.3f} GiB, "
                f"col_recv={layout.dense_col_recv_bytes / 2**30:.3f} GiB "
                "(extra on col_group, not deducted from gin_overlap_dense_recv_pool_gb)"
            )
        else:
            parts.append(f"dense inter_algo={dense_algo}")
        if expert:
            if expert_mesh is not None:
                exp_qps = (
                    expert_windows.est_gdaki_qps
                    + expert_col_windows.est_gdaki_qps
                )
                parts.append(
                    f"expert inter_algo=mesh2d ({expert_mesh[0]}x{expert_mesh[1]}), "
                    f"row_group size={expert_windows.layout.size}, "
                    f"col_group size={expert_col_windows.layout.size}, "
                    f"gin_contexts={expert_windows.gin_contexts}, "
                    f"est_gdaki_qps={exp_qps}, "
                    f"row_recv={layout.expert_recv_bytes / 2**30:.3f} GiB, "
                    f"col_recv={layout.expert_col_recv_bytes / 2**30:.3f} GiB "
                    "(extra on col_group, not deducted from gin_overlap_expert_recv_pool_gb)"
                )
            else:
                parts.append(f"expert inter_algo={expert_algo}")
        logger.info(
            "[gin_overlap] init mesh2d: "
            + "; ".join(parts)
            + f"; total est_gdaki_qps_per_gpu={total_est_qps}"
        )
    if gather and dist.get_rank() == 0:
        logger.info(
            f"[gin_overlap] init: {len(gather)} 2D buckets gathered to their owners (dense {len(dense_2d)} / "
            f"expert {len(expert_2d)})"
        )
    scheduler = new_scheduler
    from . import profiler

    profiler.on_scheduler_built(opt, new_scheduler)
    return new_scheduler


# ============================================================ calls from FusedCommBuffer and the optimizers
def bucket_ready(bucket, reduce_op):
    """Reports a full bucket (FusedCommBuffer._comm_grads). The scale is the factor of reduce_op: 1/N for AVG, 1 for
    SUM, multiplied by ``bucket._gin_extra_grad_scale`` when not None (None means not handled in FINAL_SUM and is
    treated as 1.0). A second call within the step does nothing."""
    if bucket._gin_reported:
        return
    grad_storage = bucket.grad_storage
    if grad_storage is None or grad_storage.data_ptr() != bucket._gin_grad_ptr:
        raise RuntimeError(
            f"gin_overlap: grad_storage of bucket {bucket._gin_bucket_index} is no longer its send window range"
        )
    extra_scale = (
        1.0
        if bucket._gin_extra_grad_scale is None
        else float(bucket._gin_extra_grad_scale)
    )
    scale = (
        extra_scale / bucket._comm_group.nranks
        if reduce_op == dist.ReduceOp.AVG
        else extra_scale
    )
    bucket._gin_scheduler.bucket_ready(bucket._gin_bucket_index, scale)
    bucket._gin_reported = True
    recorder = getattr(bucket, "_gin_order_recorder", None)
    if recorder is not None:
        recorder.append(bucket._gin_bucket_index)


def _order_diff_stats(old_order, new_order):
    """Returns (moved_positions, inversions) between two permutations of the
    same bucket ids."""
    if not old_order:
        return 0, 0
    moved = sum(1 for a, b in zip(old_order, new_order) if a != b)
    new_pos = {b: i for i, b in enumerate(new_order)}
    ranks = [new_pos[b] for b in old_order]
    inversions = 0
    for i in range(len(ranks)):
        ri = ranks[i]
        for j in range(i + 1, len(ranks)):
            if ri > ranks[j]:
                inversions += 1
    return moved, inversions


def _same_step_ring_stats(order, distance):
    """Returns ``(same_step_count, same_step_min_depth)`` for one recv-pool
    segment.

    A bucket at ``pos`` in ``order`` has a same-step predecessor iff its
    predecessor distance ``d`` satisfies ``d <= pos`` (so the predecessor sits
    at ``pos - d >= 0`` within the same step). Larger distances, such as
    ``pos = 0`` wrapping onto the tail of the previous step with ``d = 1``,
    are cross-step dependencies and are excluded. Returns ``-1`` for
    ``same_step_min_depth`` when there are no same-step predecessors.
    """
    same_step_depths = []
    for pos, bucket in enumerate(order):
        d = distance.get(bucket)
        if d is not None and d <= pos:
            same_step_depths.append(d)
    return len(same_step_depths), min(same_step_depths, default=-1)


def _reconfigure_release_order(opt, state):
    """After Step 1 completes, broadcasts rank 0's observed bucket completion
    order over each bucket group (sharding for dense, moe_sharding for
    expert), recomputes recv-pool ring offsets/depths, and updates the live
    GinGradCommScheduler in place without reallocating windows or resetting
    monotonic host counters."""
    opt._gin_dynamic_order_state = None
    for b in opt._gin_buckets:
        b._gin_order_recorder = None

    recorder = state["recorder"]
    world = state["world"]
    moe_group = state["moe_group"]
    num_dense = state["num_dense"]
    num_expert = state["num_expert"]

    observed_dense = [idx for idx in recorder if idx < num_dense]
    observed_expert = [idx - num_dense for idx in recorder if idx >= num_dense]

    dense_payload = [observed_dense]
    dist.broadcast_object_list(dense_payload, src=world.ranks[0], group=world)
    new_dense_order = dense_payload[0]

    if num_expert > 0:
        expert_payload = [observed_expert]
        dist.broadcast_object_list(
            expert_payload, src=moe_group.ranks[0], group=moe_group
        )
        new_expert_order = expert_payload[0]
    else:
        new_expert_order = []

    if (
        len(new_dense_order) != num_dense
        or len(new_expert_order) != num_expert
        or sorted(new_dense_order) != list(range(num_dense))
        or sorted(new_expert_order) != list(range(num_expert))
    ):
        raise RuntimeError(
            "gin_overlap: Step-1 observed bucket order is not a valid "
            f"permutation (dense {len(new_dense_order)}/{num_dense}: "
            f"{new_dense_order}; expert {len(new_expert_order)}/{num_expert}: "
            f"{new_expert_order})"
        )

    old_layout, dense_windows, expert_windows = opt._gin_scheduler_state
    dense_changed = new_dense_order != old_layout.dense_order
    expert_changed = new_expert_order != old_layout.expert_order
    if not dense_changed and not expert_changed:
        if world.rank == 0:
            logger.info(
                "[gin_overlap] Step-1 observed release order matches initial "
                "order; skipping reconfigure."
            )
        return

    new_layout = old_layout.with_order(new_dense_order, new_expert_order)

    # Wait until every rank's Step-1 GPU ops (all side streams + compute
    # stream + recv-pool reads) have globally finished before switching
    # recv-pool slot offsets and predecessor depths for Step 2.
    paddle.device.synchronize()
    if dense_changed:
        dist.barrier(group=world)
    if expert_changed:
        dist.barrier(group=moe_group)
    paddle.device.synchronize()

    opt._gin_scheduler.reconfigure_order(
        buckets=new_layout.bucket_table(),
        dense_order=new_layout.dense_order,
        expert_order=[num_dense + i for i in new_layout.expert_order],
    )
    opt._gin_scheduler_state = (new_layout, dense_windows, expert_windows)
    from . import profiler

    profiler.on_order_reconfigured(
        dense_order=new_layout.dense_order,
        expert_order=[num_dense + i for i in new_layout.expert_order],
    )

    if world.rank == 0:
        d_moved, d_inv = _order_diff_stats(
            old_layout.dense_order, new_layout.dense_order
        )
        e_moved, e_inv = _order_diff_stats(
            old_layout.expert_order, new_layout.expert_order
        )
        old_stats = [
            _same_step_ring_stats(order, distance)
            for order, distance in zip(
                (
                    old_layout.dense_order,
                    old_layout.dense_order,
                    old_layout.expert_order,
                ),
                old_layout.distance,
            )
        ]
        new_stats = [
            _same_step_ring_stats(order, distance)
            for order, distance in zip(
                (
                    new_layout.dense_order,
                    new_layout.dense_order,
                    new_layout.expert_order,
                ),
                new_layout.distance,
            )
        ]
        old_same_step = [count for count, _ in old_stats]
        new_same_step = [count for count, _ in new_stats]
        old_min_depth = [depth for _, depth in old_stats]
        new_min_depth = [depth for _, depth in new_stats]
        logger.info(
            f"[gin_overlap] release order reconfigured after Step 1 "
            f"(global rank {dist.get_rank()}): "
            f"dense moved={d_moved}/{num_dense} inversions_fixed={d_inv} "
            f"old={old_layout.dense_order} -> new={new_layout.dense_order}; "
            f"expert moved={e_moved}/{num_expert} inversions_fixed={e_inv} "
            f"old={old_layout.expert_order} -> new={new_layout.expert_order}; "
            f"same-step predecessors (intra/inter/expert): "
            f"{old_same_step[0]}/{old_same_step[1]}/{old_same_step[2]} -> "
            f"{new_same_step[0]}/{new_same_step[1]}/{new_same_step[2]}; "
            f"same-step min ring depths (intra/inter/expert): "
            f"{old_min_depth[0]}/{old_min_depth[1]}/{old_min_depth[2]} -> "
            f"{new_min_depth[0]}/{new_min_depth[1]}/{new_min_depth[2]}"
        )


def finish_step(opt):
    """End of reduce_gradients: every bucket went through _comm_grads. Waits for the step (FinishStep)."""
    from paddle.distributed.fleet.meta_optimizers.sharding_event_hook import (
        get_sharding_event_hook,
    )

    with get_sharding_event_hook().finish_step():
        opt._gin_scheduler.finish_step(
            float(_sharding_configs().gin_overlap_timeout)
        )
    state = getattr(opt, "_gin_dynamic_order_state", None)
    if state is not None:
        _reconfigure_release_order(opt, state)
