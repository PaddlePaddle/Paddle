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
  - Direct mode: each group (sharding group for dense buckets, moe_sharding group for expert buckets) has a send
    window (the grad_storage of its buckets, 256 B aligned each), a recv window (the recv pool) and a host window
    (the u64 counters).
  - 2D mesh mode (``mesh2d``, ``R x C`` nodes): each kind uses two subgroups (``row_group`` and ``col_group``) that
    share a single send buffer (registered on both subgroups without duplicating send memory) while each subgroup
    allocates its own recv window and host window.
  - Recv pool:
      * Direct mode: dense = ``[intra-node segment][inter-node segment]``, expert = ``[expert segment]``. When
        ``gin_overlap_{dense,expert}_recv_pool_gb <= 0`` (auto), the pool is ``2 x largest_bucket`` rounded up to a
        whole GiB.
      * 2D mesh mode: ``gin_overlap_{dense,expert}_recv_pool_gb`` budgets the ``row_group`` recv window only --
        dense (row-major) = ``[intra][row_send][row_recv]``, expert (column-major, no ``row_send``) = ``[row_recv]``;
        when ``<= 0`` (auto), the pool is ``2 x max(largest_bucket, sum of row-group segment lower bounds)`` rounded
        up to a whole GiB so every row-group segment holds at least 2 slots. Each ``col_group`` allocates an
        additional separate recv window (``[col_work][col_recv]``, sized proportionally to its paired ``row_group``
        segments), which is not deducted from ``gin_overlap_{dense,expert}_recv_pool_gb``.
    Each segment is a ring: buckets take one slot each in the release order and wrap to the start when the rest does
    not fit. The predecessor distance d of a slot (1..n, n = the bucket itself one step earlier) gives the credit
    target. Step 1 starts with an estimated release order from parameter positions and records the actual bucket
    completion order; after Step 1 finishes, the scheduler reconfigures the release order and recv-pool ring layout
    in place without reallocating windows.
  - Host window:
      * dense group (``row_group`` in mesh2d): one signal counter per dense bucket; 16 intra-node credits; one
        inter-node credit per node (or ``C`` in mesh2d); 16 intra-node arrival counters per dense bucket; the dense
        2D-gather arrival counters.
      * expert group (``row_group`` in mesh2d): one signal counter per expert bucket; one expert credit per group
        rank (or ``C`` in mesh2d); the expert 2D-gather arrival counters.
      * mesh2d ``col_group``: one column signal counter per bucket; ``R`` column credits; one column 2D-gather
        arrival counter per bucket.
  - The layout must be identical on all ranks (dense over the sharding group, expert over the moe_sharding group);
    init checks it with a crc.
Buckets have one index across both kinds: dense buckets 0..nd-1, expert buckets nd..nd+ne-1
(``bucket._gin_bucket_index``). The layout uses the index within the kind.

Configuration (``strategy.hybrid_configs["sharding_configs"]``)
  - ``gin_overlap_dense_recv_pool_gb`` / ``gin_overlap_expert_recv_pool_gb``: recv pool budget in GiB for the
    sharding / moe_sharding group (``<= 0`` = auto). In direct mode, auto = ``2 x largest_bucket`` rounded up to a
    whole GiB across ``[intra][inter]`` / ``[expert]``. In ``mesh2d`` mode, this budgets the ``row_group`` recv
    window (``[intra][row_send][row_recv]`` for dense, ``[row_recv]`` for expert) with auto =
    ``2 x max(largest_bucket, sum of row-group segment lower bounds)`` rounded up to a whole GiB; each
    ``col_group`` allocates an additional separate recv window (``[col_work][col_recv]``) outside this budget.
  - ``gin_overlap_contexts``: positive integer hint (>= 1) for GIN contexts requested per device communicator;
    default ``2`` (reduced from ``8`` to lower per-GPU GDAKI QP usage).
  - GIN connection topology: ``sharding`` (dense) uses ``NCCL_GIN_CONNECTION_RAIL``; ``moe_sharding`` (expert) uses
    ``NCCL_GIN_CONNECTION_RAIL`` when ``ranks_per_node == 1`` and automatically uses ``NCCL_GIN_CONNECTION_FULL``
    when ``ranks_per_node > 1``. Requires runtime NCCL >= 2.31.0.
  - ``gin_overlap_inter_algo``: inter-node reduce_scatter / gather strategy, ``'auto'`` (default), ``'direct'``,
    or ``'mesh2d'``. Under ``'auto'``, groups with more than ``gin_overlap_mesh_threshold`` (default ``32``) nodes
    switch to two-hop 2D mesh (``R x C``); explicit ``'mesh2d'`` raises ``ValueError`` when the dense node count
    cannot be factored into ``R x C`` (``R >= 2, C >= 2``).
  - ``gin_overlap_mesh_threshold``: positive integer (>= 1) node-count threshold above which
    ``gin_overlap_inter_algo='auto'`` activates 2D mesh; default ``32``.
  - ``gin_overlap_mesh_shape``: optional ``'RxC'`` (``R >= 2, C >= 2``) override for the ``sharding`` (dense)
    group mesh shape when ``gin_overlap_inter_algo != 'direct'`` (empty string = automatic factorization; ignored
    with a warning when ``gin_overlap_inter_algo='direct'``, and raises ``ValueError`` if ``R * C`` does not match
    the dense node count).
"""

from __future__ import annotations

import copy
import math
import os
import statistics
import zlib
from collections import Counter
from dataclasses import dataclass, replace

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
    "CUDA >= 13.0, NCCL >= 2.30.7 with nccl_device.h (runtime NCCL >= 2.31.0 for rail-only GIN), "
    "and a CUDA arch >= 9.0"
)

# Default GIN contexts requested for each device communicator (a hint; reduced from 8 to 2).
# Configured by sharding_configs.gin_overlap_contexts.
GIN_CONTEXTS = 2
# Default node-count threshold above which inter_algo="auto" switches from
# direct inter-node puts to two-hop 2D mesh (RxC). Configured by
# sharding_configs.gin_overlap_mesh_threshold.
GIN_MESH_THRESHOLD = 32
# Size of the mark ring of release().
NUM_WINDOW_MARKS = 1024
# Intra-node arrival counters per dense bucket (ranks per node <= 16).
_MAX_RANKS_PER_NODE = 16

# The GinGradCommScheduler of this process, None when gin_overlap is off. Set once by build_grad_comm_scheduler (one
# sharding optimizer per process). Read it on this module each time (grad_comm_scheduler.scheduler): a
# ``from ... import scheduler`` copies the value at import time, which is None.
scheduler = None

# Lightweight global callback registry for external backward-comm schedulers.
# Zero overhead when no callbacks are registered.
_trigger_callbacks = []
# Per-scheduler step progress keyed by id(real_sched), because the C++ pybind11
# GinGradCommScheduler does not expose __dict__ for dynamic attributes (and
# profiler proxies wrap it with ._real).
_scheduler_bucket_counts = {}


def register_trigger_callback(fn):
    """Register a callback ``fn(event: str)`` for gin_overlap bucket/step events."""
    if fn not in _trigger_callbacks:
        _trigger_callbacks.append(fn)


def unregister_trigger_callback(fn):
    """Unregister a previously registered trigger callback (no-op if absent)."""
    try:
        _trigger_callbacks.remove(fn)
    except ValueError:
        pass


def notify_trigger(event):
    """Notify all registered trigger callbacks of ``event`` (no-op when none registered)."""
    if not _trigger_callbacks:
        return
    for fn in list(_trigger_callbacks):
        fn(event)


def _real_scheduler_key(sched):
    """Unwrap profiler proxies (._real) so bucket_ready and finish_step share one key."""
    return id(getattr(sched, "_real", sched))


def set_scheduler_total_buckets(sched, total_buckets):
    """Record total managed buckets for ``sched`` and reset its step reported count to 0."""
    total_buckets = int(total_buckets)
    _scheduler_bucket_counts[_real_scheduler_key(sched)] = [0, total_buckets]
    if hasattr(sched, "__dict__"):
        sched.total_buckets = total_buckets
        sched.reported_count = 0


def get_scheduler_reported_count(sched):
    """Return the number of managed buckets reported in the current step for ``sched``."""
    entry = _scheduler_bucket_counts.get(_real_scheduler_key(sched))
    if entry is not None:
        return entry[0]
    return int(getattr(sched, "reported_count", 0))


def _reset_scheduler_reported_count(sched):
    entry = _scheduler_bucket_counts.get(_real_scheduler_key(sched))
    if entry is not None:
        entry[0] = 0
    if hasattr(sched, "__dict__"):
        sched.reported_count = 0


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
    """Auto recv pool size in bytes: 2 x basis, rounded up to a whole GiB, so each segment holds at least two of its
    largest slots. Direct mode passes the largest bucket of the kind ((L - 1) / L intra-node, 1 / L inter-node, or
    1x for experts); mesh2d mode passes max(largest_bucket_bytes, sum of row-group segment lower bounds) because
    dense intra + row_send + row_recv bounds can exceed one bucket."""
    return -(-2 * largest_bucket_bytes // 2**30) * 2**30


def _split_pool_segments(
    bounds,
    bound_texts,
    pool_gb,
    largest_bucket_bytes,
    pool_name,
    include_bound_in_auto=False,
):
    """Splits one recv pool proportionally across len(bounds) segments (each
    rounded down to 4 KB), ensuring every segment meets its lower bound. When
    ``pool_gb <= 0`` (auto), sizes the pool via ``_auto_pool_bytes`` using
    ``max(largest_bucket_bytes, sum(bounds))`` if ``include_bound_in_auto`` is
    True (mesh2d) and ``largest_bucket_bytes`` otherwise (direct)."""
    total_bound = sum(bounds)
    if total_bound <= 0:
        return [0] * len(bounds)
    pool_text = f"{pool_name}={pool_gb:g}" + (" (auto)" if pool_gb <= 0 else "")
    auto_basis = (
        max(largest_bucket_bytes, total_bound)
        if include_bound_in_auto
        else largest_bucket_bytes
    )
    pool = int(pool_gb * 2**30) if pool_gb > 0 else _auto_pool_bytes(auto_basis)
    if pool < total_bound:
        detail = (
            bound_texts[0]
            if len(bounds) == 1
            else f"the segment lower bounds add up to {total_bound / 2**30:.3f} GiB "
            f"({total_bound} B); " + "; ".join(bound_texts)
        )
        raise RuntimeError(
            f"{pool_text}: the pool of {pool / 2**30:.3f} GiB is too small: {detail}"
        )
    sizes = [(bound * pool // total_bound) // 4096 * 4096 for bound in bounds]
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


@dataclass(frozen=True)
class _Mesh2DLayout:
    """Strided coordinate layout of a 2D node mesh (rows x cols nodes, each
    with ranks_per_node local ranks):
      rank = row * row_stride + col * col_stride + local_rank.

    Row-major (col_major=False): row_stride = cols * ranks_per_node,
      col_stride = ranks_per_node (uses row_send transpose buffer).
    Column-major (col_major=True, requires ranks_per_node == 1):
      row_stride = 1, col_stride = rows (columns are contiguous in
      send_window, so no row_send buffer is needed).
    """

    rows: int
    cols: int
    ranks_per_node: int
    col_major: bool = False

    def __post_init__(self):
        if self.rows < 2 or self.cols < 2:
            raise ValueError(
                f"gin_overlap: mesh2d shape must satisfy R >= 2 and C >= 2, "
                f"got {self.rows}x{self.cols}"
            )
        if self.col_major and self.ranks_per_node != 1:
            raise ValueError(
                f"gin_overlap: column-major mesh2d requires "
                f"ranks_per_node == 1, got {self.ranks_per_node}"
            )

    @property
    def shape(self):
        return (self.rows, self.cols)

    @property
    def row_stride(self):
        return 1 if self.col_major else self.cols * self.ranks_per_node

    @property
    def col_stride(self):
        return self.rows if self.col_major else self.ranks_per_node

    @property
    def total_size(self):
        return self.rows * self.cols * self.ranks_per_node

    @property
    def has_row_send(self):
        return not self.col_major

    def rank(self, row, col, local_rank=0):
        return row * self.row_stride + col * self.col_stride + local_rank

    def row(self, rank):
        return (rank // self.row_stride) % self.rows

    def col(self, rank):
        return (rank // self.col_stride) % self.cols

    def local(self, rank):
        return rank % self.ranks_per_node

    def row_member_indices(self, row):
        return tuple(
            self.rank(row, col, local_rank)
            for col in range(self.cols)
            for local_rank in range(self.ranks_per_node)
        )

    def col_member_indices(self, col, local_rank=0):
        return tuple(
            self.rank(row, col, local_rank) for row in range(self.rows)
        )


def _default_mesh2d_col_major(kind):
    """Coordinate-order policy by bucket kind (must stay aligned with C++
    GinGradCommScheduler, where expert uses column-major and dense uses
    row-major): expert groups (L == 1) use column-major so columns are
    contiguous in send_window without a row_send transpose buffer; dense uses
    row-major."""
    return kind == "expert"


def _make_mesh2d_layout(kind, mesh, group_layout):
    """Validates and converts a mesh shape tuple or _Mesh2DLayout into a
    _Mesh2DLayout for `group_layout` (or returns None when mesh is None)."""
    if mesh is None:
        return None
    if group_layout is None:
        raise ValueError(
            f"gin_overlap: invalid {kind} mesh2d shape {mesh!r} with no "
            "group layout"
        )
    expected_col_major = _default_mesh2d_col_major(kind)
    if isinstance(mesh, _Mesh2DLayout):
        rows, cols, col_major = mesh.rows, mesh.cols, mesh.col_major
        if col_major != expected_col_major:
            raise ValueError(
                f"gin_overlap: {kind} mesh2d requires "
                f"col_major={expected_col_major} to match C++ "
                f"GinGradCommScheduler, got col_major={col_major}"
            )
        if mesh.ranks_per_node != group_layout.ranks_per_node:
            raise ValueError(
                f"gin_overlap: {kind} mesh2d ranks_per_node="
                f"{mesh.ranks_per_node} does not match group "
                f"ranks_per_node={group_layout.ranks_per_node}"
            )
    else:
        rows, cols = mesh
        col_major = expected_col_major
    if (
        (col_major and group_layout.ranks_per_node != 1)
        or rows < 2
        or cols < 2
        or rows * cols != group_layout.num_nodes
    ):
        extra = (
            f"moe_sharding num_nodes={group_layout.num_nodes}, "
            f"ranks_per_node={group_layout.ranks_per_node}"
            if kind == "expert"
            else f"num_nodes={group_layout.num_nodes}"
        )
        raise ValueError(
            f"gin_overlap: invalid {kind} mesh2d shape {rows}x{cols} for {extra}"
        )
    return (
        mesh
        if isinstance(mesh, _Mesh2DLayout)
        else _Mesh2DLayout(
            rows=rows,
            cols=cols,
            ranks_per_node=group_layout.ranks_per_node,
            col_major=col_major,
        )
    )


@dataclass
class _PoolSegmentPlan:
    """Layout of one ring segment inside a group's recv window."""

    base: int
    size: int
    lower_bound: int
    slot_bytes: list
    offsets: dict
    distances: dict


@dataclass
class _KindLayout:
    """Per-kind (dense or expert) window sizes, mesh layout, and offsets."""

    kind: str
    group_layout: object
    numels: list
    order: list
    mesh_layout: _Mesh2DLayout | None
    send_offsets: list
    send_bytes: int
    recv_bytes: int = 0
    col_recv_bytes: int = 0
    mesh_segments: dict | None = None
    host_bytes: int = 0
    col_host_bytes: int = 0
    credit_col_offset: int = 0
    gather_arrive_offset: int = 0
    gather_intra_arrive_offset: int = 0
    gather_col_arrive_offset: int = 0


def _plan_group_recv_pool(
    kind, group_layout, numels, order, mesh_layout, pool_gb
):
    """Plans recv-pool segments, base offsets, ring layouts, optional mesh2d
    col_group segments, and CRC table for one group (dense or expert).

    In mesh2d mode, ``gin_overlap_{kind}_recv_pool_gb`` budgets the row_group
    segments (with ``include_bound_in_auto=True``), while ``col_work`` and
    ``col_recv`` are sized proportionally into ``col_group``'s separate recv
    window (``col_recv_bytes``) in addition to that budget.

    Returns ``(segments, recv_bytes, col_recv_bytes, crc_table)``.
    """
    is_dense = kind == "dense"
    active = is_dense or bool(numels)
    group_size = group_layout.size if active else 1
    shards = [numel // group_size for numel in numels]

    def _slot_sizes(multiplier):
        return [_align(multiplier * shard * 4) for shard in shards]

    row_specs, col_specs = [], []
    if is_dense:
        row_specs.append(
            (
                "intra",
                "dense intra-node segment",
                _slot_sizes(
                    (group_layout.ranks_per_node - 1) * group_layout.num_nodes
                ),
            )
        )
    if mesh_layout is not None:
        mesh_rows, mesh_cols = mesh_layout.rows, mesh_layout.cols
        if mesh_layout.has_row_send:
            row_specs.append(
                (
                    "row_send",
                    f"{kind} mesh2d row_send segment",
                    _slot_sizes(mesh_cols * mesh_rows),
                )
            )
        row_specs.append(
            (
                "row_recv",
                f"{kind} mesh2d row_recv segment",
                _slot_sizes((mesh_cols - 1) * mesh_rows),
            )
        )
        col_specs.extend(
            (
                (
                    "col_work",
                    "row_send" if mesh_layout.has_row_send else "row_recv",
                    _slot_sizes(mesh_rows),
                ),
                ("col_recv", "row_recv", _slot_sizes(mesh_rows - 1)),
            )
        )
    elif is_dense:
        num_nodes = group_layout.num_nodes
        row_specs.append(
            (
                "inter",
                "dense inter-node segment",
                _slot_sizes(num_nodes if num_nodes > 1 else 0),
            )
        )
    else:
        row_specs.append(
            (
                "expert",
                "expert segment",
                _slot_sizes(group_size if group_size > 1 else 0),
            )
        )

    local_bounds = [
        _align(max(slot_list, default=0), 4096)
        for _, _, slot_list in (*row_specs, *col_specs)
    ]
    bounds_tensor = paddle.to_tensor(
        [*local_bounds, 4 * max(numels, default=0)], dtype="int64"
    )
    if active:
        dist.all_reduce(
            bounds_tensor, op=dist.ReduceOp.MAX, group=group_layout.group
        )
    num_row_specs = len(row_specs)
    row_bounds = [int(bounds_tensor[i]) for i in range(num_row_specs)]
    col_bounds = [
        int(bounds_tensor[num_row_specs + i]) for i in range(len(col_specs))
    ]
    largest_bytes = int(bounds_tensor[len(local_bounds)])

    bound_texts = []
    for (_, display_name, slot_list), global_bound, local_bound in zip(
        row_specs, row_bounds, local_bounds[:num_row_specs]
    ):
        suffix = ""
        if mesh_layout is None:
            largest_index = (
                max(range(len(slot_list)), key=slot_list.__getitem__)
                if slot_list
                else -1
            )
            suffix = (
                f" (largest bucket on this rank {kind}#{largest_index}, "
                f"slot {local_bound / 2**30:.3f} GiB)"
            )
        bound_texts.append(
            f"{display_name} lower bound {global_bound / 2**30:.3f} GiB{suffix}"
        )

    row_sizes = _split_pool_segments(
        row_bounds,
        bound_texts,
        pool_gb,
        largest_bytes,
        f"gin_overlap_{kind}_recv_pool_gb",
        include_bound_in_auto=mesh_layout is not None,
    )

    segments = {}

    def _place(key, slot_list, segment_bytes, lower_bound, cursor):
        offsets, distances = _recv_pool_ring(order, slot_list, segment_bytes)
        segments[key] = _PoolSegmentPlan(
            base=cursor,
            size=segment_bytes,
            lower_bound=lower_bound,
            slot_bytes=slot_list,
            offsets=offsets,
            distances=distances,
        )
        return cursor + segment_bytes

    recv_bytes = 0
    for (key, _, slot_list), segment_bytes, global_bound in zip(
        row_specs, row_sizes, row_bounds
    ):
        recv_bytes = _place(
            key, slot_list, segment_bytes, global_bound, recv_bytes
        )

    col_recv_bytes = 0
    for (key, pair_key, slot_list), col_bound in zip(col_specs, col_bounds):
        paired = segments[pair_key]
        col_segment_bytes = _proportional_col_segment(
            paired.size, paired.lower_bound, col_bound
        )
        col_recv_bytes = _place(
            key, slot_list, col_segment_bytes, col_bound, col_recv_bytes
        )

    crc_table = (
        (
            "mesh2d" if mesh_layout is not None else "direct",
            mesh_layout.shape if mesh_layout is not None else None,
            group_layout.ranks_per_node if is_dense else group_size,
            group_layout.num_nodes if is_dense else 0,
            order,
            tuple(
                (key, seg.size, seg.slot_bytes, seg.offsets, seg.distances)
                for key, seg in segments.items()
            ),
        )
        if active
        else None
    )
    return segments, recv_bytes, col_recv_bytes, crc_table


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
        if expert_mesh is not None and (
            expert is None or not self.expert_numels
        ):
            expert_mesh = None
        self.dense_send, self.dense_send_bytes = _send_layout(self.dense_numels)
        self.expert_send, self.expert_send_bytes = _send_layout(
            self.expert_numels
        )
        self.kind_layouts = {
            kind: _KindLayout(
                kind=kind,
                group_layout=group_layout,
                numels=numels,
                order=kind_order,
                mesh_layout=_make_mesh2d_layout(kind, mesh, group_layout),
                send_offsets=send_offsets,
                send_bytes=send_bytes,
            )
            for (
                kind,
                group_layout,
                numels,
                kind_order,
                mesh,
                send_offsets,
                send_bytes,
            ) in (
                (
                    "dense",
                    dense,
                    self.dense_numels,
                    self.dense_order,
                    dense_mesh,
                    self.dense_send,
                    self.dense_send_bytes,
                ),
                (
                    "expert",
                    expert,
                    self.expert_numels,
                    self.expert_order,
                    expert_mesh,
                    self.expert_send,
                    self.expert_send_bytes,
                ),
            )
        }
        self._recv_pool(cfg)
        self._host_windows()

    @property
    def dense_mesh(self):
        ml = self.kind_layouts["dense"].mesh_layout
        return ml.shape if ml is not None else None

    @property
    def expert_mesh(self):
        ml = self.kind_layouts["expert"].mesh_layout
        return ml.shape if ml is not None else None

    def _recv_pool(self, cfg):
        dense_auto = cfg.gin_overlap_dense_recv_pool_gb <= 0
        expert_auto = cfg.gin_overlap_expert_recv_pool_gb <= 0
        self.auto_sized = (dense_auto, dense_auto, expert_auto)

        pool_gbs = {
            "dense": cfg.gin_overlap_dense_recv_pool_gb,
            "expert": cfg.gin_overlap_expert_recv_pool_gb,
        }
        plans, checks = {}, []
        for kind in ("dense", "expert"):
            kl = self.kind_layouts[kind]
            segments, recv_bytes, col_recv_bytes, crc_table = (
                _plan_group_recv_pool(
                    kind,
                    kl.group_layout,
                    kl.numels,
                    kl.order,
                    kl.mesh_layout,
                    pool_gbs[kind],
                )
            )
            plans[kind] = segments
            kl.recv_bytes = recv_bytes
            kl.col_recv_bytes = col_recv_bytes
            kl.mesh_segments = (
                {
                    key: segments[key]
                    for key in ("row_send", "row_recv", "col_work", "col_recv")
                    if key in segments
                }
                if kl.mesh_layout is not None
                else None
            )
            if crc_table is not None:
                checks.append((crc_table, kl.group_layout.group))

        if not _all_ranks_same(checks, self.dense.group):
            raise RuntimeError(
                "gin_overlap: the recv pool layout (segment sizes / release order / offsets / predecessors) differs "
                "between ranks (dense must match over the sharding group, expert over the moe_sharding group); "
                "check the recv pool sizes and the bucket split on every rank"
            )

        self.dense_recv_bytes = self.kind_layouts["dense"].recv_bytes
        self.expert_recv_bytes = self.kind_layouts["expert"].recv_bytes

        def _primary_and_totals(kind, direct_key):
            segments = plans[kind]
            is_mesh = self.kind_layouts[kind].mesh_layout is not None
            primary = segments["row_recv" if is_mesh else direct_key]
            row_send = segments.get("row_send")
            extra_size = row_send.size if row_send is not None else 0
            extra_bound = row_send.lower_bound if row_send is not None else 0
            return (
                primary,
                primary.size + extra_size,
                primary.lower_bound + extra_bound,
            )

        dense_intra = plans["dense"]["intra"]
        dense_inter, dense_inter_bytes, dense_inter_bound = _primary_and_totals(
            "dense", "inter"
        )
        expert_primary, expert_bytes, expert_bound = _primary_and_totals(
            "expert", "expert"
        )
        self.segment_bytes = [
            dense_intra.size,
            dense_inter_bytes,
            expert_bytes,
        ]
        self.lower_bounds = [
            dense_intra.lower_bound,
            dense_inter_bound,
            expert_bound,
        ]
        self.segment_slots = [
            dense_intra.slot_bytes,
            dense_inter.slot_bytes,
            expert_primary.slot_bytes,
        ]
        self.base = [0, dense_inter.base, expert_primary.base]
        self.offsets = (
            dense_intra.offsets,
            dense_inter.offsets,
            expert_primary.offsets,
        )
        self.distance = (
            dense_intra.distances,
            dense_inter.distances,
            expert_primary.distances,
        )

    def with_order(self, dense_order, expert_order):
        """Returns a copy of this layout with updated release orders and
        recomputed recv-pool ring offsets/predecessor distances, reusing the
        existing send/recv/host window sizes and offsets without collectives."""
        new_orders = {
            "dense": [int(i) for i in dense_order],
            "expert": [int(i) for i in expert_order],
        }
        intra_offsets, intra_distance = _recv_pool_ring(
            new_orders["dense"], self.segment_slots[0], self.segment_bytes[0]
        )
        new_kind_layouts, primary_offsets, primary_distances = {}, {}, {}
        for kind, seg_idx in (("dense", 1), ("expert", 2)):
            kl = self.kind_layouts[kind]
            order = new_orders[kind]
            if kl.mesh_segments is None:
                offsets, distances = _recv_pool_ring(
                    order,
                    self.segment_slots[seg_idx],
                    self.segment_bytes[seg_idx],
                )
                updated_mesh = None
            else:
                updated_mesh = {
                    key: replace(
                        seg,
                        **dict(
                            zip(
                                ("offsets", "distances"),
                                _recv_pool_ring(
                                    order, seg.slot_bytes, seg.size
                                ),
                            )
                        ),
                    )
                    for key, seg in kl.mesh_segments.items()
                }
                offsets = updated_mesh["row_recv"].offsets
                distances = updated_mesh["row_recv"].distances
            new_kind_layouts[kind] = replace(
                kl, order=order, mesh_segments=updated_mesh
            )
            primary_offsets[kind] = offsets
            primary_distances[kind] = distances

        reordered = copy.copy(self)
        reordered.dense_order = new_orders["dense"]
        reordered.expert_order = new_orders["expert"]
        reordered.offsets = (
            intra_offsets,
            primary_offsets["dense"],
            primary_offsets["expert"],
        )
        reordered.distance = (
            intra_distance,
            primary_distances["dense"],
            primary_distances["expert"],
        )
        reordered.kind_layouts = new_kind_layouts
        return reordered

    def _host_windows(self):
        """Host window layout of both groups (areas 256 B aligned, total 4096 B
        aligned).
          - dense group: signal[nd] | credit_intra[16] | credit_inter[nodes|C]
            | intra_arrive[16*nd] | gather_arrive[nd] | gather_intra[16*nd].
          - expert group: signal[ne] | credit_expert[size|C] | gather_arrive[ne]
            | gather_intra[16*ne].
          - mesh2d col_group: col_signal[n] | credit_col[R] | gather_col[n].
        """
        num_dense, num_expert = len(self.dense_numels), len(self.expert_numels)
        dense_kl = self.kind_layouts["dense"]
        expert_kl = self.kind_layouts["expert"]

        def _advance_offsets(*sizes):
            cursor, offsets = 0, []
            for area_bytes in sizes:
                cursor = _align(cursor + area_bytes, 256)
                offsets.append(cursor)
            return offsets

        def _populate_kind_host(kl, host_bytes, gather_arrive, gather_intra):
            kl.host_bytes = host_bytes
            kl.gather_arrive_offset = gather_arrive
            kl.gather_intra_arrive_offset = gather_intra
            if kl.mesh_layout is not None:
                n = len(kl.numels)
                kl.credit_col_offset, kl.gather_col_arrive_offset = (
                    _advance_offsets(8 * n, 8 * kl.mesh_layout.rows)
                )
                kl.col_host_bytes = _align(
                    kl.gather_col_arrive_offset + 8 * max(n, 1), 4096
                )

        dense_credits = (
            dense_kl.mesh_layout.cols
            if dense_kl.mesh_layout is not None
            else max(self.dense.num_nodes, 1)
        )
        (
            credit_intra,
            credit_inter,
            self.intra_arrive,
            gather_arrive,
            gather_intra,
        ) = _advance_offsets(
            8 * num_dense,
            8 * 16,
            8 * dense_credits,
            8 * 16 * num_dense,
            8 * max(num_dense, 1),
        )
        self.gather_dense = (gather_arrive, gather_intra)
        self.dense_host_bytes = _align(
            gather_intra + 8 * 16 * max(num_dense, 1), 4096
        )
        _populate_kind_host(
            dense_kl, self.dense_host_bytes, gather_arrive, gather_intra
        )

        expert_credits = (
            expert_kl.mesh_layout.cols
            if expert_kl.mesh_layout is not None
            else (self.expert.size if num_expert else 0)
        )
        credit_expert, expert_gather_arrive, expert_gather_intra = (
            _advance_offsets(
                8 * num_expert,
                8 * max(expert_credits, 1),
                8 * max(num_expert, 1),
            )
        )
        self.gather_expert = (expert_gather_arrive, expert_gather_intra)
        self.expert_host_bytes = _align(
            expert_gather_intra + 8 * 16 * max(num_expert, 1), 4096
        )
        _populate_kind_host(
            expert_kl,
            self.expert_host_bytes,
            expert_gather_arrive,
            expert_gather_intra,
        )
        self.credit = (credit_intra, credit_inter, credit_expert)

    def bucket_table(self):
        """One 9-tuple (direct) or 16-tuple (when mesh2d is enabled for dense
        or expert) per bucket, dense buckets first. depth -1 = no slot in that
        segment."""
        dense_mesh_segments = self.kind_layouts["dense"].mesh_segments
        expert_mesh_segments = self.kind_layouts["expert"].mesh_segments
        use_mesh = (
            dense_mesh_segments is not None or expert_mesh_segments is not None
        )

        def _row_with_mesh(base_row, bucket_idx, mesh_segments):
            if not use_mesh:
                return base_row
            if mesh_segments is None:
                return (*base_row, 0, -1, 0, -1, 0, -1, 0)
            row_send = mesh_segments.get("row_send")
            col_work = mesh_segments["col_work"]
            col_recv = mesh_segments["col_recv"]
            return (
                *base_row,
                row_send.base + row_send.offsets.get(bucket_idx, 0)
                if row_send is not None
                else 0,
                row_send.distances.get(bucket_idx, -1)
                if row_send is not None
                else -1,
                col_work.base + col_work.offsets.get(bucket_idx, 0),
                col_work.distances.get(bucket_idx, -1),
                col_recv.base + col_recv.offsets.get(bucket_idx, 0),
                col_recv.distances.get(bucket_idx, -1),
                8 * bucket_idx,
            )

        rows = [
            _row_with_mesh(
                (
                    _LIB.DENSE_BUCKET,
                    self.dense_send[i],
                    8 * i,
                    numel // self.dense.size,
                    self.intra_arrive + i * 16 * 8,
                    self.base[0] + self.offsets[0].get(i, 0),
                    self.base[1] + self.offsets[1].get(i, 0),
                    self.distance[0].get(i, -1),
                    self.distance[1].get(i, -1),
                ),
                i,
                dense_mesh_segments,
            )
            for i, numel in enumerate(self.dense_numels)
        ]
        rows.extend(
            _row_with_mesh(
                (
                    _LIB.EXPERT_BUCKET,
                    self.expert_send[i],
                    8 * i,
                    numel // self.expert.size,
                    0,
                    self.base[2] + self.offsets[2].get(i, 0),
                    0,
                    self.distance[2].get(i, -1),
                    -1,
                ),
                i,
                expert_mesh_segments,
            )
            for i, numel in enumerate(self.expert_numels)
        )
        return rows

    @staticmethod
    def _fmt_slot(slot_list, seg_bytes):
        nonzero = [size for size in slot_list if size > 0]
        median_bytes = statistics.median(nonzero) if nonzero else 0
        return (
            f"median slot {median_bytes / 2**20:.1f} MiB, "
            f"holds {int(seg_bytes // median_bytes) if median_bytes else 0}"
        )

    def log(self, windows):
        names = (
            "dense intra-node segment",
            "dense inter-node segment",
            "expert segment",
        )
        mesh_segments_by_idx = (
            None,
            self.kind_layouts["dense"].mesh_segments,
            self.kind_layouts["expert"].mesh_segments,
        )
        segment_texts = []
        for i in range(3):
            mesh_segments = mesh_segments_by_idx[i]
            prefix = (
                f"{names[i]} {self.segment_bytes[i] / 2**30:.3f} GiB "
                f"({'auto' if self.auto_sized[i] else 'set'}, lower bound "
                f"{self.lower_bounds[i] / 2**30:.3f}, "
            )
            if mesh_segments is not None:
                mesh_row_keys = [
                    key
                    for key in ("row_send", "row_recv")
                    if key in mesh_segments
                ]
                detail = ", ".join(
                    f"{key} {mesh_segments[key].size / 2**30:.3f} GiB "
                    f"({self._fmt_slot(mesh_segments[key].slot_bytes, mesh_segments[key].size)})"
                    for key in mesh_row_keys
                )
            else:
                detail = self._fmt_slot(
                    self.segment_slots[i], self.segment_bytes[i]
                )
            segment_texts.append(f"{prefix}{detail})")
        same_step_predecessors, _ = _layout_same_step_stats(self)
        col_pool_texts = [
            f"{kind_layout.kind} col_group recv {kind_layout.col_recv_bytes / 2**30:.3f} GiB "
            f"(separate col_group window, additional to gin_overlap_{kind_layout.kind}_recv_pool_gb; "
            f"total {kind_layout.kind} recv {(kind_layout.recv_bytes + kind_layout.col_recv_bytes) / 2**30:.3f} GiB)"
            for kind_layout in (
                self.kind_layouts["dense"],
                self.kind_layouts["expert"],
            )
            if kind_layout.col_recv_bytes > 0
        ]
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


def _gin_positive_int(cfg, attr):
    if cfg is None:
        cfg = _sharding_configs()
    raw = getattr(cfg, attr)
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(
            f"gin_overlap: sharding_configs.{attr} must be an integer >= 1, "
            f"got {raw!r}"
        )
    if raw < 1:
        raise ValueError(
            f"gin_overlap: sharding_configs.{attr} must be >= 1, got {raw}"
        )
    return raw


def _gin_contexts(cfg=None):
    """GIN context count hint requested for each device communicator
    (configured by sharding_configs.gin_overlap_contexts, default
    GIN_CONTEXTS=2). Must be an integer >= 1."""
    return _gin_positive_int(cfg, "gin_overlap_contexts")


def _gin_inter_algo(cfg=None):
    """Inter-node reduce_scatter / gather strategy (configured by
    sharding_configs.gin_overlap_inter_algo, default 'auto'): 'auto',
    'direct', or 'mesh2d'. Empty or whitespace-only strings fall back to
    'auto'."""
    if cfg is None:
        cfg = _sharding_configs()
    raw = cfg.gin_overlap_inter_algo
    if not isinstance(raw, str):
        raise ValueError(
            "gin_overlap: sharding_configs.gin_overlap_inter_algo must be "
            f"'auto', 'direct', or 'mesh2d', got {raw!r}"
        )
    value = raw.strip().lower()
    if value == "":
        return "auto"
    if value not in ("auto", "direct", "mesh2d"):
        raise ValueError(
            "gin_overlap: sharding_configs.gin_overlap_inter_algo must be "
            f"'auto', 'direct', or 'mesh2d', got {raw!r}"
        )
    return value


def _gin_mesh_threshold(cfg=None):
    """Node-count threshold above which inter_algo='auto' activates mesh2d
    (configured by sharding_configs.gin_overlap_mesh_threshold, default
    GIN_MESH_THRESHOLD=32). Must be an integer >= 1."""
    return _gin_positive_int(cfg, "gin_overlap_mesh_threshold")


def _gin_mesh_shape(cfg=None):
    """Optional explicit RxC 2D-mesh shape override for the sharding (dense)
    group (configured by sharding_configs.gin_overlap_mesh_shape, default '').
    Returns (R, C) or None (automatic factorization). Applies only to sharding
    (dense) when inter_algo != 'direct'; moe_sharding always uses automatic
    factorization."""
    if cfg is None:
        cfg = _sharding_configs()
    raw = cfg.gin_overlap_mesh_shape
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ValueError(
            "gin_overlap: sharding_configs.gin_overlap_mesh_shape must be in "
            f"'RxC' format (e.g. '2x4'), got {raw!r}"
        )
    stripped = raw.strip()
    if stripped == "":
        return None
    parts = stripped.lower().split("x")
    if len(parts) != 2:
        raise ValueError(
            "gin_overlap: sharding_configs.gin_overlap_mesh_shape must be in "
            f"'RxC' format (e.g. '2x4'), got {raw!r}"
        )
    try:
        rows, cols = int(parts[0].strip()), int(parts[1].strip())
    except ValueError as e:
        raise ValueError(
            "gin_overlap: sharding_configs.gin_overlap_mesh_shape must contain "
            f"integer dimensions 'RxC', got {raw!r}"
        ) from e
    if rows < 2 or cols < 2:
        raise ValueError(
            "gin_overlap: sharding_configs.gin_overlap_mesh_shape requires "
            f"R >= 2 and C >= 2, got {rows}x{cols}"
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
                f"[gin_overlap] sharding_configs.gin_overlap_mesh_shape={mesh_shape[0]}x{mesh_shape[1]} "
                "is ignored when inter_algo='direct'"
            )
        return "direct", None

    if not is_expert and mesh_shape is not None:
        r, c = mesh_shape
        if r * c != num_nodes:
            raise ValueError(
                f"gin_overlap: sharding_configs.gin_overlap_mesh_shape={r}x{c} expects "
                f"{r * c} nodes, but {what} group has {num_nodes} nodes"
            )
        return "mesh2d", (r, c)

    if inter_algo == "auto" and num_nodes <= threshold:
        return "direct", None
    if is_expert and ranks_per_node > 1:
        if dist.get_rank() == 0:
            logger.warning(
                f"[gin_overlap] {what} has ranks_per_node={ranks_per_node} "
                "(> 1), which is unsupported by inter_algo=mesh2d; "
                "falling back to inter_algo=direct"
            )
        return "direct", None

    shape = _factor_mesh2d(num_nodes)
    if shape is not None:
        return "mesh2d", shape
    if not is_expert and inter_algo == "mesh2d":
        raise ValueError(
            f"gin_overlap: inter_algo='mesh2d' cannot factor "
            f"{what} num_nodes={num_nodes} into R x C (R >= 2, C >= 2)"
        )
    if dist.get_rank() == 0:
        extra = "" if is_expert else f" (> threshold {threshold})"
        logger.warning(
            f"[gin_overlap] {what} num_nodes={num_nodes}{extra} cannot be "
            "factored into a 2D mesh R x C (R >= 2, C >= 2); falling back "
            "to inter_algo=direct, which incurs O(N) QPs and connection "
            "memory growth at large node counts. Consider adjusting the "
            "node count to a composite number to enable mesh2d."
        )
    return "direct", None


def _mesh2d_subgroup_rank_tuples(rank_lists, mesh_layout, what):
    """Returns ``(sorted_row_tuples, sorted_col_tuples)`` across all unique
    sibling groups in ``rank_lists`` using ``mesh_layout``'s strided mapping."""
    expected_len = mesh_layout.total_size
    unique_rank_lists = sorted({tuple(r) for r in rank_lists})
    row_rank_tuples = set()
    col_rank_tuples = set()
    for ranks in unique_rank_lists:
        if len(ranks) != expected_len:
            raise RuntimeError(
                f"gin_overlap: sibling {what} group has "
                f"{len(ranks)} ranks, expected {expected_len} for "
                f"mesh {mesh_layout.rows}x{mesh_layout.cols} x "
                f"{mesh_layout.ranks_per_node}"
            )
        for row in range(mesh_layout.rows):
            row_rank_tuples.add(
                tuple(ranks[idx] for idx in mesh_layout.row_member_indices(row))
            )
        for col in range(mesh_layout.cols):
            for local_rank in range(mesh_layout.ranks_per_node):
                col_rank_tuples.add(
                    tuple(
                        ranks[idx]
                        for idx in mesh_layout.col_member_indices(
                            col, local_rank
                        )
                    )
                )
    return sorted(row_rank_tuples), sorted(col_rank_tuples)


def _create_mesh2d_new_groups(rank_lists, mesh_layout, what):
    """Creates all unique row subgroups in wave 1 and all unique column
    subgroups in wave 2 via ``dist.new_group()`` in deterministic global order.

    Wave 1 creates all ``R`` row groups in parallel and wave 2 creates all
    ``C * L`` column groups in parallel under
    ``FLAGS_eager_communication_connection=1``, avoiding extra serialization
    waves from lexicographically interleaving column groups ahead of row groups.

    Passes ``nccl_config`` with ``num_rma_ctx=0`` when supported so these
    GIN-only subgroups do not spawn Host RMA proxy threads or full-mesh RMA QPs."""
    row_tuples, col_tuples = _mesh2d_subgroup_rank_tuples(
        rank_lists, mesh_layout, what
    )
    nccl_config = dist.create_nccl_config({"num_rma_ctx": 0})
    new_group_kwargs = (
        {"nccl_config": nccl_config} if nccl_config is not None else {}
    )
    built = {}
    for sub_ranks in (*row_tuples, *col_tuples):
        built[sub_ranks] = dist.new_group(list(sub_ranks), **new_group_kwargs)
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
    dist.all_gather_object(gathered, local_info)

    dense_by_mesh, expert_by_mesh, covered = {}, {}, set()
    for dense_ranks, d_mesh, expert_ranks, e_mesh in gathered:
        dense_tuple = tuple(dense_ranks)
        covered.update(dense_tuple)
        if d_mesh is not None:
            dense_by_mesh.setdefault(tuple(d_mesh), set()).add(dense_tuple)
        if e_mesh is not None:
            expert_by_mesh.setdefault(tuple(e_mesh), set()).add(
                tuple(expert_ranks)
            )

    if len(covered) < world_size:
        raise RuntimeError(
            "gin_overlap: dist.all_gather_object() returned incomplete "
            f"sibling rank lists covering {len(covered)}/{world_size} ranks; "
            "creating mesh2d subgroups from incomplete sibling groups would "
            "misalign dist.new_group() global group IDs"
        )
    return tuple(
        {
            mesh_key: [list(ranks) for ranks in sorted(rank_set)]
            for mesh_key, rank_set in sorted(by_mesh.items())
        }
        for by_mesh in (dense_by_mesh, expert_by_mesh)
    )


def _build_mesh2d_subgroups(
    group_layout,
    mesh,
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
    kind = "expert" if is_expert else "dense"
    mesh_layout = _make_mesh2d_layout(kind, mesh, group_layout)
    my_ranks = tuple(group_layout.group.ranks)
    my_row = mesh_layout.row(group_layout.rank)
    my_col = mesh_layout.col(group_layout.rank)
    my_local = mesh_layout.local(group_layout.rank)
    my_row_ranks = tuple(
        my_ranks[idx] for idx in mesh_layout.row_member_indices(my_row)
    )
    my_col_ranks = tuple(
        my_ranks[idx]
        for idx in mesh_layout.col_member_indices(my_col, my_local)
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
        all_rank_lists, mesh_layout, group_layout.what
    )
    row_layout = _GroupLayout(built[my_row_ranks], f"{group_layout.what}_row")
    col_layout = _GroupLayout(built[my_col_ranks], f"{group_layout.what}_col")
    if (
        row_layout.size,
        row_layout.ranks_per_node,
        row_layout.node_index,
        row_layout.rank_in_node,
        col_layout.size,
        col_layout.ranks_per_node,
        col_layout.node_index,
        col_layout.rank_in_node,
    ) != (
        mesh_layout.cols * mesh_layout.ranks_per_node,
        mesh_layout.ranks_per_node,
        my_col,
        my_local,
        mesh_layout.rows,
        1,
        my_row,
        0,
    ):
        raise RuntimeError(
            f"gin_overlap: mesh2d subgroup topology mismatch for "
            f"{group_layout.what} ({mesh_layout.rows}x{mesh_layout.cols}): "
            f"row_group=(size={row_layout.size}, rpn={row_layout.ranks_per_node}, "
            f"node={row_layout.node_index}, local={row_layout.rank_in_node}), "
            f"col_group=(size={col_layout.size}, rpn={col_layout.ranks_per_node}, "
            f"node={col_layout.node_index}, local={col_layout.rank_in_node})"
        )
    return row_layout, col_layout


def _check_gin_config_consistent(
    dense_layout,
    expert_layout,
    gin_contexts,
    inter_algo="auto",
    mesh_threshold=GIN_MESH_THRESHOLD,
    mesh_shape=None,
):
    """Collective: verifies all ranks agree on GIN communicator and inter-node
    strategy settings before _resolve_inter_strategy(), _Layout collectives, or
    any ncclDevCommCreate call (mismatched gin_contexts deadlocks inside NCCL
    GDAKI context creation; mismatched inter_algo / mesh_threshold /
    mesh_shape causes local ValueError divergence or mismatched-shape
    all_reduce deadlocks inside _Layout)."""
    checks = [
        (
            (gin_contexts, inter_algo, mesh_threshold, mesh_shape),
            dense_layout.group,
        )
    ]
    if expert_layout is not None:
        checks.append(
            (
                (gin_contexts, inter_algo, mesh_threshold),
                expert_layout.group,
            )
        )
    if not _all_ranks_same(checks, dense_layout.group):
        raise RuntimeError(
            "gin_overlap: GIN communicator settings "
            f"(gin_contexts={gin_contexts}, "
            f"inter_algo={inter_algo!r}, "
            f"mesh_threshold={mesh_threshold}, "
            f"mesh_shape={mesh_shape!r}) differ between ranks "
            "(dense must match over the sharding group, expert over the "
            "moe_sharding group); ensure sharding_configs.gin_overlap_contexts, "
            "sharding_configs.gin_overlap_inter_algo, "
            "sharding_configs.gin_overlap_mesh_threshold, and "
            "sharding_configs.gin_overlap_mesh_shape are set identically on "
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
        shared_send=None,
        verify_group=None,
    ):
        from paddle.distributed.collective import _nccl_symmetric_empty

        if gin_contexts is None:
            gin_contexts = _gin_contexts()
        rail_only = not (
            layout.what in ("moe_sharding", "moe_sharding_row")
            and layout.ranks_per_node > 1
        )

        pg = layout.group.process_group
        self.layout = layout

        def _alloc_sym(nbytes):
            buf = _nccl_symmetric_empty(
                [max(nbytes, 4096) // 4], paddle.float32
            )
            buf.zero_()
            return buf

        self.send = (
            shared_send if shared_send is not None else _alloc_sym(send_bytes)
        )
        self.send_window = pg.register_comm_buffer(self.send)
        self.recv = _alloc_sym(recv_bytes)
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
    use_mesh_tuple = any(
        kl.mesh_layout is not None for kl in layout.kind_layouts.values()
    )
    rows, bucket_tables = [], {"dense": [], "expert": []}
    for kind_layout, buckets, index in (
        (layout.kind_layouts["dense"], dense_2d, dense_index),
        (layout.kind_layouts["expert"], expert_2d, expert_index),
    ):
        kind = kind_layout.kind
        group_layout = kind_layout.group_layout
        is_mesh = kind_layout.mesh_layout is not None
        for bucket in buckets:
            kind_index = index[id(bucket)]
            _, padded_numel, owner = bucket._gin_owner_bucket
            expected_numel = kind_layout.numels[kind_index]
            if padded_numel != expected_numel:
                raise RuntimeError(
                    f"gin_overlap: 2D {kind} bucket {kind_index} has padded "
                    f"size {padded_numel}, the layout has {expected_numel}"
                )
            send_offset = kind_layout.send_offsets[kind_index]
            unified = kind_index if kind == "dense" else num_dense + kind_index
            base_row = (
                unified,
                owner,
                kind_layout.gather_arrive_offset + 8 * kind_index,
                kind_layout.gather_intra_arrive_offset + kind_index * 16 * 8,
            )
            if use_mesh_tuple:
                col_arrive = (
                    kind_layout.gather_col_arrive_offset + 8 * kind_index
                    if is_mesh
                    else 0
                )
                rows.append((*base_row, col_arrive))
            else:
                rows.append(base_row)
            bucket_tables[kind].append(
                (
                    kind_index,
                    send_offset,
                    padded_numel // group_layout.size,
                    owner,
                )
            )
    checks = [
        (
            (
                (
                    kind_layout.gather_arrive_offset,
                    kind_layout.gather_intra_arrive_offset,
                ),
                kind_layout.gather_col_arrive_offset,
                len(kind_layout.numels),
                kind_layout.group_layout.ranks_per_node,
                sorted(bucket_tables[kind_layout.kind]),
            ),
            kind_layout.group_layout.group,
        )
        for kind_layout in (
            layout.kind_layouts["dense"],
            layout.kind_layouts["expert"],
        )
        if kind_layout.kind == "dense" or kind_layout.numels
    ]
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


def _discover_mesh2d_siblings(
    hcg,
    dense_kind_layout,
    expert_kind_layout,
    inter_algo,
    mesh_threshold,
    mesh_shape,
    pp_degree,
    moe_group,
):
    """Symmetric sibling discovery across the world before mesh2d
    dist.new_group() calls; returns ``(dense_by_mesh, expert_by_mesh,
    sync_expert_mesh_for_pp)``.
    - Standard hcg with _fsdp_comm_lists uses an unconditional 20-byte PP MAX
      all_reduce over ``pp_group`` when ``pp_degree > 1`` (no local
      nranks/factorization gate and no world all_gather_object).
    - Custom hcg without _fsdp_comm_lists runs one world all_gather_object()
      when mesh2d is possible on partial groups."""
    if inter_algo == "direct":
        return None, None, None
    dense_layout = dense_kind_layout.group_layout
    dense_mesh = (
        dense_kind_layout.mesh_layout.shape
        if dense_kind_layout.mesh_layout is not None
        else None
    )
    expert_layout = (
        expert_kind_layout.group_layout
        if expert_kind_layout is not None
        else None
    )
    expert_mesh = (
        expert_kind_layout.mesh_layout.shape
        if expert_kind_layout is not None
        and expert_kind_layout.mesh_layout is not None
        else None
    )
    if hcg is None or not hasattr(hcg, "_fsdp_comm_lists"):
        world_size = dist.get_world_size()
        local_size = dense_layout.local_size
        world_nodes = (
            world_size // local_size
            if world_size % local_size == 0
            else world_size
        )
        mesh2d_possible = world_nodes >= 4 and (
            inter_algo == "mesh2d"
            or mesh_shape is not None
            or world_nodes > mesh_threshold
        )
        has_partial = dense_layout.size < world_size or (
            moe_group is not None
            and 4 <= getattr(moe_group, "nranks", 0) < world_size
        )
        if mesh2d_possible and has_partial:
            dense_by_mesh, expert_by_mesh = _gather_mesh2d_world_siblings(
                dense_layout, dense_mesh, expert_layout, expert_mesh, world_size
            )
            return dense_by_mesh, expert_by_mesh, None
        return None, None, None

    if pp_degree > 1:
        pp_group = (
            hcg.get_pipe_parallel_group()
            if hasattr(hcg, "get_pipe_parallel_group")
            else None
        )
        if pp_group is None:
            raise RuntimeError(
                "gin_overlap: cannot align mesh2d subgroups across "
                f"pp_degree={pp_degree} stages because hcg did not provide "
                "a pipe_parallel_group"
            )
        # Unconditional across every rank in pp_group (independent of local
        # moe_group size or factorability) so heterogeneous PP stages never
        # diverge on collective participation.
        sentinel = -(1 << 30)
        sync_info = paddle.to_tensor(
            [
                int(expert_mesh is not None),
                expert_mesh[0] if expert_mesh is not None else 0,
                expert_mesh[1] if expert_mesh is not None else 0,
                -expert_mesh[0] if expert_mesh is not None else sentinel,
                -expert_mesh[1] if expert_mesh is not None else sentinel,
            ],
            dtype="int32",
        )
        dist.all_reduce(sync_info, op=dist.ReduceOp.MAX, group=pp_group)
        if int(sync_info[0]) == 1:
            max_rows, max_cols = int(sync_info[1]), int(sync_info[2])
            min_rows, min_cols = -int(sync_info[3]), -int(sync_info[4])
            if (max_rows, max_cols) != (min_rows, min_cols):
                raise RuntimeError(
                    "gin_overlap: inconsistent moe_sharding mesh2d shapes "
                    f"across PP stages (rows in [{min_rows}, {max_rows}], "
                    f"cols in [{min_cols}, {max_cols}])"
                )
            if expert_mesh is None:
                return None, None, (max_rows, max_cols)
    return None, None, None


def _setup_mesh2d_subgroups(
    kind_layout,
    by_mesh,
    hcg,
    *,
    sync_mesh_for_pp=None,
):
    """Creates mesh2d (row_layout, col_layout) for one kind while aligning
    dist.new_group() calls across sibling groups and heterogeneous PP stages."""
    is_expert = kind_layout.kind == "expert"
    what = "moe_sharding" if is_expert else "sharding"
    mesh_layout = kind_layout.mesh_layout
    sibling_rpn = 1 if is_expert else kind_layout.group_layout.ranks_per_node
    sibling_col_major = (
        mesh_layout.col_major
        if mesh_layout is not None
        else _default_mesh2d_col_major(kind_layout.kind)
    )

    def _create_other(mesh_shape, rank_lists):
        _create_mesh2d_new_groups(
            rank_lists,
            _Mesh2DLayout(
                rows=mesh_shape[0],
                cols=mesh_shape[1],
                ranks_per_node=sibling_rpn,
                col_major=sibling_col_major,
            ),
            what,
        )

    row_layout, col_layout = None, None
    if by_mesh is not None:
        for mesh_key, rank_lists in by_mesh.items():
            if mesh_layout is not None and mesh_key == mesh_layout.shape:
                row_layout, col_layout = _build_mesh2d_subgroups(
                    kind_layout.group_layout,
                    mesh_layout,
                    hcg,
                    is_expert=is_expert,
                    sibling_rank_lists=rank_lists,
                )
            else:
                _create_other(mesh_key, rank_lists)
    elif mesh_layout is not None:
        row_layout, col_layout = _build_mesh2d_subgroups(
            kind_layout.group_layout,
            mesh_layout,
            hcg,
            is_expert=is_expert,
        )
    elif sync_mesh_for_pp is not None:
        comm_lists = hcg._fsdp_comm_lists(is_expert=is_expert)
        if not comm_lists:
            raise RuntimeError(
                f"gin_overlap: cannot align {what} mesh2d subgroups across "
                f"heterogeneous PP stages because "
                f"hcg._fsdp_comm_lists(is_expert={is_expert}) returned no "
                "sibling rank lists"
            )
        _create_other(sync_mesh_for_pp, comm_lists)
    if mesh_layout is not None and row_layout is None:
        raise RuntimeError(
            f"gin_overlap: mesh2d is enabled for {what} with shape "
            f"{mesh_layout.rows}x{mesh_layout.cols}, but no matching sibling "
            "subgroup was built"
        )
    return row_layout, col_layout


def _init_group_windows(kind_layout, row_layout, col_layout, *, gin_contexts):
    """Creates (windows, col_windows, sched_pg) for one group (direct or mesh2d)."""
    group_layout = kind_layout.group_layout
    if group_layout is None:
        return None, None, None
    if kind_layout.mesh_layout is not None:
        row_win = _GroupWindows(
            row_layout,
            kind_layout.send_bytes,
            kind_layout.recv_bytes,
            kind_layout.host_bytes,
            gin_contexts=gin_contexts,
            verify_group=group_layout.group,
        )
        col_win = _GroupWindows(
            col_layout,
            kind_layout.send_bytes,
            kind_layout.col_recv_bytes,
            kind_layout.col_host_bytes,
            gin_contexts=gin_contexts,
            shared_send=row_win.send,
            verify_group=group_layout.group,
        )
        return row_win, col_win, row_layout.group.process_group
    win = _GroupWindows(
        group_layout,
        kind_layout.send_bytes,
        kind_layout.recv_bytes,
        kind_layout.host_bytes,
        gin_contexts=gin_contexts,
    )
    return win, None, group_layout.group.process_group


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
    gin_contexts = _gin_contexts(cfg)
    inter_algo = _gin_inter_algo(cfg)
    mesh_threshold = _gin_mesh_threshold(cfg)
    mesh_shape = _gin_mesh_shape(cfg)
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
    _check_gin_config_consistent(
        dense_layout,
        expert_layout,
        gin_contexts,
        inter_algo=inter_algo,
        mesh_threshold=mesh_threshold,
        mesh_shape=mesh_shape,
    )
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
            f"[gin_overlap] sharding_configs.gin_overlap_mesh_shape={mesh_shape[0]}x{mesh_shape[1]} "
            "applies only to the sharding (dense) group; moe_sharding uses "
            "automatic 2D mesh factorization"
        )

    def _bucket_numels(buckets):
        return [
            b._gin_owner_bucket[1]
            if getattr(b, "_gin_owner_bucket", None) is not None
            else b.grad_storage._numel()
            for b in buckets
        ]

    order = (_release_order(opt, dense), _release_order(opt, expert))
    layout = _Layout(
        dense_layout,
        expert_layout,
        _bucket_numels(dense),
        _bucket_numels(expert),
        order,
        cfg,
        dense_mesh=dense_mesh,
        expert_mesh=expert_mesh,
    )

    dense_kind_layout = layout.kind_layouts["dense"]
    expert_kind_layout = layout.kind_layouts["expert"]
    dense_by_mesh, expert_by_mesh, sync_expert_mesh_for_pp = (
        _discover_mesh2d_siblings(
            hcg,
            dense_kind_layout,
            expert_kind_layout,
            inter_algo,
            mesh_threshold,
            mesh_shape,
            pp_degree,
            moe_group,
        )
    )
    dense_windows, dense_col_windows, dense_sched_pg = _init_group_windows(
        dense_kind_layout,
        *_setup_mesh2d_subgroups(dense_kind_layout, dense_by_mesh, hcg),
        gin_contexts=gin_contexts,
    )
    expert_windows, expert_col_windows, expert_sched_pg = _init_group_windows(
        expert_kind_layout,
        *_setup_mesh2d_subgroups(
            expert_kind_layout,
            expert_by_mesh,
            hcg,
            sync_mesh_for_pp=sync_expert_mesh_for_pp,
        ),
        gin_contexts=gin_contexts,
    )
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
    }
    for kind_layout, col_win in (
        (dense_kind_layout, dense_col_windows),
        (expert_kind_layout, expert_col_windows),
    ):
        if kind_layout.mesh_layout is not None:
            sched_kwargs[f"{kind_layout.kind}_mesh"] = (
                kind_layout.mesh_layout.rows,
                kind_layout.mesh_layout.cols,
                col_win.layout.group.process_group,
                col_win.handles(),
                kind_layout.credit_col_offset,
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
        dense_kind_layout.mesh_layout is not None
        or expert_kind_layout.mesh_layout is not None
    ) and dist.get_rank() == 0:
        mesh_items = [
            (dense_kind_layout, dense_algo, dense_windows, dense_col_windows)
        ]
        if expert:
            mesh_items.append(
                (
                    expert_kind_layout,
                    expert_algo,
                    expert_windows,
                    expert_col_windows,
                )
            )
        parts = [
            (
                f"{kind_layout.kind} inter_algo=mesh2d "
                f"({kind_layout.mesh_layout.rows}x{kind_layout.mesh_layout.cols}), "
                f"row_group size={row_win.layout.size}, "
                f"col_group size={col_win.layout.size}, "
                f"gin_contexts={row_win.gin_contexts}, "
                f"est_gdaki_qps={row_win.est_gdaki_qps + col_win.est_gdaki_qps}, "
                f"row_recv={kind_layout.recv_bytes / 2**30:.3f} GiB, "
                f"col_recv={kind_layout.col_recv_bytes / 2**30:.3f} GiB "
                f"(extra on col_group, not deducted from gin_overlap_{kind_layout.kind}_recv_pool_gb)"
                if kind_layout.mesh_layout is not None
                else f"{kind_layout.kind} inter_algo={algo}"
            )
            for kind_layout, algo, row_win, col_win in mesh_items
        ]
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
    total_buckets = len(dense) + len(expert)
    set_scheduler_total_buckets(new_scheduler, total_buckets)
    for b in opt._gin_buckets:
        b._gin_total_buckets = total_buckets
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
    sched = bucket._gin_scheduler
    sched.bucket_ready(bucket._gin_bucket_index, scale)
    bucket._gin_reported = True
    recorder = getattr(bucket, "_gin_order_recorder", None)
    if recorder is not None:
        recorder.append(bucket._gin_bucket_index)

    key = _real_scheduler_key(sched)
    entry = _scheduler_bucket_counts.get(key)
    if entry is None:
        total = int(
            getattr(
                sched,
                "total_buckets",
                getattr(bucket, "_gin_total_buckets", 0),
            )
        )
        entry = [int(getattr(sched, "reported_count", 0)), total]
        _scheduler_bucket_counts[key] = entry
    entry[0] += 1
    reported, total = entry
    if hasattr(sched, "__dict__"):
        sched.reported_count = reported
    if reported == 1:
        notify_trigger("first_bucket_ready")
    if total > 0 and reported == total:
        notify_trigger("all_buckets_ready")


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
    same_step_depths = [
        d
        for pos, bucket in enumerate(order)
        if (d := distance.get(bucket)) is not None and d <= pos
    ]
    return len(same_step_depths), min(same_step_depths, default=-1)


def _layout_same_step_stats(layout):
    stats = [
        _same_step_ring_stats(order, distance)
        for order, distance in zip(
            (layout.dense_order, layout.dense_order, layout.expert_order),
            layout.distance,
        )
    ]
    return [c for c, _ in stats], [d for _, d in stats]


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
        dense_moved, dense_inversions = _order_diff_stats(
            old_layout.dense_order, new_layout.dense_order
        )
        expert_moved, expert_inversions = _order_diff_stats(
            old_layout.expert_order, new_layout.expert_order
        )
        old_same_step, old_min_depth = _layout_same_step_stats(old_layout)
        new_same_step, new_min_depth = _layout_same_step_stats(new_layout)
        logger.info(
            f"[gin_overlap] release order reconfigured after Step 1 "
            f"(global rank {dist.get_rank()}): "
            f"dense moved={dense_moved}/{num_dense} inversions_fixed={dense_inversions} "
            f"old={old_layout.dense_order} -> new={new_layout.dense_order}; "
            f"expert moved={expert_moved}/{num_expert} inversions_fixed={expert_inversions} "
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

    sched = opt._gin_scheduler
    try:
        with get_sharding_event_hook().finish_step():
            sched.finish_step(float(_sharding_configs().gin_overlap_timeout))
    finally:
        _reset_scheduler_reported_count(sched)
    notify_trigger("finish_step")
    state = getattr(opt, "_gin_dynamic_order_state", None)
    if state is not None:
        _reconfigure_release_order(opt, state)
