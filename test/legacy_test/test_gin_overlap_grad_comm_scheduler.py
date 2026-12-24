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

"""Single-process CPU tests of the gin_overlap scheduler builder
(python/paddle/distributed/communication/gin_overlap/grad_comm_scheduler.py) and of the gin_overlap branches of
FusedCommBuffer and the sharding optimizers.

The builder is Python on top of paddle.base.core.gin_overlap, which only exists in builds with WITH_GIN_OVERLAP. These
tests never use it: the module's _LIB is replaced by a namespace holding the two bucket kind constants, the scheduler
class by a recorder, and the collectives by single-process stand-ins under which every rank holds this rank's values
(all_reduce MAX / MIN leave the tensor unchanged). Groups, process groups and buckets are small fakes carrying only
the attributes the builder reads. Tensors are real CPU tensors where the builder moves data (send windows, Muon 2D
padding, parameter all_gather).
"""

import contextlib
import os
import unittest
from types import SimpleNamespace
from typing import NamedTuple
from unittest import mock

import paddle
from paddle.distributed.communication.gin_overlap import (
    grad_comm_scheduler as gcs,
)
from paddle.distributed.fleet.meta_optimizers import (
    mixed_sharding_optimizer,
    muon_sharding_optimizer,
)
from paddle.distributed.fleet.meta_optimizers.dygraph_optimizer import (
    dygraph_sharding_optimizer,
)
from paddle.distributed.fleet.meta_optimizers.dygraph_optimizer.dygraph_sharding_optimizer import (
    DygraphShardingOptimizerV2,
)
from paddle.distributed.fleet.meta_optimizers.dygraph_optimizer.hybrid_parallel_optimizer import (
    HybridParallelOptimizer,
)
from paddle.distributed.fleet.meta_optimizers.mixed_sharding_optimizer import (
    MixedShardingOptimizer,
)
from paddle.distributed.fleet.meta_optimizers.muon_sharding_optimizer import (
    MuonShardingOptimizer,
)
from paddle.distributed.fleet.utils import tensor_fusion_helper
from paddle.distributed.fleet.utils.tensor_fusion_helper import (
    HOOK_ACTION,
    FusedCommBuffer,
)

# Stand-in for core.gin_overlap: bucket_table() reads only these constants.
FAKE_LIB = SimpleNamespace(DENSE_BUCKET=0, EXPERT_BUCKET=1)
DENSE, EXPERT = FAKE_LIB.DENSE_BUCKET, FAKE_LIB.EXPERT_BUCKET


def gib(nbytes):
    """The recv pool size in GiB (the unit of the sharding config) that is exactly nbytes."""
    return nbytes / 2**30


def same_on_every_rank_all_reduce(tensor, op=None, group=None):
    """all_reduce when every rank holds this rank's values: MAX and MIN leave the tensor as it is."""


def same_on_every_rank_broadcast_object_list(object_list, src=0, group=None):
    """broadcast_object_list when every rank holds this rank's values: leaves object_list unchanged."""


def log_text(log_fn):
    return " ".join(call[0][0] for call in log_fn.call_args_list)


def gin_cfg_pair(
    d_ctx=2,
    d_conn="rail",
    d_rail=True,
    d_algo="auto",
    d_thr=32,
    d_shape=None,
    e_ctx=None,
    e_conn=None,
    e_rail=True,
    e_algo=None,
    e_thr=None,
):
    return [
        (d_ctx, d_conn, d_rail, d_algo, d_thr, d_shape),
        (
            d_ctx if e_ctx is None else e_ctx,
            d_conn if e_conn is None else e_conn,
            e_rail,
            d_algo if e_algo is None else e_algo,
            d_thr if e_thr is None else e_thr,
        ),
    ]


class FakeProcessGroup:
    """process_group of a fake group: the window API of _GroupWindows, and an all_gather whose row r is the sent
    tensor + 1000 * r (so the test can tell which rank a gathered value came from)."""

    def __init__(self, nranks, lsa_size, lsa_rank, window_handle=7):
        self.nranks = nranks
        self.dev_comm = {
            "gin_context_count": None,
            "lsa_size": lsa_size,
            "lsa_rank": lsa_rank,
            "gin_rail_only": None,
        }
        self.dev_comm_calls = []
        self.window_handle = window_handle
        self.registered = []
        self.gathered_numels = []

    def register_comm_buffer(self, tensor):
        self.registered.append(tensor)
        return self.window_handle

    def alloc_host_window(self, nbytes):
        return self.window_handle, 0, gcs._align(nbytes, 4096)

    def get_or_create_dev_comm(self, gin_contexts, rail_only=False):
        self.dev_comm_calls.append((gin_contexts, rail_only))
        info = dict(self.dev_comm)
        if info["gin_context_count"] is None:
            info["gin_context_count"] = gin_contexts
        if info["gin_rail_only"] is None:
            info["gin_rail_only"] = rail_only
        return info

    def all_gather(self, send, recv):
        # sync_params gathers in place (send is a slice of recv): read it before any row is written
        send = send.clone()
        total = send._numel()
        self.gathered_numels.append(total)
        for src_rank in range(self.nranks):
            recv._slice(src_rank * total, (src_rank + 1) * total).copy_(
                send + 1000.0 * src_rank, False
            )
        return SimpleNamespace(wait=lambda: None)


class FakeGroup:
    """A communication group: global ranks, this process's group rank, id, and a FakeProcessGroup whose LSA team is
    the node of this rank (ranks_per_node consecutive ranks)."""

    def __init__(self, ranks, rank=0, group_id=0, ranks_per_node=1):
        self.ranks = list(ranks)
        self.nranks = len(self.ranks)
        self.rank = rank
        self.id = group_id
        self.process_group = FakeProcessGroup(
            self.nranks, ranks_per_node, rank % ranks_per_node
        )


def param(name, numel=4, shape=None, is_moe_param=False, color=None):
    p = SimpleNamespace(name=name, shape=shape or [numel], main_grad=None)
    p._numel = lambda: numel
    p.is_moe_param = is_moe_param
    if color is not None:
        p.color = color
    p.backward_hooks = []
    p._register_backward_hook = p.backward_hooks.append
    return p


def expert_param(name, numel=4, shape=None):
    return param(name, numel, shape, is_moe_param=True)


class FakeGradView:
    """_sharding_param_grad_view entry of a 1D bucket parameter."""

    def __init__(self):
        self._grad_buffer = None
        self.relinked = 0

    def _link_grad_to_buffer(self):
        self.relinked += 1


def bucket(
    params,
    group,
    act=HOOK_ACTION.REDUCE_SCATTER,
    grad_storage=None,
    frozen=False,
    **overrides,
):
    """A fake FusedCommBuffer that every check of _reject_reason and _fallback_reason accepts, unless overridden.
    _gin_scheduler / _gin_reported start as FusedCommBuffer.__init__ leaves them, so a bucket that keeps its own
    collective is recognisable by _gin_scheduler staying None."""
    fake = SimpleNamespace(
        _params=params,
        _comm_group=group,
        _act=act,
        _release_grads=False,
        _free_grads_in_comm=False,
        grad_storage=grad_storage
        if grad_storage is not None
        else SimpleNamespace(dtype=paddle.float32),
        use_main_grad=True,
        _scale_after_comm=True,
        _use_reduce_avg=False,
        _sharding_param_grad_view={p.name: FakeGradView() for p in params},
        recorded_addr=0,
        _gin_scheduler=None,
        _gin_reported=False,
        _gin_extra_grad_scale=None,
    )
    fake.need_reduce_scale_sync = lambda: not frozen
    fake._record_addr = lambda: setattr(
        fake, "recorded_addr", fake.recorded_addr + 1
    )
    for key, value in overrides.items():
        setattr(fake, key, value)
    return fake


class SingleProcessTestCase(unittest.TestCase):
    """Runs the builder as one rank of groups whose ranks all agree, with the fake core.gin_overlap constants."""

    def setUp(self):
        for patcher in (
            mock.patch.object(gcs, "_LIB", FAKE_LIB),
            mock.patch.object(gcs.dist, "all_reduce", same_on_every_rank_all_reduce),
            mock.patch.object(gcs.dist, "broadcast_object_list", same_on_every_rank_broadcast_object_list),
            mock.patch.object(gcs.dist, "barrier", lambda group=None: None),
            mock.patch.object(gcs.dist, "get_rank", lambda: 0),
            mock.patch.object(gcs.dist, "in_auto_parallel_align_mode", lambda: False),
            mock.patch.object(gcs.paddle.device, "synchronize", lambda: None),
            mock.patch("paddle.distributed.collective._nccl_symmetric_empty", paddle.zeros, create=True),
            mock.patch.object(gcs, "scheduler", None),
            mock.patch.dict(
                os.environ,
                {
                    "PADDLE_LOCAL_SIZE": "2",
                    "FLAGS_pp_check_naninf": "0",
                },
            ),
        ):  # fmt: skip
            patcher.start()
            self.addCleanup(patcher.stop)


class TestSendLayout(unittest.TestCase):
    def test_align(self):
        for nbytes, alignment, aligned in (
            (0, 256, 0),
            (1, 256, 256),
            (256, 256, 256),
            (257, 256, 512),
            (5000, 4096, 8192),
        ):
            self.assertEqual(gcs._align(nbytes, alignment), aligned)

    def test_every_bucket_starts_256_byte_aligned(self):
        # 10 / 64 / 3 fp32 = 40 / 256 / 12 bytes
        self.assertEqual(gcs._send_layout([10, 64, 3]), ([0, 256, 512], 768))
        self.assertEqual(gcs._send_layout([]), ([], 0))


class TestRecvPoolRing(unittest.TestCase):
    # (case, release order, slot bytes by bucket, segment bytes, offset by bucket, predecessor distance by bucket)
    CASES = (
        ("no wrap: each bucket holds its range alone, so d = number of buckets",
         [0, 1], [100, 100], 200, {0: 0, 1: 100}, {0: 2, 1: 2}),
        ("wrap: bucket 2 reuses the range of bucket 0 in the same step",
         [0, 1, 2], [100, 100, 100], 250, {0: 0, 1: 100, 2: 0}, {0: 1, 1: 3, 2: 2}),
        ("a slot that ends exactly at the segment end does not wrap",
         [0, 1, 2], [100, 150, 50], 250, {0: 0, 1: 100, 2: 0}, {0: 1, 1: 3, 2: 2}),
        ("partial overlaps: the predecessor is the latest of several holders",
         [0, 1, 2], [100, 100, 150], 250, {0: 0, 1: 100, 2: 0}, {0: 1, 1: 2, 2: 1}),
        ("the release order, not the bucket id, decides the placement",
         [2, 0, 1], [100, 100, 150], 250, {2: 0, 0: 150, 1: 0}, {2: 1, 0: 3, 1: 2}),
        ("zero-byte slots are skipped but still count in the sequence",
         [0, 1, 2], [100, 0, 100], 300, {0: 0, 2: 100}, {0: 3, 2: 3}),
        ("a smaller slot over the start of a larger one leaves the larger holder's tail",
         [0, 1], [200, 100], 250, {0: 0, 1: 0}, {0: 1, 1: 1}),
        ("one bucket filling the whole segment",
         [0], [4096], 4096, {0: 0}, {0: 1}),
    )  # fmt: skip

    def test_offsets_and_predecessor_distances(self):
        for case, order, slots, size, offsets, distances in self.CASES:
            with self.subTest(case):
                self.assertEqual(
                    gcs._recv_pool_ring(order, slots, size),
                    (offsets, distances),
                )

    def test_slot_larger_than_segment_raises(self):
        with self.assertRaisesRegex(RuntimeError, "larger than its segment"):
            gcs._recv_pool_ring([0, 1], [100, 300], 250)


class TestRecvPoolSizes(unittest.TestCase):
    DENSE_TEXTS = ("intra bound", "inter bound")
    EXPERT_TEXTS = ("expert bound",)

    def test_dense_pool_split_in_proportion_to_the_lower_bounds(self):
        # 40960 B split 3:1 = 30720 / 10240, each rounded down to 4 KB
        sizes = gcs._split_pool_segments(
            [12288, 4096],
            self.DENSE_TEXTS,
            gib(40960),
            0,
            "gin_overlap_dense_recv_pool_gb",
        )
        self.assertEqual(sizes, [28672, 8192])

    def test_expert_pool_rounded_down_to_4kb(self):
        sizes = gcs._split_pool_segments(
            [8192],
            self.EXPERT_TEXTS,
            gib(12388),
            0,
            "gin_overlap_expert_recv_pool_gb",
        )
        self.assertEqual(sizes, [12288])

    def test_auto_pool_is_twice_the_largest_bucket_rounded_up_to_a_gib(self):
        for largest_bucket, pool_gib in ((1, 1), (2**29, 1), (2**29 + 1, 2), (3 * 2**30, 6), (3 * 2**30 + 4096, 7)):  # fmt: skip
            with self.subTest(largest_bucket=largest_bucket):
                self.assertEqual(gcs._auto_pool_bytes(largest_bucket), pool_gib * 2**30)  # fmt: skip

    def test_auto_dense_pool_is_split_like_an_explicit_one(self):
        # 4 nodes x 8 ranks, largest dense bucket 3 GiB + 4 KB -> auto 7 GiB, the same split as 7 GiB set by hand
        largest = 3 * 2**30 + 4096
        bounds = [
            gcs._align(largest * 7 // 8, 4096),
            gcs._align(largest // 8, 4096),
        ]
        auto = gcs._split_pool_segments(
            bounds,
            self.DENSE_TEXTS,
            0.0,
            largest,
            "gin_overlap_dense_recv_pool_gb",
        )
        explicit = gcs._split_pool_segments(
            bounds,
            self.DENSE_TEXTS,
            7.0,
            0,
            "gin_overlap_dense_recv_pool_gb",
        )
        self.assertEqual(auto, explicit)
        # each segment is rounded down to 4 KB, so together they may be one 4 KB page short of the 7 GiB
        self.assertIn(7 * 2**30 - sum(auto), (0, 4096))
        self.assertGreaterEqual(auto[0], bounds[0])
        self.assertGreaterEqual(auto[1], bounds[1])

    def test_auto_expert_pool(self):
        sizes = gcs._split_pool_segments(
            [2**28],
            self.EXPERT_TEXTS,
            -1.0,
            2**28,
            "gin_overlap_expert_recv_pool_gb",
        )
        self.assertEqual(sizes, [2**30])

    def test_auto_pools_always_meet_the_lower_bounds(self):
        # the slots of one bucket of B bytes: (L - 1) / L of it intra-node, 1 / L inter-node, all of it for experts
        for nodes in (1, 2, 4, 16):
            for ranks_per_node in (1, 2, 8, 16):
                for shard_numel in (1, 3, 1000, 2**20 + 7, 2**28 + 1):
                    with self.subTest(nodes=nodes, ranks_per_node=ranks_per_node, shard_numel=shard_numel):  # fmt: skip
                        largest = 4 * shard_numel * nodes * ranks_per_node
                        intra = gcs._align((ranks_per_node - 1) * nodes * shard_numel * 4) if ranks_per_node > 1 else 0  # fmt: skip
                        inter = gcs._align(nodes * shard_numel * 4) if nodes > 1 else 0  # fmt: skip
                        dense_bounds = [
                            gcs._align(intra, 4096),
                            gcs._align(inter, 4096),
                        ]
                        expert_bounds = [gcs._align(gcs._align(largest), 4096)]
                        dense_sizes = gcs._split_pool_segments(
                            dense_bounds,
                            self.DENSE_TEXTS,
                            0.0,
                            largest,
                            "gin_overlap_dense_recv_pool_gb",
                        )
                        expert_sizes = gcs._split_pool_segments(
                            expert_bounds,
                            self.EXPERT_TEXTS,
                            0.0,
                            largest,
                            "gin_overlap_expert_recv_pool_gb",
                        )
                        for size, bound in zip(
                            (*dense_sizes, *expert_sizes),
                            (*dense_bounds, *expert_bounds),
                        ):
                            self.assertGreaterEqual(size, bound)

    def test_too_small_pools_raise(self):
        cases = (
            (
                [8192, 8192],
                self.DENSE_TEXTS,
                gib(12288),
                "gin_overlap_dense_recv_pool_gb",
                "dense_recv_pool_gb=.* is too small.*intra bound.*inter bound",
            ),
            # unaligned bounds: the 4 KB rounding of the split drops both below their bound
            (
                [5000, 5000],
                self.DENSE_TEXTS,
                gib(10000),
                "gin_overlap_dense_recv_pool_gb",
                "after the split, intra bound is not met",
            ),
            (
                [8192],
                self.EXPERT_TEXTS,
                gib(4096),
                "gin_overlap_expert_recv_pool_gb",
                "expert_recv_pool_gb=.* is too small: expert bound",
            ),
        )
        for bounds, texts, pool_gb, pool_name, message in cases:
            with (
                self.subTest(message),
                self.assertRaisesRegex(RuntimeError, message),
            ):
                gcs._split_pool_segments(bounds, texts, pool_gb, 0, pool_name)


class TestReleaseOrder(unittest.TestCase):
    def setUp(self):
        self.params = [param(f"p{i}") for i in range(6)]
        self.opt = SimpleNamespace(_parameter_list=self.params)

    def test_descending_by_first_parameter_position(self):
        params = self.params
        buckets = [
            bucket([params[4]], None),
            bucket([params[0], params[5]], None),
            bucket([params[2], params[3]], None),
        ]
        self.assertEqual(gcs._release_order(self.opt, buckets), [0, 2, 1])

    def test_ties_go_to_the_larger_bucket_index(self):
        params = self.params
        buckets = [
            bucket([params[1]], None),
            bucket([params[1], params[2]], None),
            bucket([params[0]], None),
        ]
        self.assertEqual(gcs._release_order(self.opt, buckets), [1, 0, 2])

    def test_unplaceable_buckets_raise(self):
        with self.assertRaisesRegex(RuntimeError, "has no parameters"):
            gcs._release_order(self.opt, [bucket([], None)])
        with self.assertRaisesRegex(
            RuntimeError, r"1 parameters .* \['stranger'\]"
        ):
            gcs._release_order(
                self.opt, [bucket([self.params[0], param("stranger")], None)]
            )


class TestBucketClassification(unittest.TestCase):
    def test_reject_reason(self):
        group = FakeGroup(range(4))
        cases = (
            ("accepted", {}, None),
            ("other act", {"act": HOOK_ACTION.REDUCE}, "act="),
            ("release_grads", {"_release_grads": True}, "release_grads=True"),
            ("free_grads_in_comm", {"_free_grads_in_comm": True}, "free_grads_in_comm=True"),
            ("no grad_storage", {"grad_storage": None}, "grad_storage is None"),
            ("bf16 grads", {"grad_storage": SimpleNamespace(dtype=paddle.bfloat16)}, "not fp32 main_grad"),
            ("no main_grad", {"use_main_grad": False}, "not fp32 main_grad"),
        )  # fmt: skip
        for case, overrides, reason in cases:
            with self.subTest(case):
                b = bucket([param("a")], group, **overrides)
                if "grad_storage" in overrides:
                    b.grad_storage = overrides["grad_storage"]
                result = gcs._reject_reason(b, HOOK_ACTION.REDUCE_SCATTER)
                if reason is None:
                    self.assertIsNone(result)
                else:
                    self.assertIn(reason, result)

    def test_fallback_reason(self):
        group = FakeGroup(range(4))
        no_hook = param("shared", color={"color": "moe_weight_no_hook"})
        cases = (
            ("accepted", {}, None),
            ("sync-only bucket", {"sync_only": True}, "shared-parameter bucket"),
            ("no group", {"_comm_group": None}, "has 1 rank"),
            ("one-rank group", {"_comm_group": FakeGroup([0])}, "has 1 rank"),
            ("no-hook color", {"_params": [param("a"), no_hook]}, 'no-hook color "moe_weight_no_hook"'),
            ("frozen", {"frozen": True}, "frozen"),
            ("scaled before comm", {"_scale_after_comm": False}, "scaled in place before every _comm_grads"),
        )  # fmt: skip
        for case, overrides, reason in cases:
            with self.subTest(case):
                overrides = dict(overrides)
                sync_only = overrides.pop("sync_only", False)
                params = overrides.pop("_params", [param("a")])
                b = bucket(params, group, **overrides)
                sync_ids = (id(b),) if sync_only else ()
                result = gcs._fallback_reason(b, sync_ids)
                if reason is None:
                    self.assertIsNone(result)
                else:
                    self.assertIn(reason, result)

    def test_scaled_before_comm_is_accepted_with_reduce_avg(self):
        b = bucket(
            [param("a")],
            FakeGroup(range(4)),
            _scale_after_comm=False,
            _use_reduce_avg=True,
        )
        self.assertIsNone(gcs._fallback_reason(b))


class TestSplitBuckets(unittest.TestCase):
    def setUp(self):
        self.world = FakeGroup(range(8), group_id=1)
        self.moe_group = FakeGroup(range(4), group_id=2)

    def split(self, buckets, moe_group="default"):
        moe_group = self.moe_group if moe_group == "default" else moe_group
        return gcs._split_buckets(
            buckets,
            HOOK_ACTION.REDUCE_SCATTER,
            self.world,
            moe_group,
            (),
            "test",
        )

    def test_buckets_are_split_by_their_communication_group(self):
        dense = bucket([param("d0"), param("d1")], self.world)
        # an expert parallel size of 1 leaves a sub-model's experts in the
        # sharding group, and a bucket may mix both kinds
        unsharded_expert = bucket([expert_param("e0")], self.world)
        mixed = bucket([param("d2"), expert_param("e1")], self.moe_group)
        expert = bucket(
            [param("e2", color={"color": "moe_expert"})], self.moe_group
        )
        self.assertEqual(
            self.split([dense, unsharded_expert, mixed, expert]),
            ([mixed, expert], [dense, unsharded_expert]),
        )

    def test_buckets_that_keep_their_own_collective(self):
        own = (
            bucket([param("one_rank")], FakeGroup([0])),
            bucket(
                [param("shared", color={"color": "moe_weight_no_hook"})],
                self.world,
            ),
            bucket([param("other_group")], FakeGroup(range(2), group_id=3)),
            bucket([param("frozen")], self.world, frozen=True),
        )
        taken = bucket([param("fine")], self.world)
        self.assertEqual(self.split([*own, taken]), ([], [taken]))

    def test_the_first_rank_of_the_sharding_group_logs_the_fallback_buckets(
        self,
    ):
        """One warning per sharding group (world.rank == 0), not global rank 0 only: with pipeline parallelism each
        stage has its own buckets and its own sharding group, so every stage must report its own."""
        for rank, logged in ((0, True), (1, False)):
            with self.subTest(sharding_rank=rank):
                world = FakeGroup(range(8), rank=rank, group_id=1)
                buckets = [
                    bucket([param("frozen")], world, frozen=True),
                    bucket([param("fine")], world),
                ]
                with mock.patch.object(gcs, "logger") as logger:
                    expert, dense = gcs._split_buckets(
                        buckets,
                        HOOK_ACTION.REDUCE_SCATTER,
                        world,
                        self.moe_group,
                        (),
                        "test",
                    )
                self.assertEqual((expert, dense), ([], [buckets[1]]))
                self.assertEqual(logger.warning.called, logged)
                if logged:
                    message = logger.warning.call_args[0][0]
                    self.assertIn(
                        "test (global rank 0): 1/2 buckets keep their own reduce_scatter / reduce",
                        message,
                    )
                    self.assertIn("['frozen']", message)

    def test_unsupported_buckets_raise(self):
        cases = (
            ("other act", bucket([param("a")], self.world, act=HOOK_ACTION.REDUCE), "act="),
            ("release_grads", bucket([param("a")], self.world, _release_grads=True), "release_grads=True"),
        )  # fmt: skip
        for case, b, message in cases:
            with (
                self.subTest(case),
                self.assertRaisesRegex(RuntimeError, message),
            ):
                self.split([b])

    def test_reasons_are_aggregated(self):
        buckets = [
            bucket([param("a")], self.world, _release_grads=True),
            bucket([param("b")], self.world, _release_grads=True),
            bucket([param("c")], self.world, act=HOOK_ACTION.REDUCE),
            bucket([param("fine")], self.world),
        ]
        with self.assertRaises(RuntimeError) as raised:
            self.split(buckets)
        message = str(raised.exception)
        self.assertIn(
            "gin_overlap (test): 3/4 buckets cannot be used with gin_overlap",
            message,
        )
        self.assertIn("2: release_grads=True", message)
        self.assertIn("['a', 'b']", message)
        self.assertIn("1: act=", message)


class TestTopology(unittest.TestCase):
    def topology(self, ranks, local_size=None, device_count=0):
        env = (
            {"PADDLE_LOCAL_SIZE": local_size} if local_size is not None else {}
        )
        with (
            mock.patch.dict(os.environ, env),
            mock.patch.object(
                gcs.paddle.device.cuda, "device_count", lambda: device_count
            ),
        ):
            if local_size is None:
                os.environ.pop("PADDLE_LOCAL_SIZE", None)
            return gcs._topology(FakeGroup(ranks), "sharding")

    def test_members_per_node(self):
        cases = (
            ("one node", list(range(8)), "8", 0, (8, 8)),
            ("two nodes, 4 each", [0, 1, 2, 3, 8, 9, 10, 11], "8", 0, (4, 8)),
            ("one member per node", [0, 8, 16, 24], "8", 0, (1, 8)),
            ("16 per node", list(range(32)), "16", 0, (16, 16)),
            ("unset: device count", list(range(4)), None, 2, (2, 2)),
            ("unset and no device: 1 GPU per node", list(range(4)), None, 0, (1, 1)),
            ("empty: device count", list(range(4)), " ", 4, (4, 4)),
            ("not a number: device count", list(range(4)), "eight", 4, (4, 4)),
            ("not positive: device count", list(range(4)), "0", 4, (4, 4)),
        )  # fmt: skip
        for case, ranks, local_size, device_count, expected in cases:
            with self.subTest(case):
                self.assertEqual(
                    self.topology(ranks, local_size, device_count), expected
                )

    def test_unsupported_rank_lists(self):
        cases = (
            ("descending", [1, 0], "8", "not ascending"),
            ("uneven nodes", [0, 1, 2, 8], "8", "different number of members on different nodes"),
            ("more than 16 per node", list(range(32)), "32", "at most 16"),
        )  # fmt: skip
        for case, ranks, local_size, message in cases:
            with (
                self.subTest(case),
                self.assertRaisesRegex(RuntimeError, message),
            ):
                self.topology(ranks, local_size)

    def test_group_layout(self):
        with mock.patch.dict(os.environ, {"PADDLE_LOCAL_SIZE": "4"}):
            layout = gcs._GroupLayout(FakeGroup(range(8), rank=6), "sharding")
        self.assertEqual(
            (layout.size, layout.rank, layout.ranks_per_node, layout.num_nodes, layout.rank_in_node, layout.node_index),
            (8, 6, 4, 2, 2, 1),
        )  # fmt: skip


class TestCheckCompat(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(
            gcs.dist, "in_auto_parallel_align_mode", lambda: False
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def opt(self, dp_degree=1, **attrs):
        hcg = SimpleNamespace(get_data_parallel_world_size=lambda: dp_degree)
        return SimpleNamespace(_hcg=hcg, **attrs)

    def test_supported_configuration(self):
        with mock.patch.dict(os.environ, {"FLAGS_pp_check_naninf": "0"}):
            gcs._check_compat(self.opt(), "test")

    def test_align_mode_is_rejected(self):
        # align mode divides the loss already; gin_overlap would divide by the group size again
        with (
            mock.patch.dict(os.environ, {"FLAGS_pp_check_naninf": "0"}),
            mock.patch.object(
                gcs.dist, "in_auto_parallel_align_mode", lambda: True
            ),
            self.assertRaisesRegex(
                RuntimeError,
                "gin_overlap \\(test\\) does not support align mode",
            ),
        ):
            gcs._check_compat(self.opt(), "test")

    def test_unsupported_configurations(self):
        cases = (
            ("FLAGS_pp_check_naninf", "1", self.opt(), "FLAGS_pp_check_naninf=1"),
            ("dp_degree", "0", self.opt(dp_degree=2), "dp_degree > 1 \\(got 2\\)"),
            ("comm_overlap", "0", self.opt(comm_overlap=True), "comm_overlap"),
            ("pp_overlap", "0", self.opt(pp_overlap=True), "sharding_comm_overlap"),
            ("release_gradients", "0", self.opt(sd_release_grads=True), "release_gradients"),
        )  # fmt: skip
        for case, check_naninf, opt, message in cases:
            with (
                self.subTest(case),
                mock.patch.dict(
                    os.environ, {"FLAGS_pp_check_naninf": check_naninf}
                ),
                self.assertRaisesRegex(RuntimeError, message),
            ):
                gcs._check_compat(opt, "test")


def two_rank_max_all_reduce(other_rank_objects):
    """all_reduce of _all_ranks_same as seen with a second rank that checks other_rank_objects: MAX merges the
    other rank's [crc, -crc]; the MIN of the result flag is the same on both ranks, so it is left as it is."""
    other_objects = iter(other_rank_objects)

    def all_reduce(tensor, op=None, group=None):
        if op == gcs.dist.ReduceOp.MAX:
            crc = (
                gcs.zlib.crc32(repr(next(other_objects)).encode()) & 0x7FFFFFFF
            )
            other = paddle.to_tensor([crc, -crc], dtype="int64")
            tensor.copy_(paddle.maximum(tensor, other), False)

    return all_reduce


class TestAllRanksSame(unittest.TestCase):
    def check(self, objects, other_rank_objects):
        group = FakeGroup(range(2))
        with mock.patch.object(
            gcs.dist, "all_reduce", two_rank_max_all_reduce(other_rank_objects)
        ):
            return gcs._all_ranks_same([(obj, group) for obj in objects], group)

    def test_equal_and_differing_objects(self):
        table = (1, [2, 3], {4: 5})
        self.assertTrue(self.check([table], [table]))
        self.assertTrue(self.check([table, "expert"], [table, "expert"]))
        self.assertFalse(self.check([table], [(1, [2, 3], {4: 6})]))
        # a difference in any group makes the result False
        self.assertFalse(self.check([table, "expert"], [table, "other"]))
        self.assertFalse(self.check(["dense", table], ["other", table]))


# The layout used by the _Layout tests, with PADDLE_LOCAL_SIZE=2:
#   sharding group 4 ranks = 2 nodes x 2, moe_sharding group 2 ranks = 2 nodes x 1.
#   dense buckets 1024 / 512 / 1536 fp32 -> shards 256 / 128 / 384 -> intra-node and inter-node slots 8 B x shard =
#   2048 / 1024 / 3072 B; expert buckets 128 / 64 -> shards 64 / 32 -> slots 512 / 256 B. Every lower bound rounds
#   up to 4096 B. Dense pool 8192 B -> 4096 + 4096; expert pool 4096 B.
#   Release order dense [2, 0, 1]: bucket 2 at 0, bucket 0 wraps to 0, bucket 1 at 2048; bucket 2 then bucket 0 take
#   over the range of the bucket released just before them (d = 1), bucket 1 the range of bucket 2 (d = 2).
DENSE_NUMELS, EXPERT_NUMELS = [1024, 512, 1536], [128, 64]
RELEASE_ORDER = ([2, 0, 1], [1, 0])
POOL_CONFIG = SimpleNamespace(
    gin_overlap_dense_recv_pool_gb=gib(8192),
    gin_overlap_expert_recv_pool_gb=gib(4096),
)


class LayoutTestCase(SingleProcessTestCase):
    def setUp(self):
        super().setUp()
        self.world = FakeGroup(range(4), rank=1, group_id=1, ranks_per_node=2)
        self.moe_group = FakeGroup([0, 2], rank=1, group_id=2, ranks_per_node=1)
        self.dense_layout = gcs._GroupLayout(self.world, "sharding")
        self.expert_layout = gcs._GroupLayout(self.moe_group, "moe_sharding")

    def layout(
        self,
        dense_numels=DENSE_NUMELS,
        expert_numels=EXPERT_NUMELS,
        order=RELEASE_ORDER,
    ):
        return gcs._Layout(
            self.dense_layout,
            self.expert_layout,
            dense_numels,
            expert_numels,
            order,
            POOL_CONFIG,
        )


class TestLayout(LayoutTestCase):
    def test_send_recv_and_host_windows(self):
        layout = self.layout()
        self.assertEqual(
            (layout.dense_send, layout.dense_send_bytes),
            ([0, 4096, 6144], 12288),
        )
        self.assertEqual(
            (layout.expert_send, layout.expert_send_bytes), ([0, 512], 768)
        )
        self.assertEqual(layout.lower_bounds, [4096, 4096, 4096])
        self.assertEqual(layout.segment_bytes, [4096, 4096, 4096])
        self.assertEqual(
            layout.segment_slots,
            [[2048, 1024, 3072], [2048, 1024, 3072], [512, 256]],
        )
        self.assertEqual(layout.base, [0, 4096, 0])
        self.assertEqual(
            layout.offsets,
            ({2: 0, 0: 0, 1: 2048}, {2: 0, 0: 0, 1: 2048}, {1: 0, 0: 256}),
        )
        self.assertEqual(
            layout.distance,
            ({2: 1, 0: 1, 1: 2}, {2: 1, 0: 1, 1: 2}, {1: 2, 0: 2}),
        )
        self.assertEqual(
            (layout.dense_recv_bytes, layout.expert_recv_bytes), (8192, 4096)
        )
        # dense: signal 0 | credit_intra 256 | credit_inter 512 (2 nodes) | intra_arrive 768 (16 x 3 counters) |
        # gather arrive 1280 | gather intra 1536 (16 x 3 counters, ends at 1920); expert: signal 0 |
        # credit_expert 256 (2 ranks) | gather arrive 512 | gather intra 768 (16 x 2, ends at 1024)
        self.assertEqual(layout.credit, (256, 512, 256))
        self.assertEqual(layout.intra_arrive, 768)
        self.assertEqual(
            (layout.gather_dense, layout.gather_expert),
            ((1280, 1536), (512, 768)),
        )
        self.assertEqual(
            (layout.dense_host_bytes, layout.expert_host_bytes), (4096, 4096)
        )

    def test_bucket_table(self):
        # (kind, send, signal, shard numel, intra arrive, recv 0, recv 1, depth 0, depth 1)
        self.assertEqual(
            self.layout().bucket_table(),
            [
                (DENSE, 0, 0, 256, 768, 0, 4096, 1, 1),
                (DENSE, 4096, 8, 128, 896, 2048, 6144, 2, 2),
                (DENSE, 6144, 16, 384, 1024, 0, 4096, 1, 1),
                (EXPERT, 0, 0, 64, 0, 256, 0, 2, -1),
                (EXPERT, 512, 8, 32, 0, 0, 0, 2, -1),
            ],
        )

    def test_one_rank_per_node_and_no_expert_bucket(self):
        # ranks 0 and 2 with 2 GPUs per node: one member on each node, so no intra-node segment (depth -1)
        self.world = FakeGroup([0, 2], rank=0, group_id=1, ranks_per_node=1)
        self.dense_layout = gcs._GroupLayout(self.world, "sharding")
        layout = self.layout(
            dense_numels=[512], expert_numels=[], order=([0], [])
        )
        # the whole dense pool goes to the inter-node segment
        self.assertEqual(layout.segment_bytes, [0, 8192, 0])
        self.assertEqual(
            layout.bucket_table(), [(DENSE, 0, 0, 256, 768, 0, 0, -1, 1)]
        )
        self.assertEqual(layout.credit[2], 0)
        self.assertEqual(layout.expert_host_bytes, 4096)

    def test_invalid_layouts_raise(self):
        cases = (
            ("order not a permutation", {"order": ([0, 0, 1], [1, 0])}, "not a permutation"),
            ("expert order not a permutation", {"order": ([2, 0, 1], [0])}, "not a permutation"),
            ("dense size not a multiple of the group size", {"dense_numels": [1026, 512, 1536]},
             "multiple of 4 x the sharding group size"),
            ("dense shard not a multiple of 4", {"dense_numels": [1032, 512, 1536]},
             "multiple of 4 x the sharding group size"),
            ("expert size not divisible", {"expert_numels": [129, 64]}, "not divisible by the moe_sharding group"),
        )  # fmt: skip
        for case, overrides, message in cases:
            with (
                self.subTest(case),
                self.assertRaisesRegex(RuntimeError, message),
            ):
                self.layout(**overrides)

    def test_layout_differing_between_ranks_raises(self):
        with (
            mock.patch.object(
                gcs, "_all_ranks_same", lambda checks, world: False
            ),
            self.assertRaisesRegex(
                RuntimeError, "recv pool layout .* differs between ranks"
            ),
        ):
            self.layout()

    def test_auto_sized_recv_pools(self):
        # largest dense bucket 1536 x 4 B, largest expert bucket 128 x 4 B: both pools auto 1 GiB; the dense pool split
        # 1:1 like the equal lower bounds
        config = SimpleNamespace(gin_overlap_dense_recv_pool_gb=0.0, gin_overlap_expert_recv_pool_gb=0.0)  # fmt: skip
        layout = gcs._Layout(self.dense_layout, self.expert_layout, DENSE_NUMELS, EXPERT_NUMELS, RELEASE_ORDER, config)  # fmt: skip
        self.assertEqual(layout.segment_bytes, [2**29, 2**29, 2**30])
        self.assertEqual(layout.auto_sized, (True, True, True))
        with mock.patch.object(gcs, "logger") as logger:
            layout.log("windows text")
        message = logger.info.call_args[0][0]
        self.assertIn("dense intra-node segment 0.500 GiB (auto, lower bound", message)  # fmt: skip
        self.assertIn("expert segment 1.000 GiB (auto, lower bound", message)

    def test_log_on_rank_0_only(self):
        layout = self.layout()
        with mock.patch.object(gcs, "logger") as logger:
            layout.log("windows text")
        message = logger.info.call_args[0][0]
        self.assertIn(
            "3 dense buckets (sharding group 2 nodes x 2), 2 expert buckets",
            message,
        )
        self.assertIn("median slot 0.0 MiB, holds 2", message)
        self.assertIn("expert segment 0.000 GiB (set, lower bound", message)
        # dense order [2, 0, 1] has distances {2: 1, 0: 1, 1: 2}: bucket 2 at
        # pos=0 wraps onto the previous step (d=1 > pos) and is excluded,
        # leaving 2 same-step predecessors; expert has none (d=2 at pos=0, 1)
        expected_same_step = [
            gcs._same_step_ring_stats(order, distance)[0]
            for order, distance in zip(
                (layout.dense_order, layout.dense_order, layout.expert_order),
                layout.distance,
            )
        ]
        self.assertEqual(expected_same_step, [2, 2, 0])
        self.assertIn(
            "predecessors in the same step: intra-node 2 / inter-node 2 / expert 0; windows windows text",
            message,
        )
        with (
            mock.patch.object(gcs, "logger") as logger,
            mock.patch.object(gcs.dist, "get_rank", lambda: 1),
        ):
            layout.log("windows text")
        logger.info.assert_not_called()

    def test_log_excludes_cross_step_wrap_and_matches_ring_stats(self):
        # 4 dense buckets in order [0, 1, 2, 3] with slots [2048, 1024, 1024, 2048] B
        # in 4096 B segments: bucket 0 at pos=0 has cross-step wrap d=1 onto
        # tail bucket 3, while only bucket 3 at pos=3 has a same-step predecessor (d=3).
        layout = self.layout(
            dense_numels=[1024, 512, 512, 1024],
            expert_numels=[128, 64],
            order=([0, 1, 2, 3], [1, 0]),
        )
        self.assertEqual(layout.distance[0], {0: 1, 1: 4, 2: 4, 3: 3})
        self.assertEqual(layout.distance[1], {0: 1, 1: 4, 2: 4, 3: 3})
        expected = [
            gcs._same_step_ring_stats(order, distance)[0]
            for order, distance in zip(
                (layout.dense_order, layout.dense_order, layout.expert_order),
                layout.distance,
            )
        ]
        self.assertEqual(expected, [1, 1, 0])
        with mock.patch.object(gcs, "logger") as logger:
            layout.log("windows text")
        message = logger.info.call_args[0][0]
        self.assertIn("[gin_overlap] init:", message)
        self.assertIn(
            f"predecessors in the same step: intra-node {expected[0]} / "
            f"inter-node {expected[1]} / expert {expected[2]}; windows windows text",
            message,
        )


class TestGroupWindows(LayoutTestCase):
    def setUp(self):
        super().setUp()
        self.config = sharding_config()
        patcher = mock.patch.object(
            gcs, "_sharding_configs", lambda: self.config
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_windows_are_allocated_registered_and_checked(self):
        windows = gcs._GroupWindows(self.dense_layout, 12288, 100, 4000)
        self.assertEqual(
            (windows.send._numel(), windows.recv._numel()), (3072, 1024)
        )
        self.assertEqual(
            self.world.process_group.registered, [windows.send, windows.recv]
        )
        self.assertEqual(self.world.process_group.dev_comm_calls, [(2, True)])
        self.assertEqual(
            (
                windows.handles(),
                windows.host_bytes,
                windows.gin_contexts,
                windows.gin_rail_only,
                windows.connected_peers,
                windows.est_gdaki_qps,
            ),
            ((7, 7, 7), 4096, 2, True, 2, 6),
        )

    def test_unusable_windows_raise(self):
        process_group = self.world.process_group
        with self.subTest("no window API"):
            process_group.window_handle = 0
            with self.assertRaisesRegex(RuntimeError, "returned no window"):
                gcs._GroupWindows(self.dense_layout, 4096, 4096, 4096)
            process_group.window_handle = 7
        for key, value in (
            ("lsa_size", 4),
            ("lsa_rank", 0),
            ("gin_context_count", 0),
            ("gin_rail_only", False),
        ):
            with self.subTest(key):
                saved = process_group.dev_comm[key]
                process_group.dev_comm[key] = value
                with self.assertRaisesRegex(
                    RuntimeError,
                    "device communicator of the sharding group is unusable",
                ):
                    gcs._GroupWindows(self.dense_layout, 4096, 4096, 4096)
                process_group.dev_comm[key] = saved

    def test_verify_group_direct_default_and_parent_override(self):
        # Direct mode (omitting verify_group): verification all_reduce uses
        # layout.group. With verify_group=parent_group (mesh2d subgroups):
        # verification all_reduce runs on parent_group so GIN-only subgroups
        # never execute a standard NCCL collective.
        sub_group = FakeGroup([0, 1], rank=1, group_id=10, ranks_per_node=2)
        sub_layout = gcs._GroupLayout(sub_group, "sharding_row")
        for label, build_windows, expected_group in (
            (
                "direct default",
                lambda: gcs._GroupWindows(self.dense_layout, 4096, 4096, 4096),
                self.dense_layout.group,
            ),
            (
                "parent override",
                lambda: gcs._GroupWindows(
                    sub_layout, 4096, 4096, 4096, verify_group=self.world
                ),
                self.world,
            ),
        ):
            with self.subTest(label):
                calls = []

                def record_all_reduce(tensor, op=None, group=None):
                    calls.append(
                        (
                            group,
                            op,
                            list(tensor.shape),
                            tensor.dtype,
                            tensor.numpy().tolist(),
                        )
                    )

                with mock.patch.object(
                    gcs.dist, "all_reduce", record_all_reduce
                ):
                    build_windows()
                self.assertEqual(len(calls), 1)
                group, op, shape, dtype, vals = calls[0]
                self.assertIs(group, expected_group)
                self.assertEqual(
                    (op, shape, dtype, vals),
                    (gcs.dist.ReduceOp.MIN, [3], paddle.int32, [1, -2, 2]),
                )

        # Remote failure on another rank in verify_group still raises across the group.
        for label, remote_vec in (
            ("remote dev_comm_usable == 0", [0, -2, 2]),
            ("remote ranks_per_node mismatch", [1, -4, 4]),
        ):
            with self.subTest(label):
                seen_groups = []

                def failing_all_reduce(
                    tensor, op=None, group=None, _remote=remote_vec
                ):
                    seen_groups.append(group)
                    other = paddle.to_tensor(_remote, dtype="int32")
                    tensor.copy_(paddle.minimum(tensor, other), False)

                with (
                    mock.patch.object(
                        gcs.dist, "all_reduce", failing_all_reduce
                    ),
                    self.assertRaisesRegex(
                        RuntimeError,
                        "device communicator of the sharding_row group is unusable",
                    ),
                ):
                    gcs._GroupWindows(
                        sub_layout, 4096, 4096, 4096, verify_group=self.world
                    )
                self.assertEqual(seen_groups, [self.world])


def send_window(numel):
    return SimpleNamespace(send=paddle.zeros([numel], dtype="float32"))


class TestAliasGradStorage(unittest.TestCase):
    def test_1d_bucket_moves_into_its_send_range(self):
        window = send_window(64)
        params = [param("w", 6), param("b", 2)]
        b = bucket(params, None, grad_storage=paddle.arange(8, dtype="float32"))
        pointer = gcs._alias_1d(b, window, 128)
        self.assertEqual(pointer, window.send.data_ptr() + 128)
        self.assertEqual(b.grad_storage.data_ptr(), pointer)
        self.assertEqual(window.send.numpy()[32:40].tolist(), list(range(8)))
        for p in params:
            grad_view = b._sharding_param_grad_view[p.name]
            self.assertIs(grad_view._grad_buffer, b.grad_storage)
            self.assertEqual(grad_view.relinked, 1)
        self.assertEqual(b.recorded_addr, 1)

    def two_d_bucket(self, base, begin, end, param_ranges):
        """A 2D bucket whose grad_storage is base[begin:end]; parameter i has main_grad base[param_ranges[i]]."""
        params = []
        for i, (param_begin, param_end, shape) in enumerate(param_ranges):
            p = param(f"w{i}", param_end - param_begin, shape)
            p.main_grad = base._slice(param_begin, param_end)
            params.append(p)
        return bucket(
            params,
            None,
            act=HOOK_ACTION.REDUCE,
            grad_storage=base._slice(begin, end),
        )

    def test_2d_bucket_is_padded_and_main_grad_resliced(self):
        for padded_numel in (6, 8):
            with self.subTest(padded_numel=padded_numel):
                window = send_window(32)
                b = self.two_d_bucket(
                    paddle.arange(6, dtype="float32"),
                    0,
                    6,
                    [(0, 4, [2, 2]), (4, 6, [2, 1])],
                )
                pointer = gcs._alias_2d(b, window, 64, padded_numel)
                self.assertEqual(pointer, window.send.data_ptr() + 64)
                self.assertEqual(b.grad_storage._numel(), padded_numel)
                expected = list(range(6)) + [0] * (padded_numel - 6)
                self.assertEqual(
                    window.send.numpy()[16 : 16 + padded_numel].tolist(),
                    expected,
                )
                first, second = b._params
                self.assertEqual(
                    (first.main_grad.data_ptr(), list(first.main_grad.shape)),
                    (pointer, [2, 2]),
                )
                self.assertEqual(
                    (second.main_grad.data_ptr(), list(second.main_grad.shape)),
                    (pointer + 16, [2, 1]),
                )
                self.assertEqual(b.recorded_addr, 1)

    def test_invalid_2d_buckets_raise(self):
        base = paddle.arange(10, dtype="float32")
        cases = (
            ("more elements than the padded size", self.two_d_bucket(base, 0, 6, [(0, 6, [6])]), 4,
             "6 elements, more than its padded size 4"),
            ("main_grad before the bucket", self.two_d_bucket(base, 2, 8, [(0, 2, [2])]), 8,
             "starts at element -2, outside"),
            ("main_grad after the bucket", self.two_d_bucket(base, 0, 6, [(6, 8, [2])]), 8,
             "starts at element 6, outside"),
        )  # fmt: skip
        for case, b, padded_numel, message in cases:
            with (
                self.subTest(case),
                self.assertRaisesRegex(RuntimeError, message),
            ):
                gcs._alias_2d(b, send_window(16), 0, padded_numel)
        for case, main_grad in (
            ("no main_grad", None),
            ("wrong size", paddle.zeros([3])),
        ):
            with self.subTest(case):
                b = self.two_d_bucket(base, 0, 6, [(0, 2, [2])])
                b._params[0].main_grad = main_grad
                with self.assertRaisesRegex(
                    RuntimeError,
                    "main_grad of w0 is missing or does not have 2 elements",
                ):
                    gcs._alias_2d(b, send_window(16), 0, 8)


class TestGatherTable(LayoutTestCase):
    def two_d_buckets(self, dense_padded=1536, expert_padded=64):
        """Dense bucket 2 owned by group rank 3 and expert bucket 1 owned by group rank 1, both Muon 2D buckets."""
        dense_2d = bucket(
            [param("dense_2d")],
            self.world,
            act=HOOK_ACTION.REDUCE,
            _gin_owner_bucket=(1500, dense_padded, 3),
        )
        expert_2d = bucket(
            [expert_param("expert_2d")],
            self.moe_group,
            act=HOOK_ACTION.REDUCE,
            _gin_owner_bucket=(60, expert_padded, 1),
        )
        return [dense_2d], [expert_2d], {id(dense_2d): 2}, {id(expert_2d): 1}

    def test_rows(self):
        # (unified index, owner, gather arrive + 8 x index, gather intra + 128 x index)
        self.assertEqual(
            gcs._gather_table(self.layout(), *self.two_d_buckets()),
            [(2, 3, 1280 + 16, 1536 + 256), (4, 1, 512 + 8, 768 + 128)],
        )

    def test_dense_only(self):
        layout = self.layout(expert_numels=[], order=([2, 0, 1], []))
        dense_2d, _, dense_index, _ = self.two_d_buckets()
        self.assertEqual(
            gcs._gather_table(layout, dense_2d, [], dense_index, {}),
            [(2, 3, 1296, 1792)],
        )

    def test_invalid_tables_raise(self):
        layout = self.layout()
        for case, buckets, message in (
            ("dense padded size", self.two_d_buckets(dense_padded=1504), "2D dense bucket 2 has padded size 1504, the layout has 1536"),
            ("expert padded size", self.two_d_buckets(expert_padded=60), "2D expert bucket 1 has padded size 60, the layout has 64"),
        ):  # fmt: skip
            with (
                self.subTest(case),
                self.assertRaisesRegex(RuntimeError, message),
            ):
                gcs._gather_table(layout, *buckets)
        with (
            mock.patch.object(
                gcs, "_all_ranks_same", lambda checks, world: False
            ),
            self.assertRaisesRegex(
                RuntimeError, "2D-bucket table .* differ between ranks"
            ),
        ):
            gcs._gather_table(layout, *self.two_d_buckets())


def muon_opt(
    world,
    moe_group,
    buckets_1d,
    buckets_2d,
    optimizer=MuonShardingOptimizer,
    **attrs,
):
    """A MuonShardingOptimizer or MixedShardingOptimizer (without its __init__, which needs a live fleet) holding
    the attributes _select_1d_2d reads. A real instance of the class, because build_grad_comm_scheduler only takes
    the optimizers it knows."""
    fields = {
        "_use_fuse_gradients": True,
        "use_group_call_opt": False,
        "_sync_only_buffer_ids": set(),
        "_comm_buffer_list": buckets_1d,
        "comm_buffer_2d": buckets_2d,
        # both classes delegate an unknown attribute to the inner optimizer
        "_inner_opt": SimpleNamespace(),
    }
    fields.update(attrs)
    opt = optimizer.__new__(optimizer)
    for name, value in fields.items():
        setattr(opt, name, value)
    return opt


class TestSelectBuckets(unittest.TestCase):
    def setUp(self):
        self.world = FakeGroup([0, 1, 2, 3], group_id=1)
        self.moe_group = FakeGroup([2, 3], group_id=2)

    def test_v2_takes_reduce_scatter_buckets(self):
        dense, expert = (
            bucket([param("d")], self.world),
            bucket([expert_param("e")], self.moe_group),
        )
        opt = SimpleNamespace(_comm_buffer_list=[dense, expert])
        self.assertEqual(
            gcs._select_v2(opt, self.world, self.moe_group, "V2"),
            ([expert], [dense], [], []),
        )
        reduce_bucket = bucket([param("r")], self.world, act=HOOK_ACTION.REDUCE)
        opt = SimpleNamespace(_comm_buffer_list=[reduce_bucket])
        with self.assertRaisesRegex(RuntimeError, "V2.*1/1 buckets"):
            gcs._select_v2(opt, self.world, self.moe_group, "V2")

    def test_1d_2d_pads_2d_buckets_and_finds_their_owner(self):
        dense_1d = bucket([param("d1")], self.world)
        dense_2d = bucket(
            [param("d2")],
            self.world,
            act=HOOK_ACTION.REDUCE,
            grad_storage=paddle.zeros([1500]),
            _dst=3,
        )
        expert_2d = bucket(
            [expert_param("e2")],
            self.moe_group,
            act=HOOK_ACTION.REDUCE,
            grad_storage=paddle.zeros([63]),
            _dst=2,
        )
        opt = muon_opt(
            self.world, self.moe_group, [dense_1d], [dense_2d, expert_2d]
        )
        selected = gcs._select_1d_2d(opt, self.world, self.moe_group, "Muon")
        self.assertEqual(
            selected,
            ([expert_2d], [dense_1d, dense_2d], [expert_2d], [dense_2d]),
        )
        # padded to a multiple of 4 x group size: 16 for dense, 8 for expert; owner = group rank of _dst
        self.assertEqual(dense_2d._gin_owner_bucket, (1500, 1504, 3))
        self.assertEqual(expert_2d._gin_owner_bucket, (63, 64, 0))
        self.assertFalse(hasattr(dense_1d, "_gin_owner_bucket"))

    def test_1d_2d_unsupported_configurations(self):
        cases = (
            ("no fused buckets", {"_use_fuse_gradients": False}, [], "needs comm_buffer_size_MB > 0"),
            ("group call", {"use_group_call_opt": True}, [], "comm_group_call_opt"),
        )  # fmt: skip
        for case, attrs, buckets_1d, message in cases:
            with self.subTest(case):
                opt = muon_opt(
                    self.world, self.moe_group, buckets_1d, [], **attrs
                )
                with self.assertRaisesRegex(RuntimeError, message):
                    gcs._select_1d_2d(opt, self.world, self.moe_group, "Muon")
        opt = muon_opt(
            self.world, self.moe_group, [], [bucket([param("r")], self.world)]
        )
        with self.assertRaisesRegex(RuntimeError, "(?s)2D buckets.*act="):
            gcs._select_1d_2d(opt, self.world, self.moe_group, "Muon")
        # a sync-only bucket is not taken over, and does not fail the build
        shared = bucket([param("s")], self.world)
        opt = muon_opt(
            self.world,
            self.moe_group,
            [shared, bucket([param("fine")], self.world)],
            [],
            _sync_only_buffer_ids={id(shared)},
        )
        expert, dense, expert_2d, dense_2d = gcs._select_1d_2d(
            opt, self.world, self.moe_group, "Muon"
        )
        self.assertEqual([b._params[0].name for b in dense], ["fine"])


class RecordingScheduler:
    """Stand-in for core.gin_overlap.GinGradCommScheduler: keeps the constructor arguments and the calls."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.ready = []
        self.finish_timeouts = []
        self.reconfigured = []

    def bucket_ready(self, bucket_index, scale):
        self.ready.append((bucket_index, scale))

    def finish_step(self, timeout):
        self.finish_timeouts.append(timeout)

    def reconfigure_order(self, **kwargs):
        self.reconfigured.append(kwargs)


def sharding_config(**overrides):
    fields = {
        "gin_overlap_timeout": 30.0,
        "accumulate_steps": 1,
        "gin_overlap_dense_recv_pool_gb": POOL_CONFIG.gin_overlap_dense_recv_pool_gb,
        "gin_overlap_expert_recv_pool_gb": POOL_CONFIG.gin_overlap_expert_recv_pool_gb,
        "gin_overlap_contexts": 2,
        "gin_overlap_connection_type": "rail",
        "gin_overlap_inter_algo": "auto",
        "gin_overlap_mesh_threshold": 32,
        "gin_overlap_mesh_shape": "",
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


class FakeHcg:
    def __init__(self, world, moe_group=None, pp_degree=1):
        self.world, self.pp_degree = world, pp_degree
        if moe_group is not None:
            self.get_moe_sharding_parallel_group = lambda: moe_group

    def get_data_parallel_world_size(self):
        return 1

    def get_pipe_parallel_world_size(self):
        return self.pp_degree

    def get_sharding_parallel_group(self):
        return self.world


def numbered_grad_storage(numel):
    return paddle.arange(numel, dtype="float32")


class BuildTestCase(LayoutTestCase):
    def setUp(self):
        super().setUp()
        self.config = sharding_config()
        for patcher in (
            mock.patch.object(gcs, "GinGradCommScheduler", RecordingScheduler),
            mock.patch.object(gcs, "_sharding_configs", lambda: self.config),
            mock.patch.object(gcs, "logger"),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def v2_opt(
        self, dense_numels=DENSE_NUMELS, expert_numels=EXPERT_NUMELS, hcg=None
    ):
        """A DygraphShardingOptimizerV2 (without its __init__) whose buckets give RELEASE_ORDER: dense first
        parameter positions 2 / 0 / 4, expert 1 / 3."""
        dense = [
            bucket(
                [param(f"dense{i}")],
                self.world,
                grad_storage=numbered_grad_storage(n),
            )
            for i, n in enumerate(dense_numels)
        ]
        expert = [
            bucket(
                [expert_param(f"expert{i}")],
                self.moe_group,
                grad_storage=numbered_grad_storage(n),
            )
            for i, n in enumerate(expert_numels)
        ]
        position_order = ["dense1", "expert0", "dense0", "expert1", "dense2"]
        params = {b._params[0].name: b._params[0] for b in dense + expert}
        opt = DygraphShardingOptimizerV2.__new__(DygraphShardingOptimizerV2)
        opt._inner_opt = SimpleNamespace()
        opt._hcg = hcg or FakeHcg(self.world, self.moe_group)
        opt._comm_buffer_list = dense + expert
        opt._parameter_list = [
            params[name] for name in position_order if name in params
        ]
        opt._create_backward_hook = lambda b, p, use_comm: (
            "hook",
            b,
            p.name,
            use_comm,
        )
        return opt

    def opt_1d_2d(self, optimizer=MuonShardingOptimizer):
        """A MuonShardingOptimizer or MixedShardingOptimizer (without its __init__) with one 1D bucket and two 2D
        buckets, and the buckets themselves: fresh ones per call, because a build moves their grad_storage into the
        send window and registers their hooks."""
        dense_1d = bucket(
            [param("dense_1d")],
            self.world,
            grad_storage=numbered_grad_storage(1024),
        )
        dense_2d_param = param("dense_2d", 1500, [30, 50])
        dense_2d = bucket(
            [dense_2d_param],
            self.world,
            act=HOOK_ACTION.REDUCE,
            grad_storage=numbered_grad_storage(1500),
            _dst=3,
        )
        dense_2d_param.main_grad = dense_2d.grad_storage
        expert_2d_param = expert_param("expert_2d", 63, [7, 9])
        expert_2d = bucket(
            [expert_2d_param],
            self.moe_group,
            act=HOOK_ACTION.REDUCE,
            grad_storage=numbered_grad_storage(63),
            _dst=2,
        )
        expert_2d_param.main_grad = expert_2d.grad_storage
        opt = muon_opt(
            self.world,
            self.moe_group,
            [dense_1d],
            [dense_2d, expert_2d],
            optimizer=optimizer,
        )
        opt._hcg = FakeHcg(self.world, self.moe_group)
        opt._parameter_list = [
            dense_2d_param,
            dense_1d._params[0],
            expert_2d_param,
        ]
        opt._create_backward_hook = lambda b, p: ("hook", b, p.name)
        return opt, dense_1d, dense_2d, expert_2d


class TestBuildGradCommScheduler(BuildTestCase):
    def test_v2_with_dense_and_expert_buckets(self):
        opt = self.v2_opt()
        built = gcs.build_grad_comm_scheduler(opt)
        self.assertIsInstance(built, RecordingScheduler)
        self.assertIs(gcs.scheduler, built)
        self.assertIs(opt._gin_scheduler, built)
        kwargs = built.kwargs
        self.assertIs(kwargs["dense_group"], self.world.process_group)
        self.assertIs(kwargs["expert_group"], self.moe_group.process_group)
        self.assertEqual(
            (kwargs["dense_windows"], kwargs["expert_windows"]),
            ((7, 7, 7), (7, 7, 7)),
        )
        self.assertEqual(kwargs["buckets"], self.layout().bucket_table())
        self.assertEqual(
            (kwargs["dense_order"], kwargs["expert_order"]), ([2, 0, 1], [4, 3])
        )
        self.assertEqual(
            (kwargs["credit_intra_offset"], kwargs["credit_inter_offset"], kwargs["credit_expert_offset"]),
            (256, 512, 256),
        )  # fmt: skip
        self.assertEqual(kwargs["gather"], [])
        self.assertEqual(kwargs["num_window_marks"], gcs.NUM_WINDOW_MARKS)
        self.assertEqual(kwargs["num_tail_marks"], 5 + gcs.TAIL_EXTRA_MARKS)
        _, dense_windows, expert_windows = opt._gin_scheduler_state
        buckets = opt._comm_buffer_list
        self.assertEqual(opt._gin_buckets, buckets)
        sends = [(dense_windows, offset) for offset in (0, 4096, 6144)] + [
            (expert_windows, offset) for offset in (0, 512)
        ]
        for index, (b, (windows, offset)) in enumerate(zip(buckets, sends)):
            with self.subTest(bucket=index):
                # grad_storage moved into the send window with its values
                self.assertEqual(
                    b.grad_storage.data_ptr(), windows.send.data_ptr() + offset
                )
                self.assertEqual(b._gin_grad_ptr, b.grad_storage.data_ptr())
                self.assertEqual(
                    b.grad_storage.numpy().tolist(),
                    list(range(b.grad_storage._numel())),
                )
                self.assertEqual(
                    (
                        b._gin_bucket_index,
                        b._gin_scheduler,
                        b._gin_reported,
                        b._gin_extra_grad_scale,
                    ),
                    (index, built, False, None),
                )
                p = b._params[0]
                self.assertEqual(p.backward_hooks, [("hook", b, p.name, True)])
        self.assertEqual(self.world.process_group.dev_comm_calls, [(2, True)])
        self.assertEqual(
            self.moe_group.process_group.dev_comm_calls, [(2, True)]
        )
        info = log_text(gcs.logger.info)
        self.assertIn(
            "sharding group send 0.000 + recv 0.000 GiB, host 4096 B, "
            "connection=RAIL, GIN contexts 2, peers=2, est_gdaki_qps=6",
            info,
        )
        self.assertIn(
            "moe_sharding group send 0.000 + recv 0.000 GiB, host 4096 B, "
            "connection=RAIL, GIN contexts 2, peers=2, est_gdaki_qps=6",
            info,
        )
        self.assertIn("total est_gdaki_qps_per_gpu=12", info)

    def test_v2_dense_only_without_expert_parallelism(self):
        opt = self.v2_opt(
            expert_numels=[], hcg=FakeHcg(self.world, pp_degree=2)
        )
        self.config.accumulate_steps = 4
        strategy = SimpleNamespace(pipeline_configs={"accumulate_steps": 4})
        with mock.patch.object(
            paddle.distributed.fleet.fleet,
            "_user_defined_strategy",
            strategy,
            create=True,
        ):
            built = gcs.build_grad_comm_scheduler(opt)
        self.assertIsNone(built.kwargs["expert_group"])
        self.assertEqual(built.kwargs["expert_windows"], (0, 0, 0))
        self.assertEqual(built.kwargs["expert_order"], [])
        self.assertIsNone(opt._gin_scheduler_state[2])

    def test_muon_with_2d_buckets(self):
        opt, dense_1d, dense_2d, expert_2d = self.opt_1d_2d()
        dense_2d_param = dense_2d._params[0]
        built = gcs.build_grad_comm_scheduler(opt)
        # dense host window with 2 buckets: gather arrive 1024, gather intra 1280; expert with 1: 512, 768
        self.assertEqual(
            built.kwargs["gather"],
            [(1, 3, 1024 + 8, 1280 + 128), (2, 1, 512, 768)],
        )
        self.assertEqual(built.kwargs["dense_order"], [0, 1])
        self.assertEqual(
            [row[3] for row in built.kwargs["buckets"]], [256, 376, 32]
        )
        # 2D buckets: padded with zeros in the send window, main_grad re-sliced with the parameter shape
        self.assertEqual(
            dense_2d.grad_storage.numpy().tolist(), [*range(1500), 0, 0, 0, 0]
        )
        self.assertEqual(
            expert_2d.grad_storage.numpy().tolist(), [*range(63), 0]
        )
        self.assertEqual(list(dense_2d_param.main_grad.shape), [30, 50])
        self.assertEqual(
            dense_2d_param.main_grad.data_ptr(),
            dense_2d.grad_storage.data_ptr(),
        )
        self.assertEqual(
            dense_2d_param.backward_hooks, [("hook", dense_2d, "dense_2d")]
        )
        info = log_text(gcs.logger.info)
        self.assertIn(
            "2 2D buckets gathered to their owners (dense 1 / expert 1)",
            info,
        )

    def test_mixed_builds_like_muon(self):
        """MixedShardingOptimizer goes through the same _select_1d_2d and produces the same layout: the scheduler
        reads the kind of bucket, not the class."""
        muon, *_ = self.opt_1d_2d(MuonShardingOptimizer)
        muon_built = gcs.build_grad_comm_scheduler(muon)
        gcs.scheduler = None
        mixed, *_ = self.opt_1d_2d(MixedShardingOptimizer)
        mixed_built = gcs.build_grad_comm_scheduler(mixed)
        for key in ("gather", "dense_order", "expert_order", "buckets"):
            self.assertEqual(mixed_built.kwargs[key], muon_built.kwargs[key])
        self.assertIs(mixed._gin_scheduler, mixed_built)

    def test_an_optimizer_the_scheduler_does_not_know_raises(self):
        with self.assertRaisesRegex(
            RuntimeError, "SimpleNamespace is not supported"
        ):
            gcs.build_grad_comm_scheduler(SimpleNamespace())
        self.assertIsNone(gcs.scheduler)

    def test_a_fallback_bucket_keeps_its_own_collective(self):
        """A bucket with a no-hook colour parameter is not taken over: it stays out of _gin_buckets, keeps
        _gin_scheduler None (so FusedCommBuffer._comm_grads / scale_grads run its own reduce_scatter), gets no
        unified bucket index and no backward hook."""
        opt = self.v2_opt()
        shared = bucket(
            [param("shared", color={"color": "dense_weight_no_hook"})],
            self.world,
            grad_storage=numbered_grad_storage(512),
        )
        opt._comm_buffer_list = [*opt._comm_buffer_list, shared]
        opt._parameter_list = [*opt._parameter_list, shared._params[0]]
        built = gcs.build_grad_comm_scheduler(opt)
        self.assertNotIn(id(shared), {id(b) for b in opt._gin_buckets})
        self.assertEqual(len(opt._gin_buckets), 5)
        self.assertIsNone(shared._gin_scheduler)
        self.assertFalse(hasattr(shared, "_gin_bucket_index"))
        self.assertEqual(shared._params[0].backward_hooks, [])
        for b in opt._gin_buckets:
            self.assertIs(b._gin_scheduler, built)
        # this rank is not the first of its sharding group, so it logs no fallback warning
        # (TestSplitBuckets covers both ranks)
        self.assertFalse(gcs.logger.warning.called)

    def test_real_buckets_keep_their_main_grad_in_the_send_window(self):
        buckets = [real_bucket(self.world) for _ in range(2)]
        for value, b in enumerate(buckets, start=1):
            b.grad_storage.fill_(float(value))
        opt = self.v2_opt(dense_numels=[], expert_numels=[])
        opt._comm_buffer_list = buckets
        opt._parameter_list = [p for b in buckets for p in b._params]
        gcs.build_grad_comm_scheduler(opt)
        send = opt._gin_scheduler_state[1].send
        send_begin, send_end = (
            send.data_ptr(),
            send.data_ptr() + send._numel() * 4,
        )
        for value, b in enumerate(buckets, start=1):
            with self.subTest(bucket=b._gin_bucket_index):
                self.assertTrue(
                    send_begin <= b.grad_storage.data_ptr() < send_end
                )
                self.assertTrue(
                    bool(paddle.all(b.grad_storage == float(value)))
                )
                for p in b._params:
                    # main_grad is re-linked into the new grad_storage, with the parameter's shape
                    offset = p.main_grad.data_ptr() - b.grad_storage.data_ptr()
                    self.assertTrue(0 <= offset < b.grad_storage._numel() * 4)
                    self.assertEqual(p.main_grad.shape, p.shape)
                    self.assertEqual(
                        b._grads_to_addr[p.name], p.main_grad.data_ptr()
                    )

    def test_unsupported_builds_raise(self):
        cases = (
            ("no gin_overlap in this build", {"_LIB": None}, {}, RuntimeError, "built without gin_overlap.*CUDA >= 13.0"),
            ("already built", {"scheduler": object()}, {}, RuntimeError, "already built in this process"),
            ("timeout 0", {}, {"gin_overlap_timeout": 0}, ValueError, "gin_overlap_timeout must be positive, got 0"),
            ("negative timeout", {}, {"gin_overlap_timeout": -1.0}, ValueError, "must be positive"),
        )  # fmt: skip
        for case, module_overrides, config_overrides, error, message in cases:
            with self.subTest(case):
                self.config = sharding_config(**config_overrides)
                patch_module = (
                    mock.patch.multiple(gcs, **module_overrides)
                    if module_overrides
                    else contextlib.nullcontext()
                )
                with patch_module, self.assertRaisesRegex(error, message):
                    gcs.build_grad_comm_scheduler(self.v2_opt())

    def test_pipeline_accumulate_steps_must_match(self):
        self.config.accumulate_steps = 2
        strategy = SimpleNamespace(pipeline_configs={"accumulate_steps": 4})
        opt = self.v2_opt(hcg=FakeHcg(self.world, self.moe_group, pp_degree=2))
        with (
            mock.patch.object(
                paddle.distributed.fleet.fleet,
                "_user_defined_strategy",
                strategy,
                create=True,
            ),
            self.assertRaisesRegex(
                ValueError,
                "pp_degree=2 .*sharding_configs.accumulate_steps=2 .*pipeline_configs.accumulate_steps=4",
            ),
        ):
            gcs.build_grad_comm_scheduler(opt)

    def test_no_dense_bucket_raises(self):
        with self.assertRaisesRegex(RuntimeError, "there is no dense bucket"):
            gcs.build_grad_comm_scheduler(self.v2_opt(dense_numels=[]))

    def test_unsupported_optimizer_configuration_raises(self):
        opt = self.v2_opt()
        opt.comm_overlap = True
        with self.assertRaisesRegex(
            RuntimeError, "DygraphShardingOptimizerV2.*comm_overlap"
        ):
            gcs.build_grad_comm_scheduler(opt)
        self.assertIsNone(gcs.scheduler)


class TestGinContextsAndConnectionType(BuildTestCase):
    def _reset_groups(self, moe_ranks=(0, 2), moe_rpn=1):
        gcs.scheduler = None
        gcs.logger.info.reset_mock()
        self.world = FakeGroup(range(4), rank=1, group_id=1, ranks_per_node=2)
        self.moe_group = FakeGroup(
            list(moe_ranks), rank=1, group_id=2, ranks_per_node=moe_rpn
        )

    def _assert_no_dev_comm(self):
        self.assertEqual(self.world.process_group.dev_comm_calls, [])
        self.assertEqual(self.moe_group.process_group.dev_comm_calls, [])

    def test_proto_defaults_on_distributed_strategy(self):
        strategy = paddle.distributed.fleet.DistributedStrategy()
        cfg = strategy.hybrid_configs["sharding_configs"]
        self.assertEqual(cfg.gin_overlap_contexts, 2)
        self.assertEqual(cfg.gin_overlap_connection_type, "rail")
        self.assertEqual(cfg.gin_overlap_inter_algo, "auto")
        self.assertEqual(cfg.gin_overlap_mesh_threshold, 32)
        self.assertEqual(cfg.gin_overlap_mesh_shape, "")
        self.assertEqual(gcs._gin_contexts(cfg), 2)
        self.assertEqual(gcs._gin_connection_type(cfg), "rail")
        self.assertEqual(gcs._gin_inter_algo(cfg), "auto")
        self.assertEqual(gcs._gin_mesh_threshold(cfg), 32)
        self.assertIsNone(gcs._gin_mesh_shape(cfg))
        cfg.gin_overlap_contexts = 8
        cfg.gin_overlap_connection_type = "full"
        cfg.gin_overlap_inter_algo = "mesh2d"
        cfg.gin_overlap_mesh_threshold = 16
        cfg.gin_overlap_mesh_shape = "2x4"
        self.assertEqual(gcs._gin_contexts(cfg), 8)
        self.assertEqual(gcs._gin_connection_type(cfg), "full")
        self.assertEqual(gcs._gin_inter_algo(cfg), "mesh2d")
        self.assertEqual(gcs._gin_mesh_threshold(cfg), 16)
        self.assertEqual(gcs._gin_mesh_shape(cfg), (2, 4))

    def test_gin_contexts_default_and_config_overrides(self):
        self.assertEqual(gcs.GIN_CONTEXTS, 2)
        self.assertEqual(gcs._gin_contexts(), 2)
        for value in (1, 2, 4, 8):
            with self.subTest(value=value):
                cfg = sharding_config(gin_overlap_contexts=value)
                self.assertEqual(gcs._gin_contexts(cfg), value)
        for bad in (0, -1, -8, True, False, 2.5, "4", None):
            with (
                self.subTest(bad=bad),
                self.assertRaisesRegex(
                    ValueError, r"sharding_configs\.gin_overlap_contexts"
                ),
            ):
                gcs._gin_contexts(sharding_config(gin_overlap_contexts=bad))
        # Environment variables are ignored; strategy config is the sole source.
        with mock.patch.dict(
            os.environ, {"PADDLE_GIN_CONTEXTS": "4", "GIN_CONTEXTS": "8"}
        ):
            self.assertEqual(gcs._gin_contexts(), 2)
        with mock.patch.dict(
            os.environ, {"PADDLE_GIN_CONTEXTS": "0", "GIN_CONTEXTS": "0"}
        ):
            self.assertEqual(gcs._gin_contexts(), 2)

    def test_gin_connection_type_default_and_config_overrides(self):
        self.assertEqual(gcs._gin_connection_type(), "rail")
        for raw, expected in (
            ("", "rail"),
            (" ", "rail"),
            ("rail", "rail"),
            ("RAIL", "rail"),
            (" rail ", "rail"),
            (" full ", "full"),
            ("FULL", "full"),
        ):
            with self.subTest(raw=raw):
                cfg = sharding_config(gin_overlap_connection_type=raw)
                self.assertEqual(gcs._gin_connection_type(cfg), expected)
        for bad in ("invalid", "custom", "none", "1", None, 1):
            with (
                self.subTest(bad=bad),
                self.assertRaisesRegex(
                    ValueError,
                    r"sharding_configs\.gin_overlap_connection_type",
                ),
            ):
                gcs._gin_connection_type(
                    sharding_config(gin_overlap_connection_type=bad)
                )
        # Environment variables are ignored; strategy config is the sole source.
        with mock.patch.dict(
            os.environ,
            {
                "PADDLE_GIN_CONNECTION_TYPE": "full",
                "GIN_CONNECTION_TYPE": "full",
            },
        ):
            self.assertEqual(gcs._gin_connection_type(), "rail")
        with mock.patch.dict(
            os.environ,
            {
                "PADDLE_GIN_CONNECTION_TYPE": "bad",
                "GIN_CONNECTION_TYPE": "bad",
            },
        ):
            self.assertEqual(gcs._gin_connection_type(), "rail")

        # Per-group resolution under 'rail' and 'full'.
        dense_rpn2 = gcs._GroupLayout(
            FakeGroup(range(4), rank=0, group_id=1, ranks_per_node=2),
            "sharding",
        )
        expert_rpn1 = gcs._GroupLayout(
            FakeGroup([0, 2], rank=0, group_id=2, ranks_per_node=1),
            "moe_sharding",
        )
        expert_rpn2 = gcs._GroupLayout(
            FakeGroup([0, 1], rank=0, group_id=3, ranks_per_node=2),
            "moe_sharding",
        )
        self.assertIsNone(gcs._resolve_group_rail_only(None, "rail"))
        self.assertTrue(gcs._resolve_group_rail_only(dense_rpn2, "rail"))
        self.assertTrue(gcs._resolve_group_rail_only(expert_rpn1, "rail"))
        self.assertFalse(gcs._resolve_group_rail_only(expert_rpn2, "rail"))
        self.assertFalse(gcs._resolve_group_rail_only(dense_rpn2, "full"))
        self.assertFalse(gcs._resolve_group_rail_only(expert_rpn1, "full"))
        self.assertFalse(gcs._resolve_group_rail_only(expert_rpn2, "full"))
        with self.assertRaisesRegex(
            ValueError, "invalid connection_type 'bad'"
        ):
            gcs._resolve_group_rail_only(dense_rpn2, "bad")
        with self.assertRaisesRegex(
            RuntimeError,
            r"moe_sharding group has ranks_per_node=2.*"
            r"NCCL_GIN_CONNECTION_RAIL.*ranks_per_node == 1.*"
            r"sharding_configs\.gin_overlap_connection_type='full'",
        ):
            gcs._validate_gin_connection_topology(expert_rpn2, True)

    def test_build_config_overrides_passed_to_both_groups(self):
        cases = (
            ("default rail ctx=2", {}, (2, True), "RAIL", 12),
            (
                "explicit rail ctx=2",
                {"gin_overlap_connection_type": " RAIL "},
                (2, True),
                "RAIL",
                12,
            ),
            (
                "contexts=4 rail",
                {"gin_overlap_contexts": 4},
                (4, True),
                "RAIL",
                24,
            ),
            (
                "contexts=1 full",
                {
                    "gin_overlap_contexts": 1,
                    "gin_overlap_connection_type": "full",
                },
                (1, False),
                "FULL",
                8,
            ),
            (
                "contexts=8 full",
                {
                    "gin_overlap_contexts": 8,
                    "gin_overlap_connection_type": " FULL ",
                },
                (8, False),
                "FULL",
                64,
            ),
        )
        for (
            case,
            overrides,
            expected_call,
            expected_conn,
            expected_qps,
        ) in cases:
            with self.subTest(case):
                self._reset_groups()
                self.config = sharding_config(**overrides)
                gcs.build_grad_comm_scheduler(self.v2_opt())
                self.assertEqual(
                    self.world.process_group.dev_comm_calls, [expected_call]
                )
                self.assertEqual(
                    self.moe_group.process_group.dev_comm_calls, [expected_call]
                )
                info = log_text(gcs.logger.info)
                self.assertIn(
                    f"connection={expected_conn}, GIN contexts {expected_call[0]}",
                    info,
                )
                self.assertIn(
                    f"total est_gdaki_qps_per_gpu={expected_qps}", info
                )

    def test_moe_sharding_ranks_per_node_gt_1_auto_full_and_direct_rail_raises(
        self,
    ):
        # Default ('rail'): dense stays RAIL while moe_sharding with
        # ranks_per_node=2 automatically switches to FULL.
        self._reset_groups(moe_ranks=(0, 1), moe_rpn=2)
        self.assertIsInstance(
            gcs.build_grad_comm_scheduler(self.v2_opt()), RecordingScheduler
        )
        self.assertEqual(self.world.process_group.dev_comm_calls, [(2, True)])
        self.assertEqual(
            self.moe_group.process_group.dev_comm_calls, [(2, False)]
        )
        info = log_text(gcs.logger.info)
        self.assertIn(
            "sharding group send 0.000 + recv 0.000 GiB, host 4096 B, connection=RAIL, GIN contexts 2, peers=2, est_gdaki_qps=6",
            info,
        )
        self.assertIn(
            "moe_sharding group send 0.000 + recv 0.000 GiB, host 4096 B, connection=FULL, GIN contexts 2, peers=2, est_gdaki_qps=6",
            info,
        )
        self.assertIn("total est_gdaki_qps_per_gpu=12", info)

        # Direct _GroupWindows under default 'rail' also auto-selects FULL for
        # moe_sharding with ranks_per_node > 1.
        expert_layout = gcs._GroupLayout(self.moe_group, "moe_sharding")
        win = gcs._GroupWindows(expert_layout, 4096, 4096, 4096)
        self.assertEqual(
            (win.gin_rail_only, win.connected_peers, win.est_gdaki_qps),
            (False, 2, 6),
        )

        # Forcing rail_only=True directly on moe_sharding with rpn > 1 raises
        # before creating a device communicator.
        bad_moe_group = FakeGroup([0, 1], rank=1, group_id=2, ranks_per_node=2)
        bad_expert_layout = gcs._GroupLayout(bad_moe_group, "moe_sharding")
        with self.assertRaisesRegex(
            RuntimeError,
            r"moe_sharding group has ranks_per_node=2.*"
            r"NCCL_GIN_CONNECTION_RAIL.*ranks_per_node == 1.*"
            r"sharding_configs\.gin_overlap_connection_type='full'",
        ):
            gcs._GroupWindows(
                bad_expert_layout, 4096, 4096, 4096, rail_only=True
            )
        self.assertEqual(bad_moe_group.process_group.dev_comm_calls, [])

    def test_moe_sharding_ranks_per_node_gt_1_allowed_under_full(self):
        self._reset_groups(moe_ranks=(0, 1), moe_rpn=2)
        self.config = sharding_config(gin_overlap_connection_type="full")
        built = gcs.build_grad_comm_scheduler(self.v2_opt())
        self.assertIsInstance(built, RecordingScheduler)
        self.assertEqual(self.world.process_group.dev_comm_calls, [(2, False)])
        self.assertEqual(
            self.moe_group.process_group.dev_comm_calls, [(2, False)]
        )

    def test_rail_validation_uses_communicator_ranks_per_node_not_global_mod(
        self,
    ):
        # Consistent with C++ ValidateGinGroupRailTopology and NCCL ncclTeamRail
        # (which partitions rails by comm_rank % lsa_size rather than
        # global_rank % PADDLE_LOCAL_SIZE), non-uniform global_rank % local_size
        # layouts with uniform communicator ranks_per_node are permitted under
        # rail mode.
        def _check(
            case,
            local_size,
            world_ranks,
            world_rpn,
            moe_ranks=None,
            dense_numel=256,
        ):
            with (
                self.subTest(case),
                mock.patch.dict(os.environ, {"PADDLE_LOCAL_SIZE": local_size}),
            ):
                gcs.scheduler = None
                self.world = FakeGroup(
                    world_ranks, rank=0, group_id=1, ranks_per_node=world_rpn
                )
                moe = (
                    FakeGroup(moe_ranks, rank=0, group_id=2, ranks_per_node=1)
                    if moe_ranks is not None
                    else None
                )
                opt = self.v2_opt(
                    [dense_numel], [64] if moe else [], FakeHcg(self.world, moe)
                )
                self.assertIsInstance(
                    gcs.build_grad_comm_scheduler(opt), RecordingScheduler
                )
                self.assertEqual(
                    self.world.process_group.dev_comm_calls, [(2, True)]
                )
                if moe is not None:
                    self.assertEqual(
                        moe.process_group.dev_comm_calls, [(2, True)]
                    )

        _check("moe rpn=1 different global mod", "2", range(4), 2, [0, 3])
        _check("dense rpn=1 different global mod", "8", range(0, 64, 9), 1)
        _check(
            "dense rpn=3 different global mod",
            "8",
            range(0, 16, 3),
            3,
            dense_numel=240,
        )
        _check("dense rpn=1 rail=2", "8", [2, 10, 18, 26], 1)
        _check("dense rpn=4 rails=(0,2,4,6)", "8", range(0, 16, 2), 4)

    def test_mismatched_gin_settings_across_ranks_raises_before_dev_comm(self):
        # Verifies that differing sharding_configs.gin_overlap_contexts or
        # sharding_configs.gin_overlap_connection_type / per-group rail_only
        # across ranks fails via _all_ranks_same BEFORE any
        # get_or_create_dev_comm() call (preventing NCCL GDAKI allToAll
        # deadlocks and mismatched barrier allocations).
        err_pat = (
            r"GIN communicator settings .* differ between ranks.*"
            r"sharding_configs\.gin_overlap_contexts.*"
            r"sharding_configs\.gin_overlap_connection_type"
        )
        for case, overrides, moe_ranks, moe_rpn, peer_cfgs in (
            (
                "gin_contexts dense",
                {},
                (0, 2),
                1,
                gin_cfg_pair(d_ctx=4, e_ctx=2),
            ),
            (
                "mismatched connection_type rail vs full",
                {},
                (0, 2),
                1,
                gin_cfg_pair(d_conn="full", d_rail=False, e_rail=False),
            ),
            (
                "mismatched connection_type full vs rail with moe rpn=2",
                {"gin_overlap_connection_type": "full"},
                (0, 1),
                2,
                gin_cfg_pair(e_rail=False),
            ),
            ("expert ctx", {}, (0, 2), 1, gin_cfg_pair(e_ctx=4)),
            ("expert rail_only", {}, (0, 2), 1, gin_cfg_pair(e_rail=False)),
        ):
            with self.subTest(case):
                self._reset_groups(moe_ranks=moe_ranks, moe_rpn=moe_rpn)
                self.config = sharding_config(**overrides)
                with (
                    mock.patch.object(
                        gcs.dist,
                        "all_reduce",
                        two_rank_max_all_reduce(peer_cfgs),
                    ),
                    self.assertRaisesRegex(RuntimeError, err_pat),
                ):
                    gcs.build_grad_comm_scheduler(self.v2_opt())
                self._assert_no_dev_comm()
                self.assertIsNone(gcs.scheduler)

        dense_layout = gcs._GroupLayout(
            FakeGroup(range(4), rank=0, group_id=1, ranks_per_node=2),
            "sharding",
        )
        expert_layout = gcs._GroupLayout(
            FakeGroup([0, 2], rank=0, group_id=2, ranks_per_node=1),
            "moe_sharding",
        )
        with mock.patch.object(
            gcs.dist, "all_reduce", two_rank_max_all_reduce(gin_cfg_pair())
        ):
            gcs._check_gin_config_consistent(
                dense_layout, expert_layout, 2, "rail", True, True
            )

        # Dense group consistency check excludes expert_rail_only so
        # heterogeneous moe_sharding subgroups (with different ranks_per_node
        # and therefore different expert_rail_only) do not cause a false
        # mismatch on dense_layout.group; expert group excludes dense-only
        # mesh_shape.
        recorded = []

        def record_all_ranks_same(checks, world):
            recorded.append(list(checks))
            return True

        with mock.patch.object(gcs, "_all_ranks_same", record_all_ranks_same):
            for expert_rail_only in (True, False):
                gcs._check_gin_config_consistent(
                    dense_layout,
                    expert_layout,
                    2,
                    "rail",
                    True,
                    expert_rail_only,
                    inter_algo="mesh2d",
                    mesh_threshold=32,
                    mesh_shape=(2, 4),
                )
        for idx, expert_rail_only in ((0, True), (1, False)):
            self.assertEqual(
                recorded[idx][0],
                ((2, "rail", True, "mesh2d", 32, (2, 4)), dense_layout.group),
            )
            self.assertEqual(
                recorded[idx][1],
                (
                    (2, "rail", expert_rail_only, "mesh2d", 32),
                    expert_layout.group,
                ),
            )

        for case, peer_objs in (
            ("dense_rail_only mismatch", gin_cfg_pair(d_rail=False)),
            ("expert_rail_only mismatch", gin_cfg_pair(e_rail=False)),
        ):
            with (
                self.subTest(case),
                mock.patch.object(
                    gcs.dist, "all_reduce", two_rank_max_all_reduce(peer_objs)
                ),
                self.assertRaisesRegex(RuntimeError, err_pat),
            ):
                gcs._check_gin_config_consistent(
                    dense_layout, expert_layout, 2, "rail", True, True
                )

    def test_invalid_config_raises_before_dev_comm(self):
        for overrides in (
            {"gin_overlap_contexts": 0},
            {"gin_overlap_contexts": -1},
            {"gin_overlap_connection_type": "invalid"},
            {"gin_overlap_inter_algo": "ring"},
            {"gin_overlap_mesh_threshold": 0},
            {"gin_overlap_mesh_threshold": -1},
            {"gin_overlap_mesh_shape": "1x8"},
        ):
            with self.subTest(overrides=overrides):
                self.config = sharding_config(**overrides)
                with self.assertRaises(ValueError):
                    gcs.build_grad_comm_scheduler(self.v2_opt())
                self._assert_no_dev_comm()


class TestShardingConfigs(unittest.TestCase):
    def test_read_from_the_fleet_strategy(self):
        config = sharding_config()
        strategy = SimpleNamespace(hybrid_configs={"sharding_configs": config})
        with mock.patch.object(
            paddle.distributed.fleet.fleet,
            "_user_defined_strategy",
            strategy,
            create=True,
        ):
            self.assertIs(gcs._sharding_configs(), config)


def owned_bucket(nranks=4, **attrs):
    """A bucket built into a RecordingScheduler as bucket 3."""
    grad_storage = paddle.ones([8], dtype="float32")
    fields = {
        "grad_storage": grad_storage,
        "_gin_grad_ptr": grad_storage.data_ptr(),
        "_gin_bucket_index": 3,
        "_gin_scheduler": RecordingScheduler(),
        "_gin_reported": False,
        "_gin_extra_grad_scale": None,
        "_comm_group": FakeGroup(range(nranks)),
    }
    fields.update(attrs)
    return SimpleNamespace(**fields)


class TestStepCalls(unittest.TestCase):
    def test_bucket_ready_scale_follows_the_reduce_op(self):
        for reduce_op, scale in (
            (gcs.dist.ReduceOp.AVG, 0.25),
            (gcs.dist.ReduceOp.SUM, 1.0),
        ):
            with self.subTest(reduce_op=reduce_op):
                b = owned_bucket()
                gcs.bucket_ready(b, reduce_op)
                gcs.bucket_ready(b, reduce_op)  # reported once per step
                self.assertEqual(b._gin_scheduler.ready, [(3, scale)])
                self.assertTrue(b._gin_reported)

    def test_bucket_ready_applies_extra_grad_scale(self):
        for reduce_op, extra_scale, expected in (
            (gcs.dist.ReduceOp.AVG, None, 0.25),
            (gcs.dist.ReduceOp.SUM, None, 1.0),
            (gcs.dist.ReduceOp.AVG, 0.5, 0.125),
            (gcs.dist.ReduceOp.SUM, 0.5, 0.5),
            (gcs.dist.ReduceOp.AVG, 1.0, 0.25),
            (gcs.dist.ReduceOp.SUM, 1, 1.0),
        ):
            with self.subTest(reduce_op=reduce_op, extra_scale=extra_scale):
                b = owned_bucket(_gin_extra_grad_scale=extra_scale)
                gcs.bucket_ready(b, reduce_op)
                self.assertEqual(b._gin_scheduler.ready, [(3, expected)])
                self.assertIsInstance(b._gin_scheduler.ready[0][1], float)
                self.assertTrue(b._gin_reported)

    def test_bucket_ready_raises_when_grad_storage_moved(self):
        for case, grad_storage in (
            ("replaced", paddle.ones([8])),
            ("released", None),
        ):
            with self.subTest(case):
                b = owned_bucket()
                b.grad_storage = grad_storage
                with self.assertRaisesRegex(
                    RuntimeError,
                    "grad_storage of bucket 3 is no longer its send window range",
                ):
                    gcs.bucket_ready(b, gcs.dist.ReduceOp.SUM)

    def test_finish_step_waits_with_the_configured_timeout(self):
        opt = SimpleNamespace(_gin_scheduler=RecordingScheduler())
        with mock.patch.object(
            gcs,
            "_sharding_configs",
            lambda: sharding_config(gin_overlap_timeout=12),
        ):
            gcs.finish_step(opt)
        self.assertEqual(opt._gin_scheduler.finish_timeouts, [12.0])
        self.assertIsInstance(opt._gin_scheduler.finish_timeouts[0], float)


class TestDynamicReleaseOrder(BuildTestCase):
    def _report_order(self, opt, order):
        for idx in order:
            gcs.bucket_ready(opt._gin_buckets[idx], gcs.dist.ReduceOp.AVG)

    def test_order_diff_stats(self):
        self.assertEqual(gcs._order_diff_stats([], []), (0, 0))
        self.assertEqual(gcs._order_diff_stats([0, 1, 2], [0, 1, 2]), (0, 0))
        self.assertEqual(gcs._order_diff_stats([2, 0, 1], [0, 1, 2]), (3, 2))
        self.assertEqual(gcs._order_diff_stats([2, 1, 0], [0, 1, 2]), (2, 3))

    def test_same_step_ring_stats(self):
        # Empty segment (e.g. num_expert == 0) and disabled segment (empty distance)
        self.assertEqual(gcs._same_step_ring_stats([], {}), (0, -1))
        self.assertEqual(gcs._same_step_ring_stats([0, 1, 2], {}), (0, -1))
        # No same-step wrap: every bucket only depends on itself from the previous step
        self.assertEqual(
            gcs._same_step_ring_stats([0, 1, 2], {0: 3, 1: 3, 2: 3}), (0, -1)
        )
        # Single bucket wrapping onto itself across steps (pos=0, d=1 > pos)
        self.assertEqual(gcs._same_step_ring_stats([0], {0: 1}), (0, -1))

        # Big bucket at pos=0 wrapped by tail bucket pos=3 (cross-step d=1),
        # while the only same-step predecessor is pos=3 -> pos=0 (d=3).
        order = [0, 1, 2, 3]
        _, distance = gcs._recv_pool_ring(order, [2048, 1024, 1024, 2048], 4096)
        self.assertEqual(distance, {0: 1, 1: 4, 2: 4, 3: 3})
        self.assertEqual(gcs._same_step_ring_stats(order, distance), (1, 3))

        # Cross-step tail wrap covering both pos=0 (d=1) and pos=1 (d=2);
        # only pos=3 -> pos=1 (d=2) is a same-step predecessor.
        _, distance_two = gcs._recv_pool_ring(
            order, [1024, 1024, 1024, 2048], 4096
        )
        self.assertEqual(distance_two, {0: 1, 1: 2, 2: 4, 3: 2})
        self.assertEqual(gcs._same_step_ring_stats(order, distance_two), (1, 2))

        # Zero-byte slot omitted from distance is safely ignored.
        _, distance_skip = gcs._recv_pool_ring([0, 1, 2], [2048, 0, 2048], 3072)
        self.assertEqual(distance_skip, {0: 1, 2: 2})
        self.assertEqual(
            gcs._same_step_ring_stats([0, 1, 2], distance_skip), (1, 2)
        )

    def test_step1_different_order_reconfigures_once_and_clears_recorder(self):
        opt = self.v2_opt()
        built = gcs.build_grad_comm_scheduler(opt)
        # Initial orders: dense [2, 0, 1], expert [4, 3] (kind indices [1, 0])
        self.assertEqual(built.kwargs["dense_order"], [2, 0, 1])
        self.assertEqual(built.kwargs["expert_order"], [4, 3])
        # Step 1 completes in reversed order for both dense and expert
        self._report_order(opt, [0, 1, 2, 3, 4])
        with mock.patch.object(gcs, "logger") as mock_logger:
            gcs.finish_step(opt)
        # Non-zero world rank does not emit the rank-0 reconfiguration log
        mock_logger.info.assert_not_called()

        self.assertEqual(len(built.reconfigured), 1)
        reconf = built.reconfigured[0]
        self.assertEqual(reconf["dense_order"], [0, 1, 2])
        self.assertEqual(reconf["expert_order"], [3, 4])
        new_layout = opt._gin_scheduler_state[0]
        self.assertEqual(new_layout.dense_order, [0, 1, 2])
        self.assertEqual(new_layout.expert_order, [0, 1])
        self.assertEqual(reconf["buckets"], new_layout.bucket_table())
        self.assertIsNone(opt._gin_dynamic_order_state)
        for b in opt._gin_buckets:
            self.assertIsNone(b._gin_order_recorder)

        # Step 2 does not reconfigure again
        for b in opt._gin_buckets:
            b._gin_reported = False
        self._report_order(opt, [2, 1, 0, 4, 3])
        gcs.finish_step(opt)
        self.assertEqual(len(built.reconfigured), 1)

    def test_rank0_logs_reconfigure_summary_and_matching_skip(self):
        self.world = FakeGroup(range(4), rank=0, group_id=1, ranks_per_node=2)
        self.moe_group = FakeGroup([0, 2], rank=0, group_id=2, ranks_per_node=1)

        opt = self.v2_opt()
        gcs.build_grad_comm_scheduler(opt)
        self._report_order(opt, [0, 1, 2, 3, 4])
        with mock.patch.object(gcs, "logger") as mock_logger:
            gcs.finish_step(opt)
        mock_logger.info.assert_called_once()
        msg = mock_logger.info.call_args[0][0]
        self.assertIn("release order reconfigured after Step 1", msg)
        self.assertIn("dense moved=3/3 inversions_fixed=2", msg)
        self.assertIn("expert moved=2/2 inversions_fixed=1", msg)
        self.assertIn(
            "same-step predecessors (intra/inter/expert): 2/2/0 -> 1/1/0", msg
        )
        self.assertIn(
            "same-step min ring depths (intra/inter/expert): 1/1/-1 -> 1/1/-1",
            msg,
        )

        # Matching initial order logs skip on world.rank == 0
        gcs.scheduler = None
        opt2 = self.v2_opt()
        built2 = gcs.build_grad_comm_scheduler(opt2)
        self._report_order(opt2, [2, 0, 1, 4, 3])
        with mock.patch.object(gcs, "logger") as mock_logger:
            gcs.finish_step(opt2)
        self.assertEqual(built2.reconfigured, [])
        mock_logger.info.assert_called_once()
        self.assertIn("skipping reconfigure", mock_logger.info.call_args[0][0])

    def test_step1_matching_order_skips_reconfigure(self):
        opt = self.v2_opt()
        built = gcs.build_grad_comm_scheduler(opt)
        self._report_order(opt, [2, 0, 1, 4, 3])
        gcs.finish_step(opt)
        self.assertEqual(built.reconfigured, [])
        self.assertIsNone(opt._gin_dynamic_order_state)
        for b in opt._gin_buckets:
            self.assertIsNone(b._gin_order_recorder)

    def test_step1_incomplete_order_raises(self):
        opt = self.v2_opt()
        built = gcs.build_grad_comm_scheduler(opt)
        self._report_order(opt, [0, 1, 3])
        with self.assertRaisesRegex(RuntimeError, "not a valid permutation"):
            gcs.finish_step(opt)
        self.assertEqual(built.reconfigured, [])
        self.assertIsNone(opt._gin_dynamic_order_state)
        self.assertEqual(opt._gin_scheduler_state[0].dense_order, [2, 0, 1])
        self.assertEqual(opt._gin_scheduler_state[0].expert_order, [1, 0])

    def test_step1_non_permutation_broadcast_raises(self):
        for bad_kind in ("dense", "expert"):
            with self.subTest(bad_kind=bad_kind):
                gcs.scheduler = None
                opt = self.v2_opt()
                built = gcs.build_grad_comm_scheduler(opt)
                self._report_order(opt, [0, 1, 2, 3, 4])

                def dup(payload, src=0, group=None, kind=bad_kind):
                    if kind == "dense" and group is self.world:
                        payload[0] = [0, 0, 1]
                    elif kind == "expert" and group is self.moe_group:
                        payload[0] = [0, 0]

                with (
                    mock.patch.object(gcs.dist, "broadcast_object_list", dup),
                    self.assertRaisesRegex(
                        RuntimeError, "not a valid permutation"
                    ),
                ):
                    gcs.finish_step(opt)
                self.assertEqual(built.reconfigured, [])

    def test_rank0_order_is_broadcast_per_group_and_barriers_match(self):
        # Distinct world and moe_group rank-0s (e.g. moe_group spanning TP ranks)
        self.world = FakeGroup(
            [4, 5, 6, 7], rank=1, group_id=1, ranks_per_node=2
        )
        self.moe_group = FakeGroup([0, 4], rank=1, group_id=2, ranks_per_node=1)
        opt = self.v2_opt()
        built = gcs.build_grad_comm_scheduler(opt)
        self._report_order(opt, [1, 2, 0, 3, 4])
        broadcast_calls = []
        barrier_calls = []

        def fake_broadcast(payload, src=0, group=None):
            broadcast_calls.append((src, group))
            if group is self.world:
                payload[0] = [0, 2, 1]
            elif group is self.moe_group:
                payload[0] = [0, 1]

        with (
            mock.patch.object(
                gcs.dist, "broadcast_object_list", fake_broadcast
            ),
            mock.patch.object(
                gcs.dist,
                "barrier",
                lambda group=None: barrier_calls.append(group),
            ),
        ):
            gcs.finish_step(opt)
        self.assertEqual(
            broadcast_calls,
            [
                (self.world.ranks[0], self.world),
                (self.moe_group.ranks[0], self.moe_group),
            ],
        )
        self.assertEqual(barrier_calls, [self.world, self.moe_group])
        self.assertEqual(len(built.reconfigured), 1)
        self.assertEqual(built.reconfigured[0]["dense_order"], [0, 2, 1])
        self.assertEqual(built.reconfigured[0]["expert_order"], [3, 4])

    def test_barrier_runs_only_for_changed_group(self):
        cases = (
            ("dense only changed", [0, 1, 2, 4, 3], [self.world]),
            ("expert only changed", [2, 0, 1, 3, 4], [self.moe_group]),
        )
        for case, observed, expected_barriers in cases:
            with self.subTest(case):
                gcs.scheduler = None
                opt = self.v2_opt()
                built = gcs.build_grad_comm_scheduler(opt)
                self._report_order(opt, observed)
                barriers = []
                with mock.patch.object(
                    gcs.dist,
                    "barrier",
                    lambda group=None: barriers.append(group),
                ):
                    gcs.finish_step(opt)
                self.assertEqual(barriers, expected_barriers)
                self.assertEqual(len(built.reconfigured), 1)

    def test_dense_only_reconfigure_without_expert_group(self):
        self.world = FakeGroup(range(4), rank=0, group_id=1, ranks_per_node=2)
        opt = self.v2_opt(expert_numels=[], hcg=FakeHcg(self.world))
        built = gcs.build_grad_comm_scheduler(opt)
        self._report_order(opt, [0, 1, 2])
        with mock.patch.object(gcs, "logger") as mock_logger:
            gcs.finish_step(opt)
        self.assertEqual(len(built.reconfigured), 1)
        self.assertEqual(built.reconfigured[0]["dense_order"], [0, 1, 2])
        self.assertEqual(built.reconfigured[0]["expert_order"], [])
        self.assertIsNone(opt._gin_scheduler_state[2])
        mock_logger.info.assert_called_once()
        msg = mock_logger.info.call_args[0][0]
        self.assertIn("expert moved=0/0", msg)
        self.assertIn(
            "same-step predecessors (intra/inter/expert): 2/2/0 -> 1/1/0", msg
        )
        self.assertIn(
            "same-step min ring depths (intra/inter/expert): 1/1/-1 -> 1/1/-1",
            msg,
        )

    def test_reconfigure_log_excludes_cross_step_wrap_from_same_step_stats(
        self,
    ):
        self.world = FakeGroup(range(4), rank=0, group_id=1, ranks_per_node=2)
        self.moe_group = FakeGroup([0, 1], rank=0, group_id=2, ranks_per_node=2)

        # 4 dense buckets with slots [2048, 1024, 1024, 2048] B in 4096 B intra/inter segments.
        # Initial order [0, 3, 1, 2] -> same-step count=2, min_depth=2.
        # Step-1 order [0, 1, 2, 3]: bucket 0 (pos=0) has cross-step d=1 from tail bucket 3,
        # while the only same-step predecessor is bucket 3 (pos=3) -> bucket 0 (d=3).
        dense_buckets = [
            bucket(
                [param(f"dense{i}")],
                self.world,
                grad_storage=numbered_grad_storage(n),
            )
            for i, n in enumerate([1024, 512, 512, 1024])
        ]
        expert_buckets = [
            bucket(
                [expert_param(f"expert{i}")],
                self.moe_group,
                grad_storage=numbered_grad_storage(n),
            )
            for i, n in enumerate(EXPERT_NUMELS)
        ]
        opt = DygraphShardingOptimizerV2.__new__(DygraphShardingOptimizerV2)
        opt._inner_opt = SimpleNamespace()
        opt._hcg = FakeHcg(self.world, self.moe_group)
        opt._comm_buffer_list = dense_buckets + expert_buckets
        opt._parameter_list = [
            dense_buckets[2]._params[0],
            dense_buckets[1]._params[0],
            dense_buckets[3]._params[0],
            dense_buckets[0]._params[0],
            expert_buckets[0]._params[0],
            expert_buckets[1]._params[0],
        ]
        opt._create_backward_hook = lambda b, p, use_comm: (
            "hook",
            b,
            p.name,
            use_comm,
        )

        with mock.patch.object(gcs, "logger") as init_logger:
            gcs.build_grad_comm_scheduler(opt)
        init_logger.info.assert_called_once()
        init_msg = init_logger.info.call_args[0][0]
        self.assertIn("[gin_overlap] init:", init_msg)
        self.assertIn(
            "predecessors in the same step: intra-node 2 / inter-node 2 / expert 0",
            init_msg,
        )
        self.assertEqual(opt._gin_scheduler_state[0].dense_order, [0, 3, 1, 2])
        self._report_order(opt, [0, 1, 2, 3, 4, 5])
        with mock.patch.object(gcs, "logger") as mock_logger:
            gcs.finish_step(opt)

        new_layout = opt._gin_scheduler_state[0]
        self.assertEqual(new_layout.dense_order, [0, 1, 2, 3])
        # Verify cross-step d=1 at pos=0 is present in ring distances, yet excluded from same-step stats
        self.assertEqual(new_layout.distance[0], {0: 1, 1: 4, 2: 4, 3: 3})
        self.assertEqual(new_layout.distance[1], {0: 1, 1: 4, 2: 4, 3: 3})
        mock_logger.info.assert_called_once()
        msg = mock_logger.info.call_args[0][0]
        self.assertIn(
            "same-step predecessors (intra/inter/expert): 2/2/0 -> 1/1/0", msg
        )
        self.assertIn(
            "same-step min ring depths (intra/inter/expert): 2/2/-1 -> 3/3/-1",
            msg,
        )

        # Boundary: no same-step predecessors in any segment and empty expert segment (num_expert=0)
        gcs.scheduler = None
        opt_no_wrap = self.v2_opt(
            dense_numels=[512, 512, 512],
            expert_numels=[],
            hcg=FakeHcg(self.world),
        )
        gcs.build_grad_comm_scheduler(opt_no_wrap)
        self._report_order(opt_no_wrap, [0, 1, 2])
        with mock.patch.object(gcs, "logger") as mock_logger:
            gcs.finish_step(opt_no_wrap)
        mock_logger.info.assert_called_once()
        msg_no_wrap = mock_logger.info.call_args[0][0]
        self.assertIn(
            "same-step predecessors (intra/inter/expert): 0/0/0 -> 0/0/0",
            msg_no_wrap,
        )
        self.assertIn(
            "same-step min ring depths (intra/inter/expert): -1/-1/-1 -> -1/-1/-1",
            msg_no_wrap,
        )

    def test_reconfigure_recomputes_recv_pool_ring_on_small_pool(self):
        # Small intra/inter pool where order changes ring offsets and depths
        self.config = sharding_config(
            gin_overlap_dense_recv_pool_gb=gib(4096 + 4096),
            gin_overlap_expert_recv_pool_gb=gib(4096),
        )
        opt = self.v2_opt(
            dense_numels=[256, 1024, 512], expert_numels=[128, 256]
        )
        built = gcs.build_grad_comm_scheduler(opt)
        old_table = built.kwargs["buckets"]
        self._report_order(opt, [0, 1, 2, 3, 4])
        gcs.finish_step(opt)
        self.assertEqual(len(built.reconfigured), 1)
        new_table = built.reconfigured[0]["buckets"]
        new_layout = opt._gin_scheduler_state[0]
        self.assertEqual(new_table, new_layout.bucket_table())
        self.assertNotEqual(new_table, old_table)
        # Immutable fields (kind, send_offset, signal_offset, shard_numel, arrive_offset) stay identical
        for old_row, new_row in zip(old_table, new_table):
            self.assertEqual(old_row[:5], new_row[:5])


def param_storage_bucket(
    name,
    group,
    numel,
    dtype="float32",
    act=HOOK_ACTION.REDUCE_SCATTER,
    frozen=False,
):
    b = bucket([param(name)], group, act=act, frozen=frozen)
    b.param_storage = paddle.arange(numel).astype(dtype)
    return b


class TestFusedAllGather(unittest.TestCase):
    """The fake all_gather puts this rank's shards + 1000 x r in row r, so after the gather the part of rank r of
    each bucket must be this rank's part + 1000 x r."""

    def setUp(self):
        # 2 ranks, this process is rank 1
        self.group = FakeGroup([0, 1], rank=1, group_id=1)

    def assert_gathered(self, b, original):
        part = original.shape[0] // 2
        own = original[part:]
        for src_rank in range(2):
            expected = (own + 1000.0 * src_rank).tolist()
            self.assertEqual(
                b.param_storage.numpy()[
                    src_rank * part : (src_rank + 1) * part
                ].tolist(),
                expected,
            )

    def test_batches_by_size_group_and_dtype(self):
        # fp32: a big bucket is 100000 elements = 400 KB, so two fit in a 1 MiB batch; the oversized one (2.4 MB)
        # gets a batch of its own
        big = [
            param_storage_bucket(f"big{i}", self.group, 100000)
            for i in range(3)
        ]
        oversized = param_storage_bucket("oversized", self.group, 600000)
        half = param_storage_bucket("half", self.group, 8, dtype="float16")
        other_group = FakeGroup([0, 1], rank=1, group_id=2)
        elsewhere = param_storage_bucket("elsewhere", other_group, 6)
        skipped = [
            param_storage_bucket("frozen", self.group, 4, frozen=True),
            param_storage_bucket(
                "reduce", self.group, 4, act=HOOK_ACTION.REDUCE
            ),
            param_storage_bucket("one_rank", FakeGroup([0], group_id=3), 4),
        ]
        buckets = [*big, oversized, half, elsewhere, *skipped]
        originals = {
            b._params[0].name: b.param_storage.numpy().copy() for b in buckets
        }
        tensor_fusion_helper.fused_all_gather(buckets, fuse_mb=1)
        # numel of each send (this rank's half of each bucket): [big0 + big1], [big2], [oversized] in fp32, [half]
        # in fp16, [elsewhere] in the other group
        self.assertEqual(
            self.group.process_group.gathered_numels, [100000, 50000, 300000, 4]
        )
        self.assertEqual(other_group.process_group.gathered_numels, [3])
        for b in [*big, oversized, half, elsewhere]:
            with self.subTest(b._params[0].name):
                self.assert_gathered(b, originals[b._params[0].name])
        for b in skipped:
            self.assertEqual(
                b.param_storage.numpy().tolist(),
                originals[b._params[0].name].tolist(),
            )

    def test_empty_part_is_skipped(self):
        empty = param_storage_bucket("empty", self.group, 0)
        filled = param_storage_bucket("filled", self.group, 4)
        tensor_fusion_helper._all_gather_chunk(
            [empty, filled], self.group, 2, 1
        )
        self.assertEqual(
            filled.param_storage.numpy().tolist(), [2, 3, 1002, 1003]
        )

    def test_scatter_back_matches_per_part_copies(self):
        """4 ranks, buckets of different part sizes with an empty one in the middle, in fp32 / bf16 / fp16: after one
        fused batch every param_storage holds, bit for bit, what copying each rank's part of each bucket out of the
        gathered buffer one by one gives."""
        nranks, rank = 4, 2
        part_numels = [5, 0, 1, 12, 3]
        for dtype in ("float32", "bfloat16", "float16"):
            with self.subTest(dtype):
                group = FakeGroup(range(nranks), rank=rank)
                buckets = [
                    param_storage_bucket(f"b{i}", group, nranks * part_numel, dtype)
                    for i, part_numel in enumerate(part_numels)
                ]  # fmt: skip
                # the batch this rank sends, as the fake all_gather sees it; rank r's row is the same + 1000 x r
                send = paddle.concat(
                    [
                        b.param_storage._slice(part_numel * rank, part_numel * (rank + 1))
                        for b, part_numel in zip(buckets, part_numels)
                        if part_numel
                    ]
                )  # fmt: skip
                expected, column = [], 0
                for part_numel in part_numels:
                    per_part = paddle.zeros([nranks * part_numel], dtype)
                    for src_rank in range(nranks if part_numel else 0):
                        per_part._slice(
                            src_rank * part_numel, (src_rank + 1) * part_numel
                        ).copy_(
                            (send + 1000.0 * src_rank)._slice(column, column + part_numel),
                            False,
                        )  # fmt: skip
                    expected.append(per_part)
                    column += part_numel
                tensor_fusion_helper._all_gather_chunk(buckets, group, nranks, rank)  # fmt: skip
                self.assertEqual(group.process_group.gathered_numels, [sum(part_numels)])  # fmt: skip
                for b, per_part, part_numel in zip(buckets, expected, part_numels):  # fmt: skip
                    self.assertEqual(b.param_storage.dtype, per_part.dtype)
                    if part_numel:
                        self.assertEqual(b.param_storage._md5sum(), per_part._md5sum())  # fmt: skip

    def test_size_not_a_multiple_of_the_group_raises(self):
        odd = param_storage_bucket("odd", self.group, 5)
        with self.assertRaisesRegex(
            RuntimeError,
            "bucket of odd has 5 elements, not a multiple of the group size 2",
        ):
            tensor_fusion_helper.fused_all_gather([odd], fuse_mb=1)


class CallLog(list):
    """Shared list of the calls of several fakes, in order."""

    def recorder(self, name):
        return lambda *args, **kwargs: self.append(name)


def logged_buffer(calls, name, dst=0):
    return SimpleNamespace(
        _dst=dst,
        _comm_grads=calls.recorder(f"{name}.comm"),
        scale_grads=calls.recorder(f"{name}.scale"),
        apply_extra_grad_scale=calls.recorder(f"{name}.extra_scale"),
        sync_params=calls.recorder(f"{name}.sync"),
    )


def real_bucket(group, frozen=False, **kwargs):
    """A real REDUCE_SCATTER FusedCommBuffer of a Linear(4, 4) over a fake group (building it communicates nothing);
    frozen = all parameters stop_gradient after the bucket is built.
    __current_device_type__ is pinned to "gpu" because the alignment table of tensor_fusion_helper has no CPU entry
    (CPU-only builds)."""
    linear = paddle.nn.Linear(4, 4)
    for p in linear.parameters():
        p.main_grad = None
    with mock.patch.object(
        tensor_fusion_helper, "__current_device_type__", "gpu"
    ):
        b = FusedCommBuffer(
            id=0,
            params=linear.parameters(),
            comm_group=group,
            act=HOOK_ACTION.REDUCE_SCATTER,
            use_main_grad=True,
            **kwargs,
        )
    for p in linear.parameters():
        p.stop_gradient = frozen
    return b


class TestFusedCommBufferGinBranch(unittest.TestCase):
    def gin_bucket(self, frozen=False, **kwargs):
        b = real_bucket(FakeGroup(range(4)), frozen, **kwargs)
        self.assertIsNone(b._gin_scheduler)
        self.assertFalse(b._gin_reported)
        self.assertIsNone(b._gin_extra_grad_scale)
        self.assertIsNone(b._post_extra_grad_scale)
        self.assertIsNone(b._post_extra_param_scales)
        b.grad_storage.fill_(1.0)
        b._gin_scheduler, b._gin_bucket_index, b._gin_grad_ptr = (
            RecordingScheduler(),
            3,
            b.grad_storage.data_ptr(),
        )
        return b

    def test_comm_grads_reports_to_the_scheduler(self):
        cases = (
            ("AVG", {"use_reduce_avg": True}, 0.25),
            ("SUM", {}, 1.0),
            # the gin branch comes before the in-place pre-scaling of the collective path
            ("SUM, scale before comm", {"scale_after_comm": False}, 1.0),
        )  # fmt: skip
        for case, kwargs, scale in cases:
            with self.subTest(case):
                b = self.gin_bucket(**kwargs)
                b._comm_grads()
                b._comm_grads()
                self.assertEqual(b._gin_scheduler.ready, [(3, scale)])
                self.assertIsNone(b._task)
                self.assertTrue(bool(paddle.all(b.grad_storage == 1.0)))

    def test_comm_grads_of_a_frozen_bucket_does_nothing(self):
        b = self.gin_bucket(frozen=True)
        b._comm_grads()
        self.assertEqual(b._gin_scheduler.ready, [])

    def test_scale_grads_after_the_step(self):
        cases = (
            ("SUM, scale after comm", {}, False, 0.25),
            ("AVG", {"use_reduce_avg": True}, False, 1.0),
            ("SUM, scaled before comm", {"scale_after_comm": False}, False, 1.0),
            ("frozen", {}, True, 1.0),
        )  # fmt: skip
        for case, kwargs, frozen, value in cases:
            with self.subTest(case):
                b = self.gin_bucket(frozen, **kwargs)
                b._gin_reported, b._params_checked_in = True, 2
                b.scale_grads()
                self.assertTrue(bool(paddle.all(b.grad_storage == value)))
                self.assertFalse(b._gin_reported)
                self.assertEqual(b._params_checked_in, 0)


class TestFusedAllGatherMatchesSyncParams(unittest.TestCase):
    def test_same_param_storage_as_sync_params(self):
        """Real buckets of a 4-rank group (this process is rank 2): the fused all_gather leaves every param_storage
        exactly as sync_params of each bucket does."""

        def buckets():
            group = FakeGroup(range(4), rank=2)
            pair = [real_bucket(group) for _ in range(2)]
            for offset, b in enumerate(pair):
                numel = b.param_storage._numel()
                b.param_storage.copy_(paddle.arange(numel, dtype="float32") + 100.0 * offset, False)  # fmt: skip
            return pair

        per_bucket, fused = buckets(), buckets()
        for b in per_bucket:
            b.sync_params()
        tensor_fusion_helper.fused_all_gather(fused, fuse_mb=1)
        for b_sync, b_fused in zip(per_bucket, fused):
            self.assertEqual(b_sync.param_storage.numpy().tolist(), b_fused.param_storage.numpy().tolist())  # fmt: skip


class TestShardingOptimizerGinBranches(unittest.TestCase):
    """reduce_gradients / _sharding_sync_parameters / rebuild of the sharding optimizers, called on fake optimizers;
    finish_step and fused_all_gather are recorded. param_allgather_fuse_mb > 0 fuses the parameter all_gather with or
    without gin_overlap; 0 keeps sync_params per bucket."""

    def record_fused_all_gather(self, buckets, fuse_mb):
        self.calls.append(("fused_all_gather", len(buckets), fuse_mb))

    def setUp(self):
        self.calls = CallLog()
        for patcher in (
            mock.patch.object(gcs, "finish_step", lambda opt: self.calls.append("finish_step")),
            mock.patch.object(dygraph_sharding_optimizer, "fused_all_gather", self.record_fused_all_gather),
            mock.patch.object(muon_sharding_optimizer, "fused_all_gather", self.record_fused_all_gather),
            mock.patch.object(mixed_sharding_optimizer, "fused_all_gather", self.record_fused_all_gather),
        ):  # fmt: skip
            patcher.start()
            self.addCleanup(patcher.stop)

    def v2(self, gin, comm_overlap=False, fuse_mb=0.0):
        return SimpleNamespace(
            _comm_buffer_list=[logged_buffer(self.calls, "b0"), logged_buffer(self.calls, "b1")],
            sd_release_grads=False,
            _enable_timer=False,
            _all_gather_overlap_forward=False,
            comm_overlap=comm_overlap,
            _gin_scheduler=RecordingScheduler() if gin else None,
            _param_allgather_fuse_mb=fuse_mb,
        )  # fmt: skip

    def muon_or_mixed(self, gin, fuse_mb=0.0):
        """MuonShardingOptimizer and MixedShardingOptimizer read the same attributes: 2D buckets, 1D buckets, and
        nothing else on the gin_overlap path, so falling through it raises AttributeError on _use_fuse_gradients."""
        return SimpleNamespace(
            _fsdp_module_context=None,
            _global_rank=0,
            comm_buffer_2d=[
                logged_buffer(self.calls, "2d", dst=0),
                logged_buffer(self.calls, "2d_other", dst=1),
            ],
            _comm_buffer_list=[logged_buffer(self.calls, "1d")],
            _gin_scheduler=RecordingScheduler() if gin else None,
            _param_allgather_fuse_mb=fuse_mb,
            _hcg=SimpleNamespace(get_sharding_parallel_group=lambda: None),
            _rank2params_2d_by_color={},
            _color_to_group_info={},
            use_group_call_opt=False,
        )

    def test_v2_reduce_gradients(self):
        cases = (
            (
                "gin",
                True,
                False,
                [
                    "b0.comm",
                    "b1.comm",
                    "finish_step",
                    "b0.scale",
                    "b1.scale",
                    "b0.extra_scale",
                    "b1.extra_scale",
                ],
            ),
            ("collective", False, False, ["b0.comm", "b0.scale", "b1.comm", "b1.scale"]),
            ("collective with comm_overlap", False, True, ["b0.scale", "b1.scale"]),
        )  # fmt: skip
        for case, gin, comm_overlap, expected in cases:
            with self.subTest(case):
                self.calls.clear()
                DygraphShardingOptimizerV2.reduce_gradients(
                    self.v2(gin, comm_overlap), [], None
                )
                self.assertEqual(self.calls, expected)

    # (case, gin on, param_allgather_fuse_mb, fused): fused whenever the size is positive, with or without gin; the
    # default 0 keeps the per-bucket sync_params of the original code
    SYNC_CASES = (
        ("gin, fuse_mb unset", True, 0.0, False),
        ("gin, fuse_mb 2048", True, 2048.0, True),
        ("no gin, fuse_mb 2048", False, 2048.0, True),
        ("no gin, fuse_mb unset", False, 0.0, False),
    )

    def test_v2_sync_parameters(self):
        for case, gin, fuse_mb, fused in self.SYNC_CASES:
            with self.subTest(case):
                self.calls.clear()
                DygraphShardingOptimizerV2._sharding_sync_parameters(
                    self.v2(gin, fuse_mb=fuse_mb)
                )
                expected = [("fused_all_gather", 2, fuse_mb)] if fused else ["b0.sync", "b1.sync"]  # fmt: skip
                self.assertEqual(self.calls, expected)

    def test_v2_rebuild_is_refused(self):
        with self.assertRaisesRegex(
            RuntimeError, "does not support DygraphShardingOptimizerV2.rebuild"
        ):
            DygraphShardingOptimizerV2.rebuild(self.v2(gin=True))

    # the two optimizers with 1D and 2D buckets: the same gin_overlap branches, read through the same attributes
    OPTIMIZERS_1D_2D = (MuonShardingOptimizer, MixedShardingOptimizer)

    def test_1d_2d_reduce_gradients(self):
        for optimizer in self.OPTIMIZERS_1D_2D:
            with self.subTest(optimizer.__name__):
                self.calls.clear()
                optimizer.reduce_gradients(
                    self.muon_or_mixed(gin=True), [], None
                )
                self.assertEqual(
                    self.calls,
                    [
                        "2d.comm",
                        "2d_other.comm",
                        "1d.comm",
                        "finish_step",
                        "2d.scale",
                        "2d_other.scale",
                        "1d.scale",
                        "2d.extra_scale",
                        "1d.extra_scale",
                    ],
                )

    def test_1d_2d_sync_parameters(self):
        for optimizer in self.OPTIMIZERS_1D_2D:
            for case, gin, fuse_mb, fused in self.SYNC_CASES:
                with self.subTest(f"{optimizer.__name__}: {case}"):
                    self.calls.clear()
                    optimizer._sharding_sync_parameters(
                        self.muon_or_mixed(gin, fuse_mb=fuse_mb)
                    )
                    expected = [("fused_all_gather", 1, fuse_mb)] if fused else ["1d.sync"]  # fmt: skip
                    self.assertEqual(self.calls, expected)


class OwnerPartitioner:
    """The state the Muon / Mixed 2D partitioners read (see test_muon_2d_partition.py), with
    muon_owner_partition_mb. The partitioners are called unbound, on the optimizer class under test."""

    def __init__(self, comm_buffer_size_MB, owner_partition_mb):
        self.comm_buffer_size_MB = comm_buffer_size_MB
        self._owner_partition_mb = owner_partition_mb
        self._global_rank = 1


class TestOwnerPartitionSize(unittest.TestCase):
    """muon_owner_partition_mb > 0 replaces comm_buffer_size_MB as the MB per owner of the 2D
    partition; unset (None, or the default 0) keeps comm_buffer_size_MB as in the original code. Eight 1 MiB fp32
    parameters (8 MiB) may spread over int(8 / MB per owner) + 1 ranks: 9 with 1 MB (so each of the 8 parameters gets
    its own owner) and 3 with 4 MB. MuonShardingOptimizer and MixedShardingOptimizer have the same two
    partitioners."""

    PARAMS = [
        SimpleNamespace(name=f"w{i}", shape=[512, 512], dtype="float32")
        for i in range(8)
    ]

    def owners(self, optimizer, comm_buffer_size_MB, owner_partition_mb):
        state = OwnerPartitioner(comm_buffer_size_MB, owner_partition_mb)
        legacy = optimizer._partition_2d_parameters(state, self.PARAMS, 16)
        group_key = (None, tuple(range(16)))
        balanced = optimizer._partition_2d_parameters_machine_balanced(
            state,
            {group_key: [(p.name, 512 * 512, p.dtype, 4) for p in self.PARAMS]},
            dict.fromkeys(range(16), "host0"),
        )[group_key]
        return [
            sum(1 for names in mapping.values() if names)
            for mapping in (legacy, balanced)
        ]

    def test_owner_count(self):
        for optimizer in (MuonShardingOptimizer, MixedShardingOptimizer):
            for comm_buffer_size_MB, owner_partition_mb, owner_count in (
                (1, None, 8),
                (1, 0, 8),
                (1, 4, 3),
                (4, None, 3),
                (4, 0, 3),
                (4, 1, 8),
            ):
                with self.subTest(
                    optimizer=optimizer.__name__,
                    comm_buffer_size_MB=comm_buffer_size_MB,
                    owner_partition_mb=owner_partition_mb,
                ):
                    self.assertEqual(
                        self.owners(
                            optimizer, comm_buffer_size_MB, owner_partition_mb
                        ),
                        [owner_count] * 2,
                    )


class TestHybridParallelOptimizerChoice(unittest.TestCase):
    def test_gin_overlap_needs_split_param_or_muon(self):
        hcg = SimpleNamespace(get_sharding_parallel_world_size=lambda: 2)
        sharding_configs = SimpleNamespace(split_param=False, gin_overlap=True)
        strategy = SimpleNamespace(
            hybrid_configs={"sharding_configs": sharding_configs}
        )
        with self.assertRaisesRegex(
            ValueError,
            "gin_overlap supports sharding stage1 .* got DygraphShardingOptimizer$",
        ):
            HybridParallelOptimizer(SimpleNamespace(), hcg, strategy)


class TestExtraGradScale(unittest.TestCase):
    """FusedCommBuffer.configure_extra_grad_scale / apply_extra_grad_scale and
    the three sharding optimizers' set_extra_grad_scale."""

    def _reduce_bucket(self, group, dst, frozen=False):
        b = real_bucket(group, frozen=frozen)
        b._act = HOOK_ACTION.REDUCE
        b._dst = dst
        del b._sharding_param_grad_view
        return b

    def _mark_gin(self, b):
        b._gin_scheduler = RecordingScheduler()
        b._gin_bucket_index = 2
        b._gin_grad_ptr = b.grad_storage.data_ptr()
        return b

    def test_pure_gin_bucket_folds_into_final_sum_and_skips_tail(self):
        b = self._mark_gin(
            real_bucket(FakeGroup(range(4), rank=1), use_reduce_avg=True)
        )
        b.grad_storage.fill_(2.0)
        scales = {p.name: 4.0 for p in b._params}

        handled = b.configure_extra_grad_scale(scales)
        self.assertEqual(handled, {p.name for p in b._params})
        self.assertEqual(b._gin_extra_grad_scale, 4.0)
        self.assertIsNone(b._post_extra_grad_scale)
        self.assertIsNone(b._post_extra_param_scales)

        # bucket_ready passes (extra_scale / nranks) = 4.0 / 4 = 1.0 to FINAL_SUM
        b._comm_grads()
        self.assertEqual(b._gin_scheduler.ready, [(2, 1.0)])

        # apply_extra_grad_scale is a no-op for pure GIN buckets
        b.apply_extra_grad_scale()
        self.assertTrue(bool(paddle.all(b.grad_storage == 2.0)))

    def test_mixed_gin_bucket_keeps_none_and_scales_local_shard_in_tail(self):
        # Two params in one REDUCE_SCATTER bucket with different coeffs.
        group = FakeGroup(range(4), rank=0)
        b = self._mark_gin(real_bucket(group, use_reduce_avg=True))
        b.grad_storage.fill_(3.0)
        p0, p1 = b._params
        scales = {p0.name: 4.0, p1.name: 1.0}

        handled = b.configure_extra_grad_scale(scales)
        self.assertEqual(handled, {p0.name, p1.name})
        self.assertIsNone(b._gin_extra_grad_scale)
        self.assertIsNone(b._post_extra_grad_scale)
        self.assertEqual(len(b._post_extra_param_scales), 1)
        self.assertIs(b._post_extra_param_scales[0][0], p0)
        self.assertEqual(b._post_extra_param_scales[0][1], 4.0)

        # bucket_ready treats None as 1.0 -> 1.0 / 4 = 0.25
        b._comm_grads()
        self.assertEqual(b._gin_scheduler.ready, [(2, 0.25)])

        # apply_extra_grad_scale scales only this rank's _slice_grad for p0
        b.apply_extra_grad_scale()
        v0 = b._sharding_param_grad_view[p0.name]
        v1 = b._sharding_param_grad_view[p1.name]
        if v0._slice_grad is not None:
            self.assertTrue(bool(paddle.all(v0._slice_grad == 12.0)))
        if v1._slice_grad is not None:
            self.assertTrue(bool(paddle.all(v1._slice_grad == 3.0)))

        # Non-local shards in grad_storage are untouched
        shard_size = b.grad_storage._numel() // group.nranks
        self.assertTrue(
            bool(
                paddle.all(
                    b.grad_storage._slice(shard_size, b.grad_storage._numel())
                    == 3.0
                )
            )
        )

    def test_uniform_fallback_reduce_scatter_scales_only_local_shard(self):
        group = FakeGroup(range(4), rank=2)
        b = real_bucket(group)
        b.grad_storage.fill_(5.0)
        scales = {p.name: 0.5 for p in b._params}

        handled = b.configure_extra_grad_scale(scales)
        self.assertEqual(handled, {p.name for p in b._params})
        self.assertIsNone(b._gin_extra_grad_scale)
        self.assertEqual(b._post_extra_grad_scale, 0.5)
        self.assertIsNone(b._post_extra_param_scales)

        b.apply_extra_grad_scale()
        numel = b.grad_storage._numel()
        shard_size = numel // 4
        beg, end = shard_size * 2, shard_size * 3
        self.assertTrue(bool(paddle.all(b.grad_storage._slice(0, beg) == 5.0)))
        self.assertTrue(
            bool(paddle.all(b.grad_storage._slice(beg, end) == 2.5))
        )
        self.assertTrue(
            bool(paddle.all(b.grad_storage._slice(end, numel) == 5.0))
        )

    def test_uniform_fallback_reduce_scatter_single_rank_and_free_grads(self):
        # Single-rank group (e.g. ep == world_size -> moe_sharding nranks == 1)
        b_one = real_bucket(FakeGroup([0], rank=0))
        b_one.grad_storage.fill_(8.0)
        b_one.configure_extra_grad_scale({p.name: 0.25 for p in b_one._params})
        b_one.scale_grads()
        b_one.apply_extra_grad_scale()
        self.assertTrue(bool(paddle.all(b_one.grad_storage == 2.0)))

        # _free_grads_in_comm=True shrinks grad_storage to the local shard
        b_free = real_bucket(
            FakeGroup(range(4), rank=1),
            release_grads=True,
            free_grads_in_comm=True,
        )
        b_free.grad_storage = paddle.full([4], 6.0, dtype="float32")
        b_free.configure_extra_grad_scale({p.name: 2.0 for p in b_free._params})
        b_free.apply_extra_grad_scale()
        self.assertTrue(bool(paddle.all(b_free.grad_storage == 12.0)))

    def test_fallback_reduce_2d_scales_only_on_owner_rank(self):
        ranks = [10, 11, 12, 13]
        dst = 12  # rank index 2 (global rank 12) is owner

        for opt_cls in (MuonShardingOptimizer, MixedShardingOptimizer):
            with self.subTest(optimizer=opt_cls.__name__):
                b_owner = self._reduce_bucket(FakeGroup(ranks, rank=2), dst=dst)
                b_owner.grad_storage.fill_(4.0)
                b_other = self._reduce_bucket(FakeGroup(ranks, rank=1), dst=dst)
                b_other.grad_storage.fill_(4.0)

                b_mix_owner = self._reduce_bucket(
                    FakeGroup(ranks, rank=2), dst=dst
                )
                b_mix_owner.grad_storage.fill_(3.0)
                p0, p1 = b_mix_owner._params

                b_mix_other = self._reduce_bucket(
                    FakeGroup(ranks, rank=1), dst=dst
                )
                b_mix_other.grad_storage.fill_(3.0)
                q0, q1 = b_mix_other._params

                scales = {
                    **{p.name: 0.25 for p in b_owner._params + b_other._params},
                    p0.name: 2.0,
                    p1.name: 1.0,
                    q0.name: 2.0,
                    q1.name: 1.0,
                }
                for b in (b_owner, b_other, b_mix_owner, b_mix_other):
                    b._comm_grads = lambda: None
                    b.scale_grads = lambda: None

                with mock.patch.object(gcs, "finish_step", lambda opt: None):
                    opt_owner = SimpleNamespace(
                        _fsdp_module_context=None,
                        _global_rank=12,
                        _gin_scheduler=RecordingScheduler(),
                        comm_buffer_2d=[b_owner, b_mix_owner],
                        _comm_buffer_list=[],
                    )
                    opt_cls.set_extra_grad_scale(opt_owner, scales)
                    opt_cls.reduce_gradients(opt_owner, [], None)

                    opt_other = SimpleNamespace(
                        _fsdp_module_context=None,
                        _global_rank=11,
                        _gin_scheduler=RecordingScheduler(),
                        comm_buffer_2d=[b_other, b_mix_other],
                        _comm_buffer_list=[],
                    )
                    opt_cls.set_extra_grad_scale(opt_other, scales)
                    opt_cls.reduce_gradients(opt_other, [], None)

                # Owner rank scales both uniform and mixed 2D buckets
                self.assertTrue(bool(paddle.all(b_owner.grad_storage == 1.0)))
                self.assertTrue(bool(paddle.all(p0.main_grad == 6.0)))
                self.assertTrue(bool(paddle.all(p1.main_grad == 3.0)))
                # Non-owner rank skips both
                self.assertTrue(bool(paddle.all(b_other.grad_storage == 4.0)))
                self.assertTrue(bool(paddle.all(q0.main_grad == 3.0)))
                self.assertTrue(bool(paddle.all(q1.main_grad == 3.0)))

    def test_frozen_and_reset(self):
        b_frozen = self._mark_gin(real_bucket(FakeGroup(range(4)), frozen=True))
        b_frozen.grad_storage.fill_(7.0)
        handled = b_frozen.configure_extra_grad_scale(
            {p.name: 4.0 for p in b_frozen._params}
        )
        self.assertEqual(handled, {p.name for p in b_frozen._params})
        self.assertIsNone(b_frozen._gin_extra_grad_scale)
        self.assertIsNone(b_frozen._post_extra_grad_scale)
        b_frozen.apply_extra_grad_scale()
        self.assertTrue(bool(paddle.all(b_frozen.grad_storage == 7.0)))

        # Idempotent clear via empty dict, and uniform 1.0 leaves all fields None
        b = self._mark_gin(real_bucket(FakeGroup(range(4))))
        b.configure_extra_grad_scale({p.name: 4.0 for p in b._params})
        self.assertEqual(b._gin_extra_grad_scale, 4.0)
        self.assertEqual(b.configure_extra_grad_scale({}), set())
        self.assertIsNone(b._gin_extra_grad_scale)
        self.assertIsNone(b._post_extra_grad_scale)
        self.assertIsNone(b._post_extra_param_scales)

        b.configure_extra_grad_scale({p.name: 1.0 for p in b._params})
        self.assertIsNone(b._gin_extra_grad_scale)
        self.assertIsNone(b._post_extra_grad_scale)
        self.assertIsNone(b._post_extra_param_scales)

        # Uniform 0.0 folds cleanly into _gin_extra_grad_scale
        b.configure_extra_grad_scale({p.name: 0.0 for p in b._params})
        self.assertEqual(b._gin_extra_grad_scale, 0.0)
        self.assertIsNone(b._post_extra_grad_scale)
        self.assertIsNone(b._post_extra_param_scales)

        # Non-finite or negative scale raises ValueError
        for bad in (float("nan"), float("inf"), -1.0):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                b.configure_extra_grad_scale({b._params[0].name: bad})

    def test_sharding_optimizers_set_extra_grad_scale(self):
        group = FakeGroup(range(4), rank=0)
        b1 = self._mark_gin(real_bucket(group))
        b2 = self._reduce_bucket(group, dst=0)
        scales = {p.name: 4.0 for p in b1._params + b2._params}

        # Active gin_overlap on V2
        v2_on = SimpleNamespace(
            _gin_scheduler=RecordingScheduler(), _comm_buffer_list=[b1]
        )
        handled_v2 = DygraphShardingOptimizerV2.set_extra_grad_scale(
            v2_on, scales
        )
        self.assertEqual(handled_v2, {p.name for p in b1._params})
        self.assertEqual(b1._gin_extra_grad_scale, 4.0)

        # Inactive gin_overlap on V2 returns empty set
        v2_off = SimpleNamespace(_gin_scheduler=None, _comm_buffer_list=[b1])
        self.assertEqual(
            DygraphShardingOptimizerV2.set_extra_grad_scale(v2_off, scales),
            set(),
        )

        # Active gin_overlap on Muon / Mixed covers both 2D and 1D buckets
        for opt_cls in (MuonShardingOptimizer, MixedShardingOptimizer):
            with self.subTest(optimizer=opt_cls.__name__):
                opt_on = SimpleNamespace(
                    _gin_scheduler=RecordingScheduler(),
                    comm_buffer_2d=[b2],
                    _comm_buffer_list=[b1],
                )
                handled = opt_cls.set_extra_grad_scale(opt_on, scales)
                self.assertEqual(
                    handled, {p.name for p in b1._params + b2._params}
                )
                self.assertEqual(b1._gin_extra_grad_scale, 4.0)
                self.assertEqual(b2._post_extra_grad_scale, 4.0)

                opt_off = SimpleNamespace(
                    _gin_scheduler=None,
                    comm_buffer_2d=[b2],
                    _comm_buffer_list=[b1],
                )
                self.assertEqual(
                    opt_cls.set_extra_grad_scale(opt_off, scales), set()
                )


class _StrategyCase(NamedTuple):
    num_nodes: int
    ranks_per_node: int
    inter_algo: str
    threshold: int
    mesh_shape: tuple
    is_expert: bool
    expected: tuple
    warning_tokens: tuple


class TestMesh2DFactorizationAndConfig(SingleProcessTestCase):
    def setUp(self):
        super().setUp()
        self.config = sharding_config()
        patcher = mock.patch.object(
            gcs, "_sharding_configs", lambda: self.config
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_factor_mesh2d(self):
        expected = {
            **dict.fromkeys((1, 2, 3, 5, 7, 13, 67, 127), None),
            4: (2, 2),
            6: (2, 3),
            8: (2, 4),
            12: (3, 4),
            16: (4, 4),
            32: (4, 8),
            36: (6, 6),
            64: (8, 8),
            96: (8, 12),
            128: (8, 16),
            256: (16, 16),
            288: (18, 16),
            384: (24, 16),
            512: (16, 32),
            768: (24, 32),
            1024: (32, 32),
            1152: (36, 32),
            1280: (40, 32),
            2048: (32, 64),
        }
        for num_nodes, shape in expected.items():
            with self.subTest(num_nodes=num_nodes):
                got = gcs._factor_mesh2d(num_nodes)
                self.assertEqual(got, shape)
                if got is not None:
                    self.assertGreaterEqual(got[0], 2)
                    self.assertGreaterEqual(got[1], 2)
                    self.assertEqual(got[0] * got[1], num_nodes)

    def test_config_parsing_and_ignored_env_vars(self):
        # gin_overlap_inter_algo
        self.assertEqual(gcs._gin_inter_algo(), "auto")
        for raw, expected in (
            ("", "auto"),
            (" ", "auto"),
            ("auto", "auto"),
            ("DIRECT", "direct"),
            (" mesh2d ", "mesh2d"),
        ):
            with self.subTest(field="inter_algo", raw=raw):
                cfg = sharding_config(gin_overlap_inter_algo=raw)
                self.assertEqual(gcs._gin_inter_algo(cfg), expected)
        for bad in ("ring", "invalid", None, 1):
            with (
                self.subTest(field="inter_algo", bad=bad),
                self.assertRaisesRegex(
                    ValueError, r"sharding_configs\.gin_overlap_inter_algo"
                ),
            ):
                gcs._gin_inter_algo(sharding_config(gin_overlap_inter_algo=bad))
        with mock.patch.dict(
            os.environ,
            {
                "PADDLE_GIN_INTER_ALGO": "mesh2d",
                "GIN_INTER_ALGO": "direct",
            },
        ):
            self.assertEqual(gcs._gin_inter_algo(), "auto")
        with mock.patch.dict(
            os.environ,
            {"PADDLE_GIN_INTER_ALGO": "bad", "GIN_INTER_ALGO": "bad"},
        ):
            self.assertEqual(gcs._gin_inter_algo(), "auto")

        # gin_overlap_mesh_threshold
        self.assertEqual(gcs.GIN_MESH_THRESHOLD, 32)
        self.assertEqual(gcs._gin_mesh_threshold(), 32)
        for value in (1, 4, 32, 64, 128):
            with self.subTest(field="mesh_threshold", value=value):
                cfg = sharding_config(gin_overlap_mesh_threshold=value)
                self.assertEqual(gcs._gin_mesh_threshold(cfg), value)
        for bad in (0, -1, -8, True, False, 16.5, "32", None):
            with (
                self.subTest(field="mesh_threshold", bad=bad),
                self.assertRaisesRegex(
                    ValueError,
                    r"sharding_configs\.gin_overlap_mesh_threshold",
                ),
            ):
                gcs._gin_mesh_threshold(
                    sharding_config(gin_overlap_mesh_threshold=bad)
                )
        with mock.patch.dict(
            os.environ,
            {
                "PADDLE_GIN_MESH_THRESHOLD": "4",
                "GIN_MESH_THRESHOLD": "16",
            },
        ):
            self.assertEqual(gcs._gin_mesh_threshold(), 32)
        with mock.patch.dict(
            os.environ,
            {
                "PADDLE_GIN_MESH_THRESHOLD": "0",
                "GIN_MESH_THRESHOLD": "-1",
            },
        ):
            self.assertEqual(gcs._gin_mesh_threshold(), 32)

        # gin_overlap_mesh_shape
        self.assertIsNone(gcs._gin_mesh_shape())
        for raw, expected in (
            (None, None),
            ("", None),
            (" ", None),
            ("2x4", (2, 4)),
            (" 3X4 ", (3, 4)),
            ("32x36", (32, 36)),
        ):
            with self.subTest(field="mesh_shape", raw=raw):
                cfg = sharding_config(gin_overlap_mesh_shape=raw)
                self.assertEqual(gcs._gin_mesh_shape(cfg), expected)
        for bad in ("8", "2x4x2", "1x8", "8x1", "axb", "-2x4", 8, (2, 4)):
            with (
                self.subTest(field="mesh_shape", bad=bad),
                self.assertRaisesRegex(
                    ValueError, r"sharding_configs\.gin_overlap_mesh_shape"
                ),
            ):
                gcs._gin_mesh_shape(sharding_config(gin_overlap_mesh_shape=bad))
        with mock.patch.dict(
            os.environ,
            {
                "PADDLE_GIN_MESH_SHAPE": "2x4",
                "GIN_MESH_SHAPE": "4x4",
            },
        ):
            self.assertIsNone(gcs._gin_mesh_shape())
        with mock.patch.dict(
            os.environ,
            {"PADDLE_GIN_MESH_SHAPE": "bad", "GIN_MESH_SHAPE": "bad"},
        ):
            self.assertIsNone(gcs._gin_mesh_shape())

    def test_resolve_inter_strategy(self):
        prime_warns = ("2D mesh", "O(N)", "composite")
        default_thr = gcs.GIN_MESH_THRESHOLD
        self.assertEqual(default_thr, 32)
        cases = (
            # Default threshold boundary: 32 <= 32 -> direct, 36 > 32 -> 6x6, 64 > 32 -> 8x8.
            _StrategyCase(
                32, 8, "auto", default_thr, None, False, ("direct", None), ()
            ),
            _StrategyCase(
                36,
                8,
                "auto",
                default_thr,
                None,
                False,
                ("mesh2d", (6, 6)),
                (),
            ),
            _StrategyCase(
                64,
                8,
                "auto",
                default_thr,
                None,
                False,
                ("mesh2d", (8, 8)),
                (),
            ),
            _StrategyCase(
                256,
                8,
                "auto",
                default_thr,
                None,
                False,
                ("mesh2d", (16, 16)),
                (),
            ),
            # Prime node count under auto warns clearly and falls back to direct.
            _StrategyCase(
                37,
                8,
                "auto",
                default_thr,
                None,
                False,
                ("direct", None),
                prime_warns,
            ),
            _StrategyCase(
                67,
                8,
                "auto",
                default_thr,
                None,
                False,
                ("direct", None),
                prime_warns,
            ),
            # Explicit direct keeps direct even above threshold or with mesh_shape
            # (warning that mesh_shape is ignored under direct).
            _StrategyCase(
                256,
                8,
                "direct",
                default_thr,
                (16, 16),
                False,
                ("direct", None),
                ("sharding_configs.gin_overlap_mesh_shape=16x16", "ignored"),
            ),
            # Explicit mesh_shape under auto / mesh2d works for 8-node testing.
            _StrategyCase(
                8, 8, "auto", default_thr, (2, 4), False, ("mesh2d", (2, 4)), ()
            ),
            _StrategyCase(
                8,
                8,
                "mesh2d",
                default_thr,
                (2, 4),
                False,
                ("mesh2d", (2, 4)),
                (),
            ),
            # Expert under auto respects threshold and ranks_per_node == 1.
            _StrategyCase(
                32, 1, "auto", default_thr, None, True, ("direct", None), ()
            ),
            _StrategyCase(
                36, 1, "auto", default_thr, None, True, ("mesh2d", (6, 6)), ()
            ),
            _StrategyCase(
                64, 1, "auto", default_thr, None, True, ("mesh2d", (8, 8)), ()
            ),
            _StrategyCase(8, 1, "auto", 4, None, True, ("mesh2d", (2, 4)), ()),
            _StrategyCase(
                8,
                2,
                "auto",
                4,
                None,
                True,
                ("direct", None),
                ("ranks_per_node",),
            ),
            _StrategyCase(
                7, 1, "auto", 4, None, True, ("direct", None), prime_warns
            ),
            # Expert under forced mesh2d skips threshold when factorable and rpn == 1;
            # otherwise warns and falls back to direct.
            _StrategyCase(
                8, 1, "mesh2d", default_thr, None, True, ("mesh2d", (2, 4)), ()
            ),
            *(
                _StrategyCase(
                    num_nodes,
                    rpn,
                    "mesh2d",
                    default_thr,
                    None,
                    True,
                    ("direct", None),
                    ("direct",),
                )
                for num_nodes, rpn in ((2, 1), (3, 1), (7, 1), (8, 2))
            ),
        )
        with mock.patch.object(gcs, "logger"):
            for case in cases:
                with self.subTest(case=case):
                    gcs.logger.warning.reset_mock()
                    what = "moe_sharding" if case.is_expert else "sharding"
                    got = gcs._resolve_inter_strategy(
                        case.num_nodes,
                        case.ranks_per_node,
                        what,
                        case.inter_algo,
                        case.threshold,
                        mesh_shape=case.mesh_shape,
                        is_expert=case.is_expert,
                    )
                    self.assertEqual(got, case.expected)
                    if case.warning_tokens:
                        self.assertTrue(gcs.logger.warning.called)
                        msg = gcs.logger.warning.call_args[0][0]
                        for tok in case.warning_tokens:
                            self.assertIn(tok, msg)
                    else:
                        self.assertFalse(gcs.logger.warning.called)
            # Mismatched mesh_shape and prime dense node count under forced mesh2d raise ValueError.
            with self.assertRaisesRegex(
                ValueError,
                r"sharding_configs\.gin_overlap_mesh_shape=2x4 expects 8 nodes",
            ):
                gcs._resolve_inter_strategy(
                    16, 8, "sharding", "auto", default_thr, mesh_shape=(2, 4)
                )
            with self.assertRaisesRegex(ValueError, "cannot factor"):
                gcs._resolve_inter_strategy(
                    67, 8, "sharding", "mesh2d", default_thr
                )

    def test_mesh2d_subgroup_rank_tuples_matches_global_rank_formula(self):
        # Binds Python subgroup rank-tuple construction (after dist.new_group's
        # ascending sort) directly to C++ GinMeshLayout::Rank(col_group.rank,
        # row_group.node_index, row_group.rank_in_node) == group_rank for both
        # row-major and column-major layouts (including R > C and sparse EP ranks).
        cases = (
            (2, 4, 2, False, list(range(16))),
            (3, 4, 2, False, list(range(24))),
            (4, 3, 1, False, list(range(12))),
            (2, 4, 1, True, list(range(1, 16, 2))),
            (3, 4, 1, True, [i * 8 + 3 for i in range(12)]),
            (4, 3, 1, True, [i * 4 + 1 for i in range(12)]),
        )
        for rows, cols, ranks_per_node, col_major, group_ranks in cases:
            with self.subTest(
                rows=rows, cols=cols, rpn=ranks_per_node, col_major=col_major
            ):
                mesh_layout = gcs._Mesh2DLayout(
                    rows=rows,
                    cols=cols,
                    ranks_per_node=ranks_per_node,
                    col_major=col_major,
                )
                row_tuples, col_tuples = gcs._mesh2d_subgroup_rank_tuples(
                    [group_ranks],
                    mesh_layout,
                    "moe_sharding" if col_major else "sharding",
                )
                self.assertEqual(len(row_tuples), rows)
                self.assertEqual(len(col_tuples), cols * ranks_per_node)
                for group_rank, global_rank in enumerate(group_ranks):
                    containing_rows = [
                        sorted(t) for t in row_tuples if global_rank in t
                    ]
                    containing_cols = [
                        sorted(t) for t in col_tuples if global_rank in t
                    ]
                    self.assertEqual(len(containing_rows), 1)
                    self.assertEqual(len(containing_cols), 1)
                    row_group_rank = containing_rows[0].index(global_rank)
                    row_node_index = row_group_rank // ranks_per_node
                    row_local_rank = row_group_rank % ranks_per_node
                    col_group_rank = containing_cols[0].index(global_rank)
                    # C++ GinGradCommScheduler::GlobalRank formula:
                    reconstructed = mesh_layout.rank(
                        col_group_rank, row_node_index, row_local_rank
                    )
                    self.assertEqual(reconstructed, group_rank)
                    if col_major:
                        self.assertEqual(
                            row_node_index * rows + col_group_rank, group_rank
                        )
                    else:
                        self.assertEqual(
                            (col_group_rank * cols + row_node_index)
                            * ranks_per_node
                            + row_local_rank,
                            group_rank,
                        )


class TestMesh2DBuilder(BuildTestCase):
    """Verifies mesh2d sub-group partitioning, zero full-cluster dev_comm,
    shared send registration across row_group & col_group, 16-tuple bucket
    table, 5-tuple gather table, and init logs."""

    MESH_2X4_CONFIG = {
        "gin_overlap_inter_algo": "mesh2d",
        "gin_overlap_mesh_shape": "2x4",
        "gin_overlap_mesh_threshold": 4,
    }

    @staticmethod
    def _forbid_all_gather(*args, **kwargs):
        raise AssertionError("dist.all_gather_object() must not be called")

    @staticmethod
    def _is_verify_ar(op, shape, dtype):
        return (
            op == gcs.dist.ReduceOp.MIN
            and shape == [3]
            and dtype == paddle.int32
        )

    @staticmethod
    def _expected_2x4_groups(starts, *, is_expert=False):
        rows, cols = [], []
        for s in starts:
            if is_expert:
                # Column-major (R=2, C=4, L=1):
                #   row r -> [s + r*2 + c*4] (stride R=2 in sibling indices)
                #   col c -> [s + c*4, s + c*4 + 2] (contiguous R=2 sibling indices)
                rows.extend(
                    list(range(s + offset, s + 16, 4)) for offset in range(4)
                )
                cols.extend(
                    [s + blk + k, s + blk + k + 2]
                    for blk in range(0, 16, 4)
                    for k in (0, 1)
                )
            else:
                rows.extend((list(range(s, s + 8)), list(range(s + 8, s + 16))))
                cols.extend([i, i + 8] for i in range(s, s + 8))
        return rows + cols

    def _make_fake_new_group(self, my_global_rank, local_size):
        created = []

        def fake_new_group(ranks, **kwargs):
            ranks = list(ranks)
            created.append(ranks)
            if my_global_rank in ranks:
                per_node = {}
                for r in ranks:
                    per_node[r // local_size] = (
                        per_node.get(r // local_size, 0) + 1
                    )
                return FakeGroup(
                    ranks,
                    rank=ranks.index(my_global_rank),
                    group_id=100 + len(created),
                    ranks_per_node=next(iter(per_node.values())),
                )
            return FakeGroup(ranks, rank=-1, group_id=100 + len(created))

        return created, fake_new_group

    def _setup_mesh_groups(
        self,
        world_ranks,
        world_rpn,
        moe_ranks=None,
        moe_rpn=1,
        my_rank=0,
        pp_degree=1,
        fsdp_lists=None,
        auto_fsdp=False,
        pp_group=None,
        dense_pool_gb=0.0,
        expert_pool_gb=0.0,
    ):
        gcs.scheduler = None
        gcs.logger.info.reset_mock()
        gcs.logger.warning.reset_mock()
        w_ranks = list(world_ranks)
        world = FakeGroup(
            w_ranks,
            rank=w_ranks.index(my_rank),
            group_id=1,
            ranks_per_node=world_rpn,
        )
        moe = None
        if moe_ranks is not None:
            m_ranks = list(moe_ranks)
            m_idx = m_ranks.index(my_rank) if my_rank in m_ranks else 0
            moe = FakeGroup(
                m_ranks, rank=m_idx, group_id=2, ranks_per_node=moe_rpn
            )
        self.world, self.moe_group = world, moe
        self.config = sharding_config(
            gin_overlap_dense_recv_pool_gb=dense_pool_gb,
            gin_overlap_expert_recv_pool_gb=expert_pool_gb,
        )
        hcg = FakeHcg(world, moe, pp_degree=pp_degree)
        if auto_fsdp:

            def _auto(is_expert=False):
                if is_expert and moe is not None:
                    return [
                        list(range(0, len(w_ranks), 2)),
                        list(range(1, len(w_ranks), 2)),
                    ]
                return [w_ranks]

            hcg._fsdp_comm_lists = _auto
        elif fsdp_lists is not None:
            hcg._fsdp_comm_lists = fsdp_lists
        if pp_group is not None:
            hcg.get_pipe_parallel_group = lambda: pp_group
        return world, moe, hcg

    def _capture_layout_log(self, d_numels, e_numels, cfg, *, mesh=None):
        with mock.patch.dict(os.environ, {"PADDLE_LOCAL_SIZE": "2"}):
            d_lay = gcs._GroupLayout(
                FakeGroup(range(16), rank=0, group_id=1, ranks_per_node=2),
                "sharding",
            )
            e_lay = gcs._GroupLayout(
                FakeGroup(
                    list(range(0, 16, 2)), rank=0, group_id=2, ranks_per_node=1
                ),
                "moe_sharding",
            )
            order = (list(range(len(d_numels))), list(range(len(e_numels))))
            lay = gcs._Layout(
                d_lay,
                e_lay,
                d_numels,
                e_numels,
                order,
                cfg,
                dense_mesh=mesh,
                expert_mesh=mesh,
            )
            with (
                mock.patch.object(gcs, "logger") as lg,
                mock.patch.object(gcs.dist, "get_rank", lambda: 0),
            ):
                lay.log("windows text")
        return lay, lg.info.call_args[0][0]

    @contextlib.contextmanager
    def _mesh_env(
        self,
        cfg_overrides=None,
        *,
        env=None,
        local_size=2,
        my_rank=0,
        world_size=None,
        get_rank=None,
        new_group=None,
        all_reduce=None,
        all_gather_object=None,
        create_nccl_config=None,
        pp_accum=None,
    ):
        created = []
        if new_group is None:
            created, new_group = self._make_fake_new_group(my_rank, local_size)
        prev_config = self.config
        if cfg_overrides:
            merged = dict(vars(self.config))
            merged.update(cfg_overrides)
            self.config = SimpleNamespace(**merged)
        try:
            with contextlib.ExitStack() as stack:
                stack.enter_context(
                    mock.patch.dict(
                        os.environ,
                        {"PADDLE_LOCAL_SIZE": str(local_size), **(env or {})},
                    )
                )
                for attr, val in (
                    ("new_group", new_group),
                    (
                        "get_world_size",
                        (lambda: world_size)
                        if world_size is not None
                        else None,
                    ),
                    (
                        "get_rank",
                        (lambda: get_rank) if get_rank is not None else None,
                    ),
                    ("all_reduce", all_reduce),
                    ("all_gather_object", all_gather_object),
                    ("create_nccl_config", create_nccl_config),
                ):
                    if val is not None:
                        stack.enter_context(
                            mock.patch.object(gcs.dist, attr, val)
                        )
                if pp_accum is not None:
                    stack.enter_context(
                        mock.patch.object(
                            paddle.distributed.fleet.fleet,
                            "_user_defined_strategy",
                            SimpleNamespace(
                                pipeline_configs={"accumulate_steps": pp_accum}
                            ),
                            create=True,
                        )
                    )
                yield created
        finally:
            self.config = prev_config

    def _build_env(self, opt, cfg_overrides=None, **kw):
        with self._mesh_env(cfg_overrides, **kw) as created:
            return gcs.build_grad_comm_scheduler(opt), created

    def test_build_mesh2d_dense_and_expert_no_full_dev_comm(self):
        # 8 nodes x 2 GPUs/node = 16 ranks; mesh2d = 2x4 for dense (row=4*2=8,
        # col=2), and expert has 8 nodes x 1 GPU/node = 8 ranks (mesh2d = 2x4
        # via threshold=4). Test from global rank 11 (node=5 -> row=1, col=1,
        # local=1).
        my_rank, moe_ranks = 11, list(range(1, 16, 2))
        world, moe, hcg = self._setup_mesh_groups(
            range(16), 2, moe_ranks, 1, my_rank=my_rank, auto_fsdp=True
        )
        opt = self.v2_opt([256, 128, 384], [64, 32], hcg=hcg)
        built, created = self._build_env(
            opt,
            {**self.MESH_2X4_CONFIG, "gin_overlap_contexts": 2},
            my_rank=my_rank,
            get_rank=0,
        )

        # Full sharding_group & moe_sharding_group must NEVER create a dev_comm.
        self.assertEqual(world.process_group.dev_comm_calls, [])
        self.assertEqual(moe.process_group.dev_comm_calls, [])
        layout, d_row, e_row = opt._gin_scheduler_state
        d_col, e_col = opt._gin_mesh_state
        self.assertEqual(
            (layout.dense_mesh, layout.expert_mesh), ((2, 4), (2, 4))
        )
        self.assertEqual(
            (
                d_row.layout.group.ranks,
                d_col.layout.group.ranks,
                e_row.layout.group.ranks,
                e_col.layout.group.ranks,
            ),
            (list(range(8, 16)), [3, 11], [3, 7, 11, 15], [9, 11]),
        )
        self.assertIn("row_send", layout.dense_mesh_segments)
        self.assertNotIn("row_send", layout.expert_mesh_segments)
        # 2-wave dist.new_group ordering: all row groups before all col groups.
        self.assertEqual(
            created,
            [
                *self._expected_2x4_groups([0]),
                *self._expected_2x4_groups([0], is_expert=True),
            ],
        )
        # Shared send tensor registered on BOTH row_group and col_group (zero dup alloc).
        self.assertIs(d_col.send, d_row.send)
        self.assertIs(e_col.send, e_row.send)
        for win in (d_row, d_col, e_row, e_col):
            self.assertEqual(
                win.layout.group.process_group.dev_comm_calls, [(2, True)]
            )

        kw = built.kwargs
        self.assertIs(kw["dense_group"], d_row.layout.group.process_group)
        self.assertIs(kw["dense_col_group"], d_col.layout.group.process_group)
        self.assertIs(kw["expert_group"], e_row.layout.group.process_group)
        self.assertIs(kw["expert_col_group"], e_col.layout.group.process_group)
        self.assertEqual(
            (
                kw["dense_mesh_rows"],
                kw["dense_mesh_cols"],
                kw["dense_mesh_col_major"],
                kw["expert_mesh_rows"],
                kw["expert_mesh_cols"],
                kw["expert_mesh_col_major"],
            ),
            (2, 4, False, 2, 4, True),
        )
        self.assertEqual(len(kw["buckets"]), 5)
        for row in kw["buckets"]:
            self.assertEqual(len(row), 16)
            if row[0] == DENSE:
                for idx in (10, 12, 14):
                    self.assertGreaterEqual(row[idx], 1)
            else:
                self.assertEqual((row[9], row[10]), (0, -1))
                for idx in (7, 12, 14):
                    self.assertGreaterEqual(row[idx], 1)

        info = log_text(gcs.logger.info)
        for snippet in (
            "dense inter_algo=mesh2d (2x4)",
            "row_group size=8, col_group size=2",
            "expert inter_algo=mesh2d (2x4)",
            "gin_contexts=2",
            "est_gdaki_qps=16",
            "total est_gdaki_qps_per_gpu=32",
            "extra col_group recv pools:",
            "additional to gin_overlap_dense_recv_pool_gb",
            "additional to gin_overlap_expert_recv_pool_gb",
            "not deducted from gin_overlap_dense_recv_pool_gb",
            "not deducted from gin_overlap_expert_recv_pool_gb",
            "sharding_configs.gin_overlap_mesh_shape=2x4 applies only to the sharding (dense) group",
        ):
            self.assertIn(snippet, info)

    def test_build_mesh2d_subgroups_fail_fast_never_calls_all_gather_object(
        self,
    ):
        self.assertFalse(hasattr(gcs, "_SPLIT_GROUP_ID_COUNTER"))
        sibling0, sibling1 = list(range(0, 16)), list(range(16, 32))
        grp0 = FakeGroup(sibling0, rank=11, group_id=1, ranks_per_node=2)
        layout0 = gcs._GroupLayout(grp0, "sharding")

        def hcg_with(fn):
            h = FakeHcg(grp0)
            h._fsdp_comm_lists = fn
            return h

        for label, hcg_case, explicit_siblings in (
            ("hcg=None", None, None),
            ("missing _fsdp_comm_lists", FakeHcg(grp0), None),
            (
                "empty _fsdp_comm_lists",
                hcg_with(lambda is_expert=False: []),
                None,
            ),
            (
                "my_ranks not in _fsdp_comm_lists",
                hcg_with(lambda is_expert=False: [sibling1]),
                None,
            ),
            ("explicit sibling_rank_lists omits my_ranks", None, [sibling1]),
            ("explicit sibling_rank_lists empty", None, []),
        ):
            with (
                self.subTest(fail_fast=label),
                self._mesh_env(
                    my_rank=11,
                    world_size=32,
                    all_gather_object=self._forbid_all_gather,
                ),
                self.assertRaisesRegex(
                    RuntimeError,
                    r"group size=16 < world_size=32.*misalign dist\.new_group",
                ),
            ):
                gcs._build_mesh2d_subgroups(
                    layout0,
                    (2, 4),
                    hcg_case,
                    False,
                    sibling_rank_lists=explicit_siblings,
                )

        with self._mesh_env(
            my_rank=11, world_size=32, all_gather_object=self._forbid_all_gather
        ) as created:
            row_l, col_l = gcs._build_mesh2d_subgroups(
                layout0,
                (2, 4),
                hcg_with(mock.Mock(side_effect=AssertionError("unused"))),
                False,
                sibling_rank_lists=[sibling1, sibling0],
            )
        self.assertEqual(created, self._expected_2x4_groups([0, 16]))
        self.assertEqual(
            (row_l.group.ranks, col_l.group.ranks),
            (list(range(8, 16)), [3, 11]),
        )

        with self._mesh_env(
            env={"NCCL_COMM_SPLIT_SHARE_RESOURCES": "1"},
            my_rank=11,
            world_size=16,
            all_gather_object=self._forbid_all_gather,
        ) as created_single:
            row_s, col_s = gcs._build_mesh2d_subgroups(
                layout0, (2, 4), FakeHcg(grp0), False
            )
        self.assertEqual(
            ((row_s.size, col_s.size), created_single),
            ((8, 2), self._expected_2x4_groups([0])),
        )

        # _setup_mesh2d_subgroups must raise explicitly when mesh_layout is set
        # but by_mesh contains no matching mesh shape for this rank.
        kind_layout = gcs._KindLayout(
            kind="dense",
            group_layout=layout0,
            numels=[256],
            order=[0],
            mesh_layout=gcs._Mesh2DLayout(
                rows=2, cols=4, ranks_per_node=2, col_major=False
            ),
            send_offsets=[0],
            send_bytes=1024,
        )
        with (
            self._mesh_env(my_rank=11, world_size=16),
            self.assertRaisesRegex(
                RuntimeError,
                "mesh2d is enabled for sharding with shape 2x4, but no matching sibling subgroup was built",
            ),
        ):
            gcs._setup_mesh2d_subgroups(kind_layout, {}, FakeHcg(grp0))

    def test_build_mesh2d_subgroups_new_group_two_wave_order(self):
        # Verify dist.new_group() always creates ALL row subgroups (wave 1)
        # strictly before ALL column subgroups (wave 2), with identical global
        # order across all ranks and sibling groups.
        ep_s0, ep_s1 = list(range(0, 16, 2)), list(range(1, 16, 2))
        tp_s0 = [n * 8 + l for n in range(4) for l in range(4)]
        tp_s1 = [n * 8 + l for n in range(4) for l in range(4, 8)]

        def _check(
            name,
            world_size,
            local_size,
            mesh,
            is_expert,
            siblings,
            expected,
            checks,
        ):
            orders = []
            for ranks, my_rank, expected_row, expected_col in checks:
                with self.subTest(case=name, my_rank=my_rank):
                    rpn = 1 if is_expert else len(ranks) // (mesh[0] * mesh[1])
                    grp = FakeGroup(
                        ranks,
                        rank=ranks.index(my_rank),
                        group_id=2 if is_expert else 1,
                        ranks_per_node=rpn,
                    )
                    hcg = None
                    if siblings is not None:
                        hcg = FakeHcg(grp, grp if is_expert else None)
                        hcg._fsdp_comm_lists = (
                            lambda is_expert=False, _s=siblings: _s
                        )
                    with self._mesh_env(
                        local_size=local_size,
                        my_rank=my_rank,
                        world_size=world_size,
                    ) as created:
                        lay = gcs._GroupLayout(
                            grp, "moe_sharding" if is_expert else "sharding"
                        )
                        row_l, col_l = gcs._build_mesh2d_subgroups(
                            lay, mesh, hcg=hcg, is_expert=is_expert
                        )
                    self.assertEqual(created, expected)
                    orders.append(created)
                    if expected_row is not None:
                        self.assertEqual(
                            (row_l.group.ranks, col_l.group.ranks),
                            (expected_row, expected_col),
                        )
                    else:
                        self.assertEqual((row_l.size, col_l.size), (8, 2))
            self.assertEqual(orders[0], orders[1])
            return orders[0]

        _check(
            "2x2_L1",
            4,
            1,
            (2, 2),
            False,
            None,
            [[0, 1], [2, 3], [0, 2], [1, 3]],
            (
                (list(range(4)), 0, [0, 1], [0, 2]),
                (list(range(4)), 3, [2, 3], [1, 3]),
            ),
        )
        _check(
            "2x4_L8",
            64,
            8,
            (2, 4),
            False,
            None,
            [
                list(range(32)),
                list(range(32, 64)),
                *([i, i + 32] for i in range(32)),
            ],
            (
                (list(range(64)), 0, list(range(32)), [0, 32]),
                (list(range(64)), 45, list(range(32, 64)), [13, 45]),
            ),
        )
        ep_created = _check(
            "2x4_L1_2siblings",
            16,
            2,
            (2, 4),
            True,
            [ep_s1, ep_s0],
            self._expected_2x4_groups([0], is_expert=True),
            (
                (ep_s0, 0, [0, 4, 8, 12], [0, 2]),
                (ep_s1, 11, [3, 7, 11, 15], [9, 11]),
            ),
        )
        self.assertEqual(
            sorted(r for g in ep_created[:4] for r in g), list(range(16))
        )
        self.assertEqual(
            sorted(r for g in ep_created[4:] for r in g), list(range(16))
        )
        _check(
            "2x2_L4_2siblings",
            32,
            8,
            (2, 2),
            False,
            [tp_s1, tp_s0],
            sorted([tp_s0[:8], tp_s0[8:], tp_s1[:8], tp_s1[8:]])
            + sorted(
                [[s[i], s[i + 8]] for s in (tp_s0, tp_s1) for i in range(8)]
            ),
            ((tp_s0, 0, None, None), (tp_s1, 29, None, None)),
        )

    def test_build_grad_comm_scheduler_symmetric_world_all_gather_and_heterogeneous_pp(
        self,
    ):
        sibling0, sibling1 = list(range(0, 16)), list(range(16, 32))
        mesh_2x4 = {
            "gin_overlap_inter_algo": "mesh2d",
            "gin_overlap_mesh_shape": "2x4",
        }
        # 1) No-overhead paths NEVER call dist.all_gather_object().
        for label, world_size, cfg_ov, lists in (
            (
                "std_hcg",
                32,
                mesh_2x4,
                lambda is_expert=False: [sibling0, sibling1],
            ),
            ("direct", 32, {"gin_overlap_inter_algo": "direct"}, None),
            ("single_group", 16, mesh_2x4, None),
        ):
            with self.subTest(no_gather=label):
                _, _, hcg = self._setup_mesh_groups(
                    sibling0, 2, my_rank=11, fsdp_lists=lists
                )
                self._build_env(
                    self.v2_opt([256, 128], [], hcg=hcg),
                    cfg_ov,
                    my_rank=11,
                    world_size=world_size,
                    all_gather_object=self._forbid_all_gather,
                )

        # 2) Custom hcg on heterogeneous PP=2: Stage 0 (dense only) & Stage 1 (dense + expert).
        s0_m0, s0_m1 = list(range(0, 16, 2)), list(range(1, 16, 2))
        s1_m0, s1_m1 = list(range(16, 32, 2)), list(range(17, 32, 2))
        world_payloads = (
            [(sibling0, (2, 4), None, None)] * 16
            + [(sibling1, (2, 4), s1_m0, (2, 4))] * 8
            + [(sibling1, (2, 4), s1_m1, (2, 4))] * 8
        )
        expected_dense = self._expected_2x4_groups([0, 16])
        expected_s1_moe = self._expected_2x4_groups([16], is_expert=True)
        stage_created = {}
        for stage_name, my_rank, dense_ranks, moe_ranks, has_expert in (
            ("stage0_no_expert", 3, sibling0, None, False),
            ("stage1_with_expert", 27, sibling1, s1_m1, True),
        ):
            with self.subTest(pp_stage=stage_name):
                _, _, hcg = self._setup_mesh_groups(
                    dense_ranks, 2, moe_ranks, 1, my_rank=my_rank, pp_degree=2
                )
                opt = self.v2_opt(
                    [256, 128], [64, 32] if has_expert else [], hcg=hcg
                )
                gather_calls = []

                def fake_world_gather(out, obj, group=None, _c=gather_calls):
                    _c.append((obj, group))
                    out.extend(reversed(world_payloads))

                built, created = self._build_env(
                    opt,
                    self.MESH_2X4_CONFIG,
                    my_rank=my_rank,
                    world_size=32,
                    all_gather_object=fake_world_gather,
                    pp_accum=1,
                )
                self.assertEqual(
                    (len(gather_calls), gather_calls[0][1]), (1, None)
                )
                self.assertEqual(created, expected_dense + expected_s1_moe)
                stage_created[stage_name] = created
                if has_expert:
                    self.assertIsNotNone(opt._gin_scheduler_state[2])
                    self.assertIsNotNone(opt._gin_mesh_state[1])
                    self.assertEqual(
                        built.kwargs["expert_group"].dev_comm_calls, [(2, True)]
                    )
                    self.assertEqual(
                        built.kwargs["expert_col_group"].dev_comm_calls,
                        [(2, True)],
                    )
                else:
                    self.assertEqual(
                        (
                            opt._gin_scheduler_state[2],
                            opt._gin_mesh_state[1],
                            built.kwargs["expert_group"],
                            built.kwargs["expert_windows"],
                        ),
                        (None, None, None, (0, 0, 0)),
                    )
        self.assertEqual(
            stage_created["stage0_no_expert"],
            stage_created["stage1_with_expert"],
        )

        # 3) Standard hcg WITH _fsdp_comm_lists on heterogeneous PP=2 aligns via PP MAX all_reduce.
        pp_grp = FakeGroup([3, 19], rank=0, group_id=3, ranks_per_node=1)
        _, m_s0, hcg_pp = self._setup_mesh_groups(
            sibling0,
            2,
            s0_m1,
            1,
            my_rank=3,
            pp_degree=2,
            pp_group=pp_grp,
            fsdp_lists=lambda is_expert=False: (
                [s0_m0, s0_m1, s1_m0, s1_m1]
                if is_expert
                else [sibling0, sibling1]
            ),
        )
        opt_s0 = self.v2_opt([256, 128], [], hcg=hcg_pp)

        def pp_max_all_reduce(tensor, op=None, group=None):
            if group is pp_grp and op == gcs.dist.ReduceOp.MAX:
                tensor.fill_(1)

        built_s0, created_s0 = self._build_env(
            opt_s0,
            self.MESH_2X4_CONFIG,
            my_rank=3,
            world_size=32,
            pp_accum=1,
            all_gather_object=self._forbid_all_gather,
            all_reduce=pp_max_all_reduce,
        )
        self.assertEqual(
            created_s0,
            expected_dense + self._expected_2x4_groups([0, 16], is_expert=True),
        )
        self.assertEqual(
            (
                opt_s0._gin_scheduler_state[2],
                opt_s0._gin_mesh_state[1],
                m_s0.process_group.dev_comm_calls,
                built_s0.kwargs["expert_group"],
            ),
            (None, None, [], None),
        )

        # 4) _gather_mesh2d_world_siblings rejects incomplete world coverage.
        dense_layout0 = gcs._GroupLayout(
            FakeGroup(sibling0, rank=0, group_id=1, ranks_per_node=2),
            "sharding",
        )

        def incomplete_gather(out, obj, group=None):
            out.append((sibling0, (2, 4), None, None))

        with (
            mock.patch.object(gcs.dist, "all_gather_object", incomplete_gather),
            self.assertRaisesRegex(
                RuntimeError,
                r"incomplete sibling rank lists covering 16/32 ranks",
            ),
        ):
            gcs._gather_mesh2d_world_siblings(
                dense_layout0, (2, 4), None, None, 32
            )

    def test_mesh_shape_logging_direct_and_moe_sharding(self):
        moe_r0 = list(range(0, 16, 2))
        for algo, has_moe, rank, expect_warn, expect_info in (
            ("direct", True, 0, True, False),
            ("direct", True, 1, False, False),
            ("auto", True, 0, False, True),
            ("mesh2d", True, 0, False, True),
            ("auto", True, 1, False, False),
            ("auto", False, 0, False, False),
        ):
            with self.subTest(algo=algo, has_moe=has_moe, rank=rank):
                _, _, hcg = self._setup_mesh_groups(
                    range(16),
                    2,
                    moe_r0 if has_moe else None,
                    1,
                    my_rank=rank,
                    auto_fsdp=True,
                )
                opt = self.v2_opt([256], [64] if has_moe else [], hcg=hcg)
                self._build_env(
                    opt,
                    {
                        "gin_overlap_inter_algo": algo,
                        "gin_overlap_mesh_shape": "2x4",
                    },
                    my_rank=rank,
                    get_rank=rank,
                )
                warns = log_text(gcs.logger.warning)
                infos = log_text(gcs.logger.info)
                if expect_warn:
                    self.assertIn(
                        "sharding_configs.gin_overlap_mesh_shape=2x4 is ignored when inter_algo='direct'",
                        warns,
                    )
                else:
                    self.assertNotIn(
                        "sharding_configs.gin_overlap_mesh_shape", warns
                    )
                if expect_info:
                    self.assertIn(
                        "sharding_configs.gin_overlap_mesh_shape=2x4 applies only to the sharding (dense) group; moe_sharding uses automatic 2D mesh factorization",
                        infos,
                    )
                else:
                    self.assertNotIn(
                        "sharding_configs.gin_overlap_mesh_shape", infos
                    )

    def test_layout_log_reports_separate_col_recv_pool(self):
        cfg = sharding_config(
            gin_overlap_dense_recv_pool_gb=0.0,
            gin_overlap_expert_recv_pool_gb=0.0,
        )
        _, direct_msg = self._capture_layout_log([256], [64], cfg)
        self.assertNotIn("extra col_group recv pools", direct_msg)

        mesh_l, msg = self._capture_layout_log([256], [64], cfg, mesh=(2, 4))
        self.assertIn("extra col_group recv pools:", msg)
        for kind, row_b, col_b in (
            ("dense", mesh_l.dense_recv_bytes, mesh_l.dense_col_recv_bytes),
            ("expert", mesh_l.expert_recv_bytes, mesh_l.expert_col_recv_bytes),
        ):
            self.assertIn(
                f"{kind} col_group recv {col_b / 2**30:.3f} GiB "
                f"(separate col_group window, additional to gin_overlap_{kind}_recv_pool_gb; "
                f"total {kind} recv {(row_b + col_b) / 2**30:.3f} GiB)",
                msg,
            )

    def test_build_mesh2d_forced_dense_with_small_expert_fallback(self):
        world, moe, hcg = self._setup_mesh_groups(range(16), 2, [0, 2], 1)
        opt = self.v2_opt([256], [64], hcg=hcg)
        self._build_env(
            opt, {"gin_overlap_inter_algo": "mesh2d"}, world_size=16
        )
        layout = opt._gin_scheduler_state[0]
        self.assertEqual(
            (layout.dense_mesh, layout.expert_mesh), ((2, 4), None)
        )
        self.assertEqual(
            (
                world.process_group.dev_comm_calls,
                moe.process_group.dev_comm_calls,
            ),
            ([], [(2, True)]),
        )
        self.assertTrue(gcs.logger.warning.called)

    def test_build_mesh2d_expert_only_and_layout_guards(self):
        world, moe, hcg = self._setup_mesh_groups(
            range(16), 2, list(range(0, 16, 2)), 1, auto_fsdp=True
        )
        opt = self.v2_opt([256], [64], hcg=hcg)
        orig_resolve = gcs._resolve_inter_strategy

        def expert_only(
            n, rpn, what, algo, thresh, mesh_shape=None, is_expert=False
        ):
            return (
                ("direct", None)
                if not is_expert
                else orig_resolve(
                    n, rpn, what, "mesh2d", thresh, None, is_expert=True
                )
            )

        with (
            self._mesh_env(),
            mock.patch.object(gcs, "_resolve_inter_strategy", expert_only),
        ):
            built = gcs.build_grad_comm_scheduler(opt)
        layout = opt._gin_scheduler_state[0]
        self.assertEqual(
            (layout.dense_mesh, layout.expert_mesh), (None, (2, 4))
        )
        self.assertEqual(
            (
                world.process_group.dev_comm_calls,
                moe.process_group.dev_comm_calls,
            ),
            ([(2, True)], []),
        )
        dense_row, expert_row = built.kwargs["buckets"]
        self.assertEqual(
            (len(dense_row), dense_row[9:]), (16, (0, -1, 0, -1, 0, -1, 0))
        )
        self.assertNotIn("row_send", layout.expert_mesh_segments)
        self.assertEqual((expert_row[9], expert_row[10]), (0, -1))
        self.assertGreaterEqual(expert_row[7], 1)
        self.assertGreaterEqual(expert_row[12], 1)
        self.assertGreaterEqual(expert_row[14], 1)
        info = log_text(gcs.logger.info)
        self.assertIn("dense inter_algo=direct", info)
        self.assertIn("expert inter_algo=mesh2d (2x4)", info)

        # Helper & _Layout / _build_mesh2d_subgroups validation guards
        self.assertEqual(gcs._proportional_col_segment(8192, 4096, 0), 0)
        self.assertEqual(gcs._proportional_col_segment(8192, 0, 5000), 8192)
        for bounds, pool_gb, pat in (
            ([8192, 8192], gib(4096), "too small"),
            ([5000, 5000], gib(10000), "after the split"),
        ):
            with self.assertRaisesRegex(RuntimeError, pat):
                gcs._split_pool_segments(
                    bounds,
                    ["seg0", "seg1"],
                    pool_gb,
                    0,
                    "test_pool",
                    include_bound_in_auto=True,
                )

        d_lay, e_lay = (
            gcs._GroupLayout(world, "sharding"),
            gcs._GroupLayout(moe, "moe_sharding"),
        )
        self.assertIsNone(
            gcs._Layout(
                d_lay,
                e_lay,
                [256],
                [],
                ([0], []),
                self.config,
                dense_mesh=(2, 4),
                expert_mesh=(2, 4),
            ).expert_mesh
        )
        for args, kw, pat in (
            (
                (d_lay, None, [256], [], ([0], []), self.config),
                {"dense_mesh": (2, 2)},
                "invalid dense mesh2d shape",
            ),
            (
                (d_lay, e_lay, [256], [64], ([0], [0]), self.config),
                {"dense_mesh": (2, 4), "expert_mesh": (2, 2)},
                "invalid expert mesh2d shape",
            ),
        ):
            with self.assertRaisesRegex(ValueError, pat):
                gcs._Layout(*args, **kw)
        bad_hcg = FakeHcg(world)
        bad_hcg._fsdp_comm_lists = lambda is_expert=False: [
            list(range(16)),
            list(range(16, 20)),
        ]
        with self.assertRaisesRegex(RuntimeError, "expected 16 for mesh"):
            gcs._build_mesh2d_subgroups(d_lay, (2, 4), bad_hcg)

    def test_build_mesh2d_muon_2d_gather_5tuple(self):
        world, moe, hcg = self._setup_mesh_groups(range(16), 2, [0, 2], 1)
        dense_1d = bucket(
            [param("d1")], world, grad_storage=numbered_grad_storage(256)
        )
        p2d = param("d2", 300, [15, 20])
        dense_2d = bucket(
            [p2d],
            world,
            act=HOOK_ACTION.REDUCE,
            grad_storage=numbered_grad_storage(300),
            _dst=11,
        )
        p2d.main_grad = dense_2d.grad_storage
        e2d_p = expert_param("e2", 63, [7, 9])
        expert_2d = bucket(
            [e2d_p],
            moe,
            act=HOOK_ACTION.REDUCE,
            grad_storage=numbered_grad_storage(63),
            _dst=2,
        )
        e2d_p.main_grad = expert_2d.grad_storage
        opt = muon_opt(world, moe, [dense_1d], [dense_2d, expert_2d])
        opt._hcg = hcg
        opt._parameter_list = [p2d, dense_1d._params[0], e2d_p]
        opt._create_backward_hook = lambda b, p: ("hook", b, p.name)

        with self._mesh_env({"gin_overlap_mesh_shape": "2x4"}, world_size=16):
            built = gcs.build_grad_comm_scheduler(opt)
        self.assertEqual(world.process_group.dev_comm_calls, [])
        self.assertEqual(moe.process_group.dev_comm_calls, [(2, True)])
        dense_g, expert_g = built.kwargs["gather"]
        self.assertEqual((len(dense_g), dense_g[0], dense_g[1]), (5, 1, 11))
        self.assertGreater(dense_g[4], 0)
        self.assertEqual((len(expert_g), expert_g[4]), (5, 0))

    def test_build_mesh2d_verify_group_never_runs_all_reduce_on_subgroups(self):
        # In mesh2d mode, every _GroupWindows verification all_reduce runs on
        # the parent group (world/moe) rather than the newly created row/col
        # subgroups so GIN-only subgroups never activate lazy collective channels.
        my_rank = 11
        world, moe, hcg = self._setup_mesh_groups(
            range(16),
            2,
            list(range(1, 16, 2)),
            1,
            my_rank=my_rank,
            auto_fsdp=True,
        )

        # 1) Mesh2d: every all_reduce runs on parent group (world/moe), never subgroups.
        mesh_calls = []

        def record_mesh_ar(tensor, op=None, group=None):
            mesh_calls.append((group, op, list(tensor.shape), tensor.dtype))

        gcs.scheduler = None
        opt = self.v2_opt([256, 128], [64, 32], hcg=hcg)
        with self._mesh_env(
            self.MESH_2X4_CONFIG,
            my_rank=my_rank,
            get_rank=0,
            all_reduce=record_mesh_ar,
        ):
            gcs.build_grad_comm_scheduler(opt)
        subgroups = {
            win.layout.group
            for win in (*opt._gin_scheduler_state[1:], *opt._gin_mesh_state)
        }
        for group, *_ in mesh_calls:
            self.assertNotIn(group, subgroups)
            self.assertIn(group, {world, moe})
        self.assertEqual(
            [
                group
                for group, op, sh, dt in mesh_calls
                if self._is_verify_ar(op, sh, dt)
            ],
            [world, world, moe, moe],
        )

        # 2) Direct mode: never calls dist.new_group() and verifies on world/moe.
        direct_calls = []

        def record_direct_ar(tensor, op=None, group=None):
            direct_calls.append((group, op, list(tensor.shape), tensor.dtype))

        def forbid_new_group(*args, **kwargs):
            raise AssertionError("direct mode must not call dist.new_group()")

        gcs.scheduler = None
        opt_direct = self.v2_opt([256, 128], [64, 32], hcg=hcg)
        with self._mesh_env(
            {"gin_overlap_inter_algo": "direct"},
            my_rank=my_rank,
            get_rank=0,
            new_group=forbid_new_group,
            all_reduce=record_direct_ar,
        ):
            gcs.build_grad_comm_scheduler(opt_direct)
        self.assertEqual(
            [
                group
                for group, op, sh, dt in direct_calls
                if self._is_verify_ar(op, sh, dt)
            ],
            [world, moe],
        )

        # 3) Remote failure on dense_col propagates through parent world without touching subgroups.
        for label, remote_vec in (
            ("remote dev_comm_usable == 0 on col", [0, -1, 1]),
            ("remote ranks_per_node mismatch on col", [1, -2, 2]),
        ):
            with self.subTest(label):
                gcs.scheduler = None
                _, base_new_group = self._make_fake_new_group(my_rank, 2)
                created_subgroups, seen_groups = [], []
                verify_count = 0

                def track_new_group(ranks, **kw):
                    grp = base_new_group(ranks)
                    created_subgroups.append(grp)
                    return grp

                def fail_second(tensor, op=None, group=None, _rem=remote_vec):
                    nonlocal verify_count
                    seen_groups.append(group)
                    if self._is_verify_ar(op, list(tensor.shape), tensor.dtype):
                        verify_count += 1
                        if verify_count == 2:
                            tensor.copy_(
                                paddle.minimum(
                                    tensor,
                                    paddle.to_tensor(_rem, dtype="int32"),
                                ),
                                False,
                            )

                opt_fail = self.v2_opt([256, 128], [64, 32], hcg=hcg)
                with (
                    self._mesh_env(
                        self.MESH_2X4_CONFIG,
                        my_rank=my_rank,
                        get_rank=0,
                        new_group=track_new_group,
                        all_reduce=fail_second,
                    ),
                    self.assertRaisesRegex(
                        RuntimeError,
                        "device communicator of the sharding_col group is unusable",
                    ),
                ):
                    gcs.build_grad_comm_scheduler(opt_fail)
                for group in seen_groups:
                    self.assertNotIn(group, created_subgroups)
                    self.assertIn(group, {world, moe})

    def test_mesh2d_step1_reconfigure_recomputes_all_mesh_rings(self):
        world, moe, hcg = self._setup_mesh_groups(
            range(16),
            2,
            list(range(0, 16, 2)),
            1,
            auto_fsdp=True,
            dense_pool_gb=gib(4096 * 4),
            expert_pool_gb=gib(4096 * 3),
        )
        opt = self.v2_opt([256, 1024, 512], [128, 512, 256], hcg=hcg)
        opt._parameter_list.append(opt._comm_buffer_list[-1]._params[0])
        with self._mesh_env(self.MESH_2X4_CONFIG, world_size=16) as created:
            built = gcs.build_grad_comm_scheduler(opt)
        old_table = built.kwargs["buckets"]
        self.assertEqual(len(old_table), 6)
        for row in old_table:
            self.assertEqual(len(row), 16)

        for idx in (0, 2, 1, 3, 5, 4):
            gcs.bucket_ready(opt._gin_buckets[idx], gcs.dist.ReduceOp.AVG)
        barriers = []
        with mock.patch.object(
            gcs.dist, "barrier", lambda group=None: barriers.append(group)
        ):
            gcs.finish_step(opt)

        self.assertEqual(barriers, [world, moe])
        self.assertGreater(len(created), 0)
        self.assertEqual(len(built.reconfigured), 1)
        reconf = built.reconfigured[0]
        self.assertEqual(
            (reconf["dense_order"], reconf["expert_order"]),
            ([0, 2, 1], [3, 5, 4]),
        )
        new_layout, new_table = opt._gin_scheduler_state[0], reconf["buckets"]
        self.assertEqual(new_table, new_layout.bucket_table())
        self.assertNotEqual(new_table, old_table)

        for old_row, new_row in zip(old_table, new_table):
            self.assertEqual(
                (old_row[:5], old_row[15]), (new_row[:5], new_row[15])
            )
            is_dense = new_row[0] == DENSE
            shard_bytes = new_row[3] * 4
            mesh_segments = (
                new_layout.dense_mesh_segments
                if is_dense
                else new_layout.expert_mesh_segments
            )
            mesh_rows, mesh_cols = (
                new_layout.dense_mesh if is_dense else new_layout.expert_mesh
            )
            checks = [
                (
                    "row_recv",
                    new_row[6 if is_dense else 5],
                    new_row[8 if is_dense else 7],
                    (mesh_cols - 1) * mesh_rows * shard_bytes,
                ),
                ("col_work", new_row[11], new_row[12], mesh_rows * shard_bytes),
                (
                    "col_recv",
                    new_row[13],
                    new_row[14],
                    (mesh_rows - 1) * shard_bytes,
                ),
            ]
            if is_dense:
                checks.insert(
                    0,
                    (
                        "row_send",
                        new_row[9],
                        new_row[10],
                        mesh_cols * mesh_rows * shard_bytes,
                    ),
                )
            else:
                self.assertEqual((new_row[9], new_row[10]), (0, -1))
                self.assertNotIn("row_send", mesh_segments)
            for key, offset, depth, span in checks:
                seg = mesh_segments[key]
                self.assertGreaterEqual(depth, 1)
                self.assertLessEqual(depth, 3)
                self.assertGreaterEqual(offset, seg.base)
                self.assertLessEqual(offset + span, seg.base + seg.size)

    def test_mesh2d_per_group_rail_and_config_consistency(self):
        base_cfg = {
            "gin_overlap_inter_algo": "mesh2d",
            "gin_overlap_mesh_shape": "2x2",
        }

        def fsdp(is_expert=False):
            return (
                [[0, 1], [2, 3], [4, 5], [6, 7]]
                if is_expert
                else [list(range(8))]
            )

        # 1) Default 'rail': dense mesh2d uses RAIL, moe rpn=2 falls back to direct FULL.
        _, _, hcg = self._setup_mesh_groups(
            range(8), 2, [0, 1], 2, fsdp_lists=fsdp
        )
        opt = self.v2_opt(
            dense_numels=[256, 128], expert_numels=[64, 32], hcg=hcg
        )
        with self._mesh_env(base_cfg):
            built = gcs.build_grad_comm_scheduler(opt)
        self.assertIsInstance(built, RecordingScheduler)
        _, dense_win, expert_win = opt._gin_scheduler_state
        dense_col_win, expert_col_win = opt._gin_mesh_state
        self.assertEqual(
            (
                dense_win.gin_rail_only,
                dense_col_win.gin_rail_only,
                expert_win.gin_rail_only,
                expert_col_win,
            ),
            (True, True, False, None),
        )

        # 2) Full mode uses FULL on both groups; mismatched settings reject before new_group.
        gcs.scheduler = None
        opt_full = self.v2_opt(
            dense_numels=[256, 128], expert_numels=[64, 32], hcg=hcg
        )
        with self._mesh_env(
            {**base_cfg, "gin_overlap_connection_type": "full"}
        ):
            built_full = gcs.build_grad_comm_scheduler(opt_full)
        self.assertIsInstance(built_full, RecordingScheduler)
        _, d_win_f, e_win_f = opt_full._gin_scheduler_state
        d_col_win_f, e_col_win_f = opt_full._gin_mesh_state
        self.assertEqual(
            (
                d_win_f.gin_rail_only,
                d_col_win_f.gin_rail_only,
                e_win_f.gin_rail_only,
                e_col_win_f,
            ),
            (False, False, False, None),
        )

        # Direct rail_only=True on moe_sharding_row with rpn > 1 raises.
        bad_moe_row = gcs._GroupLayout(
            FakeGroup([0, 1], rank=0, group_id=9, ranks_per_node=2),
            "moe_sharding_row",
        )
        with self.assertRaisesRegex(
            RuntimeError,
            r"moe_sharding group has ranks_per_node=2.*NCCL_GIN_CONNECTION_RAIL",
        ):
            gcs._validate_gin_connection_topology(bad_moe_row, True)

        gcs.scheduler = None
        ng_calls = []
        with (
            self._mesh_env(
                base_cfg,
                new_group=lambda r, **kw: ng_calls.append(list(r)),
                all_reduce=two_rank_max_all_reduce(
                    [
                        (4, "rail", True, "mesh2d", 32, (2, 2)),
                        (2, "rail", False, "mesh2d", 32),
                    ]
                ),
            ),
            self.assertRaisesRegex(
                RuntimeError,
                "GIN communicator settings .* differ between ranks",
            ),
        ):
            gcs.build_grad_comm_scheduler(
                self.v2_opt(
                    dense_numels=[256, 128],
                    expert_numels=[64, 32],
                    hcg=hcg,
                )
            )
        self.assertEqual(ng_calls, [])

    def test_mismatched_mesh2d_config_raises_before_strategy_layout_and_dev_comm(
        self,
    ):
        a, t, sh = (
            "gin_overlap_inter_algo",
            "gin_overlap_mesh_threshold",
            "gin_overlap_mesh_shape",
        )
        cases = (
            (
                "algo mesh2d vs direct",
                8,
                {a: "mesh2d"},
                gin_cfg_pair(d_algo="direct"),
                a,
            ),
            (
                "algo mesh2d vs auto 2n",
                4,
                {a: "mesh2d"},
                gin_cfg_pair(d_algo="auto"),
                a,
            ),
            ("thr 1 vs 32", 8, {t: 1}, gin_cfg_pair(d_thr=32), t),
            (
                "shape 2x2 vs None",
                8,
                {a: "mesh2d", sh: "2x2"},
                gin_cfg_pair(d_algo="mesh2d"),
                sh,
            ),
            (
                "shape 2x4 vs None",
                8,
                {a: "auto", sh: "2x4"},
                gin_cfg_pair(),
                sh,
            ),
            (
                "exp algo mismatch",
                8,
                {a: "mesh2d"},
                gin_cfg_pair(d_algo="mesh2d", e_algo="direct"),
                a,
            ),
            (
                "exp thr mismatch",
                8,
                {t: 1},
                gin_cfg_pair(d_thr=1, e_thr=32),
                t,
            ),
        )
        for case, ws, cfg_ov, peer_cfgs, cfg_field in cases:
            with self.subTest(case):
                world, moe, hcg = self._setup_mesh_groups(
                    range(ws), 2, list(range(0, ws, 2)), 1
                )
                ng_calls = []
                with (
                    self._mesh_env(
                        cfg_ov,
                        new_group=lambda r, **kw: ng_calls.append(list(r)),
                        all_reduce=two_rank_max_all_reduce(peer_cfgs),
                    ),
                    mock.patch.object(gcs, "_resolve_inter_strategy") as m_res,
                    mock.patch.object(gcs, "_Layout") as m_lay,
                    self.assertRaisesRegex(
                        RuntimeError,
                        rf"GIN communicator settings .* differ between ranks.*sharding_configs\.{cfg_field}",
                    ),
                ):
                    gcs.build_grad_comm_scheduler(
                        self.v2_opt([256, 128], [64, 32], hcg=hcg)
                    )
                m_res.assert_not_called()
                m_lay.assert_not_called()
                self.assertEqual(
                    (
                        ng_calls,
                        world.process_group.dev_comm_calls,
                        moe.process_group.dev_comm_calls,
                        gcs.scheduler,
                    ),
                    ([], [], [], None),
                )

    def test_mesh2d_subgroups_pass_num_rma_ctx_zero_nccl_config(self):
        my_rank = 11
        _, _, hcg = self._setup_mesh_groups(
            range(16),
            2,
            list(range(1, 16, 2)),
            1,
            my_rank=my_rank,
            auto_fsdp=True,
        )
        opt = self.v2_opt([256, 128], [64, 32], hcg=hcg)
        sentinel_cfg, config_requests, created_calls = object(), [], []
        _, base_ng = self._make_fake_new_group(my_rank, 2)

        def recording_ng(ranks, nccl_config=None):
            created_calls.append((list(ranks), nccl_config))
            return base_ng(ranks)

        def recording_create_nccl_config(cfg):
            config_requests.append(dict(cfg))
            return sentinel_cfg

        with self._mesh_env(
            self.MESH_2X4_CONFIG,
            my_rank=my_rank,
            get_rank=0,
            new_group=recording_ng,
            create_nccl_config=recording_create_nccl_config,
        ):
            gcs.build_grad_comm_scheduler(opt)
        self.assertEqual(
            config_requests, [{"num_rma_ctx": 0}, {"num_rma_ctx": 0}]
        )
        self.assertEqual(len(created_calls), 22)
        for _, cfg in created_calls:
            self.assertIs(cfg, sentinel_cfg)

    def test_create_mesh2d_new_groups_nccl_config_and_create_api(self):
        mesh_layout = gcs._Mesh2DLayout(rows=2, cols=2, ranks_per_node=1)
        for exc_cls, msg in (
            (TypeError, "unexpected keyword argument 'num_rma_ctx'"),
            (RuntimeError, "num_rma_ctx needs NCCL"),
            (ValueError, "invalid"),
        ):
            with (
                mock.patch.object(
                    gcs.dist, "create_nccl_config", side_effect=exc_cls(msg)
                ),
                self.assertRaisesRegex(exc_cls, msg),
            ):
                gcs._create_mesh2d_new_groups(
                    [list(range(4))], mesh_layout, "sharding"
                )
        with mock.patch.object(
            paddle.distributed.collective, "_default_backend", None
        ):
            self.assertIsNone(gcs.dist.create_nccl_config({"num_rma_ctx": 0}))

        core = paddle.base.core
        if hasattr(core, "NCCLConfig"):
            self.assertIsNotNone(core.NCCLConfig.create())
            self.assertIsNotNone(core.NCCLConfig.create(num_rma_ctx=-1))
            with self.assertRaises(ValueError):
                core.NCCLConfig.create(num_rma_ctx=-2)
            if (
                paddle.is_compiled_with_cuda()
                and not paddle.is_compiled_with_rocm()
                and hasattr(core, "nccl_version")
                and core.nccl_version() >= 23007
            ):
                self.assertIsInstance(
                    core.NCCLConfig.create(num_rma_ctx=0), core.NCCLConfig
                )
                self.assertIsInstance(
                    core.NCCLConfig.create(
                        commName="mesh2d_ut", ll_buffsize=0, num_rma_ctx=0
                    ),
                    core.NCCLConfig,
                )
                with mock.patch.object(
                    paddle.distributed.collective, "_default_backend", "nccl"
                ):
                    self.assertIsInstance(
                        gcs.dist.create_nccl_config({"num_rma_ctx": 0}),
                        core.NCCLConfig,
                    )

    def test_mesh2d_log_holds_counts_row_send_and_row_recv_accurately(self):
        # 2x4 mesh (N=8), L=2 -> dense pool 264 KiB gives exact holds=3;
        # expert has no row_send (only row_recv slot = 6 * 4 KiB = 24 KiB),
        # so 112 KiB gives holds=4 (vs holds=3 for direct 32 KiB slot).
        cfg = sharding_config(
            gin_overlap_dense_recv_pool_gb=gib(264 * 1024),
            gin_overlap_expert_recv_pool_gb=gib(112 * 1024),
        )
        _, msg = self._capture_layout_log(
            [16 * 1024, 16 * 1024], [8 * 1024, 8 * 1024], cfg, mesh=(2, 4)
        )
        for tok in (
            "dense intra-node segment",
            "median slot 0.0 MiB, holds 3)",
            "row_send 0.000 GiB (median slot 0.0 MiB, holds 3), row_recv 0.000 GiB (median slot 0.0 MiB, holds 3))",
            "expert segment 0.000 GiB (set, lower bound 0.000, row_recv 0.000 GiB (median slot 0.0 MiB, holds 4))",
        ):
            self.assertIn(tok, msg)
        self.assertNotIn("holds 7", msg)
        self.assertEqual(msg.count("row_send "), 1)


class TestMesh2DEndToEndSimulation(SingleProcessTestCase):
    """End-to-end numerical & protocol simulation of the full two-hop mesh2d
    pipeline (INTRA_COPY -> INTRA_SUM -> ROW_PUT -> ROW_SUM -> COL_PUT ->
    FINAL_SUM -> Two-hop 2D GATHER) across 2 steps with ring wrap-around."""

    @staticmethod
    def _ring_sum(sources, self_index, scale=None):
        """Matches the exact (self_index + 1 + step) % count ring summation
        order in sum.cu (LaunchMeshIntraSum / LaunchMeshRowSum /
        LaunchMeshFinalSum) so float32 results align bit-for-bit."""
        import numpy as np

        acc = np.zeros_like(sources[0], dtype=np.float32)
        for step in range(len(sources)):
            val = sources[(self_index + 1 + step) % len(sources)].astype(
                np.float32
            )
            if scale is not None:
                val = np.float32(val * np.float32(scale))
            acc = np.float32(acc + val)
        return acc

    def _check_peers(self, host, base, count, skip, target, exact=False):
        cmp_fn = self.assertEqual if exact else self.assertGreaterEqual
        for i in range(count):
            if i != skip:
                cmp_fn(int(host[base + i]), target)

    def _sim_mesh_row_put(self, state, bucket_state):
        layout = state.mesh_layout
        target = bucket_state.credit_target(bucket_state.row[8])
        block_len = bucket_state.row_block_numel
        for global_rank in range(state.world_size):
            row_idx = layout.row(global_rank)
            col_idx = layout.col(global_rank)
            local_idx = layout.local(global_rank)
            for step in range(layout.cols - 1):
                peer_col = (col_idx + 1 + step) % layout.cols
                self.assertGreaterEqual(
                    int(
                        state.row_host[global_rank][state.credit_row + peer_col]
                    ),
                    target,
                )
                peer_global = layout.rank(row_idx, peer_col, local_idx)
                self.assertEqual(layout.local(peer_global), local_idx)
                self.assertEqual(layout.row(peer_global), row_idx)
                dst_slot = col_idx - (1 if col_idx > peer_col else 0)
                src_start = bucket_state.row_send_offset + peer_col * block_len
                dst_start = bucket_state.row_recv_offset + dst_slot * block_len
                state.row_recv[peer_global][
                    dst_start : dst_start + block_len
                ] = state.row_recv[global_rank][
                    src_start : src_start + block_len
                ]
                state.row_host[peer_global][bucket_state.row_signal] += 1

    def _sim_mesh_col_put(self, state, bucket_state):
        layout = state.mesh_layout
        target = bucket_state.credit_target(bucket_state.row[14])
        shard_numel = bucket_state.shard_numel
        for global_rank in range(state.world_size):
            row_idx = layout.row(global_rank)
            col_idx = layout.col(global_rank)
            local_idx = layout.local(global_rank)
            for step in range(layout.rows - 1):
                peer_row = (row_idx + 1 + step) % layout.rows
                self.assertGreaterEqual(
                    int(
                        state.col_host[global_rank][state.credit_col + peer_row]
                    ),
                    target,
                )
                peer_global = layout.rank(peer_row, col_idx, local_idx)
                self.assertEqual(layout.local(peer_global), local_idx)
                self.assertEqual(layout.col(peer_global), col_idx)
                dst_slot = row_idx - (1 if row_idx > peer_row else 0)
                src_start = (
                    bucket_state.col_work_offset + peer_row * shard_numel
                )
                dst_start = (
                    bucket_state.col_recv_offset + dst_slot * shard_numel
                )
                state.col_recv[peer_global][
                    dst_start : dst_start + shard_numel
                ] = state.col_recv[global_rank][
                    src_start : src_start + shard_numel
                ]
                state.col_host[peer_global][bucket_state.col_signal] += 1

    def _sim_mesh_row_sum(self, state, bucket_state, step_idx):
        layout = state.mesh_layout
        block_len = bucket_state.row_block_numel
        col_work_target = bucket_state.credit_target(bucket_state.row[12])
        for global_rank in range(state.world_size):
            row_idx = layout.row(global_rank)
            col_idx = layout.col(global_rank)
            local_idx = layout.local(global_rank)
            self.assertEqual(
                int(state.row_host[global_rank][bucket_state.row_signal]),
                (step_idx + 1) * (layout.cols - 1),
            )
            self._check_peers(
                state.col_host[global_rank],
                state.credit_col,
                layout.rows,
                row_idx,
                col_work_target,
            )
            sources = []
            for source_col in range(layout.cols):
                if source_col == col_idx:
                    start = (
                        bucket_state.row_send_offset + source_col * block_len
                    )
                else:
                    slot = source_col - (1 if source_col > col_idx else 0)
                    start = bucket_state.row_recv_offset + slot * block_len
                sources.append(
                    state.row_recv[global_rank][start : start + block_len]
                )
            state.col_recv[global_rank][
                bucket_state.col_work_offset : bucket_state.col_work_offset
                + block_len
            ] = self._ring_sum(sources, col_idx)
            for peer_col in range(layout.cols):
                if peer_col != col_idx:
                    peer_global = layout.rank(row_idx, peer_col, local_idx)
                    state.row_host[peer_global][state.credit_row + col_idx] += 1

    def _sim_mesh_final_sum(self, state, bucket_state, step_idx):
        layout = state.mesh_layout
        shard_numel = bucket_state.shard_numel
        outputs = {}
        for global_rank in range(state.world_size):
            row_idx = layout.row(global_rank)
            col_idx = layout.col(global_rank)
            local_idx = layout.local(global_rank)
            self.assertEqual(
                int(state.col_host[global_rank][bucket_state.col_signal]),
                (step_idx + 1) * (layout.rows - 1),
            )
            sources = []
            for source_row in range(layout.rows):
                if source_row == row_idx:
                    start = (
                        bucket_state.col_work_offset + source_row * shard_numel
                    )
                else:
                    slot = source_row - (1 if source_row > row_idx else 0)
                    start = bucket_state.col_recv_offset + slot * shard_numel
                sources.append(
                    state.col_recv[global_rank][start : start + shard_numel]
                )
            result = self._ring_sum(sources, row_idx, scale=bucket_state.scale)
            dst_start = bucket_state.send_offset + global_rank * shard_numel
            state.send_buf[global_rank][dst_start : dst_start + shard_numel] = (
                result
            )
            outputs[global_rank] = result
            for peer_row in range(layout.rows):
                if peer_row != row_idx:
                    peer_global = layout.rank(peer_row, col_idx, local_idx)
                    state.col_host[peer_global][state.credit_col + row_idx] += 1
        return outputs

    def _sim_two_hop_gather(
        self, state, bucket_state, step_idx, bucket_idx, owner, expected_shards
    ):
        import numpy as np

        layout = state.mesh_layout
        ranks_per_node = layout.ranks_per_node
        mesh_cols = layout.cols
        mesh_rows = layout.rows
        shard_numel = bucket_state.shard_numel
        owner_row = layout.row(owner)
        owner_col = layout.col(owner)
        owner_local = layout.local(owner)
        gather_row_counter = (state.gather_row_base + 8 * bucket_idx) // 8
        gather_intra_counter = (
            state.gather_intra_base + bucket_idx * 16 * 8
        ) // 8
        gather_col_counter = (state.gather_col_base + 8 * bucket_idx) // 8

        def copy_shard(src, dst, offset, count, hosts, counter_index):
            state.send_buf[dst][offset : offset + count] = state.send_buf[src][
                offset : offset + count
            ]
            hosts[dst][counter_index] += 1

        for global_rank in range(state.world_size):
            node, local_rank = divmod(global_rank, ranks_per_node)
            if local_rank != owner_local:
                copy_shard(
                    global_rank,
                    node * ranks_per_node + owner_local,
                    bucket_state.send_offset + global_rank * shard_numel,
                    shard_numel,
                    state.row_host,
                    gather_intra_counter + local_rank,
                )
        for global_rank in range(state.world_size):
            node, local_rank = divmod(global_rank, ranks_per_node)
            row_idx = layout.row(global_rank)
            col_idx = layout.col(global_rank)
            if local_rank == owner_local and col_idx != owner_col:
                self._check_peers(
                    state.row_host[global_rank],
                    gather_intra_counter,
                    ranks_per_node,
                    owner_local,
                    step_idx + 1,
                    exact=True,
                )
                target_global = layout.rank(row_idx, owner_col, owner_local)
                self.assertEqual(
                    (layout.row(target_global), layout.local(target_global)),
                    (row_idx, owner_local),
                )
                copy_shard(
                    global_rank,
                    target_global,
                    bucket_state.send_offset
                    + node * ranks_per_node * shard_numel,
                    ranks_per_node * shard_numel,
                    state.row_host,
                    gather_row_counter,
                )
        for global_rank in range(state.world_size):
            row_idx = layout.row(global_rank)
            col_idx = layout.col(global_rank)
            local_rank = layout.local(global_rank)
            if (
                local_rank == owner_local
                and col_idx == owner_col
                and row_idx != owner_row
            ):
                self._check_peers(
                    state.row_host[global_rank],
                    gather_intra_counter,
                    ranks_per_node,
                    owner_local,
                    step_idx + 1,
                    exact=True,
                )
                self.assertEqual(
                    int(state.row_host[global_rank][gather_row_counter]),
                    (step_idx + 1) * (mesh_cols - 1),
                )
                copy_shard(
                    global_rank,
                    owner,
                    bucket_state.send_offset
                    + row_idx * layout.row_stride * shard_numel,
                    layout.row_stride * shard_numel,
                    state.col_host,
                    gather_col_counter,
                )
        self._check_peers(
            state.row_host[owner],
            gather_intra_counter,
            ranks_per_node,
            owner_local,
            step_idx + 1,
            exact=True,
        )
        self.assertEqual(
            int(state.row_host[owner][gather_row_counter]),
            (step_idx + 1) * (mesh_cols - 1),
        )
        self.assertEqual(
            int(state.col_host[owner][gather_col_counter]),
            (step_idx + 1) * (mesh_rows - 1),
        )
        for global_rank in range(state.world_size):
            offset = bucket_state.send_offset + global_rank * shard_numel
            np.testing.assert_array_equal(
                state.send_buf[owner][offset : offset + shard_numel],
                expected_shards[global_rank],
            )

    def _run_mesh2d_simulation(self, mesh_rows, mesh_cols, ranks_per_node):
        import numpy as np

        mesh_layout = gcs._Mesh2DLayout(
            rows=mesh_rows,
            cols=mesh_cols,
            ranks_per_node=ranks_per_node,
            col_major=False,
        )
        num_nodes = mesh_rows * mesh_cols
        world_size = mesh_layout.total_size
        shard_numels, order = [8, 12, 16], [2, 0, 1]
        bucket_numels = [shard * world_size for shard in shard_numels]
        world = FakeGroup(
            range(world_size),
            rank=0,
            group_id=1,
            ranks_per_node=ranks_per_node,
        )
        with mock.patch.dict(
            os.environ, {"PADDLE_LOCAL_SIZE": str(ranks_per_node)}
        ):
            dense_group_layout = gcs._GroupLayout(world, "sharding")
        max_shard = max(shard_numels)
        tight_pool = max(
            (
                gcs._align(
                    (ranks_per_node - 1) * num_nodes * max_shard * 4, 4096
                )
                if ranks_per_node > 1
                else 0
            )
            + gcs._align(mesh_cols * mesh_rows * max_shard * 4, 4096)
            + gcs._align((mesh_cols - 1) * mesh_rows * max_shard * 4, 4096),
            max(bucket_numels) * 4,
        )
        cfg = sharding_config(
            gin_overlap_dense_recv_pool_gb=gib(tight_pool),
            gin_overlap_expert_recv_pool_gb=0.0,
        )
        layout = gcs._Layout(
            dense_group_layout,
            None,
            bucket_numels,
            [],
            (order, []),
            cfg,
            dense_mesh=(mesh_rows, mesh_cols),
        )
        table = layout.bucket_table()
        self.assertEqual(len(table), 3)
        for row in table:
            self.assertEqual(len(row), 16)

        state = SimpleNamespace(
            mesh_layout=mesh_layout,
            world_size=world_size,
            row_host=[
                np.zeros(layout.dense_host_bytes // 8, dtype=np.uint64)
                for _ in range(world_size)
            ],
            col_host=[
                np.zeros(layout.dense_col_host_bytes // 8, dtype=np.uint64)
                for _ in range(world_size)
            ],
            credit_intra=layout.credit[0] // 8,
            credit_row=layout.credit[1] // 8,
            credit_col=layout.credit_dense_col // 8,
            gather_row_base=layout.gather_dense[0],
            gather_intra_base=layout.gather_dense[1],
            gather_col_base=layout.gather_dense_col,
        )
        send_len = max(layout.dense_send_bytes, 4096) // 4
        row_recv_len = max(layout.dense_recv_bytes, 4096) // 4
        col_recv_len = max(layout.dense_col_recv_bytes, 4096) // 4
        rng = np.random.default_rng(
            42 + mesh_rows * 100 + mesh_cols * 10 + ranks_per_node
        )
        extra_scales = [1.0, 2.5, 0.75]
        owners = [0, world_size // 2, world_size - 1]

        for step_idx in range(2):
            state.send_buf = [
                np.zeros(send_len, dtype=np.float32) for _ in range(world_size)
            ]
            state.row_recv = [
                np.full(row_recv_len, np.nan, dtype=np.float32)
                for _ in range(world_size)
            ]
            state.col_recv = [
                np.full(col_recv_len, np.nan, dtype=np.float32)
                for _ in range(world_size)
            ]
            orig_grads = {}
            for bucket_idx, shard_numel in enumerate(shard_numels):
                grad_all = rng.uniform(
                    -2.0, 2.0, size=(world_size, world_size, shard_numel)
                ).astype(np.float32)
                orig_grads[bucket_idx] = grad_all
                send_offset = table[bucket_idx][1] // 4
                for global_rank in range(world_size):
                    state.send_buf[global_rank][
                        send_offset : send_offset + world_size * shard_numel
                    ] = grad_all[global_rank].reshape(-1)

            for pos, bucket_idx in enumerate(order):
                row = table[bucket_idx]

                def credit_target(depth, _step=step_idx, _pos=pos):
                    if depth < 0:
                        return 0
                    return max(0, _step * len(order) + _pos - depth + 1)

                bucket_state = SimpleNamespace(
                    row=row,
                    send_offset=row[1] // 4,
                    intra_offset=row[5] // 4,
                    row_recv_offset=row[6] // 4,
                    row_send_offset=row[9] // 4,
                    col_work_offset=row[11] // 4,
                    col_recv_offset=row[13] // 4,
                    row_signal=row[2] // 8,
                    intra_arrive=row[4] // 8,
                    col_signal=row[15] // 8,
                    shard_numel=row[3],
                    row_block_numel=mesh_rows * row[3],
                    scale=np.float32(
                        extra_scales[bucket_idx] / float(world_size)
                    ),
                    credit_target=credit_target,
                )
                # Stages 1-2: INTRA_COPY -> INTRA_SUM (col-major into row_send + intra_credit)
                if ranks_per_node > 1:
                    intra_target = bucket_state.credit_target(row[7])
                    for global_rank in range(world_size):
                        node, local_rank = divmod(global_rank, ranks_per_node)
                        self._check_peers(
                            state.row_host[global_rank],
                            state.credit_intra,
                            ranks_per_node,
                            local_rank,
                            intra_target,
                        )
                        for peer_local in range(ranks_per_node):
                            if peer_local == local_rank:
                                continue
                            peer_global = node * ranks_per_node + peer_local
                            dst_slot = local_rank - (
                                1 if peer_local < local_rank else 0
                            )
                            for node_idx in range(num_nodes):
                                src_off = (
                                    bucket_state.send_offset
                                    + (node_idx * ranks_per_node + peer_local)
                                    * bucket_state.shard_numel
                                )
                                dst_off = (
                                    bucket_state.intra_offset
                                    + (dst_slot * num_nodes + node_idx)
                                    * bucket_state.shard_numel
                                )
                                state.row_recv[peer_global][
                                    dst_off : dst_off + bucket_state.shard_numel
                                ] = state.send_buf[global_rank][
                                    src_off : src_off + bucket_state.shard_numel
                                ]
                            state.row_host[peer_global][
                                bucket_state.intra_arrive + local_rank
                            ] += 1
                row_send_target = bucket_state.credit_target(row[10])
                for global_rank in range(world_size):
                    node, local_rank = divmod(global_rank, ranks_per_node)
                    self._check_peers(
                        state.row_host[global_rank],
                        bucket_state.intra_arrive,
                        ranks_per_node,
                        local_rank,
                        step_idx + 1,
                        exact=True,
                    )
                    self._check_peers(
                        state.row_host[global_rank],
                        state.credit_row,
                        mesh_cols,
                        node % mesh_cols,
                        row_send_target,
                    )
                    for out_col in range(mesh_cols):
                        for out_row in range(mesh_rows):
                            in_node = out_row * mesh_cols + out_col
                            sources = []
                            for peer_local in range(ranks_per_node):
                                if peer_local == local_rank:
                                    off = (
                                        bucket_state.send_offset
                                        + (
                                            in_node * ranks_per_node
                                            + local_rank
                                        )
                                        * bucket_state.shard_numel
                                    )
                                    sources.append(
                                        state.send_buf[global_rank][
                                            off : off + bucket_state.shard_numel
                                        ]
                                    )
                                else:
                                    slot = peer_local - (
                                        1 if peer_local > local_rank else 0
                                    )
                                    off = (
                                        bucket_state.intra_offset
                                        + (slot * num_nodes + in_node)
                                        * bucket_state.shard_numel
                                    )
                                    sources.append(
                                        state.row_recv[global_rank][
                                            off : off + bucket_state.shard_numel
                                        ]
                                    )
                            dst_off = (
                                bucket_state.row_send_offset
                                + (out_col * mesh_rows + out_row)
                                * bucket_state.shard_numel
                            )
                            state.row_recv[global_rank][
                                dst_off : dst_off + bucket_state.shard_numel
                            ] = self._ring_sum(sources, local_rank)
                    for peer_local in range(ranks_per_node):
                        if peer_local != local_rank:
                            state.row_host[node * ranks_per_node + peer_local][
                                state.credit_intra + local_rank
                            ] += 1

                # Stages 3-7: ROW_PUT -> ROW_SUM -> COL_PUT -> FINAL_SUM -> Two-Hop 2D GATHER
                self._sim_mesh_row_put(state, bucket_state)
                self._sim_mesh_row_sum(state, bucket_state, step_idx)
                self._sim_mesh_col_put(state, bucket_state)
                expected_shards = self._sim_mesh_final_sum(
                    state, bucket_state, step_idx
                )
                for global_rank in range(world_size):
                    ref = orig_grads[bucket_idx][:, global_rank, :].astype(
                        np.float64
                    ).sum(axis=0) * float(bucket_state.scale)
                    np.testing.assert_allclose(
                        expected_shards[global_rank], ref, rtol=1e-5, atol=1e-5
                    )
                self._sim_two_hop_gather(
                    state,
                    bucket_state,
                    step_idx,
                    bucket_idx,
                    owners[bucket_idx],
                    expected_shards,
                )

    def _run_expert_colmajor_mesh2d_simulation(self, mesh_rows, mesh_cols):
        """End-to-end simulation of column-major expert mesh2d (L == 1,
        E = R * C, global_rank = col * R + row) without row_send / prep:
        ROW_PUT (direct from send_window) -> ROW_SUM (self_values direct from
        send_window) -> COL_PUT -> FINAL_SUM -> Col-Major Two-Hop 2D GATHER."""
        import numpy as np

        mesh_layout = gcs._Mesh2DLayout(
            rows=mesh_rows, cols=mesh_cols, ranks_per_node=1, col_major=True
        )
        expert_size = mesh_layout.total_size
        shard_numels, order = [8, 12, 16], [2, 0, 1]
        dense_numels = [4 * expert_size * 4]
        expert_numels = [shard * expert_size for shard in shard_numels]
        world = FakeGroup(
            range(expert_size), rank=0, group_id=1, ranks_per_node=1
        )
        moe = FakeGroup(
            range(expert_size), rank=0, group_id=2, ranks_per_node=1
        )
        with mock.patch.dict(os.environ, {"PADDLE_LOCAL_SIZE": "1"}):
            dense_group_layout = gcs._GroupLayout(world, "sharding")
            expert_group_layout = gcs._GroupLayout(moe, "moe_sharding")

        max_shard = max(shard_numels)
        # Tight expert recv pool at exact (E - R) * max_shard lower bound (no row_send).
        tight_expert_pool = gcs._align(
            (mesh_cols - 1) * mesh_rows * max_shard * 4, 4096
        )
        cfg = sharding_config(
            gin_overlap_dense_recv_pool_gb=0.0,
            gin_overlap_expert_recv_pool_gb=gib(tight_expert_pool),
        )
        layout = gcs._Layout(
            dense_group_layout,
            expert_group_layout,
            dense_numels,
            expert_numels,
            ([0], order),
            cfg,
            expert_mesh=(mesh_rows, mesh_cols),
        )
        self.assertEqual(layout.lower_bounds[2], tight_expert_pool)
        self.assertNotIn("row_send", layout.expert_mesh_segments)
        table = layout.bucket_table()[1:]  # skip the single dummy dense bucket
        self.assertEqual(len(table), 3)
        for row in table:
            self.assertEqual(len(row), 16)
            self.assertEqual((row[0], row[9], row[10]), (EXPERT, 0, -1))

        row_host = [
            np.zeros(layout.expert_host_bytes // 8, dtype=np.uint64)
            for _ in range(expert_size)
        ]
        col_host = [
            np.zeros(layout.expert_col_host_bytes // 8, dtype=np.uint64)
            for _ in range(expert_size)
        ]
        credit_row = layout.credit[2] // 8
        credit_col = layout.credit_expert_col // 8
        gather_row_base = layout.gather_expert[0]
        gather_col_base = layout.gather_expert_col

        send_len = max(layout.expert_send_bytes, 4096) // 4
        row_recv_len = max(layout.expert_recv_bytes, 4096) // 4
        col_recv_len = max(layout.expert_col_recv_bytes, 4096) // 4
        rng = np.random.default_rng(1337 + mesh_rows * 100 + mesh_cols)
        extra_scales = [1.0, 2.5, 0.75]
        owners = [0, expert_size // 2, expert_size - 1]

        for step_idx in range(2):
            send_buf = [
                np.zeros(send_len, dtype=np.float32) for _ in range(expert_size)
            ]
            row_recv = [
                np.full(row_recv_len, np.nan, dtype=np.float32)
                for _ in range(expert_size)
            ]
            col_recv = [
                np.full(col_recv_len, np.nan, dtype=np.float32)
                for _ in range(expert_size)
            ]
            orig_grads = {}
            for bucket_idx, shard_numel in enumerate(shard_numels):
                grad_all = rng.uniform(
                    -2.0, 2.0, size=(expert_size, expert_size, shard_numel)
                ).astype(np.float32)
                orig_grads[bucket_idx] = grad_all
                send_offset = table[bucket_idx][1] // 4
                for global_rank in range(expert_size):
                    send_buf[global_rank][
                        send_offset : send_offset + expert_size * shard_numel
                    ] = grad_all[global_rank].reshape(-1)

            for pos, bucket_idx in enumerate(order):
                row = table[bucket_idx]
                send_offset = row[1] // 4
                row_recv_offset = (
                    row[5] // 4
                )  # expert row_recv is recv_offset[0]
                col_work_offset = row[11] // 4
                col_recv_offset = row[13] // 4
                row_signal = row[2] // 8
                col_signal = row[15] // 8
                shard_numel = row[3]
                row_block_numel = mesh_rows * shard_numel
                scale = np.float32(
                    extra_scales[bucket_idx] / float(expert_size)
                )

                def credit_target(depth, _step=step_idx, _pos=pos):
                    if depth < 0:
                        return 0
                    return max(0, _step * len(order) + _pos - depth + 1)

                # Stage 1: ROW_PUT directly from send_window[peer_col * R] -> peer's row_recv
                row_recv_target = credit_target(row[7])
                for global_rank in range(expert_size):
                    col_idx = mesh_layout.col(global_rank)
                    row_idx = mesh_layout.row(global_rank)
                    for step in range(mesh_cols - 1):
                        peer_col = (col_idx + 1 + step) % mesh_cols
                        self.assertGreaterEqual(
                            int(row_host[global_rank][credit_row + peer_col]),
                            row_recv_target,
                        )
                        peer_global = mesh_layout.rank(row_idx, peer_col)
                        dst_slot = col_idx - (1 if col_idx > peer_col else 0)
                        src_start = send_offset + peer_col * row_block_numel
                        dst_start = row_recv_offset + dst_slot * row_block_numel
                        row_recv[peer_global][
                            dst_start : dst_start + row_block_numel
                        ] = send_buf[global_rank][
                            src_start : src_start + row_block_numel
                        ]
                        row_host[peer_global][row_signal] += 1

                # Stage 2: ROW_SUM reads self directly from send_window[my_col * R] + row_recv
                col_work_target = credit_target(row[12])
                for global_rank in range(expert_size):
                    col_idx = mesh_layout.col(global_rank)
                    row_idx = mesh_layout.row(global_rank)
                    self.assertEqual(
                        int(row_host[global_rank][row_signal]),
                        (step_idx + 1) * (mesh_cols - 1),
                    )
                    self._check_peers(
                        col_host[global_rank],
                        credit_col,
                        mesh_rows,
                        row_idx,
                        col_work_target,
                    )
                    sources = []
                    for source_col in range(mesh_cols):
                        if source_col == col_idx:
                            start = send_offset + col_idx * row_block_numel
                            sources.append(
                                send_buf[global_rank][
                                    start : start + row_block_numel
                                ]
                            )
                        else:
                            slot = source_col - (
                                1 if source_col > col_idx else 0
                            )
                            start = row_recv_offset + slot * row_block_numel
                            sources.append(
                                row_recv[global_rank][
                                    start : start + row_block_numel
                                ]
                            )
                    col_recv[global_rank][
                        col_work_offset : col_work_offset + row_block_numel
                    ] = self._ring_sum(sources, col_idx)
                    for peer_col in range(mesh_cols):
                        if peer_col != col_idx:
                            row_host[mesh_layout.rank(row_idx, peer_col)][
                                credit_row + col_idx
                            ] += 1

                # Stage 3: COL_PUT from col_work[peer_row] -> peer's col_recv
                col_recv_target = credit_target(row[14])
                for global_rank in range(expert_size):
                    col_idx = mesh_layout.col(global_rank)
                    row_idx = mesh_layout.row(global_rank)
                    for step in range(mesh_rows - 1):
                        peer_row = (row_idx + 1 + step) % mesh_rows
                        self.assertGreaterEqual(
                            int(col_host[global_rank][credit_col + peer_row]),
                            col_recv_target,
                        )
                        peer_global = mesh_layout.rank(peer_row, col_idx)
                        dst_slot = row_idx - (1 if row_idx > peer_row else 0)
                        src_start = col_work_offset + peer_row * shard_numel
                        dst_start = col_recv_offset + dst_slot * shard_numel
                        col_recv[peer_global][
                            dst_start : dst_start + shard_numel
                        ] = col_recv[global_rank][
                            src_start : src_start + shard_numel
                        ]
                        col_host[peer_global][col_signal] += 1

                # Stage 4: FINAL_SUM writes send_window[col * R + row] and verifies exact bits
                expected_shards = {}
                for global_rank in range(expert_size):
                    col_idx = mesh_layout.col(global_rank)
                    row_idx = mesh_layout.row(global_rank)
                    self.assertEqual(
                        int(col_host[global_rank][col_signal]),
                        (step_idx + 1) * (mesh_rows - 1),
                    )
                    sources = []
                    for source_row in range(mesh_rows):
                        if source_row == row_idx:
                            start = col_work_offset + row_idx * shard_numel
                        else:
                            slot = source_row - (
                                1 if source_row > row_idx else 0
                            )
                            start = col_recv_offset + slot * shard_numel
                        sources.append(
                            col_recv[global_rank][start : start + shard_numel]
                        )
                    result = self._ring_sum(sources, row_idx, scale=scale)
                    dst_start = send_offset + global_rank * shard_numel
                    send_buf[global_rank][
                        dst_start : dst_start + shard_numel
                    ] = result
                    expected_shards[global_rank] = result
                    for peer_row in range(mesh_rows):
                        if peer_row != row_idx:
                            col_host[mesh_layout.rank(peer_row, col_idx)][
                                credit_col + row_idx
                            ] += 1

                    # Bitwise check against two-level ring-order ground truth
                    row_sums = [
                        self._ring_sum(
                            [
                                orig_grads[bucket_idx][
                                    mesh_layout.rank(rr, cc), global_rank, :
                                ]
                                for cc in range(mesh_cols)
                            ],
                            col_idx,
                        )
                        for rr in range(mesh_rows)
                    ]
                    bit_ref = self._ring_sum(row_sums, row_idx, scale=scale)
                    np.testing.assert_array_equal(result, bit_ref)
                    fp64_ref = orig_grads[bucket_idx][:, global_rank, :].astype(
                        np.float64
                    ).sum(axis=0) * float(scale)
                    np.testing.assert_allclose(
                        result, fp64_ref, rtol=1e-5, atol=1e-5
                    )

                # Stage 5: Col-Major Two-Hop 2D GATHER (Hop 1 col_group -> Hop 2 row_group)
                owner = owners[bucket_idx]
                owner_col = mesh_layout.col(owner)
                owner_row = mesh_layout.row(owner)
                gather_row_counter = (gather_row_base + 8 * bucket_idx) // 8
                gather_col_counter = (gather_col_base + 8 * bucket_idx) // 8

                for global_rank in range(expert_size):
                    col_idx = mesh_layout.col(global_rank)
                    row_idx = mesh_layout.row(global_rank)
                    if row_idx != owner_row:
                        dst_rank = mesh_layout.rank(owner_row, col_idx)
                        off = send_offset + global_rank * shard_numel
                        send_buf[dst_rank][off : off + shard_numel] = send_buf[
                            global_rank
                        ][off : off + shard_numel]
                        col_host[dst_rank][gather_col_counter] += 1
                for global_rank in range(expert_size):
                    col_idx = mesh_layout.col(global_rank)
                    row_idx = mesh_layout.row(global_rank)
                    if row_idx == owner_row and col_idx != owner_col:
                        self.assertEqual(
                            int(col_host[global_rank][gather_col_counter]),
                            (step_idx + 1) * (mesh_rows - 1),
                        )
                        off = send_offset + col_idx * row_block_numel
                        send_buf[owner][off : off + row_block_numel] = send_buf[
                            global_rank
                        ][off : off + row_block_numel]
                        row_host[owner][gather_row_counter] += 1
                self.assertEqual(
                    int(col_host[owner][gather_col_counter]),
                    (step_idx + 1) * (mesh_rows - 1),
                )
                self.assertEqual(
                    int(row_host[owner][gather_row_counter]),
                    (step_idx + 1) * (mesh_cols - 1),
                )
                for global_rank in range(expert_size):
                    off = send_offset + global_rank * shard_numel
                    np.testing.assert_array_equal(
                        send_buf[owner][off : off + shard_numel],
                        expected_shards[global_rank],
                    )

    def test_simulation_2x4x2_16_gpus(self):
        self._run_mesh2d_simulation(2, 4, 2)

    def test_simulation_3x4x2_24_gpus(self):
        self._run_mesh2d_simulation(3, 4, 2)

    def test_simulation_2x4x1_8_gpus_single_rank_per_node(self):
        self._run_mesh2d_simulation(2, 4, 1)

    def test_simulation_expert_colmajor_2x4(self):
        self._run_expert_colmajor_mesh2d_simulation(2, 4)

    def test_simulation_expert_colmajor_3x4(self):
        self._run_expert_colmajor_mesh2d_simulation(3, 4)

    def test_simulation_expert_colmajor_4x3(self):
        self._run_expert_colmajor_mesh2d_simulation(4, 3)

    def test_simulation_expert_colmajor_3x2(self):
        self._run_expert_colmajor_mesh2d_simulation(3, 2)


class TestMesh2DAutoRecvPool(SingleProcessTestCase):
    """Verifies auto recv pool sizing in mesh2d for both dense and expert
    groups so every mesh segment holds >= 2 maximum-sized slots instead of
    degrading to ring depth 1 when total_bound > largest_bucket_bytes."""

    def _assert_mesh_auto_pool(
        self,
        recv_bytes,
        target_gib,
        slack_pages,
        mesh_segments,
        mesh_rows,
        mesh_cols,
        shard_numel,
        num_buckets,
        *,
        extra_seg_slots=(),
        extra_dists=(),
        has_row_send=True,
    ):
        target_bytes = target_gib * 2**30
        self.assertLessEqual(recv_bytes, target_bytes)
        self.assertGreaterEqual(recv_bytes, target_bytes - slack_pages * 4096)
        mesh_keys = (
            ("row_send", "row_recv", "col_work", "col_recv")
            if has_row_send
            else ("row_recv", "col_work", "col_recv")
        )
        if not has_row_send:
            self.assertNotIn("row_send", mesh_segments)
        seg_slots = [
            *extra_seg_slots,
            (
                mesh_segments["row_recv"].size,
                gcs._align((mesh_cols - 1) * mesh_rows * shard_numel * 4),
            ),
            (
                mesh_segments["col_work"].size,
                gcs._align(mesh_rows * shard_numel * 4),
            ),
            (
                mesh_segments["col_recv"].size,
                gcs._align((mesh_rows - 1) * shard_numel * 4),
            ),
        ]
        if has_row_send:
            seg_slots.append(
                (
                    mesh_segments["row_send"].size,
                    gcs._align(mesh_cols * mesh_rows * shard_numel * 4),
                )
            )
        for seg_size, slot_size in seg_slots:
            self.assertGreaterEqual(seg_size, 2 * slot_size)
        for dist_map in (
            *extra_dists,
            *(mesh_segments[key].distances for key in mesh_keys),
        ):
            self.assertEqual(len(dist_map), num_buckets)
            for depth in dist_map.values():
                self.assertGreaterEqual(depth, 2)

    def test_expert_mesh2d_colmajor_pool_bound_and_depth_improvement(self):
        # 8x12 expert (E=96, R=8, C=12, L=1): without row_send, lower bound is
        # (E - R) * shard = 88 * shard (vs 96 * shard direct and 184 * shard
        # with row_send), giving 96/88 = 1.091x ring depth and fitting a 512 MiB
        # bucket with depth >= 2 inside a 1 GiB auto pool.
        mesh_rows, mesh_cols, local_size = 8, 12, 8
        num_nodes = mesh_rows * mesh_cols
        world = FakeGroup(
            range(num_nodes * local_size),
            rank=0,
            group_id=1,
            ranks_per_node=local_size,
        )
        moe = FakeGroup(
            [n * local_size for n in range(num_nodes)],
            rank=0,
            group_id=2,
            ranks_per_node=1,
        )
        with mock.patch.dict(
            os.environ, {"PADDLE_LOCAL_SIZE": str(local_size)}
        ):
            dense_layout = gcs._GroupLayout(world, "sharding")
            expert_layout = gcs._GroupLayout(moe, "moe_sharding")

        def make_layout(shard_numel, expert_pool_gb=0.0, use_mesh=True):
            cfg = sharding_config(
                gin_overlap_dense_recv_pool_gb=0.0,
                gin_overlap_expert_recv_pool_gb=expert_pool_gb,
            )
            return gcs._Layout(
                dense_layout,
                expert_layout,
                [4 * dense_layout.size * 16],
                [shard_numel * num_nodes] * 12,
                ([0], list(reversed(range(12)))),
                cfg,
                expert_mesh=(mesh_rows, mesh_cols) if use_mesh else None,
            )

        shard_512 = (512 * 2**20 // 4) // num_nodes
        self.assertLessEqual(shard_512 * num_nodes * 4, 2**29)
        lay = make_layout(shard_512)
        expected_bound = gcs._align(
            gcs._align((num_nodes - mesh_rows) * shard_512 * 4), 4096
        )
        self.assertEqual(lay.lower_bounds[2], expected_bound)
        self.assertAlmostEqual(
            (num_nodes * shard_512 * 4)
            / ((num_nodes - mesh_rows) * shard_512 * 4),
            96.0 / 88.0,
            places=6,
        )
        self._assert_mesh_auto_pool(
            lay.expert_recv_bytes,
            1,
            1,
            lay.expert_mesh_segments,
            mesh_rows,
            mesh_cols,
            shard_512,
            12,
            has_row_send=False,
        )
        for row in lay.bucket_table()[1:]:
            self.assertEqual((row[9], row[10]), (0, -1))

        # Fixed pool sized to 12 * (88 * s): mesh2d holds all 12 buckets without
        # same-step wrap (min depth == 12), while direct (96 * s) wraps at 11.
        shard_96m = (96 * 2**20 // 4) // num_nodes
        pool_12x88 = gib(
            12 * gcs._align((num_nodes - mesh_rows) * shard_96m * 4)
        )
        lay_mesh = make_layout(
            shard_96m, expert_pool_gb=pool_12x88, use_mesh=True
        )
        lay_direct = make_layout(
            shard_96m, expert_pool_gb=pool_12x88, use_mesh=False
        )
        self.assertEqual(
            min(lay_mesh.expert_mesh_segments["row_recv"].distances.values()),
            12,
        )
        self.assertLess(min(lay_direct.distance[2].values()), 12)

        # Explicit pool above (E - R) * s (~469.3 MiB) succeeds; below raises.
        lay_half = make_layout(shard_512, expert_pool_gb=0.5)
        self.assertEqual(lay_half.expert_recv_bytes, 2**29)
        with self.assertRaisesRegex(
            RuntimeError, r"gin_overlap_expert_recv_pool_gb=0\.4.*too small"
        ):
            make_layout(shard_512, expert_pool_gb=0.4)

    def test_dense_mesh2d_auto_pool_512mib_promotes_to_2gib_and_depth_ge_2(
        self,
    ):
        mesh_rows, mesh_cols, local_size = 2, 32, 8
        num_nodes = mesh_rows * mesh_cols
        world_size = num_nodes * local_size
        world = FakeGroup(
            range(world_size), rank=0, group_id=1, ranks_per_node=local_size
        )
        with mock.patch.dict(
            os.environ, {"PADDLE_LOCAL_SIZE": str(local_size)}
        ):
            dense_layout = gcs._GroupLayout(world, "sharding")
        numel_512 = 512 * 2**20 // 4
        shard_512 = numel_512 // world_size
        self.assertEqual(numel_512 % (4 * world_size), 0)
        cfg_auto = sharding_config(
            gin_overlap_dense_recv_pool_gb=0.0,
            gin_overlap_expert_recv_pool_gb=0.0,
        )
        lay = gcs._Layout(
            dense_layout,
            None,
            [numel_512] * 3,
            [],
            ([2, 1, 0], []),
            cfg_auto,
            dense_mesh=(mesh_rows, mesh_cols),
        )
        self._assert_mesh_auto_pool(
            lay.dense_recv_bytes,
            2,
            3,
            lay.dense_mesh_segments,
            mesh_rows,
            mesh_cols,
            shard_512,
            3,
            extra_seg_slots=(
                (
                    lay.segment_bytes[0],
                    gcs._align((local_size - 1) * num_nodes * shard_512 * 4),
                ),
            ),
            extra_dists=(lay.distance[0],),
        )

    def test_split_pool_segments_mesh_auto_and_explicit_pool_gb(self):
        dense_bounds = [448 * 2**20, 64 * 2**20, 62 * 2**20]
        dense_sizes = gcs._split_pool_segments(
            dense_bounds,
            ["intra", "row_send", "row_recv"],
            0.0,
            512 * 2**20,
            "dense_pool",
            include_bound_in_auto=True,
        )
        self.assertLessEqual(2 * 2**30 - sum(dense_sizes), 3 * 4096)
        for seg, bound in zip(dense_sizes, dense_bounds):
            self.assertGreaterEqual(seg, 2 * bound)
        self.assertEqual(
            gcs._split_pool_segments(
                [256 * 2**20],
                ["intra"],
                -1.0,
                600 * 2**20,
                "dense_pool",
                include_bound_in_auto=True,
            ),
            [2 * 2**30],
        )
        explicit = gcs._split_pool_segments(
            dense_bounds,
            ["intra", "row_send", "row_recv"],
            1.0,
            512 * 2**20,
            "dense_pool",
            include_bound_in_auto=True,
        )
        self.assertLessEqual(2**30 - sum(explicit), 3 * 4096)
        self.assertEqual(
            gcs._split_pool_segments(
                [0, 0], ["a", "b"], 0.0, 0, "p", include_bound_in_auto=True
            ),
            [0, 0],
        )


if __name__ == "__main__":
    unittest.main()
