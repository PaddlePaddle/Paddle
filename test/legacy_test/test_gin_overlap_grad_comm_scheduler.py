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
                    "GIN_CONTEXTS": "",
                    "PADDLE_GIN_CONTEXTS": "",
                    "GIN_CONNECTION_TYPE": "",
                    "PADDLE_GIN_CONNECTION_TYPE": "",
                    "PADDLE_GIN_INTER_ALGO": "",
                    "GIN_INTER_ALGO": "",
                    "PADDLE_GIN_MESH_THRESHOLD": "",
                    "GIN_MESH_THRESHOLD": "",
                    "PADDLE_GIN_MESH_SHAPE": "",
                    "GIN_MESH_SHAPE": "",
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
    TEXTS = ("intra bound", "inter bound", "expert bound")
    # largest (dense, expert) bucket in bytes; only used when a pool size is auto (<= 0)
    NO_BUCKETS = (0, 0)

    def test_dense_pool_split_in_proportion_to_the_lower_bounds(self):
        # 40960 B split 3:1 = 30720 / 10240, each rounded down to 4 KB
        sizes = gcs._recv_pool_sizes(
            [12288, 4096, 0], self.TEXTS, gib(40960), 1.0, self.NO_BUCKETS
        )
        self.assertEqual(sizes, [28672, 8192, 0])

    def test_expert_pool_rounded_down_to_4kb(self):
        sizes = gcs._recv_pool_sizes(
            [0, 0, 8192], self.TEXTS, 1.0, gib(12388), self.NO_BUCKETS
        )
        self.assertEqual(sizes, [0, 0, 12288])

    def test_auto_pool_is_twice_the_largest_bucket_rounded_up_to_a_gib(self):
        for largest_bucket, pool_gib in ((1, 1), (2**29, 1), (2**29 + 1, 2), (3 * 2**30, 6), (3 * 2**30 + 4096, 7)):  # fmt: skip
            with self.subTest(largest_bucket=largest_bucket):
                self.assertEqual(gcs._auto_pool_bytes(largest_bucket), pool_gib * 2**30)  # fmt: skip

    def test_auto_dense_pool_is_split_like_an_explicit_one(self):
        # 4 nodes x 8 ranks, largest dense bucket 3 GiB + 4 KB -> auto 7 GiB, the same split as 7 GiB set by hand
        largest = 3 * 2**30 + 4096
        bounds = [gcs._align(largest * 7 // 8, 4096), gcs._align(largest // 8, 4096), 0]  # fmt: skip
        auto = gcs._recv_pool_sizes(bounds, self.TEXTS, 0.0, 0.0, (largest, 0))
        explicit = gcs._recv_pool_sizes(bounds, self.TEXTS, 7.0, 0.0, (0, 0))
        self.assertEqual(auto, explicit)
        # each segment is rounded down to 4 KB, so together they may be one 4 KB page short of the 7 GiB
        self.assertIn(7 * 2**30 - sum(auto), (0, 4096))
        self.assertGreaterEqual(auto[0], bounds[0])
        self.assertGreaterEqual(auto[1], bounds[1])

    def test_auto_expert_pool(self):
        sizes = gcs._recv_pool_sizes([0, 0, 2**28], self.TEXTS, 0.0, -1.0, (0, 2**28))  # fmt: skip
        self.assertEqual(sizes, [0, 0, 2**30])

    def test_auto_pools_always_meet_the_lower_bounds(self):
        # the slots of one bucket of B bytes: (L - 1) / L of it intra-node, 1 / L inter-node, all of it for experts
        for nodes in (1, 2, 4, 16):
            for ranks_per_node in (1, 2, 8, 16):
                for shard_numel in (1, 3, 1000, 2**20 + 7, 2**28 + 1):
                    with self.subTest(nodes=nodes, ranks_per_node=ranks_per_node, shard_numel=shard_numel):  # fmt: skip
                        largest = 4 * shard_numel * nodes * ranks_per_node
                        intra = gcs._align((ranks_per_node - 1) * nodes * shard_numel * 4) if ranks_per_node > 1 else 0  # fmt: skip
                        inter = gcs._align(nodes * shard_numel * 4) if nodes > 1 else 0  # fmt: skip
                        bounds = [gcs._align(intra, 4096), gcs._align(inter, 4096), gcs._align(gcs._align(largest), 4096)]  # fmt: skip
                        sizes = gcs._recv_pool_sizes(bounds, self.TEXTS, 0.0, 0.0, (largest, largest))  # fmt: skip
                        for size, bound in zip(sizes, bounds):
                            self.assertGreaterEqual(size, bound)

    def test_too_small_pools_raise(self):
        cases = (
            ([8192, 8192, 0], gib(12288), 1.0, "dense_recv_pool_gb=.* is too small.*intra bound.*inter bound"),
            # unaligned bounds: the 4 KB rounding of the split drops both below their bound
            ([5000, 5000, 0], gib(10000), 1.0, "after the split, intra bound is not met"),
            ([0, 0, 8192], 1.0, gib(4096), "expert_recv_pool_gb=.* is too small: expert bound"),
        )  # fmt: skip
        for bounds, dense_gb, expert_gb, message in cases:
            with (
                self.subTest(message),
                self.assertRaisesRegex(RuntimeError, message),
            ):
                gcs._recv_pool_sizes(
                    bounds, self.TEXTS, dense_gb, expert_gb, self.NO_BUCKETS
                )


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
        # Direct mode (verify_group=None): verification all_reduce uses layout.group.
        direct_calls = []

        def record_all_reduce(tensor, op=None, group=None):
            direct_calls.append(
                (
                    group,
                    op,
                    list(tensor.shape),
                    tensor.dtype,
                    tensor.numpy().tolist(),
                )
            )

        with mock.patch.object(gcs.dist, "all_reduce", record_all_reduce):
            gcs._GroupWindows(self.dense_layout, 4096, 4096, 4096)
        self.assertEqual(len(direct_calls), 1)
        group, op, shape, dtype, vals = direct_calls[0]
        self.assertIs(group, self.dense_layout.group)
        self.assertEqual(op, gcs.dist.ReduceOp.MIN)
        self.assertEqual(shape, [3])
        self.assertEqual(dtype, paddle.int32)
        self.assertEqual(vals, [1, -2, 2])

        # With verify_group=parent_group: verification all_reduce runs on parent_group
        # and never touches layout.group.
        sub_group = FakeGroup([0, 1], rank=1, group_id=10, ranks_per_node=2)
        sub_layout = gcs._GroupLayout(sub_group, "sharding_row")
        parent_calls = []

        def record_parent_all_reduce(tensor, op=None, group=None):
            parent_calls.append((group, op, tensor.numpy().tolist()))

        with mock.patch.object(
            gcs.dist, "all_reduce", record_parent_all_reduce
        ):
            gcs._GroupWindows(
                sub_layout,
                4096,
                4096,
                4096,
                verify_group=self.world,
            )
        self.assertEqual(len(parent_calls), 1)
        self.assertIs(parent_calls[0][0], self.world)
        self.assertIsNot(parent_calls[0][0], sub_group)
        self.assertEqual(parent_calls[0][1], gcs.dist.ReduceOp.MIN)
        self.assertEqual(parent_calls[0][2], [1, -2, 2])

        # Remote failure on another rank in verify_group (dev_comm_usable == 0 or
        # mismatched ranks_per_node) still raises RuntimeError across the whole group.
        for label, remote_vec in (
            ("remote dev_comm_usable == 0", [0, -2, 2]),
            ("remote ranks_per_node mismatch", [1, -4, 4]),
        ):
            with self.subTest(label):
                seen_groups = []

                def failing_parent_all_reduce(
                    tensor, op=None, group=None, _remote=remote_vec
                ):
                    seen_groups.append(group)
                    other = paddle.to_tensor(_remote, dtype="int32")
                    tensor.copy_(paddle.minimum(tensor, other), False)

                with (
                    mock.patch.object(
                        gcs.dist, "all_reduce", failing_parent_all_reduce
                    ),
                    self.assertRaisesRegex(
                        RuntimeError,
                        "device communicator of the sharding_row group is unusable",
                    ),
                ):
                    gcs._GroupWindows(
                        sub_layout,
                        4096,
                        4096,
                        4096,
                        verify_group=self.world,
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
        info = " ".join(call[0][0] for call in gcs.logger.info.call_args_list)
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
        info = " ".join(call[0][0] for call in gcs.logger.info.call_args_list)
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
    def test_gin_contexts_default_and_env_overrides(self):
        self.assertEqual(gcs.GIN_CONTEXTS, 2)
        self.assertEqual(gcs._gin_contexts(), 2)
        for env_key in ("GIN_CONTEXTS", "PADDLE_GIN_CONTEXTS"):
            for raw, expected in (("1", 1), ("4", 4), ("8", 8), (" 4 ", 4)):
                with (
                    self.subTest(env_key=env_key, raw=raw),
                    mock.patch.dict(os.environ, {env_key: raw}),
                ):
                    self.assertEqual(gcs._gin_contexts(), expected)
            for bad in ("0", "-1", "-8", "abc", "2.5"):
                with (
                    self.subTest(env_key=env_key, bad=bad),
                    mock.patch.dict(os.environ, {env_key: bad}),
                    self.assertRaisesRegex(ValueError, env_key),
                ):
                    gcs._gin_contexts()
        # PADDLE_GIN_CONTEXTS takes precedence over GIN_CONTEXTS; blank falls back
        with mock.patch.dict(
            os.environ, {"PADDLE_GIN_CONTEXTS": "8", "GIN_CONTEXTS": "4"}
        ):
            self.assertEqual(gcs._gin_contexts(), 8)
        with mock.patch.dict(
            os.environ, {"PADDLE_GIN_CONTEXTS": " ", "GIN_CONTEXTS": "4"}
        ):
            self.assertEqual(gcs._gin_contexts(), 4)

    def test_gin_connection_type_default_and_env_overrides(self):
        self.assertIsNone(gcs._gin_connection_type())
        for env_key in ("GIN_CONNECTION_TYPE", "PADDLE_GIN_CONNECTION_TYPE"):
            for raw, expected in (
                ("rail", "rail"),
                ("RAIL", "rail"),
                (" full ", "full"),
                ("FULL", "full"),
            ):
                with (
                    self.subTest(env_key=env_key, raw=raw),
                    mock.patch.dict(os.environ, {env_key: raw}),
                ):
                    self.assertEqual(gcs._gin_connection_type(), expected)
            for bad in ("custom", "none", "1"):
                with (
                    self.subTest(env_key=env_key, bad=bad),
                    mock.patch.dict(os.environ, {env_key: bad}),
                    self.assertRaisesRegex(ValueError, env_key),
                ):
                    gcs._gin_connection_type()
        # PADDLE_GIN_CONNECTION_TYPE takes precedence over GIN_CONNECTION_TYPE;
        # blank falls back to GIN_CONNECTION_TYPE.
        with mock.patch.dict(
            os.environ,
            {
                "PADDLE_GIN_CONNECTION_TYPE": "rail",
                "GIN_CONNECTION_TYPE": "full",
            },
        ):
            self.assertEqual(gcs._gin_connection_type(), "rail")
        with mock.patch.dict(
            os.environ,
            {
                "PADDLE_GIN_CONNECTION_TYPE": " ",
                "GIN_CONNECTION_TYPE": "full",
            },
        ):
            self.assertEqual(gcs._gin_connection_type(), "full")

        # Per-group resolution under unset (None), explicit 'rail', and 'full'.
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
        self.assertIsNone(gcs._resolve_group_rail_only(None, None))
        self.assertTrue(gcs._resolve_group_rail_only(dense_rpn2, None))
        self.assertTrue(gcs._resolve_group_rail_only(expert_rpn1, None))
        self.assertFalse(gcs._resolve_group_rail_only(expert_rpn2, None))
        self.assertFalse(gcs._resolve_group_rail_only(dense_rpn2, "full"))
        self.assertFalse(gcs._resolve_group_rail_only(expert_rpn1, "full"))
        self.assertFalse(gcs._resolve_group_rail_only(expert_rpn2, "full"))
        self.assertTrue(gcs._resolve_group_rail_only(dense_rpn2, "rail"))
        self.assertTrue(gcs._resolve_group_rail_only(expert_rpn1, "rail"))
        with self.assertRaisesRegex(
            RuntimeError, "moe_sharding group has ranks_per_node=2"
        ):
            gcs._resolve_group_rail_only(expert_rpn2, "rail")

    def test_build_env_overrides_passed_to_both_groups(self):
        for case, env, expected_call, expected_conn, expected_total_qps in (
            ("default rail ctx=2", {}, (2, True), "RAIL", 12),
            (
                "explicit rail ctx=2",
                {"PADDLE_GIN_CONNECTION_TYPE": "rail"},
                (2, True),
                "RAIL",
                12,
            ),
            ("GIN_CONTEXTS=4", {"GIN_CONTEXTS": "4"}, (4, True), "RAIL", 24),
            (
                "PADDLE_GIN_CONTEXTS=1 full",
                {
                    "PADDLE_GIN_CONTEXTS": "1",
                    "PADDLE_GIN_CONNECTION_TYPE": "full",
                },
                (1, False),
                "FULL",
                8,
            ),
            (
                "GIN_CONTEXTS=8 GIN_CONNECTION_TYPE=full",
                {"GIN_CONTEXTS": "8", "GIN_CONNECTION_TYPE": "full"},
                (8, False),
                "FULL",
                64,
            ),
        ):
            with self.subTest(case):
                gcs.scheduler = None
                self.world = FakeGroup(
                    range(4), rank=1, group_id=1, ranks_per_node=2
                )
                self.moe_group = FakeGroup(
                    [0, 2], rank=1, group_id=2, ranks_per_node=1
                )
                gcs.logger.info.reset_mock()
                with mock.patch.dict(os.environ, env):
                    gcs.build_grad_comm_scheduler(self.v2_opt())
                self.assertEqual(
                    self.world.process_group.dev_comm_calls, [expected_call]
                )
                self.assertEqual(
                    self.moe_group.process_group.dev_comm_calls, [expected_call]
                )
                info = " ".join(
                    call[0][0] for call in gcs.logger.info.call_args_list
                )
                self.assertIn(
                    f"connection={expected_conn}, GIN contexts {expected_call[0]}",
                    info,
                )
                self.assertIn(
                    f"total est_gdaki_qps_per_gpu={expected_total_qps}", info
                )

    def test_moe_sharding_ranks_per_node_gt_1_auto_full_and_explicit_rail_raises(
        self,
    ):
        # Default (unset env): dense stays RAIL while moe_sharding with
        # ranks_per_node=2 automatically switches to FULL.
        self.world = FakeGroup(range(4), rank=1, group_id=1, ranks_per_node=2)
        self.moe_group = FakeGroup([0, 1], rank=1, group_id=2, ranks_per_node=2)
        gcs.logger.info.reset_mock()
        built = gcs.build_grad_comm_scheduler(self.v2_opt())
        self.assertIsInstance(built, RecordingScheduler)
        self.assertEqual(self.world.process_group.dev_comm_calls, [(2, True)])
        self.assertEqual(
            self.moe_group.process_group.dev_comm_calls, [(2, False)]
        )
        info = " ".join(call[0][0] for call in gcs.logger.info.call_args_list)
        self.assertIn(
            "sharding group send 0.000 + recv 0.000 GiB, host 4096 B, "
            "connection=RAIL, GIN contexts 2, peers=2, est_gdaki_qps=6",
            info,
        )
        self.assertIn(
            "moe_sharding group send 0.000 + recv 0.000 GiB, host 4096 B, "
            "connection=FULL, GIN contexts 2, peers=2, est_gdaki_qps=6",
            info,
        )
        self.assertIn("total est_gdaki_qps_per_gpu=12", info)

        # Direct _GroupWindows under default env also auto-selects FULL for
        # moe_sharding with ranks_per_node > 1.
        expert_layout = gcs._GroupLayout(self.moe_group, "moe_sharding")
        win = gcs._GroupWindows(expert_layout, 4096, 4096, 4096)
        self.assertFalse(win.gin_rail_only)
        self.assertEqual(win.connected_peers, 2)
        self.assertEqual(win.est_gdaki_qps, 6)

        # Explicit rail forces rail on both groups and raises for moe rpn > 1.
        for env_key in ("GIN_CONNECTION_TYPE", "PADDLE_GIN_CONNECTION_TYPE"):
            with self.subTest(explicit_rail=env_key):
                gcs.scheduler = None
                self.world = FakeGroup(
                    range(4), rank=1, group_id=1, ranks_per_node=2
                )
                self.moe_group = FakeGroup(
                    [0, 1], rank=1, group_id=2, ranks_per_node=2
                )
                with (
                    mock.patch.dict(os.environ, {env_key: "rail"}),
                    self.assertRaisesRegex(
                        RuntimeError,
                        r"moe_sharding group has ranks_per_node=2.*"
                        r"NCCL_GIN_CONNECTION_RAIL.*ranks_per_node == 1.*"
                        r"unset PADDLE_GIN_CONNECTION_TYPE.*"
                        r"PADDLE_GIN_CONNECTION_TYPE=full",
                    ),
                ):
                    gcs.build_grad_comm_scheduler(self.v2_opt())
                self.assertEqual(self.world.process_group.dev_comm_calls, [])
                self.assertEqual(
                    self.moe_group.process_group.dev_comm_calls, []
                )
                self.assertIsNone(gcs.scheduler)

                bad_expert_layout = gcs._GroupLayout(
                    self.moe_group, "moe_sharding"
                )
                with (
                    mock.patch.dict(os.environ, {env_key: "rail"}),
                    self.assertRaisesRegex(
                        RuntimeError, "moe_sharding group has ranks_per_node=2"
                    ),
                ):
                    gcs._GroupWindows(bad_expert_layout, 4096, 4096, 4096)
                with self.assertRaisesRegex(
                    RuntimeError, "moe_sharding group has ranks_per_node=2"
                ):
                    gcs._GroupWindows(
                        bad_expert_layout, 4096, 4096, 4096, rail_only=True
                    )
                self.assertEqual(
                    self.moe_group.process_group.dev_comm_calls, []
                )

    def test_moe_sharding_ranks_per_node_gt_1_allowed_under_full(self):
        for env_key in ("GIN_CONNECTION_TYPE", "PADDLE_GIN_CONNECTION_TYPE"):
            with self.subTest(env_key=env_key):
                gcs.scheduler = None
                self.world = FakeGroup(
                    range(4), rank=1, group_id=1, ranks_per_node=2
                )
                self.moe_group = FakeGroup(
                    [0, 1], rank=1, group_id=2, ranks_per_node=2
                )
                with mock.patch.dict(os.environ, {env_key: "full"}):
                    built = gcs.build_grad_comm_scheduler(self.v2_opt())
                self.assertIsInstance(built, RecordingScheduler)
                self.assertEqual(
                    self.world.process_group.dev_comm_calls, [(2, False)]
                )
                self.assertEqual(
                    self.moe_group.process_group.dev_comm_calls, [(2, False)]
                )

    def test_rail_validation_uses_communicator_ranks_per_node_not_global_mod(
        self,
    ):
        # Consistent with C++ ValidateGinGroupRailTopology and NCCL
        # ncclTeamRail (which partitions rails by comm_rank % lsa_size rather
        # than global_rank % PADDLE_LOCAL_SIZE), non-uniform global_rank %
        # local_size layouts with uniform communicator ranks_per_node are
        # permitted under rail mode.
        cases = (
            (
                "moe rpn=1 different global mod",
                "2",
                list(range(4)),
                2,
                [0, 3],
                1,
                [256],
                [64],
            ),
            (
                "dense rpn=1 different global mod",
                "8",
                [0, 9, 18, 27, 36, 45, 54, 63],
                1,
                None,
                None,
                [256],
                [],
            ),
            (
                "dense rpn=3 different global mod",
                "8",
                [0, 3, 6, 9, 12, 15],
                3,
                None,
                None,
                [240],
                [],
            ),
            (
                "dense rpn=1 rail=2",
                "8",
                [2, 10, 18, 26],
                1,
                None,
                None,
                [256],
                [],
            ),
            (
                "dense rpn=4 rails=(0,2,4,6)",
                "8",
                [0, 2, 4, 6, 8, 10, 12, 14],
                4,
                None,
                None,
                [256],
                [],
            ),
        )
        for (
            case,
            local_size,
            world_ranks,
            world_rpn,
            moe_ranks,
            moe_rpn,
            dense_numels,
            expert_numels,
        ) in cases:
            with (
                self.subTest(case),
                mock.patch.dict(os.environ, {"PADDLE_LOCAL_SIZE": local_size}),
            ):
                gcs.scheduler = None
                self.world = FakeGroup(
                    world_ranks, rank=0, group_id=1, ranks_per_node=world_rpn
                )
                moe = (
                    FakeGroup(
                        moe_ranks, rank=0, group_id=2, ranks_per_node=moe_rpn
                    )
                    if moe_ranks is not None
                    else None
                )
                opt = self.v2_opt(
                    dense_numels=dense_numels,
                    expert_numels=expert_numels,
                    hcg=FakeHcg(self.world, moe),
                )
                built = gcs.build_grad_comm_scheduler(opt)
                self.assertIsInstance(built, RecordingScheduler)
                self.assertEqual(
                    self.world.process_group.dev_comm_calls, [(2, True)]
                )
                if moe is not None:
                    self.assertEqual(
                        moe.process_group.dev_comm_calls, [(2, True)]
                    )

    def test_mismatched_gin_settings_across_ranks_raises_before_dev_comm(self):
        # Verifies that differing GIN_CONTEXTS or GIN_CONNECTION_TYPE /
        # per-group rail_only across ranks fails via _all_ranks_same BEFORE any
        # get_or_create_dev_comm() call (preventing NCCL GDAKI allToAll
        # deadlocks and mismatched barrier allocations).
        cases = (
            (
                "mismatched gin_contexts on dense",
                {},
                [0, 2],
                1,
                [
                    (4, None, True, "auto", 64, None),
                    (2, None, True, "auto", 64),
                ],
            ),
            (
                "mismatched connection_type unset vs full",
                {},
                [0, 2],
                1,
                [
                    (2, "full", False, "auto", 64, None),
                    (2, "full", False, "auto", 64),
                ],
            ),
            (
                "mismatched connection_type rail vs unset with moe rpn=2",
                {"PADDLE_GIN_CONNECTION_TYPE": "rail"},
                [0, 1],
                2,
                [
                    (2, None, True, "auto", 64, None),
                    (2, None, False, "auto", 64),
                ],
            ),
            (
                "mismatched expert config over moe_group",
                {},
                [0, 2],
                1,
                [
                    (2, None, True, "auto", 64, None),
                    (4, None, True, "auto", 64),
                ],
            ),
            (
                "mismatched expert_rail_only over moe_group",
                {},
                [0, 2],
                1,
                [
                    (2, None, True, "auto", 64, None),
                    (2, None, False, "auto", 64),
                ],
            ),
        )
        for case, env, moe_ranks, moe_rpn, peer_configs in cases:
            with self.subTest(case):
                gcs.scheduler = None
                self.world = FakeGroup(
                    range(4), rank=1, group_id=1, ranks_per_node=2
                )
                self.moe_group = FakeGroup(
                    moe_ranks, rank=1, group_id=2, ranks_per_node=moe_rpn
                )
                with (
                    mock.patch.dict(os.environ, env),
                    mock.patch.object(
                        gcs.dist,
                        "all_reduce",
                        two_rank_max_all_reduce(peer_configs),
                    ),
                    self.assertRaisesRegex(
                        RuntimeError,
                        "GIN communicator settings .* differ between ranks",
                    ),
                ):
                    gcs.build_grad_comm_scheduler(self.v2_opt())
                self.assertEqual(self.world.process_group.dev_comm_calls, [])
                self.assertEqual(
                    self.moe_group.process_group.dev_comm_calls, []
                )
                self.assertIsNone(gcs.scheduler)

        # Matching settings across ranks pass _check_gin_config_consistent.
        dense_layout = gcs._GroupLayout(
            FakeGroup(range(4), rank=0, group_id=1, ranks_per_node=2),
            "sharding",
        )
        expert_layout = gcs._GroupLayout(
            FakeGroup([0, 2], rank=0, group_id=2, ranks_per_node=1),
            "moe_sharding",
        )
        with mock.patch.object(
            gcs.dist,
            "all_reduce",
            two_rank_max_all_reduce(
                [(2, None, True, "auto", 64, None), (2, None, True, "auto", 64)]
            ),
        ):
            gcs._check_gin_config_consistent(
                dense_layout, expert_layout, 2, None, True, True
            )

        # Dense group consistency check excludes expert_rail_only so
        # heterogeneous moe_sharding subgroups (with different ranks_per_node
        # and therefore different expert_rail_only) do not cause a false
        # mismatch on dense_layout.group; expert group excludes dense-only
        # mesh_shape.
        recorded_checks = []

        def spy_all_ranks_same(checks, world):
            recorded_checks.append((list(checks), world))
            return True

        with mock.patch.object(gcs, "_all_ranks_same", spy_all_ranks_same):
            gcs._check_gin_config_consistent(
                dense_layout,
                expert_layout,
                2,
                None,
                True,
                True,
                inter_algo="mesh2d",
                mesh_threshold=32,
                mesh_shape=(2, 4),
            )
            gcs._check_gin_config_consistent(
                dense_layout,
                expert_layout,
                2,
                None,
                True,
                False,
                inter_algo="mesh2d",
                mesh_threshold=32,
                mesh_shape=(2, 4),
            )
        self.assertEqual(
            recorded_checks[0][0][0],
            ((2, None, True, "mesh2d", 32, (2, 4)), dense_layout.group),
        )
        self.assertEqual(
            recorded_checks[1][0][0],
            ((2, None, True, "mesh2d", 32, (2, 4)), dense_layout.group),
        )
        self.assertEqual(
            recorded_checks[0][0][1],
            ((2, None, True, "mesh2d", 32), expert_layout.group),
        )
        self.assertEqual(
            recorded_checks[1][0][1],
            ((2, None, False, "mesh2d", 32), expert_layout.group),
        )

        # Direct mismatch on dense_rail_only or expert_rail_only still raises.
        for case, peer_objs in (
            (
                "dense_rail_only mismatch",
                [
                    (2, None, False, "auto", 64, None),
                    (2, None, True, "auto", 64),
                ],
            ),
            (
                "expert_rail_only mismatch",
                [
                    (2, None, True, "auto", 64, None),
                    (2, None, False, "auto", 64),
                ],
            ),
        ):
            with (
                self.subTest(case),
                mock.patch.object(
                    gcs.dist,
                    "all_reduce",
                    two_rank_max_all_reduce(peer_objs),
                ),
                self.assertRaisesRegex(
                    RuntimeError,
                    "GIN communicator settings .* differ between ranks",
                ),
            ):
                gcs._check_gin_config_consistent(
                    dense_layout, expert_layout, 2, None, True, True
                )

    def test_invalid_env_raises_before_dev_comm(self):
        for env in ({"GIN_CONTEXTS": "0"}, {"GIN_CONNECTION_TYPE": "bad"}):
            with self.subTest(env=env):
                with (
                    mock.patch.dict(os.environ, env),
                    self.assertRaises(ValueError),
                ):
                    gcs.build_grad_comm_scheduler(self.v2_opt())
                self.assertEqual(self.world.process_group.dev_comm_calls, [])
                self.assertEqual(
                    self.moe_group.process_group.dev_comm_calls, []
                )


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


class TestMesh2DFactorizationAndEnv(SingleProcessTestCase):
    def test_factor_mesh2d(self):
        expected = (
            (1, None),
            (2, None),
            (3, None),
            (5, None),
            (7, None),
            (13, None),
            (67, None),
            (127, None),
            (4, (2, 2)),
            (6, (2, 3)),
            (8, (2, 4)),
            (12, (3, 4)),
            (16, (4, 4)),
            (32, (4, 8)),
            (64, (8, 8)),
            (96, (8, 12)),
            (128, (8, 16)),
            (256, (16, 16)),
            (288, (18, 16)),
            (384, (24, 16)),
            (512, (16, 32)),
            (768, (24, 32)),
            (1024, (32, 32)),
            (1152, (36, 32)),
            (1280, (40, 32)),
            (2048, (32, 64)),
        )
        for num_nodes, shape in expected:
            with self.subTest(num_nodes=num_nodes):
                got = gcs._factor_mesh2d(num_nodes)
                self.assertEqual(got, shape)
                if got is not None:
                    r, c = got
                    self.assertGreaterEqual(r, 2)
                    self.assertGreaterEqual(c, 2)
                    self.assertEqual(r * c, num_nodes)

    def test_env_parsing_and_precedence(self):
        self.assertEqual(gcs._gin_inter_algo(), "auto")
        self.assertEqual(gcs._gin_mesh_threshold(), 64)
        self.assertIsNone(gcs._gin_mesh_shape())

        for key in ("PADDLE_GIN_INTER_ALGO", "GIN_INTER_ALGO"):
            for raw, exp in (
                ("auto", "auto"),
                ("DIRECT", "direct"),
                (" mesh2d ", "mesh2d"),
            ):
                with mock.patch.dict(os.environ, {key: raw}):
                    self.assertEqual(gcs._gin_inter_algo(), exp)
            with (
                mock.patch.dict(os.environ, {key: "ring"}),
                self.assertRaisesRegex(ValueError, key),
            ):
                gcs._gin_inter_algo()
        with mock.patch.dict(
            os.environ,
            {"PADDLE_GIN_INTER_ALGO": "direct", "GIN_INTER_ALGO": "mesh2d"},
        ):
            self.assertEqual(gcs._gin_inter_algo(), "direct")
        with mock.patch.dict(
            os.environ,
            {"PADDLE_GIN_INTER_ALGO": " ", "GIN_INTER_ALGO": "mesh2d"},
        ):
            self.assertEqual(gcs._gin_inter_algo(), "mesh2d")

        for key in ("PADDLE_GIN_MESH_THRESHOLD", "GIN_MESH_THRESHOLD"):
            for raw, exp in (("0", 0), ("4", 4), (" 128 ", 128)):
                with mock.patch.dict(os.environ, {key: raw}):
                    self.assertEqual(gcs._gin_mesh_threshold(), exp)
            for bad in ("-1", "abc", "16.5"):
                with (
                    mock.patch.dict(os.environ, {key: bad}),
                    self.assertRaisesRegex(ValueError, key),
                ):
                    gcs._gin_mesh_threshold()
        with mock.patch.dict(
            os.environ,
            {"PADDLE_GIN_MESH_THRESHOLD": "16", "GIN_MESH_THRESHOLD": "32"},
        ):
            self.assertEqual(gcs._gin_mesh_threshold(), 16)

        for key in ("PADDLE_GIN_MESH_SHAPE", "GIN_MESH_SHAPE"):
            for raw, exp in (
                ("2x4", (2, 4)),
                (" 3X4 ", (3, 4)),
                ("32x36", (32, 36)),
            ):
                with mock.patch.dict(os.environ, {key: raw}):
                    self.assertEqual(gcs._gin_mesh_shape(), exp)
            for bad in ("8", "2x4x2", "1x8", "8x1", "axb", "-2x4"):
                with (
                    mock.patch.dict(os.environ, {key: bad}),
                    self.assertRaisesRegex(ValueError, key),
                ):
                    gcs._gin_mesh_shape()
        with mock.patch.dict(
            os.environ,
            {"PADDLE_GIN_MESH_SHAPE": "2x4", "GIN_MESH_SHAPE": "4x2"},
        ):
            self.assertEqual(gcs._gin_mesh_shape(), (2, 4))

    def test_resolve_inter_strategy(self):
        with mock.patch.object(gcs, "logger"):
            self.assertEqual(
                gcs._resolve_inter_strategy(64, 8, "sharding", "auto", 64),
                ("direct", None),
            )
            self.assertEqual(
                gcs._resolve_inter_strategy(256, 8, "sharding", "auto", 64),
                ("mesh2d", (16, 16)),
            )
            # Prime node count under auto warns clearly and falls back to direct
            gcs.logger.warning.reset_mock()
            self.assertEqual(
                gcs._resolve_inter_strategy(67, 8, "sharding", "auto", 64),
                ("direct", None),
            )
            self.assertTrue(gcs.logger.warning.called)
            dense_warn = gcs.logger.warning.call_args[0][0]
            self.assertIn("2D mesh", dense_warn)
            self.assertIn("O(N)", dense_warn)
            self.assertIn("composite", dense_warn)
            # Explicit direct keeps direct even above threshold or with mesh_shape
            self.assertEqual(
                gcs._resolve_inter_strategy(
                    256, 8, "sharding", "direct", 64, mesh_shape=(16, 16)
                ),
                ("direct", None),
            )
            # Explicit mesh_shape under auto / mesh2d works for 8-node testing
            self.assertEqual(
                gcs._resolve_inter_strategy(
                    8, 8, "sharding", "auto", 64, mesh_shape=(2, 4)
                ),
                ("mesh2d", (2, 4)),
            )
            self.assertEqual(
                gcs._resolve_inter_strategy(
                    8, 8, "sharding", "mesh2d", 64, mesh_shape=(2, 4)
                ),
                ("mesh2d", (2, 4)),
            )
            # Mismatched mesh_shape raises ValueError
            with self.assertRaisesRegex(ValueError, "expects 8 nodes"):
                gcs._resolve_inter_strategy(
                    16, 8, "sharding", "auto", 64, mesh_shape=(2, 4)
                )
            # Prime node count under explicit mesh2d raises ValueError
            with self.assertRaisesRegex(ValueError, "cannot factor"):
                gcs._resolve_inter_strategy(67, 8, "sharding", "mesh2d", 64)
            # Expert under auto: respects threshold and rpn == 1
            self.assertEqual(
                gcs._resolve_inter_strategy(
                    8, 1, "moe_sharding", "auto", 64, is_expert=True
                ),
                ("direct", None),
            )
            self.assertEqual(
                gcs._resolve_inter_strategy(
                    8, 1, "moe_sharding", "auto", 4, is_expert=True
                ),
                ("mesh2d", (2, 4)),
            )
            # Expert under auto above threshold but rpn > 1 or prime -> warn & fallback to direct
            gcs.logger.warning.reset_mock()
            self.assertEqual(
                gcs._resolve_inter_strategy(
                    8, 2, "moe_sharding", "auto", 4, is_expert=True
                ),
                ("direct", None),
            )
            self.assertTrue(gcs.logger.warning.called)
            gcs.logger.warning.reset_mock()
            self.assertEqual(
                gcs._resolve_inter_strategy(
                    7, 1, "moe_sharding", "auto", 4, is_expert=True
                ),
                ("direct", None),
            )
            self.assertTrue(gcs.logger.warning.called)
            expert_warn = gcs.logger.warning.call_args[0][0]
            self.assertIn("2D mesh", expert_warn)
            self.assertIn("O(N)", expert_warn)
            self.assertIn("composite", expert_warn)
            # Expert under explicit forced mesh2d: symmetric with dense (skips
            # threshold) when rpn == 1 and factorable; warns and falls back to
            # direct when rpn > 1 or non-factorable (< 4 or prime)
            self.assertEqual(
                gcs._resolve_inter_strategy(
                    8, 1, "moe_sharding", "mesh2d", 64, is_expert=True
                ),
                ("mesh2d", (2, 4)),
            )
            for num_nodes, rpn in ((2, 1), (3, 1), (7, 1), (8, 2)):
                with self.subTest(expert_forced_fallback=(num_nodes, rpn)):
                    gcs.logger.warning.reset_mock()
                    self.assertEqual(
                        gcs._resolve_inter_strategy(
                            num_nodes,
                            rpn,
                            "moe_sharding",
                            "mesh2d",
                            64,
                            is_expert=True,
                        ),
                        ("direct", None),
                    )
                    self.assertTrue(gcs.logger.warning.called)


class TestMesh2DBuilder(BuildTestCase):
    """Verifies mesh2d sub-group partitioning, zero full-cluster dev_comm,
    shared send registration across row_group & col_group, 16-tuple bucket
    table, 5-tuple gather table, and init logs."""

    def _make_fake_new_group(self, my_global_rank, local_size):
        created = []

        def fake_new_group(ranks):
            ranks = list(ranks)
            created.append(ranks)
            if my_global_rank in ranks:
                per_node = {}
                for r in ranks:
                    per_node[r // local_size] = (
                        per_node.get(r // local_size, 0) + 1
                    )
                rpn = next(iter(per_node.values()))
                return FakeGroup(
                    ranks,
                    rank=ranks.index(my_global_rank),
                    group_id=100 + len(created),
                    ranks_per_node=rpn,
                )
            return FakeGroup(ranks, rank=-1, group_id=100 + len(created))

        return created, fake_new_group

    def test_build_mesh2d_dense_and_expert_no_full_dev_comm(self):
        # 8 nodes x 2 GPUs/node = 16 ranks; mesh2d = 2x4 for dense (row=4*2=8,
        # col=2), and expert has 8 nodes x 1 GPU/node = 8 ranks (mesh2d = 2x4
        # via threshold=4). Test from global rank 11 (node=5 -> row=1, col=1,
        # local=1).
        my_rank = 11
        local_size = 2
        world = FakeGroup(range(16), rank=my_rank, group_id=1, ranks_per_node=2)
        # Expert group on rail 1 (ranks 1, 3, 5, 7, 9, 11, 13, 15): my rank idx = 5
        moe_ranks = list(range(1, 16, 2))
        moe = FakeGroup(moe_ranks, rank=5, group_id=2, ranks_per_node=1)
        self.world = world
        self.moe_group = moe

        created_groups, fake_new_group = self._make_fake_new_group(
            my_rank, local_size
        )

        # Sibling lists simulate EP=2 so dist.new_group ordering across both
        # moe_sharding groups is verified too.
        hcg = FakeHcg(world, moe)
        hcg._fsdp_comm_lists = lambda is_expert=False: (
            [list(range(0, 16, 2)), moe_ranks]
            if is_expert
            else [list(range(16))]
        )

        # Dense numels must be multiples of 4 * 16 = 64; expert multiples of 8
        dense_numels = [256, 128, 384]
        expert_numels = [64, 32]
        opt = self.v2_opt(
            dense_numels=dense_numels, expert_numels=expert_numels, hcg=hcg
        )
        # Use auto-sized recv pools (<= 0) so all mesh segments fit cleanly
        self.config = sharding_config(
            gin_overlap_dense_recv_pool_gb=0.0,
            gin_overlap_expert_recv_pool_gb=0.0,
        )

        with (
            mock.patch.dict(
                os.environ,
                {
                    "PADDLE_LOCAL_SIZE": str(local_size),
                    "PADDLE_GIN_INTER_ALGO": "mesh2d",
                    "PADDLE_GIN_MESH_SHAPE": "2x4",
                    "PADDLE_GIN_MESH_THRESHOLD": "4",
                    "GIN_CONTEXTS": "2",
                },
            ),
            mock.patch.object(gcs.dist, "new_group", fake_new_group),
            mock.patch.object(gcs.dist, "get_rank", lambda: 0),
        ):
            built = gcs.build_grad_comm_scheduler(opt)

        # CRITICAL: full sharding_group & moe_sharding_group NEVER create dev_comm!
        self.assertEqual(world.process_group.dev_comm_calls, [])
        self.assertEqual(moe.process_group.dev_comm_calls, [])

        layout, dense_row_win, expert_row_win = opt._gin_scheduler_state
        dense_col_win, expert_col_win = opt._gin_mesh_state
        self.assertEqual(layout.dense_mesh, (2, 4))
        self.assertEqual(layout.expert_mesh, (2, 4))

        # Exact row_group & col_group membership for rank 11 (row=1, col=1, local=1)
        self.assertEqual(
            dense_row_win.layout.group.ranks, [8, 9, 10, 11, 12, 13, 14, 15]
        )
        self.assertEqual(dense_col_win.layout.group.ranks, [3, 11])
        self.assertEqual(expert_row_win.layout.group.ranks, [9, 11, 13, 15])
        self.assertEqual(expert_col_win.layout.group.ranks, [3, 11])

        # Verify 2-wave dist.new_group ordering: all row groups before all col groups
        expected_dense_groups = [
            list(range(0, 8)),
            list(range(8, 16)),
            *([i, i + 8] for i in range(8)),
        ]
        expected_expert_groups = [
            [0, 2, 4, 6],
            [1, 3, 5, 7],
            [8, 10, 12, 14],
            [9, 11, 13, 15],
            *([i, i + 8] for i in range(8)),
        ]
        self.assertEqual(
            created_groups, expected_dense_groups + expected_expert_groups
        )

        # Shared send tensor registered on BOTH row_group and col_group (zero dup alloc)
        self.assertIs(dense_col_win.send, dense_row_win.send)
        self.assertIs(expert_col_win.send, expert_row_win.send)

        # Sub-groups create rail-only dev_comms with ctx=2
        self.assertEqual(
            dense_row_win.layout.group.process_group.dev_comm_calls, [(2, True)]
        )
        self.assertEqual(
            dense_col_win.layout.group.process_group.dev_comm_calls, [(2, True)]
        )
        self.assertEqual(
            expert_row_win.layout.group.process_group.dev_comm_calls,
            [(2, True)],
        )
        self.assertEqual(
            expert_col_win.layout.group.process_group.dev_comm_calls,
            [(2, True)],
        )

        # Scheduler received row_group as dense_group/expert_group and col_groups via mesh kwargs
        kw = built.kwargs
        self.assertIs(
            kw["dense_group"], dense_row_win.layout.group.process_group
        )
        self.assertIs(
            kw["dense_col_group"], dense_col_win.layout.group.process_group
        )
        self.assertEqual((kw["dense_mesh_rows"], kw["dense_mesh_cols"]), (2, 4))
        self.assertIs(
            kw["expert_group"], expert_row_win.layout.group.process_group
        )
        self.assertIs(
            kw["expert_col_group"], expert_col_win.layout.group.process_group
        )
        self.assertEqual(
            (kw["expert_mesh_rows"], kw["expert_mesh_cols"]), (2, 4)
        )
        # 16-tuple bucket table
        self.assertEqual(len(kw["buckets"]), 5)
        for row in kw["buckets"]:
            self.assertEqual(len(row), 16)
            # row_send_depth, col_work_depth, col_recv_depth all valid (>= 1)
            self.assertGreaterEqual(row[10], 1)
            self.assertGreaterEqual(row[12], 1)
            self.assertGreaterEqual(row[14], 1)

        info = " ".join(call[0][0] for call in gcs.logger.info.call_args_list)
        self.assertIn("dense inter_algo=mesh2d (2x4)", info)
        self.assertIn("row_group size=8, col_group size=2", info)
        self.assertIn("expert inter_algo=mesh2d (2x4)", info)
        self.assertIn("gin_contexts=2", info)
        # row_group (4 nodes) -> (4 + 1) * 2 = 10, col_group (2 nodes) -> (2 + 1) * 2 = 6
        self.assertIn("est_gdaki_qps=16", info)
        self.assertIn("total est_gdaki_qps_per_gpu=32", info)
        self.assertIn("extra col_group recv pools:", info)
        self.assertIn("additional to gin_overlap_dense_recv_pool_gb", info)
        self.assertIn("additional to gin_overlap_expert_recv_pool_gb", info)
        self.assertIn("not deducted from gin_overlap_dense_recv_pool_gb", info)
        self.assertIn("not deducted from gin_overlap_expert_recv_pool_gb", info)
        self.assertIn(
            "PADDLE_GIN_MESH_SHAPE=2x4 applies only to the sharding (dense) group",
            info,
        )

    def test_build_mesh2d_subgroups_fail_fast_never_calls_all_gather_object(
        self,
    ):
        # _build_mesh2d_subgroups must NEVER implicitly call world-level
        # dist.all_gather_object() and must not use pg.split():
        # - when sibling_rank_lists is explicitly passed, uses it directly;
        # - otherwise uses hcg._fsdp_comm_lists(is_expert=...);
        # - when missing/incomplete for a partial group (size < world_size),
        #   fails fast with RuntimeError instead of blocking on a one-sided
        #   world collective;
        # - single global group (size == world_size) safely uses [my_ranks].
        self.assertFalse(hasattr(gcs, "_SPLIT_GROUP_ID_COUNTER"))
        sibling0 = list(range(0, 16))
        sibling1 = list(range(16, 32))
        grp0 = FakeGroup(sibling0, rank=11, group_id=1, ranks_per_node=2)
        layout0 = gcs._GroupLayout(grp0, "sharding")

        def forbid_all_gather_object(*args, **kwargs):
            raise AssertionError(
                "_build_mesh2d_subgroups must never call dist.all_gather_object()"
            )

        hcg_no_lists = FakeHcg(grp0)
        hcg_empty_lists = FakeHcg(grp0)
        hcg_empty_lists._fsdp_comm_lists = lambda is_expert=False: []
        hcg_wrong_lists = FakeHcg(grp0)
        hcg_wrong_lists._fsdp_comm_lists = lambda is_expert=False: [sibling1]

        _, fake_new_group = self._make_fake_new_group(11, 2)
        for label, hcg_case, explicit_siblings in (
            ("hcg=None", None, None),
            ("missing _fsdp_comm_lists", hcg_no_lists, None),
            ("empty _fsdp_comm_lists", hcg_empty_lists, None),
            ("my_ranks not in _fsdp_comm_lists", hcg_wrong_lists, None),
            ("explicit sibling_rank_lists omits my_ranks", None, [sibling1]),
            ("explicit sibling_rank_lists empty", None, []),
        ):
            with (
                self.subTest(fail_fast=label),
                mock.patch.dict(os.environ, {"PADDLE_LOCAL_SIZE": "2"}),
                mock.patch.object(gcs.dist, "get_world_size", lambda: 32),
                mock.patch.object(
                    gcs.dist, "all_gather_object", forbid_all_gather_object
                ),
                mock.patch.object(gcs.dist, "new_group", fake_new_group),
                self.assertRaisesRegex(
                    RuntimeError,
                    r"group size=16 < world_size=32.*misalign dist\.new_group",
                ),
            ):
                gcs._build_mesh2d_subgroups(
                    layout0,
                    (2, 4),
                    hcg_case,
                    is_expert=False,
                    sibling_rank_lists=explicit_siblings,
                )

        # Explicit sibling_rank_lists takes priority over hcg._fsdp_comm_lists
        # and builds 2-wave subgroups without touching all_gather_object.
        expected_rows = [
            list(range(0, 8)),
            list(range(8, 16)),
            list(range(16, 24)),
            list(range(24, 32)),
        ]
        expected_cols = [
            *([i, i + 8] for i in range(8)),
            *([i, i + 8] for i in range(16, 24)),
        ]
        created_exp, fake_new_group_exp = self._make_fake_new_group(11, 2)

        def forbid_fsdp_comm_lists(is_expert=False):
            raise AssertionError(
                "_fsdp_comm_lists should not be called when sibling_rank_lists is given"
            )

        hcg_forbid = FakeHcg(grp0)
        hcg_forbid._fsdp_comm_lists = forbid_fsdp_comm_lists
        with (
            mock.patch.dict(os.environ, {"PADDLE_LOCAL_SIZE": "2"}),
            mock.patch.object(gcs.dist, "get_world_size", lambda: 32),
            mock.patch.object(
                gcs.dist, "all_gather_object", forbid_all_gather_object
            ),
            mock.patch.object(gcs.dist, "new_group", fake_new_group_exp),
        ):
            row_l, col_l = gcs._build_mesh2d_subgroups(
                layout0,
                (2, 4),
                hcg=hcg_forbid,
                is_expert=False,
                sibling_rank_lists=[sibling1, sibling0],
            )
        self.assertEqual(created_exp, expected_rows + expected_cols)
        self.assertEqual(row_l.group.ranks, list(range(8, 16)))
        self.assertEqual(col_l.group.ranks, [3, 11])

        # Single global group (len(my_ranks) == world_size) safely proceeds
        # via dist.new_group() without calling all_gather_object, and is
        # unaffected by NCCL_COMM_SPLIT_SHARE_RESOURCES=1.
        created_single, fake_new_group_single = self._make_fake_new_group(11, 2)
        with (
            mock.patch.dict(
                os.environ,
                {
                    "PADDLE_LOCAL_SIZE": "2",
                    "NCCL_COMM_SPLIT_SHARE_RESOURCES": "1",
                },
            ),
            mock.patch.object(gcs.dist, "get_world_size", lambda: 16),
            mock.patch.object(
                gcs.dist, "all_gather_object", forbid_all_gather_object
            ),
            mock.patch.object(gcs.dist, "new_group", fake_new_group_single),
        ):
            row_s, col_s = gcs._build_mesh2d_subgroups(
                layout0, (2, 4), hcg_no_lists, is_expert=False
            )
        self.assertEqual(row_s.size, 8)
        self.assertEqual(col_s.size, 2)
        self.assertEqual(
            created_single,
            [list(range(0, 8)), list(range(8, 16))]
            + [[i, i + 8] for i in range(8)],
        )

    def test_build_mesh2d_subgroups_new_group_two_wave_order(self):
        # Verify dist.new_group() always creates ALL row subgroups (wave 1)
        # strictly before ALL column subgroups (wave 2), with stable
        # lexicographical order within each wave and identical global order
        # across all ranks and sibling groups.

        # Case 1: 2x2 mesh, L=1 (4 ranks). Must be (0,1),(2,3),(0,2),(1,3)
        # rather than lexicographically interleaved (0,1),(0,2),(1,3),(2,3).
        expected_2x2 = [[0, 1], [2, 3], [0, 2], [1, 3]]
        for my_rank, exp_row, exp_col in (
            (0, [0, 1], [0, 2]),
            (3, [2, 3], [1, 3]),
        ):
            with self.subTest(case="2x2_L1", my_rank=my_rank):
                grp = FakeGroup(
                    range(4), rank=my_rank, group_id=1, ranks_per_node=1
                )
                created, fake_new_group = self._make_fake_new_group(my_rank, 1)
                with (
                    mock.patch.dict(os.environ, {"PADDLE_LOCAL_SIZE": "1"}),
                    mock.patch.object(gcs.dist, "get_world_size", lambda: 4),
                    mock.patch.object(gcs.dist, "new_group", fake_new_group),
                ):
                    layout = gcs._GroupLayout(grp, "sharding")
                    row_l, col_l = gcs._build_mesh2d_subgroups(
                        layout, (2, 2), hcg=None, is_expert=False
                    )
                self.assertEqual(created, expected_2x2)
                self.assertEqual(row_l.group.ranks, exp_row)
                self.assertEqual(col_l.group.ranks, exp_col)

        # Case 2: 2x4 mesh, L=8 (8 nodes x 8 GPUs/node = 64 ranks).
        # Wave 1: 2 disjoint 32-rank rows; Wave 2: 32 disjoint 2-rank cols.
        expected_rows_l8 = [list(range(0, 32)), list(range(32, 64))]
        expected_cols_l8 = [[i, i + 32] for i in range(32)]
        for my_rank, exp_row, exp_col in (
            (0, list(range(0, 32)), [0, 32]),
            (45, list(range(32, 64)), [13, 45]),
        ):
            with self.subTest(case="2x4_L8", my_rank=my_rank):
                grp = FakeGroup(
                    range(64), rank=my_rank, group_id=1, ranks_per_node=8
                )
                created, fake_new_group = self._make_fake_new_group(my_rank, 8)
                with (
                    mock.patch.dict(os.environ, {"PADDLE_LOCAL_SIZE": "8"}),
                    mock.patch.object(gcs.dist, "get_world_size", lambda: 64),
                    mock.patch.object(gcs.dist, "new_group", fake_new_group),
                ):
                    layout = gcs._GroupLayout(grp, "sharding")
                    row_l, col_l = gcs._build_mesh2d_subgroups(
                        layout, (2, 4), hcg=None, is_expert=False
                    )
                self.assertEqual(created, expected_rows_l8 + expected_cols_l8)
                self.assertEqual(row_l.group.ranks, exp_row)
                self.assertEqual(col_l.group.ranks, exp_col)

        # Case 3: Multi-sibling (2x4, L=1, EP=2 on 16 ranks) and (2x2, L=4,
        # TP=2 on 32 ranks = 4 nodes x 8 GPUs/node). All rows across all
        # siblings must strictly precede all cols, and groups within each wave
        # must be pairwise disjoint.
        ep_s0 = list(range(0, 16, 2))
        ep_s1 = list(range(1, 16, 2))
        expected_ep_rows = [
            [0, 2, 4, 6],
            [1, 3, 5, 7],
            [8, 10, 12, 14],
            [9, 11, 13, 15],
        ]
        expected_ep_cols = [[i, i + 8] for i in range(8)]
        ep_orders = []
        for sibling, my_rank, exp_row, exp_col in (
            (ep_s0, 0, [0, 2, 4, 6], [0, 8]),
            (ep_s1, 11, [9, 11, 13, 15], [3, 11]),
        ):
            with self.subTest(case="2x4_L1_2siblings", my_rank=my_rank):
                grp = FakeGroup(
                    sibling,
                    rank=sibling.index(my_rank),
                    group_id=2,
                    ranks_per_node=1,
                )
                hcg = FakeHcg(grp, grp)
                hcg._fsdp_comm_lists = lambda is_expert=False: [ep_s1, ep_s0]
                created, fake_new_group = self._make_fake_new_group(my_rank, 2)
                with (
                    mock.patch.dict(os.environ, {"PADDLE_LOCAL_SIZE": "2"}),
                    mock.patch.object(gcs.dist, "get_world_size", lambda: 16),
                    mock.patch.object(gcs.dist, "new_group", fake_new_group),
                ):
                    layout = gcs._GroupLayout(grp, "moe_sharding")
                    row_l, col_l = gcs._build_mesh2d_subgroups(
                        layout, (2, 4), hcg=hcg, is_expert=True
                    )
                self.assertEqual(created, expected_ep_rows + expected_ep_cols)
                ep_orders.append(created)
                self.assertEqual(row_l.group.ranks, exp_row)
                self.assertEqual(col_l.group.ranks, exp_col)
                # Wave 1 rows are pairwise disjoint; wave 2 cols are pairwise disjoint
                wave1_flat = [r for g in created[:4] for r in g]
                wave2_flat = [r for g in created[4:] for r in g]
                self.assertEqual(sorted(wave1_flat), list(range(16)))
                self.assertEqual(sorted(wave2_flat), list(range(16)))
        self.assertEqual(ep_orders[0], ep_orders[1])

        tp_s0 = [n * 8 + l for n in range(4) for l in range(0, 4)]
        tp_s1 = [n * 8 + l for n in range(4) for l in range(4, 8)]
        expected_tp_rows = sorted([tp_s0[:8], tp_s0[8:], tp_s1[:8], tp_s1[8:]])
        expected_tp_cols = sorted(
            [[tp_s0[i], tp_s0[i + 8]] for i in range(8)]
            + [[tp_s1[i], tp_s1[i + 8]] for i in range(8)]
        )
        tp_orders = []
        for sibling, my_rank in ((tp_s0, 0), (tp_s1, 29)):
            with self.subTest(case="2x2_L4_2siblings", my_rank=my_rank):
                grp = FakeGroup(
                    sibling,
                    rank=sibling.index(my_rank),
                    group_id=1,
                    ranks_per_node=4,
                )
                hcg = FakeHcg(grp)
                hcg._fsdp_comm_lists = lambda is_expert=False: [tp_s1, tp_s0]
                created, fake_new_group = self._make_fake_new_group(my_rank, 8)
                with (
                    mock.patch.dict(os.environ, {"PADDLE_LOCAL_SIZE": "8"}),
                    mock.patch.object(gcs.dist, "get_world_size", lambda: 32),
                    mock.patch.object(gcs.dist, "new_group", fake_new_group),
                ):
                    layout = gcs._GroupLayout(grp, "sharding")
                    row_l, col_l = gcs._build_mesh2d_subgroups(
                        layout, (2, 2), hcg=hcg, is_expert=False
                    )
                self.assertEqual(created, expected_tp_rows + expected_tp_cols)
                tp_orders.append(created)
                self.assertEqual(row_l.size, 8)
                self.assertEqual(col_l.size, 2)
        self.assertEqual(tp_orders[0], tp_orders[1])

    def test_build_grad_comm_scheduler_symmetric_world_all_gather_and_heterogeneous_pp(
        self,
    ):
        # 1) No-overhead paths: standard hcg with _fsdp_comm_lists, direct
        # mode, and single global group NEVER call dist.all_gather_object().
        def forbid_all_gather_object(*args, **kwargs):
            raise AssertionError(
                "dist.all_gather_object() must not be called on this path"
            )

        sibling0 = list(range(0, 16))
        sibling1 = list(range(16, 32))
        # (1a) Standard hcg with _fsdp_comm_lists (PP=1, world_size=32)
        world_std = FakeGroup(sibling0, rank=11, group_id=1, ranks_per_node=2)
        self.world = world_std
        self.moe_group = None
        hcg_std = FakeHcg(world_std)
        hcg_std._fsdp_comm_lists = lambda is_expert=False: [sibling0, sibling1]
        opt_std = self.v2_opt(
            dense_numels=[256, 128], expert_numels=[], hcg=hcg_std
        )
        self.config = sharding_config(
            gin_overlap_dense_recv_pool_gb=0.0,
            gin_overlap_expert_recv_pool_gb=0.0,
        )
        _, fake_new_group_std = self._make_fake_new_group(11, 2)
        with (
            mock.patch.dict(
                os.environ,
                {
                    "PADDLE_LOCAL_SIZE": "2",
                    "PADDLE_GIN_INTER_ALGO": "mesh2d",
                    "PADDLE_GIN_MESH_SHAPE": "2x4",
                },
            ),
            mock.patch.object(gcs.dist, "get_world_size", lambda: 32),
            mock.patch.object(
                gcs.dist, "all_gather_object", forbid_all_gather_object
            ),
            mock.patch.object(gcs.dist, "new_group", fake_new_group_std),
        ):
            gcs.build_grad_comm_scheduler(opt_std)

        # (1b) inter_algo="direct" even without _fsdp_comm_lists & partial group
        gcs.scheduler = None
        world_dir = FakeGroup(sibling0, rank=11, group_id=1, ranks_per_node=2)
        self.world = world_dir
        opt_dir = self.v2_opt(
            dense_numels=[256, 128], expert_numels=[], hcg=FakeHcg(world_dir)
        )
        with (
            mock.patch.dict(
                os.environ,
                {
                    "PADDLE_LOCAL_SIZE": "2",
                    "PADDLE_GIN_INTER_ALGO": "direct",
                },
            ),
            mock.patch.object(gcs.dist, "get_world_size", lambda: 32),
            mock.patch.object(
                gcs.dist, "all_gather_object", forbid_all_gather_object
            ),
        ):
            gcs.build_grad_comm_scheduler(opt_dir)

        # (1c) Single global group (len == world_size) without _fsdp_comm_lists
        gcs.scheduler = None
        world_single = FakeGroup(
            sibling0, rank=11, group_id=1, ranks_per_node=2
        )
        self.world = world_single
        opt_single = self.v2_opt(
            dense_numels=[256, 128], expert_numels=[], hcg=FakeHcg(world_single)
        )
        _, fake_new_group_single = self._make_fake_new_group(11, 2)
        with (
            mock.patch.dict(
                os.environ,
                {
                    "PADDLE_LOCAL_SIZE": "2",
                    "PADDLE_GIN_INTER_ALGO": "mesh2d",
                    "PADDLE_GIN_MESH_SHAPE": "2x4",
                },
            ),
            mock.patch.object(gcs.dist, "get_world_size", lambda: 16),
            mock.patch.object(
                gcs.dist, "all_gather_object", forbid_all_gather_object
            ),
            mock.patch.object(gcs.dist, "new_group", fake_new_group_single),
        ):
            gcs.build_grad_comm_scheduler(opt_single)

        # 2) Custom hcg without _fsdp_comm_lists on heterogeneous PP=2 (32 ranks):
        #    - Stage 0 (ranks 0..15): dense buckets ONLY (expert=[], expert_mesh=None)
        #    - Stage 1 (ranks 16..31): dense + expert buckets (EP=2 on rails 0/1,
        #      moe_sharding = [16,18,...,30] and [17,19,...,31], expert_mesh=(2,4))
        #    Both stages symmetrically run ONE world dist.all_gather_object()
        #    and invoke the EXACT same 2-wave dist.new_group() sequence (dense
        #    rows, dense cols, expert rows, expert cols), while Stage 0 creates
        #    NO expert windows or devComms.
        s1_moe_rail0 = list(range(16, 32, 2))
        s1_moe_rail1 = list(range(17, 32, 2))
        world_payloads = (
            [(sibling0, (2, 4), None, None)] * 16
            + [(sibling1, (2, 4), s1_moe_rail0, (2, 4))] * 8
            + [(sibling1, (2, 4), s1_moe_rail1, (2, 4))] * 8
        )
        expected_dense_groups = [
            list(range(0, 8)),
            list(range(8, 16)),
            list(range(16, 24)),
            list(range(24, 32)),
            *([i, i + 8] for i in range(8)),
            *([i, i + 8] for i in range(16, 24)),
        ]
        expected_expert_groups = [
            [16, 18, 20, 22],
            [17, 19, 21, 23],
            [24, 26, 28, 30],
            [25, 27, 29, 31],
            *([i, i + 8] for i in range(16, 24)),
        ]
        expected_all_groups = expected_dense_groups + expected_expert_groups

        stage_created = {}
        strategy_pp2 = SimpleNamespace(pipeline_configs={"accumulate_steps": 1})
        for stage_name, my_rank, dense_ranks, moe_ranks, has_exp in (
            ("stage0_no_expert", 3, sibling0, None, False),
            ("stage1_with_expert", 27, sibling1, s1_moe_rail1, True),
        ):
            with self.subTest(pp_stage=stage_name):
                gcs.scheduler = None
                w = FakeGroup(
                    dense_ranks,
                    rank=dense_ranks.index(my_rank),
                    group_id=1,
                    ranks_per_node=2,
                )
                m = (
                    FakeGroup(
                        moe_ranks,
                        rank=moe_ranks.index(my_rank),
                        group_id=2,
                        ranks_per_node=1,
                    )
                    if moe_ranks is not None
                    else None
                )
                self.world = w
                self.moe_group = m
                hcg_custom = FakeHcg(w, m, pp_degree=2)
                opt = self.v2_opt(
                    dense_numels=[256, 128],
                    expert_numels=[64, 32] if has_exp else [],
                    hcg=hcg_custom,
                )
                gather_calls = []

                def fake_world_gather(
                    object_list, obj, group=None, _calls=gather_calls
                ):
                    _calls.append((obj, group))
                    # Deliberately return reversed order to verify deterministic sorting
                    object_list.extend(reversed(world_payloads))

                created, fake_new_group = self._make_fake_new_group(my_rank, 2)
                with (
                    mock.patch.dict(
                        os.environ,
                        {
                            "PADDLE_LOCAL_SIZE": "2",
                            "PADDLE_GIN_INTER_ALGO": "mesh2d",
                            "PADDLE_GIN_MESH_SHAPE": "2x4",
                            "PADDLE_GIN_MESH_THRESHOLD": "4",
                        },
                    ),
                    mock.patch.object(
                        paddle.distributed.fleet.fleet,
                        "_user_defined_strategy",
                        strategy_pp2,
                        create=True,
                    ),
                    mock.patch.object(gcs.dist, "get_world_size", lambda: 32),
                    mock.patch.object(
                        gcs.dist, "all_gather_object", fake_world_gather
                    ),
                    mock.patch.object(gcs.dist, "new_group", fake_new_group),
                ):
                    built = gcs.build_grad_comm_scheduler(opt)

                self.assertEqual(len(gather_calls), 1)
                self.assertIsNone(gather_calls[0][1])
                self.assertEqual(created, expected_all_groups)
                stage_created[stage_name] = created
                if has_exp:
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
                    # Non-expert stage aligns GIDs without creating expert devComm/windows
                    self.assertIsNone(opt._gin_scheduler_state[2])
                    self.assertIsNone(opt._gin_mesh_state[1])
                    self.assertIsNone(built.kwargs["expert_group"])
                    self.assertEqual(built.kwargs["expert_windows"], (0, 0, 0))
        self.assertEqual(
            stage_created["stage0_no_expert"],
            stage_created["stage1_with_expert"],
        )

        # 3) Standard hcg WITH _fsdp_comm_lists on heterogeneous PP=2:
        #    Stage 0 (expert=[]) aligns expert dist.new_group() via PP MAX
        #    all_reduce without calling dist.all_gather_object() or creating
        #    expert windows/devComms.
        s0_moe_rail0 = list(range(0, 16, 2))
        s0_moe_rail1 = list(range(1, 16, 2))
        all_moe_lists = [s0_moe_rail0, s0_moe_rail1, s1_moe_rail0, s1_moe_rail1]
        expected_pp_std_expert_groups = [
            [0, 2, 4, 6],
            [1, 3, 5, 7],
            [8, 10, 12, 14],
            [9, 11, 13, 15],
            [16, 18, 20, 22],
            [17, 19, 21, 23],
            [24, 26, 28, 30],
            [25, 27, 29, 31],
            *([i, i + 8] for i in range(8)),
            *([i, i + 8] for i in range(16, 24)),
        ]
        gcs.scheduler = None
        w_s0 = FakeGroup(sibling0, rank=3, group_id=1, ranks_per_node=2)
        m_s0 = FakeGroup(s0_moe_rail1, rank=1, group_id=2, ranks_per_node=1)
        pp_grp = FakeGroup([3, 19], rank=0, group_id=3, ranks_per_node=1)
        self.world = w_s0
        self.moe_group = m_s0
        hcg_pp_std = FakeHcg(w_s0, m_s0, pp_degree=2)
        hcg_pp_std.get_pipe_parallel_group = lambda: pp_grp
        hcg_pp_std._fsdp_comm_lists = lambda is_expert=False: (
            all_moe_lists if is_expert else [sibling0, sibling1]
        )
        opt_s0_std = self.v2_opt(
            dense_numels=[256, 128], expert_numels=[], hcg=hcg_pp_std
        )
        created_s0_std, fake_ng_s0_std = self._make_fake_new_group(3, 2)

        def pp_max_all_reduce(tensor, op=None, group=None):
            if group is pp_grp and op == gcs.dist.ReduceOp.MAX:
                tensor.fill_(1)

        with (
            mock.patch.dict(
                os.environ,
                {
                    "PADDLE_LOCAL_SIZE": "2",
                    "PADDLE_GIN_INTER_ALGO": "mesh2d",
                    "PADDLE_GIN_MESH_SHAPE": "2x4",
                    "PADDLE_GIN_MESH_THRESHOLD": "4",
                },
            ),
            mock.patch.object(
                paddle.distributed.fleet.fleet,
                "_user_defined_strategy",
                strategy_pp2,
                create=True,
            ),
            mock.patch.object(gcs.dist, "get_world_size", lambda: 32),
            mock.patch.object(
                gcs.dist, "all_gather_object", forbid_all_gather_object
            ),
            mock.patch.object(gcs.dist, "all_reduce", pp_max_all_reduce),
            mock.patch.object(gcs.dist, "new_group", fake_ng_s0_std),
        ):
            built_s0_std = gcs.build_grad_comm_scheduler(opt_s0_std)
        self.assertEqual(
            created_s0_std,
            expected_dense_groups + expected_pp_std_expert_groups,
        )
        self.assertIsNone(opt_s0_std._gin_scheduler_state[2])
        self.assertIsNone(opt_s0_std._gin_mesh_state[1])
        self.assertEqual(m_s0.process_group.dev_comm_calls, [])
        self.assertIsNone(built_s0_std.kwargs["expert_group"])

        # 4) _gather_mesh2d_world_siblings error guards
        d_layout0 = gcs._GroupLayout(
            FakeGroup(sibling0, rank=0, group_id=1, ranks_per_node=2),
            "sharding",
        )
        error_cases = (
            (
                "all_gather_object raises",
                lambda out, obj, group=None: (_ for _ in ()).throw(
                    RuntimeError("comm timeout")
                ),
                r"failed to gather mesh2d sibling groups.*comm timeout",
            ),
            (
                "all_gather_object returns empty",
                lambda out, obj, group=None: None,
                r"did not return valid 4-tuple mesh2d sibling metadata",
            ),
            (
                "all_gather_object returns non-4-tuple elements",
                lambda out, obj, group=None: out.extend([None] * 32),
                r"did not return valid 4-tuple mesh2d sibling metadata",
            ),
            (
                "all_gather_object invalid dense ranks",
                lambda out, obj, group=None: out.extend(
                    [(None, (2, 4), None, None)]
                ),
                r"returned invalid dense rank list",
            ),
            (
                "all_gather_object invalid expert ranks",
                lambda out, obj, group=None: out.extend(
                    [
                        (sibling0, (2, 4), None, (2, 4)),
                        (sibling1, (2, 4), None, None),
                    ]
                ),
                r"returned invalid expert rank list",
            ),
            (
                "all_gather_object incomplete coverage",
                lambda out, obj, group=None: out.extend(
                    [(sibling0, (2, 4), None, None)]
                ),
                r"incomplete sibling rank lists covering 16/32 ranks",
            ),
        )
        for label, bad_gather, pattern in error_cases:
            with (
                self.subTest(gather_error=label),
                mock.patch.object(gcs.dist, "all_gather_object", bad_gather),
                self.assertRaisesRegex(RuntimeError, pattern),
            ):
                gcs._gather_mesh2d_world_siblings(
                    d_layout0, (2, 4), None, None, 32
                )

    def test_mesh_shape_logging_direct_and_moe_sharding(self):
        # 1) PADDLE_GIN_MESH_SHAPE with inter_algo="direct": logs warning on
        #    rank 0 only.
        for rank, expect_warn in ((0, True), (1, False)):
            with self.subTest(direct_rank=rank):
                gcs.scheduler = None
                gcs.logger.warning.reset_mock()
                gcs.logger.info.reset_mock()
                self.world = FakeGroup(
                    range(16), rank=rank, group_id=1, ranks_per_node=2
                )
                self.moe_group = FakeGroup(
                    list(range(0, 16, 2)), rank=0, group_id=2, ranks_per_node=1
                )
                opt = self.v2_opt(dense_numels=[256], expert_numels=[64])
                self.config = sharding_config(
                    gin_overlap_dense_recv_pool_gb=0.0,
                    gin_overlap_expert_recv_pool_gb=0.0,
                )
                with (
                    mock.patch.dict(
                        os.environ,
                        {
                            "PADDLE_LOCAL_SIZE": "2",
                            "PADDLE_GIN_INTER_ALGO": "direct",
                            "PADDLE_GIN_MESH_SHAPE": "2x4",
                        },
                    ),
                    mock.patch.object(gcs.dist, "get_rank", lambda _r=rank: _r),
                ):
                    gcs.build_grad_comm_scheduler(opt)
                warns = " ".join(
                    call[0][0] for call in gcs.logger.warning.call_args_list
                )
                infos = " ".join(
                    call[0][0] for call in gcs.logger.info.call_args_list
                )
                if expect_warn:
                    self.assertIn(
                        "PADDLE_GIN_MESH_SHAPE=2x4 is ignored when inter_algo='direct'",
                        warns,
                    )
                else:
                    self.assertNotIn("PADDLE_GIN_MESH_SHAPE", warns)
                self.assertNotIn("moe_sharding uses automatic", infos)

        # 2) PADDLE_GIN_MESH_SHAPE with moe_sharding under auto / mesh2d:
        #    logs info on rank 0 only explaining dense-only scope; silent when
        #    no moe_sharding group exists.
        for algo, has_moe, rank, expect_info in (
            ("auto", True, 0, True),
            ("mesh2d", True, 0, True),
            ("auto", True, 1, False),
            ("auto", False, 0, False),
        ):
            with self.subTest(algo=algo, has_moe=has_moe, rank=rank):
                gcs.scheduler = None
                gcs.logger.info.reset_mock()
                world = FakeGroup(
                    range(16), rank=rank, group_id=1, ranks_per_node=2
                )
                moe = (
                    FakeGroup(
                        list(range(0, 16, 2)),
                        rank=0,
                        group_id=2,
                        ranks_per_node=1,
                    )
                    if has_moe
                    else None
                )
                self.world = world
                self.moe_group = moe
                hcg = FakeHcg(world, moe)
                hcg._fsdp_comm_lists = lambda is_expert=False, _m=moe: (
                    [list(range(0, 16, 2)), list(range(1, 16, 2))]
                    if is_expert and _m is not None
                    else [list(range(16))]
                )
                opt = self.v2_opt(
                    dense_numels=[256],
                    expert_numels=[64] if has_moe else [],
                    hcg=hcg,
                )
                self.config = sharding_config(
                    gin_overlap_dense_recv_pool_gb=0.0,
                    gin_overlap_expert_recv_pool_gb=0.0,
                )
                _, fake_new_group = self._make_fake_new_group(rank, 2)
                with (
                    mock.patch.dict(
                        os.environ,
                        {
                            "PADDLE_LOCAL_SIZE": "2",
                            "PADDLE_GIN_INTER_ALGO": algo,
                            "PADDLE_GIN_MESH_SHAPE": "2x4",
                        },
                    ),
                    mock.patch.object(gcs.dist, "new_group", fake_new_group),
                    mock.patch.object(gcs.dist, "get_rank", lambda _r=rank: _r),
                ):
                    gcs.build_grad_comm_scheduler(opt)
                infos = " ".join(
                    call[0][0] for call in gcs.logger.info.call_args_list
                )
                if expect_info:
                    self.assertIn(
                        "PADDLE_GIN_MESH_SHAPE=2x4 applies only to the "
                        "sharding (dense) group; moe_sharding uses automatic "
                        "2D mesh factorization",
                        infos,
                    )
                else:
                    self.assertNotIn("PADDLE_GIN_MESH_SHAPE", infos)

    def test_layout_log_reports_separate_col_recv_pool(self):
        world = FakeGroup(range(16), rank=0, group_id=1, ranks_per_node=2)
        moe = FakeGroup(
            list(range(0, 16, 2)), rank=0, group_id=2, ranks_per_node=1
        )
        with mock.patch.dict(os.environ, {"PADDLE_LOCAL_SIZE": "2"}):
            dense_layout = gcs._GroupLayout(world, "sharding")
            expert_layout = gcs._GroupLayout(moe, "moe_sharding")
        cfg = SimpleNamespace(
            gin_overlap_dense_recv_pool_gb=0.0,
            gin_overlap_expert_recv_pool_gb=0.0,
        )
        # Direct mode does not print extra col_group recv pool section
        direct_layout = gcs._Layout(
            dense_layout,
            expert_layout,
            [256],
            [64],
            ([0], [0]),
            cfg,
        )
        with mock.patch.object(gcs, "logger") as logger:
            direct_layout.log("win")
        self.assertNotIn(
            "extra col_group recv pools", logger.info.call_args[0][0]
        )

        # Mesh2d mode prints both dense and expert separate col_group recv pools
        mesh_layout = gcs._Layout(
            dense_layout,
            expert_layout,
            [256],
            [64],
            ([0], [0]),
            cfg,
            dense_mesh=(2, 4),
            expert_mesh=(2, 4),
        )
        with mock.patch.object(gcs, "logger") as logger:
            mesh_layout.log("win")
        msg = logger.info.call_args[0][0]
        self.assertIn("extra col_group recv pools:", msg)
        self.assertIn(
            f"dense col_group recv {mesh_layout.dense_col_recv_bytes / 2**30:.3f} GiB "
            "(separate col_group window, additional to gin_overlap_dense_recv_pool_gb; "
            f"total dense recv {(mesh_layout.dense_recv_bytes + mesh_layout.dense_col_recv_bytes) / 2**30:.3f} GiB)",
            msg,
        )
        self.assertIn(
            f"expert col_group recv {mesh_layout.expert_col_recv_bytes / 2**30:.3f} GiB "
            "(separate col_group window, additional to gin_overlap_expert_recv_pool_gb; "
            f"total expert recv {(mesh_layout.expert_recv_bytes + mesh_layout.expert_col_recv_bytes) / 2**30:.3f} GiB)",
            msg,
        )

    def test_build_mesh2d_forced_dense_with_small_expert_fallback(self):
        # Forcing PADDLE_GIN_INTER_ALGO=mesh2d on 8-node dense + 2-node expert:
        # dense uses mesh2d (2x4), small expert (< 4 nodes) logs warning and
        # cleanly falls back to direct without raising.
        world = FakeGroup(range(16), rank=0, group_id=1, ranks_per_node=2)
        moe = FakeGroup([0, 2], rank=0, group_id=2, ranks_per_node=1)
        self.world = world
        self.moe_group = moe
        _, fake_new_group = self._make_fake_new_group(0, 2)
        hcg = FakeHcg(world, moe)
        opt = self.v2_opt(dense_numels=[256], expert_numels=[64], hcg=hcg)
        self.config = sharding_config(
            gin_overlap_dense_recv_pool_gb=0.0,
            gin_overlap_expert_recv_pool_gb=0.0,
        )
        gcs.logger.warning.reset_mock()
        with (
            mock.patch.dict(
                os.environ,
                {
                    "PADDLE_LOCAL_SIZE": "2",
                    "PADDLE_GIN_INTER_ALGO": "mesh2d",
                },
            ),
            mock.patch.object(gcs.dist, "get_world_size", lambda: 16),
            mock.patch.object(gcs.dist, "new_group", fake_new_group),
        ):
            gcs.build_grad_comm_scheduler(opt)
        layout, _, _ = opt._gin_scheduler_state
        self.assertEqual(layout.dense_mesh, (2, 4))
        self.assertIsNone(layout.expert_mesh)
        self.assertEqual(world.process_group.dev_comm_calls, [])
        self.assertEqual(moe.process_group.dev_comm_calls, [(2, True)])
        self.assertTrue(gcs.logger.warning.called)

    def test_build_mesh2d_expert_only_and_layout_guards(self):
        # Cover dense=direct + expert=mesh2d path in _Layout._recv_pool_mesh,
        # bucket_table(), and build_grad_comm_scheduler() init logging.
        world = FakeGroup(range(16), rank=0, group_id=1, ranks_per_node=2)
        moe_ranks = list(range(0, 16, 2))
        moe = FakeGroup(moe_ranks, rank=0, group_id=2, ranks_per_node=1)
        self.world = world
        self.moe_group = moe
        _, fake_new_group = self._make_fake_new_group(0, 2)
        hcg = FakeHcg(world, moe)
        hcg._fsdp_comm_lists = lambda is_expert=False: (
            [moe_ranks, list(range(1, 16, 2))]
            if is_expert
            else [list(range(16))]
        )
        opt = self.v2_opt(dense_numels=[256], expert_numels=[64], hcg=hcg)
        self.config = sharding_config(
            gin_overlap_dense_recv_pool_gb=0.0,
            gin_overlap_expert_recv_pool_gb=0.0,
        )
        orig_resolve = gcs._resolve_inter_strategy

        def expert_only_mesh(
            num_nodes,
            ranks_per_node,
            what,
            inter_algo,
            threshold,
            mesh_shape=None,
            is_expert=False,
        ):
            if not is_expert:
                return "direct", None
            return orig_resolve(
                num_nodes,
                ranks_per_node,
                what,
                "mesh2d",
                threshold,
                mesh_shape=None,
                is_expert=True,
            )

        gcs.logger.info.reset_mock()
        with (
            mock.patch.dict(os.environ, {"PADDLE_LOCAL_SIZE": "2"}),
            mock.patch.object(gcs, "_resolve_inter_strategy", expert_only_mesh),
            mock.patch.object(gcs.dist, "new_group", fake_new_group),
        ):
            built = gcs.build_grad_comm_scheduler(opt)
        layout, _, _ = opt._gin_scheduler_state
        self.assertIsNone(layout.dense_mesh)
        self.assertEqual(layout.expert_mesh, (2, 4))
        self.assertEqual(world.process_group.dev_comm_calls, [(2, True)])
        self.assertEqual(moe.process_group.dev_comm_calls, [])
        # 16-tuple rows: dense row has zeroed mesh fields, expert row has active mesh depths
        dense_row, expert_row = built.kwargs["buckets"]
        self.assertEqual(len(dense_row), 16)
        self.assertEqual(dense_row[9:], (0, -1, 0, -1, 0, -1, 0))
        self.assertGreaterEqual(expert_row[10], 1)
        info = " ".join(call[0][0] for call in gcs.logger.info.call_args_list)
        self.assertIn("dense inter_algo=direct", info)
        self.assertIn("expert inter_algo=mesh2d (2x4)", info)

        # Helper & _Layout / _build_mesh2d_subgroups validation guards
        self.assertEqual(gcs._proportional_col_segment(8192, 4096, 0), 0)
        self.assertEqual(gcs._proportional_col_segment(8192, 0, 5000), 8192)
        with self.assertRaisesRegex(RuntimeError, "too small"):
            gcs._split_mesh_pool_segments(
                [8192, 8192],
                ["seg0", "seg1"],
                gib(4096),
                0,
                "test_pool",
            )
        with self.assertRaisesRegex(RuntimeError, "after the split"):
            gcs._split_mesh_pool_segments(
                [5000, 5000],
                ["seg0", "seg1"],
                gib(10000),
                0,
                "test_pool",
            )

        dense_layout = gcs._GroupLayout(world, "sharding")
        expert_layout = gcs._GroupLayout(moe, "moe_sharding")
        # expert_mesh is cleared when expert_numels is empty
        empty_exp_layout = gcs._Layout(
            dense_layout,
            expert_layout,
            [256],
            [],
            ([0], []),
            self.config,
            dense_mesh=(2, 4),
            expert_mesh=(2, 4),
        )
        self.assertIsNone(empty_exp_layout.expert_mesh)
        with self.assertRaisesRegex(ValueError, "invalid dense mesh2d shape"):
            gcs._Layout(
                dense_layout,
                None,
                [256],
                [],
                ([0], []),
                self.config,
                dense_mesh=(2, 2),
            )
        with self.assertRaisesRegex(ValueError, "invalid expert mesh2d shape"):
            gcs._Layout(
                dense_layout,
                expert_layout,
                [256],
                [64],
                ([0], [0]),
                self.config,
                dense_mesh=(2, 4),
                expert_mesh=(2, 2),
            )
        bad_hcg = FakeHcg(world)
        bad_hcg._fsdp_comm_lists = lambda is_expert=False: [
            list(range(16)),
            list(range(16, 20)),
        ]
        with self.assertRaisesRegex(RuntimeError, "expected 16 for mesh"):
            gcs._build_mesh2d_subgroups(dense_layout, (2, 4), bad_hcg)

    def test_build_mesh2d_muon_2d_gather_5tuple(self):
        # 8 nodes x 2 GPUs = 16 ranks; Muon 2D dense bucket owned by rank 11,
        # expert 2D bucket direct (N_exp = 2 <= threshold).
        world = FakeGroup(range(16), rank=0, group_id=1, ranks_per_node=2)
        moe = FakeGroup([0, 2], rank=0, group_id=2, ranks_per_node=1)
        self.world = world
        self.moe_group = moe
        _, fake_new_group = self._make_fake_new_group(0, 2)
        self.config = sharding_config(
            gin_overlap_dense_recv_pool_gb=0.0,
            gin_overlap_expert_recv_pool_gb=0.0,
        )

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
        opt._hcg = FakeHcg(world, moe)
        opt._parameter_list = [p2d, dense_1d._params[0], e2d_p]
        opt._create_backward_hook = lambda b, p: ("hook", b, p.name)

        with (
            mock.patch.dict(
                os.environ,
                {
                    "PADDLE_LOCAL_SIZE": "2",
                    "PADDLE_GIN_MESH_SHAPE": "2x4",
                },
            ),
            mock.patch.object(gcs.dist, "get_world_size", lambda: 16),
            mock.patch.object(gcs.dist, "new_group", fake_new_group),
        ):
            built = gcs.build_grad_comm_scheduler(opt)

        self.assertEqual(world.process_group.dev_comm_calls, [])
        # Expert stayed direct (2 <= 64), so moe_group created its dev_comm
        self.assertEqual(moe.process_group.dev_comm_calls, [(2, True)])
        self.assertEqual(len(built.kwargs["gather"]), 2)
        # 5-tuple gather entries: dense entry has non-zero col_arrive, expert entry has 0
        dense_g, expert_g = built.kwargs["gather"]
        self.assertEqual(len(dense_g), 5)
        self.assertEqual(dense_g[0], 1)  # unified bucket id
        self.assertEqual(dense_g[1], 11)  # global owner rank
        self.assertGreater(dense_g[4], 0)  # col_arrive_offset in col_host
        self.assertEqual(len(expert_g), 5)
        self.assertEqual(expert_g[4], 0)

    def test_build_mesh2d_verify_group_never_runs_all_reduce_on_subgroups(self):
        # Mesh2d (dense + expert): every dist.all_reduce (including all 4
        # _GroupWindows checks) must run on the parent group (world / moe) and
        # NEVER on row_group / col_group.
        my_rank = 11
        local_size = 2
        world = FakeGroup(range(16), rank=my_rank, group_id=1, ranks_per_node=2)
        moe_ranks = list(range(1, 16, 2))
        moe = FakeGroup(moe_ranks, rank=5, group_id=2, ranks_per_node=1)
        self.world = world
        self.moe_group = moe
        _, fake_new_group = self._make_fake_new_group(my_rank, local_size)
        hcg = FakeHcg(world, moe)
        hcg._fsdp_comm_lists = lambda is_expert=False: (
            [list(range(0, 16, 2)), moe_ranks]
            if is_expert
            else [list(range(16))]
        )
        opt = self.v2_opt(
            dense_numels=[256, 128], expert_numels=[64, 32], hcg=hcg
        )
        self.config = sharding_config(
            gin_overlap_dense_recv_pool_gb=0.0,
            gin_overlap_expert_recv_pool_gb=0.0,
        )

        mesh_all_reduce_calls = []

        def record_all_reduce(tensor, op=None, group=None):
            mesh_all_reduce_calls.append(
                (group, op, list(tensor.shape), tensor.dtype)
            )

        with (
            mock.patch.dict(
                os.environ,
                {
                    "PADDLE_LOCAL_SIZE": str(local_size),
                    "PADDLE_GIN_INTER_ALGO": "mesh2d",
                    "PADDLE_GIN_MESH_SHAPE": "2x4",
                    "PADDLE_GIN_MESH_THRESHOLD": "4",
                },
            ),
            mock.patch.object(gcs.dist, "new_group", fake_new_group),
            mock.patch.object(gcs.dist, "all_reduce", record_all_reduce),
            mock.patch.object(gcs.dist, "get_rank", lambda: 0),
        ):
            gcs.build_grad_comm_scheduler(opt)

        _, dense_row_win, expert_row_win = opt._gin_scheduler_state
        dense_col_win, expert_col_win = opt._gin_mesh_state
        subgroups = {
            dense_row_win.layout.group,
            dense_col_win.layout.group,
            expert_row_win.layout.group,
            expert_col_win.layout.group,
        }
        for group, _op, _shape, _dtype in mesh_all_reduce_calls:
            self.assertNotIn(group, subgroups)
            self.assertIn(group, {world, moe})

        verify_calls = [
            group
            for group, op, shape, dtype in mesh_all_reduce_calls
            if op == gcs.dist.ReduceOp.MIN
            and shape == [3]
            and dtype == paddle.int32
        ]
        # dense_row + dense_col verified on world; expert_row + expert_col on moe
        self.assertEqual(verify_calls, [world, world, moe, moe])

        # Direct mode: _GroupWindows verification all_reduce stays on layout.group
        gcs.scheduler = None
        opt_direct = self.v2_opt(
            dense_numels=[256, 128], expert_numels=[64, 32], hcg=hcg
        )
        direct_all_reduce_calls = []

        def record_direct_all_reduce(tensor, op=None, group=None):
            direct_all_reduce_calls.append(
                (group, op, list(tensor.shape), tensor.dtype)
            )

        with (
            mock.patch.dict(
                os.environ,
                {
                    "PADDLE_LOCAL_SIZE": str(local_size),
                    "PADDLE_GIN_INTER_ALGO": "direct",
                },
            ),
            mock.patch.object(gcs.dist, "all_reduce", record_direct_all_reduce),
            mock.patch.object(gcs.dist, "get_rank", lambda: 0),
        ):
            gcs.build_grad_comm_scheduler(opt_direct)

        direct_verify_calls = [
            group
            for group, op, shape, dtype in direct_all_reduce_calls
            if op == gcs.dist.ReduceOp.MIN
            and shape == [3]
            and dtype == paddle.int32
        ]
        self.assertEqual(direct_verify_calls, [world, moe])

        # Remote failure in mesh2d: another rank has unusable dev_comm or
        # mismatched ranks_per_node on dense_col -> propagated through parent
        # world all_reduce and raises RuntimeError without touching subgroups.
        for label, remote_vec in (
            ("remote dev_comm_usable == 0 on col", [0, -1, 1]),
            ("remote ranks_per_node mismatch on col", [1, -2, 2]),
        ):
            with self.subTest(label):
                gcs.scheduler = None
                opt_fail = self.v2_opt(
                    dense_numels=[256, 128], expert_numels=[64, 32], hcg=hcg
                )
                created_subgroups = []

                def tracking_new_group(ranks):
                    g = fake_new_group(ranks)
                    created_subgroups.append(g)
                    return g

                verify_idx = 0
                seen_groups = []

                def fail_on_second_verify(
                    tensor, op=None, group=None, _remote=remote_vec
                ):
                    nonlocal verify_idx
                    seen_groups.append(group)
                    if (
                        op == gcs.dist.ReduceOp.MIN
                        and list(tensor.shape) == [3]
                        and tensor.dtype == paddle.int32
                    ):
                        verify_idx += 1
                        if verify_idx == 2:
                            other = paddle.to_tensor(_remote, dtype="int32")
                            tensor.copy_(paddle.minimum(tensor, other), False)

                with (
                    mock.patch.dict(
                        os.environ,
                        {
                            "PADDLE_LOCAL_SIZE": str(local_size),
                            "PADDLE_GIN_INTER_ALGO": "mesh2d",
                            "PADDLE_GIN_MESH_SHAPE": "2x4",
                            "PADDLE_GIN_MESH_THRESHOLD": "4",
                        },
                    ),
                    mock.patch.object(
                        gcs.dist, "new_group", tracking_new_group
                    ),
                    mock.patch.object(
                        gcs.dist, "all_reduce", fail_on_second_verify
                    ),
                    mock.patch.object(gcs.dist, "get_rank", lambda: 0),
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
        # Step-1 dynamic release order reconfiguration in mesh2d mode must
        # recompute all 4 mesh rings (row_send, row_recv, col_work, col_recv)
        # strictly within their segment bounds for both dense and expert groups
        # and barrier only on the parent groups (never on GIN-only subgroups).
        local_size = 2
        world = FakeGroup(range(16), rank=0, group_id=1, ranks_per_node=2)
        moe_ranks = list(range(0, 16, 2))
        moe = FakeGroup(moe_ranks, rank=0, group_id=2, ranks_per_node=1)
        self.world = world
        self.moe_group = moe
        created, fake_new_group = self._make_fake_new_group(0, local_size)
        hcg = FakeHcg(world, moe)
        hcg._fsdp_comm_lists = lambda is_expert=False: (
            [moe_ranks, list(range(1, 16, 2))]
            if is_expert
            else [list(range(16))]
        )
        opt = self.v2_opt(
            dense_numels=[256, 1024, 512],
            expert_numels=[128, 512, 256],
            hcg=hcg,
        )
        # Include expert2 in _parameter_list (v2_opt defaults to expert0..1)
        opt._parameter_list.append(opt._comm_buffer_list[-1]._params[0])
        # Tight pools so ring slots wrap and change offsets/depths on reorder
        self.config = sharding_config(
            gin_overlap_dense_recv_pool_gb=gib(4096 * 4),
            gin_overlap_expert_recv_pool_gb=gib(4096 * 3),
        )
        with (
            mock.patch.dict(
                os.environ,
                {
                    "PADDLE_LOCAL_SIZE": str(local_size),
                    "PADDLE_GIN_INTER_ALGO": "mesh2d",
                    "PADDLE_GIN_MESH_SHAPE": "2x4",
                    "PADDLE_GIN_MESH_THRESHOLD": "4",
                },
            ),
            mock.patch.object(gcs.dist, "get_world_size", lambda: 16),
            mock.patch.object(gcs.dist, "new_group", fake_new_group),
        ):
            built = gcs.build_grad_comm_scheduler(opt)

        old_layout = opt._gin_scheduler_state[0]
        old_table = built.kwargs["buckets"]
        self.assertEqual(len(old_table), 6)
        self.assertTrue(all(len(row) == 16 for row in old_table))

        # Report Step-1 buckets in a different order than initial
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
        self.assertEqual(reconf["dense_order"], [0, 2, 1])
        self.assertEqual(reconf["expert_order"], [3, 5, 4])
        new_layout = opt._gin_scheduler_state[0]
        new_table = reconf["buckets"]
        self.assertEqual(new_table, new_layout.bucket_table())
        self.assertNotEqual(new_table, old_table)

        # Immutable fields stay identical; all mesh2d ring offsets stay in bounds
        for idx, (old_row, new_row) in enumerate(zip(old_table, new_table)):
            self.assertEqual(old_row[:5], new_row[:5])
            self.assertEqual(old_row[15], new_row[15])  # col_signal_offset
            is_dense = new_row[0] == DENSE
            kind_count = 3
            shard_bytes = new_row[3] * 4
            mr = (
                new_layout.dense_mesh_rings
                if is_dense
                else new_layout.expert_mesh_rings
            )
            r_dim, c_dim = (
                new_layout.dense_mesh if is_dense else new_layout.expert_mesh
            )
            row_recv_off = new_row[6] if is_dense else new_row[5]
            row_recv_depth = new_row[8] if is_dense else new_row[7]
            row_send_off, row_send_depth = new_row[9], new_row[10]
            col_work_off, col_work_depth = new_row[11], new_row[12]
            col_recv_off, col_recv_depth = new_row[13], new_row[14]
            for d in (
                row_recv_depth,
                row_send_depth,
                col_work_depth,
                col_recv_depth,
            ):
                self.assertGreaterEqual(d, 1)
                self.assertLessEqual(d, kind_count)
            self.assertGreaterEqual(row_send_off, mr["row_send_base"])
            self.assertLessEqual(
                row_send_off + c_dim * r_dim * shard_bytes,
                mr["row_send_base"] + mr["row_send_seg"],
            )
            self.assertGreaterEqual(row_recv_off, mr["row_recv_base"])
            self.assertLessEqual(
                row_recv_off + (c_dim - 1) * r_dim * shard_bytes,
                mr["row_recv_base"] + mr["row_recv_seg"],
            )
            self.assertGreaterEqual(col_work_off, mr["col_work_base"])
            self.assertLessEqual(
                col_work_off + r_dim * shard_bytes,
                mr["col_work_base"] + mr["col_work_seg"],
            )
            self.assertGreaterEqual(col_recv_off, mr["col_recv_base"])
            self.assertLessEqual(
                col_recv_off + (r_dim - 1) * shard_bytes,
                mr["col_recv_base"] + mr["col_recv_seg"],
            )

    def test_mesh2d_per_group_rail_and_config_consistency(self):
        # 1) Under default unset env, dense mesh2d (2x2, rpn=2) uses RAIL on
        # both row/col subgroups while moe_sharding with rpn=2 falls back to
        # direct and automatically uses FULL.
        world = FakeGroup(range(8), rank=0, group_id=1, ranks_per_node=2)
        moe = FakeGroup([0, 1], rank=0, group_id=2, ranks_per_node=2)
        self.world = world
        self.moe_group = moe
        hcg = FakeHcg(world, moe)
        hcg._fsdp_comm_lists = lambda is_expert=False: (
            [[0, 1], [2, 3], [4, 5], [6, 7]] if is_expert else [list(range(8))]
        )
        self.config = sharding_config(
            gin_overlap_dense_recv_pool_gb=0.0,
            gin_overlap_expert_recv_pool_gb=0.0,
        )
        opt = self.v2_opt(
            dense_numels=[256, 128], expert_numels=[64, 32], hcg=hcg
        )
        _, fake_ng = self._make_fake_new_group(0, 2)
        with (
            mock.patch.dict(
                os.environ,
                {
                    "PADDLE_LOCAL_SIZE": "2",
                    "PADDLE_GIN_INTER_ALGO": "mesh2d",
                    "PADDLE_GIN_MESH_SHAPE": "2x2",
                },
            ),
            mock.patch.object(gcs.dist, "new_group", fake_ng),
        ):
            built = gcs.build_grad_comm_scheduler(opt)
        self.assertIsInstance(built, RecordingScheduler)
        _, dense_win, expert_win = opt._gin_scheduler_state
        dense_col_win, expert_col_win = opt._gin_mesh_state
        self.assertTrue(dense_win.gin_rail_only)
        self.assertTrue(dense_col_win.gin_rail_only)
        self.assertFalse(expert_win.gin_rail_only)
        self.assertIsNone(expert_col_win)

        # 2) Explicit rail mode rejects moe_sharding with rpn=2 before creating
        # any mesh2d subgroups.
        gcs.scheduler = None
        new_group_calls = []
        with (
            mock.patch.dict(
                os.environ,
                {
                    "PADDLE_LOCAL_SIZE": "2",
                    "PADDLE_GIN_INTER_ALGO": "mesh2d",
                    "PADDLE_GIN_MESH_SHAPE": "2x2",
                    "PADDLE_GIN_CONNECTION_TYPE": "rail",
                },
            ),
            mock.patch.object(
                gcs.dist,
                "new_group",
                lambda ranks, **kw: new_group_calls.append(list(ranks)),
            ),
            self.assertRaisesRegex(
                RuntimeError,
                r"moe_sharding group has ranks_per_node=2.*"
                r"NCCL_GIN_CONNECTION_RAIL",
            ),
        ):
            gcs.build_grad_comm_scheduler(
                self.v2_opt(
                    dense_numels=[256, 128], expert_numels=[64, 32], hcg=hcg
                )
            )
        self.assertEqual(new_group_calls, [])

        # 3) Mismatched GIN settings across ranks fail before creating any
        # mesh2d subgroups or devComms.
        gcs.scheduler = None
        with (
            mock.patch.dict(
                os.environ,
                {
                    "PADDLE_LOCAL_SIZE": "2",
                    "PADDLE_GIN_INTER_ALGO": "mesh2d",
                    "PADDLE_GIN_MESH_SHAPE": "2x2",
                },
            ),
            mock.patch.object(
                gcs.dist,
                "all_reduce",
                two_rank_max_all_reduce(
                    [
                        (4, None, True, "mesh2d", 64, (2, 2)),
                        (2, None, False, "mesh2d", 64),
                    ]
                ),
            ),
            mock.patch.object(
                gcs.dist,
                "new_group",
                lambda ranks, **kw: new_group_calls.append(list(ranks)),
            ),
            self.assertRaisesRegex(
                RuntimeError,
                "GIN communicator settings .* differ between ranks",
            ),
        ):
            gcs.build_grad_comm_scheduler(
                self.v2_opt(
                    dense_numels=[256, 128], expert_numels=[64, 32], hcg=hcg
                )
            )
        self.assertEqual(new_group_calls, [])

    def test_mismatched_mesh2d_env_raises_before_strategy_layout_and_dev_comm(
        self,
    ):
        # Verifies that cross-rank mismatches in PADDLE_GIN_INTER_ALGO,
        # PADDLE_GIN_MESH_THRESHOLD, or PADDLE_GIN_MESH_SHAPE fail inside
        # _check_gin_config_consistent BEFORE _resolve_inter_strategy(),
        # _Layout's shape-dependent all_reduce (6-vs-3 / 5-vs-2), new_group(),
        # or get_or_create_dev_comm() are ever entered.
        cases = (
            (
                "inter_algo mesh2d vs direct on 4 nodes",
                8,
                [0, 2, 4, 6],
                1,
                {"PADDLE_GIN_INTER_ALGO": "mesh2d"},
                [
                    (2, None, True, "direct", 64, None),
                    (2, None, True, "direct", 64),
                ],
                "PADDLE_GIN_INTER_ALGO",
            ),
            (
                "inter_algo mesh2d vs auto on non-factorable 2 nodes (must not raise local ValueError)",
                4,
                [0, 2],
                1,
                {"PADDLE_GIN_INTER_ALGO": "mesh2d"},
                [
                    (2, None, True, "auto", 64, None),
                    (2, None, True, "auto", 64),
                ],
                "PADDLE_GIN_INTER_ALGO",
            ),
            (
                "mesh_threshold 1 vs 64 under auto on 4 nodes",
                8,
                [0, 2, 4, 6],
                1,
                {"PADDLE_GIN_MESH_THRESHOLD": "1"},
                [
                    (2, None, True, "auto", 64, None),
                    (2, None, True, "auto", 64),
                ],
                "PADDLE_GIN_MESH_THRESHOLD",
            ),
            (
                "mesh_shape 2x2 vs None on 4 nodes",
                8,
                [0, 2, 4, 6],
                1,
                {
                    "PADDLE_GIN_INTER_ALGO": "mesh2d",
                    "PADDLE_GIN_MESH_SHAPE": "2x2",
                },
                [
                    (2, None, True, "mesh2d", 64, None),
                    (2, None, True, "mesh2d", 64),
                ],
                "PADDLE_GIN_MESH_SHAPE",
            ),
            (
                "mesh_shape 2x4 (incompatible with 4 nodes) vs None (must not raise local ValueError)",
                8,
                [0, 2, 4, 6],
                1,
                {
                    "PADDLE_GIN_INTER_ALGO": "auto",
                    "PADDLE_GIN_MESH_SHAPE": "2x4",
                },
                [
                    (2, None, True, "auto", 64, None),
                    (2, None, True, "auto", 64),
                ],
                "PADDLE_GIN_MESH_SHAPE",
            ),
            (
                "expert inter_algo mismatch over moe_group",
                8,
                [0, 2, 4, 6],
                1,
                {"PADDLE_GIN_INTER_ALGO": "mesh2d"},
                [
                    (2, None, True, "mesh2d", 64, None),
                    (2, None, True, "direct", 64),
                ],
                "PADDLE_GIN_INTER_ALGO",
            ),
            (
                "expert mesh_threshold mismatch over moe_group",
                8,
                [0, 2, 4, 6],
                1,
                {"PADDLE_GIN_MESH_THRESHOLD": "1"},
                [
                    (2, None, True, "auto", 1, None),
                    (2, None, True, "auto", 64),
                ],
                "PADDLE_GIN_MESH_THRESHOLD",
            ),
        )
        for (
            case,
            world_size,
            moe_ranks,
            moe_rpn,
            env,
            peer_configs,
            expected_env_name,
        ) in cases:
            with self.subTest(case):
                gcs.scheduler = None
                world = FakeGroup(
                    range(world_size), rank=0, group_id=1, ranks_per_node=2
                )
                moe = FakeGroup(
                    moe_ranks, rank=0, group_id=2, ranks_per_node=moe_rpn
                )
                self.world = world
                self.moe_group = moe
                hcg = FakeHcg(world, moe)
                opt = self.v2_opt(
                    dense_numels=[256, 128], expert_numels=[64, 32], hcg=hcg
                )
                new_group_calls = []
                with (
                    mock.patch.dict(
                        os.environ, {"PADDLE_LOCAL_SIZE": "2", **env}
                    ),
                    mock.patch.object(
                        gcs.dist,
                        "all_reduce",
                        two_rank_max_all_reduce(peer_configs),
                    ),
                    mock.patch.object(
                        gcs, "_resolve_inter_strategy"
                    ) as mock_resolve,
                    mock.patch.object(gcs, "_Layout") as mock_layout,
                    mock.patch.object(
                        gcs.dist,
                        "new_group",
                        lambda ranks, **kw: new_group_calls.append(list(ranks)),
                    ),
                    self.assertRaisesRegex(
                        RuntimeError,
                        rf"GIN communicator settings .* differ between ranks.*{expected_env_name}",
                    ),
                ):
                    gcs.build_grad_comm_scheduler(opt)
                mock_resolve.assert_not_called()
                mock_layout.assert_not_called()
                self.assertEqual(new_group_calls, [])
                self.assertEqual(world.process_group.dev_comm_calls, [])
                self.assertEqual(moe.process_group.dev_comm_calls, [])
                self.assertIsNone(gcs.scheduler)

    def test_mesh2d_subgroups_pass_num_rma_ctx_zero_nccl_config(self):
        # Every Wave-1 row and Wave-2 col dist.new_group() call created for
        # mesh2d (dense + expert) must pass the NCCLConfig returned by
        # dist.create_nccl_config({"num_rma_ctx": 0}).
        my_rank = 11
        local_size = 2
        world = FakeGroup(range(16), rank=my_rank, group_id=1, ranks_per_node=2)
        moe_ranks = list(range(1, 16, 2))
        moe = FakeGroup(moe_ranks, rank=5, group_id=2, ranks_per_node=1)
        self.world = world
        self.moe_group = moe

        hcg = FakeHcg(world, moe)
        hcg._fsdp_comm_lists = lambda is_expert=False: (
            [list(range(0, 16, 2)), moe_ranks]
            if is_expert
            else [list(range(16))]
        )
        opt = self.v2_opt(
            dense_numels=[256, 128], expert_numels=[64, 32], hcg=hcg
        )
        self.config = sharding_config(
            gin_overlap_dense_recv_pool_gb=0.0,
            gin_overlap_expert_recv_pool_gb=0.0,
        )

        sentinel_cfg = object()
        config_requests = []

        def fake_create_nccl_config(cfg_dict):
            config_requests.append(dict(cfg_dict))
            return sentinel_cfg

        created_calls = []
        _, base_new_group = self._make_fake_new_group(my_rank, local_size)

        def recording_new_group(ranks, nccl_config=None):
            created_calls.append((list(ranks), nccl_config))
            return base_new_group(ranks)

        with (
            mock.patch.dict(
                os.environ,
                {
                    "PADDLE_LOCAL_SIZE": str(local_size),
                    "PADDLE_GIN_INTER_ALGO": "mesh2d",
                    "PADDLE_GIN_MESH_SHAPE": "2x4",
                    "PADDLE_GIN_MESH_THRESHOLD": "4",
                },
            ),
            mock.patch.object(
                gcs.dist, "create_nccl_config", fake_create_nccl_config
            ),
            mock.patch.object(gcs.dist, "new_group", recording_new_group),
            mock.patch.object(gcs.dist, "get_rank", lambda: 0),
        ):
            gcs.build_grad_comm_scheduler(opt)

        self.assertEqual(
            config_requests, [{"num_rma_ctx": 0}, {"num_rma_ctx": 0}]
        )
        self.assertEqual(len(created_calls), 10 + 12)
        for _, cfg in created_calls:
            self.assertIs(cfg, sentinel_cfg)

    def test_make_mesh2d_nccl_config_fallback_and_create_api(self):
        # Failures creating NCCLConfig(num_rma_ctx=0) must propagate directly
        # instead of silently falling back to default num_rma_ctx.
        for exc_cls, msg in (
            (TypeError, "unexpected keyword argument 'num_rma_ctx'"),
            (RuntimeError, "num_rma_ctx needs NCCL"),
            (ValueError, "invalid"),
        ):
            with (
                mock.patch.object(
                    gcs.dist,
                    "create_nccl_config",
                    side_effect=exc_cls(msg),
                ),
                self.assertRaisesRegex(exc_cls, msg),
            ):
                gcs._make_mesh2d_nccl_config()

        # Non-NCCL default backend returns None from dist.create_nccl_config.
        with mock.patch.object(
            paddle.distributed.collective, "_default_backend", None
        ):
            self.assertIsNone(gcs._make_mesh2d_nccl_config())

        # Verify C++/pybind NCCLConfig.create defaults, validation, and
        # num_rma_ctx passthrough on CUDA builds.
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
                cfg = core.NCCLConfig.create(num_rma_ctx=0)
                self.assertIsInstance(cfg, core.NCCLConfig)
                cfg_combined = core.NCCLConfig.create(
                    commName="mesh2d_ut", ll_buffsize=0, num_rma_ctx=0
                )
                self.assertIsInstance(cfg_combined, core.NCCLConfig)
                with mock.patch.object(
                    paddle.distributed.collective, "_default_backend", "nccl"
                ):
                    via_dist = gcs._make_mesh2d_nccl_config()
                    self.assertIsInstance(via_dist, core.NCCLConfig)

    def test_mesh2d_log_holds_counts_row_send_and_row_recv_accurately(self):
        # 2x4 mesh (N=8 nodes), local_size=2, ranks_per_node=2 for dense
        # (16 ranks) and ranks_per_node=1 for expert (8 ranks).
        # With C=4, row_send_slot : row_recv_slot = 4 : 3. Previously, log()
        # divided (row_send_seg + row_recv_seg) by median(row_recv_slots),
        # inflating holds by (2C - 1) / (C - 1) = 7/3 (~2.33x).
        with mock.patch.dict(os.environ, {"PADDLE_LOCAL_SIZE": "2"}):
            dense_group = FakeGroup(
                list(range(16)), rank=0, group_id=1, ranks_per_node=2
            )
            expert_group = FakeGroup(
                list(range(0, 16, 2)), rank=0, group_id=2, ranks_per_node=1
            )
            dense_layout = gcs._GroupLayout(dense_group, "sharding")
            expert_layout = gcs._GroupLayout(expert_group, "moe_sharding")
            # Each dense bucket has shard_numel = 1024 (4 KiB):
            #   intra_slot    = 1 * 8 * 4 KiB = 32 KiB
            #   row_send_slot = 4 * 2 * 4 KiB = 32 KiB
            #   row_recv_slot = 3 * 2 * 4 KiB = 24 KiB
            # Dense pool = 3 * (32 + 32 + 24) KiB = 264 KiB -> exact holds=3
            # for intra, row_send, and row_recv!
            # Each expert bucket has shard_numel = 1024 (4 KiB):
            #   row_send_slot = 4 * 2 * 4 KiB = 32 KiB
            #   row_recv_slot = 3 * 2 * 4 KiB = 24 KiB
            # Expert pool = 2 * (32 + 24) KiB = 112 KiB -> exact holds=2 for
            # both row_send and row_recv (previously overcounted as 4)!
            cfg = SimpleNamespace(
                gin_overlap_dense_recv_pool_gb=gib(264 * 1024),
                gin_overlap_expert_recv_pool_gb=gib(112 * 1024),
            )
            layout = gcs._Layout(
                dense_layout,
                expert_layout,
                [16 * 1024, 16 * 1024],
                [8 * 1024, 8 * 1024],
                ([0, 1], [0, 1]),
                cfg,
                dense_mesh=(2, 4),
                expert_mesh=(2, 4),
            )
            with (
                mock.patch.object(gcs, "logger") as mock_logger,
                mock.patch.object(gcs.dist, "get_rank", lambda: 0),
            ):
                layout.log("windows text")
            msg = mock_logger.info.call_args[0][0]
            self.assertIn("dense intra-node segment", msg)
            self.assertIn("median slot 0.0 MiB, holds 3)", msg)
            self.assertIn(
                "row_send 0.000 GiB (median slot 0.0 MiB, holds 3), "
                "row_recv 0.000 GiB (median slot 0.0 MiB, holds 3))",
                msg,
            )
            self.assertIn(
                "row_send 0.000 GiB (median slot 0.0 MiB, holds 2), "
                "row_recv 0.000 GiB (median slot 0.0 MiB, holds 2))",
                msg,
            )
            # Confirm inflated holds (7 for dense inter, 4 for expert) do not appear.
            self.assertNotIn("holds 7", msg)
            self.assertNotIn("holds 4", msg)


class TestMesh2DEndToEndSimulation(SingleProcessTestCase):
    """End-to-end numerical & protocol simulation of the full two-hop mesh2d
    pipeline:
      INTRA_COPY -> INTRA_SUM (col-major into row_send) -> ROW_PUT (1 Put/peer)
      -> ROW_SUM (col_work + row_credit) -> COL_PUT (1 Put/peer)
      -> FINAL_SUM (grad_storage + scale + col_credit)
      -> Two-hop 2D GATHER (intra LSA -> Hop-1 row_group Put -> Hop-2 col_group Put)

    Tests R=2, C=4, L=2 (16 GPUs), R=3, C=4, L=2 (24 GPUs), and R=2, C=4, L=1
    (8 GPUs, expert/single-GPU-per-node path) across 2 steps with ring-buffer
    wrap-around and exhaustive 2D owner checks."""

    @staticmethod
    def _ring_sum(sources, self_index, scale=None):
        """Matches sum.cu exact float32 ring summation order."""
        import numpy as np

        n = len(sources)
        acc = np.zeros_like(sources[0], dtype=np.float32)
        for step in range(n):
            src = (self_index + 1 + step) % n
            val = sources[src].astype(np.float32)
            if scale is not None:
                val = np.float32(val * np.float32(scale))
            acc = np.float32(acc + val)
        return acc

    def _run_mesh2d_simulation(self, mesh_rows, mesh_cols, ranks_per_node):
        import numpy as np

        R, C, L = mesh_rows, mesh_cols, ranks_per_node
        N = R * C
        S = N * L
        # 3 buckets with different shard sizes so ring pool wraps within a step
        shard_numels = [8, 12, 16]
        bucket_numels = [s * S for s in shard_numels]
        order = [2, 0, 1]

        # Build the exact Python _Layout for this topology with tight recv pool
        # (forces ring wrap-around & credit verification across buckets!)
        world = FakeGroup(range(S), rank=0, group_id=1, ranks_per_node=L)
        with mock.patch.dict(os.environ, {"PADDLE_LOCAL_SIZE": str(L)}):
            dense_layout = gcs._GroupLayout(world, "sharding")

        # Minimum pool holds ~1.5x largest bucket -> guarantees same-step wrap
        largest_bytes = max(bucket_numels) * 4
        # Compute exact minimum lower bounds to pick a tight pool that wraps
        max_s = max(shard_numels)
        intra_lb = gcs._align((L - 1) * N * max_s * 4, 4096) if L > 1 else 0
        rs_lb = gcs._align(C * R * max_s * 4, 4096)
        rr_lb = gcs._align((C - 1) * R * max_s * 4, 4096)
        tight_pool = max(intra_lb + rs_lb + rr_lb, largest_bytes)
        cfg = SimpleNamespace(
            gin_overlap_dense_recv_pool_gb=gib(tight_pool),
            gin_overlap_expert_recv_pool_gb=0.0,
        )
        layout = gcs._Layout(
            dense_layout,
            None,
            bucket_numels,
            [],
            (order, []),
            cfg,
            dense_mesh=(R, C),
        )
        table = layout.bucket_table()
        self.assertEqual(len(table), 3)
        for row in table:
            self.assertEqual(len(row), 16)

        # Allocate simulated per-GPU buffers (float32 arrays) and u64 counters
        send_floats = max(layout.dense_send_bytes, 4096) // 4
        row_recv_floats = max(layout.dense_recv_bytes, 4096) // 4
        col_recv_floats = max(layout.dense_col_recv_bytes, 4096) // 4
        row_host_u64 = layout.dense_host_bytes // 8
        col_host_u64 = layout.dense_col_host_bytes // 8

        row_host = [np.zeros(row_host_u64, dtype=np.uint64) for _ in range(S)]
        col_host = [np.zeros(col_host_u64, dtype=np.uint64) for _ in range(S)]
        credit_intra_off, credit_row_off, _ = layout.credit
        credit_col_off = layout.credit_dense_col
        gather_row_base, gather_intra_base = layout.gather_dense
        gather_col_base = layout.gather_dense_col

        rng = np.random.default_rng(42 + R * 100 + C * 10 + L)
        extra_scales = [1.0, 2.5, 0.75]

        # Fixed owner per bucket across steps (covers first, middle, and last ranks)
        owners = [0, S // 2, S - 1]

        for step_idx in range(2):
            send_buf = [
                np.zeros(send_floats, dtype=np.float32) for _ in range(S)
            ]
            row_recv_buf = [
                np.full(row_recv_floats, np.nan, dtype=np.float32)
                for _ in range(S)
            ]
            col_recv_buf = [
                np.full(col_recv_floats, np.nan, dtype=np.float32)
                for _ in range(S)
            ]

            # Populate deterministic random gradients on every rank for all buckets
            orig_grads = {}
            for b_idx, s_numel in enumerate(shard_numels):
                send_off = table[b_idx][1] // 4
                g_all = rng.uniform(-2.0, 2.0, size=(S, S, s_numel)).astype(
                    np.float32
                )
                orig_grads[b_idx] = g_all
                for g in range(S):
                    send_buf[g][send_off : send_off + S * s_numel] = g_all[
                        g
                    ].reshape(-1)

            # Execute buckets in release order through all 6 stages + 2-hop gather
            for pos, b_idx in enumerate(order):
                (
                    _kind,
                    send_off_b,
                    row_sig_off,
                    s_numel,
                    intra_arr_off,
                    intra_recv_off_b,
                    row_recv_off_b,
                    intra_depth,
                    row_recv_depth,
                    row_send_off_b,
                    row_send_depth,
                    col_work_off_b,
                    col_work_depth,
                    col_recv_off_b,
                    col_recv_depth,
                    col_sig_off,
                ) = table[b_idx]
                send_f = send_off_b // 4
                intra_f = intra_recv_off_b // 4
                rs_f = row_send_off_b // 4
                rr_f = row_recv_off_b // 4
                cw_f = col_work_off_b // 4
                cr_f = col_recv_off_b // 4
                scale = np.float32(extra_scales[b_idx] / float(S))
                num_b = len(order)

                def credit_target(depth):
                    if depth < 0:
                        return 0
                    t = step_idx * num_b + pos - depth + 1
                    return max(0, t)

                # ---- Stage 1: INTRA_COPY (via row_group LSA)
                if L > 1:
                    t_intra = credit_target(intra_depth)
                    for g in range(S):
                        node, loc = g // L, g % L
                        for lp in range(L):
                            if lp == loc:
                                continue
                            self.assertGreaterEqual(
                                int(row_host[g][credit_intra_off // 8 + lp]),
                                t_intra,
                            )
                            peer_g = node * L + lp
                            row_slot = loc if lp > loc else loc - 1
                            for n_idx in range(N):
                                src = send_f + (n_idx * L + lp) * s_numel
                                dst = intra_f + (row_slot * N + n_idx) * s_numel
                                row_recv_buf[peer_g][dst : dst + s_numel] = (
                                    send_buf[g][src : src + s_numel]
                                )
                            row_host[peer_g][intra_arr_off // 8 + loc] += 1

                # ---- Stage 2: INTRA_SUM (col-major into row_send + intra_credit)
                t_rs = credit_target(row_send_depth)
                for g in range(S):
                    node, loc = g // L, g % L
                    r_g, c_g = node // C, node % C
                    # Check intra arrivals and row_send credit
                    for lp in range(L):
                        if lp != loc:
                            self.assertEqual(
                                int(row_host[g][intra_arr_off // 8 + lp]),
                                step_idx + 1,
                            )
                    for cp in range(C):
                        if cp != c_g:
                            self.assertGreaterEqual(
                                int(row_host[g][credit_row_off // 8 + cp]), t_rs
                            )
                    # Compute col-major [C][R][s_numel] into row_send
                    for out_c in range(C):
                        for out_r in range(R):
                            in_s = out_r * C + out_c
                            srcs = []
                            for lp in range(L):
                                if lp == loc:
                                    off = send_f + (in_s * L + loc) * s_numel
                                    srcs.append(
                                        send_buf[g][off : off + s_numel]
                                    )
                                else:
                                    slot = lp - (1 if lp > loc else 0)
                                    off = intra_f + (slot * N + in_s) * s_numel
                                    srcs.append(
                                        row_recv_buf[g][off : off + s_numel]
                                    )
                            out_s = out_c * R + out_r
                            dst = rs_f + out_s * s_numel
                            row_recv_buf[g][dst : dst + s_numel] = (
                                self._ring_sum(srcs, loc)
                            )
                    # Return intra_credit
                    for lp in range(L):
                        if lp != loc:
                            peer_g = node * L + lp
                            row_host[peer_g][credit_intra_off // 8 + loc] += 1

                # ---- Stage 3: ROW_PUT (1 single contiguous Put per row peer)
                t_rr = credit_target(row_recv_depth)
                row_blk = R * s_numel
                for g in range(S):
                    node, loc = g // L, g % L
                    r_g, c_g = node // C, node % C
                    for k in range(C - 1):
                        peer_c = (c_g + 1 + k) % C
                        self.assertGreaterEqual(
                            int(row_host[g][credit_row_off // 8 + peer_c]), t_rr
                        )
                        peer_g = (r_g * C + peer_c) * L + loc
                        # Verify rail-aligned & same row!
                        self.assertEqual(peer_g % L, loc)
                        self.assertEqual((peer_g // L) // C, r_g)
                        sender_slot = c_g - (1 if c_g > peer_c else 0)
                        src = rs_f + peer_c * row_blk
                        dst = rr_f + sender_slot * row_blk
                        row_recv_buf[peer_g][dst : dst + row_blk] = (
                            row_recv_buf[g][src : src + row_blk]
                        )
                        row_host[peer_g][row_sig_off // 8] += 1

                # ---- Stage 4: ROW_SUM (into col_work + row_credit)
                t_cw = credit_target(col_work_depth)
                for g in range(S):
                    node, loc = g // L, g % L
                    r_g, c_g = node // C, node % C
                    self.assertEqual(
                        int(row_host[g][row_sig_off // 8]),
                        (step_idx + 1) * (C - 1),
                    )
                    for rp in range(R):
                        if rp != r_g:
                            self.assertGreaterEqual(
                                int(col_host[g][credit_col_off // 8 + rp]), t_cw
                            )
                    srcs = []
                    for cp in range(C):
                        if cp == c_g:
                            off = rs_f + c_g * row_blk
                            srcs.append(row_recv_buf[g][off : off + row_blk])
                        else:
                            slot = cp - (1 if cp > c_g else 0)
                            off = rr_f + slot * row_blk
                            srcs.append(row_recv_buf[g][off : off + row_blk])
                    col_recv_buf[g][cw_f : cw_f + row_blk] = self._ring_sum(
                        srcs, c_g
                    )
                    # Return row_credit
                    for cp in range(C):
                        if cp != c_g:
                            peer_g = (r_g * C + cp) * L + loc
                            row_host[peer_g][credit_row_off // 8 + c_g] += 1

                # ---- Stage 5: COL_PUT (1 single contiguous Put per col peer)
                t_cr = credit_target(col_recv_depth)
                for g in range(S):
                    node, loc = g // L, g % L
                    r_g, c_g = node // C, node % C
                    for k in range(R - 1):
                        peer_r = (r_g + 1 + k) % R
                        self.assertGreaterEqual(
                            int(col_host[g][credit_col_off // 8 + peer_r]), t_cr
                        )
                        peer_g = (peer_r * C + c_g) * L + loc
                        # Verify same col & same rail!
                        self.assertEqual(peer_g % L, loc)
                        self.assertEqual((peer_g // L) % C, c_g)
                        sender_slot = r_g - (1 if r_g > peer_r else 0)
                        src = cw_f + peer_r * s_numel
                        dst = cr_f + sender_slot * s_numel
                        col_recv_buf[peer_g][dst : dst + s_numel] = (
                            col_recv_buf[g][src : src + s_numel]
                        )
                        col_host[peer_g][col_sig_off // 8] += 1

                # ---- Stage 6: FINAL_SUM (with scale -> grad_storage[g] + col_credit)
                expected_shards = {}
                for g in range(S):
                    node, loc = g // L, g % L
                    r_g, c_g = node // C, node % C
                    self.assertEqual(
                        int(col_host[g][col_sig_off // 8]),
                        (step_idx + 1) * (R - 1),
                    )
                    srcs = []
                    for rp in range(R):
                        if rp == r_g:
                            off = cw_f + r_g * s_numel
                            srcs.append(col_recv_buf[g][off : off + s_numel])
                        else:
                            slot = rp - (1 if rp > r_g else 0)
                            off = cr_f + slot * s_numel
                            srcs.append(col_recv_buf[g][off : off + s_numel])
                    out_shard = self._ring_sum(srcs, r_g, scale=scale)
                    dst = send_f + g * s_numel
                    send_buf[g][dst : dst + s_numel] = out_shard
                    expected_shards[g] = out_shard
                    # Verify mathematical equivalence to full all-rank sum * scale
                    ref_f64 = orig_grads[b_idx][:, g, :].astype(np.float64).sum(
                        axis=0
                    ) * float(scale)
                    np.testing.assert_allclose(
                        out_shard, ref_f64, rtol=1e-5, atol=1e-5
                    )
                    # Return col_credit
                    for rp in range(R):
                        if rp != r_g:
                            peer_g = (rp * C + c_g) * L + loc
                            col_host[peer_g][credit_col_off // 8 + r_g] += 1

                # ---- Stage 7: Two-Hop 2D GATHER to owner
                owner = owners[b_idx]
                owner_node, owner_l = owner // L, owner % L
                owner_r, owner_c = owner_node // C, owner_node % C
                g_row_off = (gather_row_base + 8 * b_idx) // 8
                g_intra_off = (gather_intra_base + b_idx * 16 * 8) // 8
                g_col_off = (gather_col_base + 8 * b_idx) // 8

                # Phase 7a: same-node intra LSA copies (l != owner_l)
                if L > 1:
                    for g in range(S):
                        node, loc = g // L, g % L
                        if loc == owner_l:
                            continue
                        relay_g = node * L + owner_l
                        off = send_f + g * s_numel
                        send_buf[relay_g][off : off + s_numel] = send_buf[g][
                            off : off + s_numel
                        ]
                        row_host[relay_g][g_intra_off + loc] += 1

                # Phase 7b: Hop-1 row_group Put (l == owner_l, c != owner_c)
                node_blk = L * s_numel
                for g in range(S):
                    node, loc = g // L, g % L
                    r_g, c_g = node // C, node % C
                    if loc != owner_l or c_g == owner_c:
                        continue
                    for lp in range(L):
                        if lp != owner_l:
                            self.assertEqual(
                                int(row_host[g][g_intra_off + lp]),
                                step_idx + 1,
                            )
                    target_g = (r_g * C + owner_c) * L + owner_l
                    # Verify same row & rail-aligned
                    self.assertEqual((target_g // L) // C, r_g)
                    self.assertEqual(target_g % L, owner_l)
                    off = send_f + node * node_blk
                    send_buf[target_g][off : off + node_blk] = send_buf[g][
                        off : off + node_blk
                    ]
                    row_host[target_g][g_row_off] += 1

                # Phase 7c: Hop-2 col_group Put (l == owner_l, c == owner_c, r != owner_r)
                row_gather_blk = C * L * s_numel
                for g in range(S):
                    node, loc = g // L, g % L
                    r_g, c_g = node // C, node % C
                    if loc != owner_l or c_g != owner_c or r_g == owner_r:
                        continue
                    for lp in range(L):
                        if lp != owner_l:
                            self.assertEqual(
                                int(row_host[g][g_intra_off + lp]),
                                step_idx + 1,
                            )
                    self.assertEqual(
                        int(row_host[g][g_row_off]), (step_idx + 1) * (C - 1)
                    )
                    # Verify same col & rail-aligned -> lands directly on owner
                    off = send_f + r_g * row_gather_blk
                    send_buf[owner][off : off + row_gather_blk] = send_buf[g][
                        off : off + row_gather_blk
                    ]
                    col_host[owner][g_col_off] += 1

                # Phase 7d: Owner verifies all 3 arrival counters & bit-exact full tensor!
                for lp in range(L):
                    if lp != owner_l:
                        self.assertEqual(
                            int(row_host[owner][g_intra_off + lp]),
                            step_idx + 1,
                        )
                self.assertEqual(
                    int(row_host[owner][g_row_off]), (step_idx + 1) * (C - 1)
                )
                self.assertEqual(
                    int(col_host[owner][g_col_off]), (step_idx + 1) * (R - 1)
                )
                for g in range(S):
                    off = send_f + g * s_numel
                    np.testing.assert_array_equal(
                        send_buf[owner][off : off + s_numel],
                        expected_shards[g],
                    )

    def test_simulation_2x4x2_16_gpus(self):
        self._run_mesh2d_simulation(mesh_rows=2, mesh_cols=4, ranks_per_node=2)

    def test_simulation_3x4x2_24_gpus(self):
        self._run_mesh2d_simulation(mesh_rows=3, mesh_cols=4, ranks_per_node=2)

    def test_simulation_2x4x1_8_gpus_single_rank_per_node(self):
        self._run_mesh2d_simulation(mesh_rows=2, mesh_cols=4, ranks_per_node=1)


class TestMesh2DAutoRecvPool(SingleProcessTestCase):
    """Verifies auto recv pool sizing in mesh2d for both dense and expert
    groups so every mesh segment holds >= 2 maximum-sized slots instead of
    degrading to ring depth 1 when total_bound > largest_bucket_bytes."""

    def test_expert_mesh2d_auto_pool_512mib_promotes_to_2gib_and_depth_ge_2(
        self,
    ):
        # 24 nodes x 8 GPUs/node for dense; expert mesh2d 2x12 (C_e=12, L_e=1).
        # Bucket size M <= 512 MiB: row_send (~512 MiB) + row_recv (~469.3 MiB)
        # = ~981.3 MiB -> 2 * total_bound = ~1.92 GiB -> auto pool rounds up to
        # 2 GiB (not 1 GiB) so every segment holds >= 2 slots (depth >= 2).
        r_e, c_e = 2, 12
        n_nodes, local_size = r_e * c_e, 8
        world = FakeGroup(
            range(n_nodes * local_size),
            rank=0,
            group_id=1,
            ranks_per_node=local_size,
        )
        moe = FakeGroup(
            [node * local_size for node in range(n_nodes)],
            rank=0,
            group_id=2,
            ranks_per_node=1,
        )
        with mock.patch.dict(
            os.environ, {"PADDLE_LOCAL_SIZE": str(local_size)}
        ):
            dense_layout = gcs._GroupLayout(world, "sharding")
            expert_layout = gcs._GroupLayout(moe, "moe_sharding")

        # Exact largest multiple of n_nodes with 4 * numel <= 512 MiB (2**29 B)
        shard_512 = (512 * 2**20 // 4) // n_nodes
        exp_numel_512 = shard_512 * n_nodes
        self.assertLessEqual(exp_numel_512 * 4, 2**29)
        dense_numels = [4 * dense_layout.size * 16]
        expert_numels = [exp_numel_512] * 4
        cfg_auto = SimpleNamespace(
            gin_overlap_dense_recv_pool_gb=0.0,
            gin_overlap_expert_recv_pool_gb=0.0,
        )
        layout = gcs._Layout(
            dense_layout,
            expert_layout,
            dense_numels,
            expert_numels,
            ([0], [3, 2, 1, 0]),
            cfg_auto,
            dense_mesh=None,
            expert_mesh=(r_e, c_e),
        )
        # Auto pool must promote to 2 GiB (within 2 * 4 KB rounding slack)
        self.assertGreater(layout.expert_recv_bytes, 2**30)
        self.assertLessEqual(2 * 2**30 - layout.expert_recv_bytes, 2 * 4096)

        mr = layout.expert_mesh_rings
        row_send_slot = gcs._align(c_e * r_e * shard_512 * 4)
        row_recv_slot = gcs._align((c_e - 1) * r_e * shard_512 * 4)
        col_work_slot = gcs._align(r_e * shard_512 * 4)
        col_recv_slot = gcs._align((r_e - 1) * shard_512 * 4)
        self.assertGreaterEqual(mr["row_send_seg"], 2 * row_send_slot)
        self.assertGreaterEqual(mr["row_recv_seg"], 2 * row_recv_slot)
        self.assertGreaterEqual(mr["col_work_seg"], 2 * col_work_slot)
        self.assertGreaterEqual(mr["col_recv_seg"], 2 * col_recv_slot)
        for key in (
            "row_send_dist",
            "row_recv_dist",
            "col_work_dist",
            "col_recv_dist",
        ):
            self.assertEqual(len(mr[key]), 4)
            for depth in mr[key].values():
                self.assertGreaterEqual(depth, 2)

        # At M <= 256 MiB with C_e=12, total_bound ~= 491 MiB, so
        # 2 * total_bound ~= 982 MiB <= 1 GiB: auto pool stays at 1 GiB
        # without extra memory while still keeping ring depth >= 2.
        shard_256 = (256 * 2**20 // 4) // n_nodes
        layout_256 = gcs._Layout(
            dense_layout,
            expert_layout,
            dense_numels,
            [shard_256 * n_nodes] * 4,
            ([0], [3, 2, 1, 0]),
            cfg_auto,
            dense_mesh=None,
            expert_mesh=(r_e, c_e),
        )
        self.assertLessEqual(layout_256.expert_recv_bytes, 2**30)
        self.assertLessEqual(2**30 - layout_256.expert_recv_bytes, 2 * 4096)
        for key in (
            "row_send_dist",
            "row_recv_dist",
            "col_work_dist",
            "col_recv_dist",
        ):
            for depth in layout_256.expert_mesh_rings[key].values():
                self.assertGreaterEqual(depth, 2)

        # Manual pool_gb > 0 preserves explicit sizing (not auto-upgraded) and
        # still rejects pools smaller than total_bound.
        cfg_explicit = SimpleNamespace(
            gin_overlap_dense_recv_pool_gb=0.0,
            gin_overlap_expert_recv_pool_gb=1.0,
        )
        layout_explicit = gcs._Layout(
            dense_layout,
            expert_layout,
            dense_numels,
            expert_numels,
            ([0], [3, 2, 1, 0]),
            cfg_explicit,
            dense_mesh=None,
            expert_mesh=(r_e, c_e),
        )
        self.assertLessEqual(layout_explicit.expert_recv_bytes, 2**30)
        self.assertLessEqual(
            2**30 - layout_explicit.expert_recv_bytes, 2 * 4096
        )

        cfg_too_small = SimpleNamespace(
            gin_overlap_dense_recv_pool_gb=0.0,
            gin_overlap_expert_recv_pool_gb=0.5,
        )
        with self.assertRaisesRegex(
            RuntimeError, r"gin_overlap_expert_recv_pool_gb=0\.5.*too small"
        ):
            gcs._Layout(
                dense_layout,
                expert_layout,
                dense_numels,
                expert_numels,
                ([0], [3, 2, 1, 0]),
                cfg_too_small,
                dense_mesh=None,
                expert_mesh=(r_e, c_e),
            )

    def test_dense_mesh2d_auto_pool_512mib_promotes_to_2gib_and_depth_ge_2(
        self,
    ):
        # L=8, R=2, C=32 (64 nodes, 512 ranks), M=512 MiB:
        # intra=448 MiB, row_send=64 MiB, row_recv=62 MiB -> total_bound=574 MiB
        # > M=512 MiB -> auto pool promotes to 2 GiB so every segment holds >= 2
        # slots (3 slots here) and every bucket has ring depth >= 2.
        r_d, c_d, local_size = 2, 32, 8
        n_nodes = r_d * c_d
        world_size = n_nodes * local_size
        world = FakeGroup(
            range(world_size),
            rank=0,
            group_id=1,
            ranks_per_node=local_size,
        )
        with mock.patch.dict(
            os.environ, {"PADDLE_LOCAL_SIZE": str(local_size)}
        ):
            dense_layout = gcs._GroupLayout(world, "sharding")

        numel_512 = 512 * 2**20 // 4
        shard_512 = numel_512 // world_size
        self.assertEqual(numel_512 % (4 * world_size), 0)
        cfg_auto = SimpleNamespace(
            gin_overlap_dense_recv_pool_gb=0.0,
            gin_overlap_expert_recv_pool_gb=0.0,
        )
        layout = gcs._Layout(
            dense_layout,
            None,
            [numel_512] * 3,
            [],
            ([2, 1, 0], []),
            cfg_auto,
            dense_mesh=(r_d, c_d),
            expert_mesh=None,
        )
        # Auto pool must promote to 2 GiB (within 3 * 4 KB rounding slack)
        self.assertGreater(layout.dense_recv_bytes, 2**30)
        self.assertLessEqual(2 * 2**30 - layout.dense_recv_bytes, 3 * 4096)

        mr = layout.dense_mesh_rings
        intra_slot = gcs._align((local_size - 1) * n_nodes * shard_512 * 4)
        row_send_slot = gcs._align(c_d * r_d * shard_512 * 4)
        row_recv_slot = gcs._align((c_d - 1) * r_d * shard_512 * 4)
        col_work_slot = gcs._align(r_d * shard_512 * 4)
        col_recv_slot = gcs._align((r_d - 1) * shard_512 * 4)
        self.assertGreaterEqual(layout.segment_bytes[0], 2 * intra_slot)
        self.assertGreaterEqual(mr["row_send_seg"], 2 * row_send_slot)
        self.assertGreaterEqual(mr["row_recv_seg"], 2 * row_recv_slot)
        self.assertGreaterEqual(mr["col_work_seg"], 2 * col_work_slot)
        self.assertGreaterEqual(mr["col_recv_seg"], 2 * col_recv_slot)
        for dist_map in (
            layout.distance[0],
            mr["row_send_dist"],
            mr["row_recv_dist"],
            mr["col_work_dist"],
            mr["col_recv_dist"],
        ):
            self.assertEqual(len(dist_map), 3)
            for depth in dist_map.values():
                self.assertGreaterEqual(depth, 2)

    def test_split_mesh_pool_segments_auto_and_explicit_pool_gb(self):
        # total_bound > largest_bucket_bytes -> auto pool sizes by total_bound
        dense_bounds = [448 * 2**20, 64 * 2**20, 62 * 2**20]
        dense_sizes = gcs._split_mesh_pool_segments(
            dense_bounds,
            ["intra", "row_send", "row_recv"],
            0.0,
            512 * 2**20,
            "dense_pool",
        )
        self.assertLessEqual(2 * 2**30 - sum(dense_sizes), 3 * 4096)
        for seg, bound in zip(dense_sizes, dense_bounds):
            self.assertGreaterEqual(seg, 2 * bound)

        # largest_bucket_bytes > total_bound -> preserves direct auto floor
        direct_like = gcs._split_mesh_pool_segments(
            [256 * 2**20],
            ["intra"],
            -1.0,
            600 * 2**20,
            "dense_pool",
        )
        self.assertEqual(direct_like, [2 * 2**30])

        # Explicit pool_gb > 0 stays exact and does not auto-grow
        explicit = gcs._split_mesh_pool_segments(
            dense_bounds,
            ["intra", "row_send", "row_recv"],
            1.0,
            512 * 2**20,
            "dense_pool",
        )
        self.assertLessEqual(2**30 - sum(explicit), 3 * 4096)
        self.assertEqual(
            gcs._split_mesh_pool_segments([0, 0], ["a", "b"], 0.0, 0, "p"),
            [0, 0],
        )


if __name__ == "__main__":
    unittest.main()
