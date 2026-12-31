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

"""Unit tests for ShardingEventHook and gin_overlap.profiler."""

from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from paddle.distributed.communication.gin_overlap import (
    profiler as gin_profiler,
)
from paddle.distributed.fleet.meta_optimizers.sharding_event_hook import (
    BWD_PHASE,
    NULL_SPAN,
    SPAN_CLEAR_GRAD,
    SPAN_SYNC_2D_BCAST,
    ShardingEventHook,
    get_sharding_event_hook,
    sharding_span,
)
from paddle.distributed.fleet.meta_parallel.pipeline_event_hook import (
    get_pipeline_event_hook,
)


class _FakeTensor:
    def __init__(self, numel: int, elem_size: int = 4, name: str = "p"):
        self._n = numel
        self._es = elem_size
        self.name = name
        self.shape = [numel]

    def _numel(self) -> int:
        return self._n

    def element_size(self) -> int:
        return self._es


class _FakeScheduler:
    """Stand-in for C++ GinGradCommScheduler profiling API."""

    def __init__(self, num_buckets: int = 2):
        self.profiling = False
        self.set_profiling_calls: list[bool] = []
        self.anchor_calls = 0
        self.bwd_end_calls = 0
        self.step_count = 0
        self.num_buckets = num_buckets

    def set_profiling(self, enabled: bool) -> None:
        self.profiling = bool(enabled)
        self.set_profiling_calls.append(bool(enabled))

    def is_profiling(self) -> bool:
        return self.profiling

    def record_profile_anchor(self) -> None:
        self.anchor_calls += 1

    def record_profile_bwd_end(self) -> None:
        self.bwd_end_calls += 1

    def get_step_profile(self):
        if not self.profiling:
            return None
        self.step_count += 1
        return {
            "step": self.step_count,
            "num_buckets": self.num_buckets,
            "num_dense": self.num_buckets,
            "num_expert": 0,
            "dense_ranks_per_node": 2,
            "dense_num_nodes": 1,
            "expert_size": 0,
            "bwd_end_ms": 20.0,
            "finish_end_ms": 24.0,
            "finish_cpu_ms": {
                "proxy_wait_ms": 1.2,
                "wait_owned_gathers_ms": 0.4,
                "join_flush_ms": 0.3,
                "total_ms": 1.9,
            },
            "buckets": [
                {
                    "b": 0,
                    "kind": 0,
                    "shard_bytes": 1024 * 1024,
                    "total_bytes": 2 * 1024 * 1024,
                    "is_2d": False,
                    "is_owner": False,
                    "ready_ms": 5.0,
                    "ops": {
                        "intra_copy": (6.0, 7.5, 0, 0),
                        "intra_sum": (8.0, 9.0, 0, 1, 16),
                        "put": (9.5, 10.5, 0, 2),
                        "final_sum": (11.0, 12.0, 0, 3, 64),
                    },
                },
                {
                    "b": 1,
                    "kind": 0,
                    "shard_bytes": 2 * 1024 * 1024,
                    "total_bytes": 4 * 1024 * 1024,
                    "is_2d": True,
                    "is_owner": False,
                    "ready_ms": 21.0,
                    "ops": {
                        "intra_copy": (21.2, 21.8, 1, -1),
                        "intra_sum": (21.9, 22.3, 1, -1, 32),
                        "put": (22.4, 22.8, 1, -1),
                        "final_sum": (22.9, 23.3, 1, -1, 32),
                        "gather": (23.4, 23.8, 1, -1),
                    },
                },
            ],
            "windows": [
                {
                    "w": 0,
                    "gpu_ms": 5.5,
                    "ops_mask": 1 | 4 | 16,
                    "intra_blocks": 0,
                    "final_blocks": 0,
                    "released": [1, 0, 0, 0, 0, 0, 0],
                    "blockers": [0, 8, 7, 8, 8, 8],
                },
                {
                    "w": 1,
                    "gpu_ms": 7.8,
                    "ops_mask": 2 | 8,
                    "intra_blocks": 16,
                    "final_blocks": 64,
                    "released": [0, 0, 0, 0, 0, 0, 0],
                    "blockers": [8, 1, 8, 8, 7, 8],
                },
            ],
        }


def _make_fake_opt(with_gin: bool = False):
    grp = SimpleNamespace(id=1, nranks=2, ranks=[0, 1])
    hcg = SimpleNamespace(
        get_sharding_parallel_group=lambda: grp,
        get_moe_sharding_parallel_group=lambda: None,
        get_expert_parallel_group=lambda: None,
        get_context_parallel_group=lambda: None,
    )
    b0 = SimpleNamespace(
        grad_storage=_FakeTensor(512 * 1024, 4, "g0"),
        _params=[_FakeTensor(512 * 1024, 4, "w0")],
        _comm_group=grp,
        _gin_bucket_index=0 if with_gin else None,
        _gin_scheduler=object() if with_gin else None,
        _act=2,
        _dst=-1,
    )
    b1 = SimpleNamespace(
        grad_storage=_FakeTensor(1024 * 1024, 4, "g1"),
        _params=[_FakeTensor(1024 * 1024, 4, "w1")],
        _comm_group=grp,
        _gin_bucket_index=1 if with_gin else None,
        _gin_scheduler=object() if with_gin else None,
        _act=1,
        _dst=0,
    )
    layout = SimpleNamespace(dense_order=[0, 1], expert_order=[])
    return SimpleNamespace(
        _hcg=hcg,
        comm_buffer_2d=[b1],
        _comm_buffer_list=[b0],
        _sync_only_buffer_ids=set(),
        _gin_scheduler=None,
        _gin_scheduler_state=(layout, None, None) if with_gin else None,
        comm_overlap=False,
        use_group_call_opt=False,
        comm_buffer_size_MB=256,
        _param_allgather_fuse_mb=64.0,
        _owner_partition_mb=128,
        _rank2params_2d_by_color={
            "default": {0: [_FakeTensor(1024 * 1024, 4, "w1")]}
        },
        _color_to_group_info={"default": {"world_size": 2}},
    )


class TestShardingEventHook(unittest.TestCase):
    def test_null_span_when_disabled(self):
        hook = ShardingEventHook()
        self.assertFalse(hook.enabled)
        self.assertIs(hook.span("custom"), NULL_SPAN)
        self.assertIs(hook.reduce_gradients(gin_mode=True), NULL_SPAN)
        self.assertIs(hook.finish_step(), NULL_SPAN)
        self.assertIs(hook.scale_grads(), NULL_SPAN)
        self.assertIs(hook.extra_grad_scale(), NULL_SPAN)
        self.assertIs(hook.optimizer_step(), NULL_SPAN)
        self.assertIs(hook.assign_grad(), NULL_SPAN)
        self.assertIs(hook.apply_opt(), NULL_SPAN)
        self.assertIs(hook.grad_clip(), NULL_SPAN)
        self.assertIs(hook.opt_update("AdamW", num_params=3), NULL_SPAN)
        self.assertIs(hook.sync_params(), NULL_SPAN)
        self.assertIs(hook.sync_2d_bcast(nbytes=16), NULL_SPAN)
        self.assertIs(hook.sync_1d_allgather(nbytes=32), NULL_SPAN)
        self.assertIs(hook.clear_grad(), NULL_SPAN)
        self.assertIs(hook.loss_valid(), NULL_SPAN)
        with hook.reduce_gradients():
            pass
        hook.bwd_phase("dispatch", "pre")

    def test_emit_span_and_exception_cleanup(self):
        hook = ShardingEventHook()
        seen = []
        handle = hook.register(lambda ev, pl: seen.append((ev, pl)))
        self.assertTrue(hook.enabled)

        with hook.reduce_gradients(gin_mode=True):
            with hook.finish_step():
                pass
            with hook.scale_grads():
                pass
            with hook.extra_grad_scale():
                pass

        with hook.optimizer_step():
            with hook.assign_grad():
                pass
            with hook.apply_opt():
                with hook.grad_clip():
                    pass
                with hook.opt_update("MuonOptimizer", num_params=4):
                    pass
            with hook.sync_params(sync_2d_bytes=128):
                with hook.sync_2d_bcast(nbytes=128):
                    pass
                with hook.sync_1d_allgather(nbytes=64):
                    pass

        with hook.clear_grad():
            pass
        with hook.loss_valid():
            pass
        hook.bwd_phase("combine", "post")

        names = [ev for ev, _ in seen]
        self.assertIn("reduce_gradients_begin", names)
        self.assertIn("reduce_gradients_end", names)
        self.assertIn("finish_step_begin", names)
        self.assertIn("finish_step_end", names)
        self.assertIn("opt_update_begin", names)
        self.assertIn("opt_update_end", names)
        self.assertIn("sync_1d_allgather_begin", names)
        self.assertIn("sync_1d_allgather_end", names)
        self.assertEqual(
            seen[-1], (BWD_PHASE, {"kind": "combine", "phase": "post"})
        )

        # End event is still emitted on exception
        seen.clear()
        with self.assertRaises(RuntimeError), hook.opt_update("AdamW", 2):
            raise RuntimeError("boom")
        self.assertEqual(
            seen,
            [
                ("opt_update_begin", {"name": "AdamW", "num_params": 2}),
                ("opt_update_end", {"name": "AdamW", "num_params": 2}),
            ],
        )

        hook.unregister(handle)
        self.assertFalse(hook.enabled)
        seen.clear()
        with hook.clear_grad():
            pass
        self.assertEqual(seen, [])

        hook.register(lambda ev, pl: seen.append(ev))
        hook.clear()
        self.assertFalse(hook.enabled)

    def test_sharding_span_decorator(self):
        hook = get_sharding_event_hook()
        hook.clear()
        payload_calls = []

        @sharding_span(SPAN_CLEAR_GRAD)
        def plain_fn(x):
            """Plain docstring."""
            return x + 1

        @sharding_span(
            SPAN_SYNC_2D_BCAST,
            lambda x, scale=1: (
                payload_calls.append((x, scale)) or {"nbytes": x * scale}
            ),
        )
        def payload_fn(x, scale=1):
            if x < 0:
                raise ValueError("neg")
            return x * scale

        self.assertEqual(plain_fn.__name__, "plain_fn")
        self.assertEqual(plain_fn.__doc__, "Plain docstring.")

        # Disabled fast path: payload_fn is not called.
        self.assertEqual(plain_fn(3), 4)
        self.assertEqual(payload_fn(4, scale=2), 8)
        self.assertEqual(payload_calls, [])

        # Enabled path: emits begin/end with payload and cleans up on error.
        seen = []
        handle = hook.register(lambda ev, pl: seen.append((ev, pl)))
        try:
            self.assertEqual(plain_fn(5), 6)
            self.assertEqual(payload_fn(4, scale=3), 12)
            with self.assertRaises(ValueError):
                payload_fn(-1, scale=2)
        finally:
            hook.unregister(handle)

        self.assertEqual(payload_calls, [(4, 3), (-1, 2)])
        self.assertEqual(
            seen,
            [
                ("clear_grad_begin", {}),
                ("clear_grad_end", {}),
                ("sync_2d_bcast_begin", {"nbytes": 12}),
                ("sync_2d_bcast_end", {"nbytes": 12}),
                ("sync_2d_bcast_begin", {"nbytes": -2}),
                ("sync_2d_bcast_end", {"nbytes": -2}),
            ],
        )


class TestGinOverlapProfiler(unittest.TestCase):
    def setUp(self):
        gin_profiler._reset_for_test()

    def tearDown(self):
        gin_profiler._reset_for_test()

    def _run_synthetic_step(
        self,
        pp_hook,
        sh_hook,
        gin_mode: bool = False,
        ga: int = 2,
        include_moe: bool = True,
        extra_sleep_s: float = 0.0,
    ):
        for micro in range(ga):
            with pp_hook.forward(micro=micro):
                time.sleep(0.0005)
        for micro in range(ga):
            with pp_hook.backward(micro=micro):
                if include_moe:
                    gin_profiler.record_bwd_phase("dispatch", "pre_fence")
                    time.sleep(0.0002)
                    gin_profiler.record_bwd_phase("dispatch", "pre")
                    time.sleep(0.0003)
                    gin_profiler.record_bwd_phase("dispatch", "post")
                    gin_profiler.record_bwd_phase("dispatch", "done")
                    time.sleep(0.0003)
                    gin_profiler.record_bwd_phase("combine", "pre_fence")
                    time.sleep(0.0002)
                    gin_profiler.record_bwd_phase("combine", "post_fence")
                    time.sleep(0.0003)
                    gin_profiler.record_bwd_phase("combine", "pre")
                    time.sleep(0.0003)
                    gin_profiler.record_bwd_phase("combine", "post")
                if extra_sleep_s > 0:
                    time.sleep(extra_sleep_s)

        with sh_hook.reduce_gradients(gin_mode=gin_mode):
            if gin_mode:
                with sh_hook.finish_step():
                    time.sleep(0.0005)
            with sh_hook.scale_grads():
                time.sleep(0.0002)
            if gin_mode:
                with sh_hook.extra_grad_scale():
                    time.sleep(0.0002)

        with sh_hook.optimizer_step():
            with sh_hook.assign_grad():
                time.sleep(0.0001)
            with sh_hook.apply_opt():
                with sh_hook.grad_clip():
                    time.sleep(0.0002)
                with sh_hook.opt_update("MuonOptimizer", num_params=3):
                    time.sleep(0.0004)
                with sh_hook.opt_update("AdamWOptimizer", num_params=5):
                    time.sleep(0.0003)
                with sh_hook.opt_update("CustomSGD", num_params=1):
                    time.sleep(0.0001)
            with sh_hook.sync_params():
                with sh_hook.sync_2d_bcast(nbytes=4 * 1024 * 1024):
                    time.sleep(0.0003)
                with sh_hook.sync_1d_allgather(nbytes=2 * 1024 * 1024):
                    time.sleep(0.0003)

        with sh_hook.clear_grad():
            time.sleep(0.0001)

    def test_parse_step_windows_and_disabled_noop(self):
        self.assertEqual(gin_profiler.parse_step_windows("11-25"), [(11, 25)])
        self.assertEqual(
            gin_profiler.parse_step_windows("5, 10-12, 20"),
            [(5, 5), (10, 12), (20, 20)],
        )
        self.assertEqual(gin_profiler.parse_step_windows(""), [])

        opt = _make_fake_opt(with_gin=False)
        with mock.patch.dict(os.environ, {"GIN_PROFILE": "0"}, clear=False):
            self.assertFalse(gin_profiler.maybe_enable(opt))
            self.assertFalse(gin_profiler.is_active())
            self.assertFalse(get_sharding_event_hook().enabled)

    def test_end_to_end_baseline_gin_and_reconfigure(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base_dir = os.path.join(tmpdir, "base")
            gin_dir = os.path.join(tmpdir, "gin")

            pp_hook = get_pipeline_event_hook()
            sh_hook = get_sharding_event_hook()

            # 1) Baseline run across 2 simulated ranks (steps 2-3 captured out of 1..4)
            for rank in (0, 1):
                gin_profiler._reset_for_test()
                opt = _make_fake_opt(with_gin=False)
                env = {
                    "GIN_PROFILE": "1",
                    "GIN_PROFILE_STEPS": "2-3",
                    "GIN_PROFILE_OUT": base_dir,
                    "GIN_PROFILE_CPP": "1",
                }
                with (
                    mock.patch.dict(os.environ, env, clear=False),
                    mock.patch.object(
                        gin_profiler, "_get_rank_world", return_value=(rank, 2)
                    ),
                    mock.patch.object(
                        gin_profiler,
                        "_resolve_event_cls",
                        return_value=gin_profiler._HostEvent,
                    ),
                ):
                    self.assertTrue(gin_profiler.maybe_enable(opt))
                    self.assertTrue(gin_profiler.is_active())
                    for _step in range(4):
                        self._run_synthetic_step(
                            pp_hook,
                            sh_hook,
                            gin_mode=False,
                            extra_sleep_s=0.001 if rank == 1 else 0.0,
                        )
                    gin_profiler.flush(force_sync=True)

            # Verify step window & anchor_is_prev_sync on step 2
            with open(os.path.join(base_dir, "step_rank_0.jsonl")) as f:
                base_recs = [json.loads(line) for line in f if line.strip()]
            self.assertEqual([r["step"] for r in base_recs], [2, 3])
            self.assertTrue(base_recs[0]["anchor_is_prev_sync"])
            self.assertFalse(base_recs[0]["gin_mode"])
            self.assertIn("MuonOptimizer", base_recs[0]["opt_updates"])
            self.assertIn("AdamWOptimizer", base_recs[0]["opt_updates"])
            self.assertIn("CustomSGD", base_recs[0]["opt_updates"])
            self.assertIsNotNone(base_recs[0]["phases_ms"]["muon_ns"])
            self.assertIsNotNone(base_recs[0]["phases_ms"]["adamw"])
            self.assertIsNotNone(base_recs[0]["phases_ms"]["bwd_combine_dw1"])
            self.assertEqual(base_recs[0]["deepep_counts"]["disp_done"], 2)

            # 2) GIN run across 2 simulated ranks with mock C++ scheduler & order reconfig
            for rank in (0, 1):
                gin_profiler._reset_for_test()
                opt = _make_fake_opt(with_gin=True)
                sched = _FakeScheduler(num_buckets=2)
                opt._gin_scheduler = sched
                env = {
                    "GIN_PROFILE": "1",
                    "GIN_PROFILE_STEPS": "2-3",
                    "GIN_PROFILE_OUT": gin_dir,
                    "GIN_PROFILE_CPP": "1",
                }
                with (
                    mock.patch.dict(os.environ, env, clear=False),
                    mock.patch.object(
                        gin_profiler, "_get_rank_world", return_value=(rank, 2)
                    ),
                    mock.patch.object(
                        gin_profiler,
                        "_resolve_event_cls",
                        return_value=gin_profiler._HostEvent,
                    ),
                ):
                    gin_profiler.on_scheduler_built(opt, sched)
                    self.assertTrue(gin_profiler.maybe_enable(opt))
                    gin_profiler.on_order_reconfigured(
                        dense_order=[1, 0], expert_order=[]
                    )
                    # Step 1 (out of window): profiling stays False
                    self.assertFalse(sched.is_profiling())
                    for _step in range(4):
                        self._run_synthetic_step(
                            pp_hook,
                            sh_hook,
                            gin_mode=True,
                            extra_sleep_s=0.0005 if rank == 1 else 0.0,
                        )
                    gin_profiler.flush(force_sync=True)

                # GA=2 across 2 captured steps: anchor called once/step, bwd_end twice/step
                self.assertEqual(sched.anchor_calls, 2)
                self.assertEqual(sched.bwd_end_calls, 4)
                # Step 1 init False -> end step1 True -> end step2 True -> end step3 False -> end step4 False
                self.assertEqual(
                    sched.set_profiling_calls, [False, True, True, False, False]
                )

            with open(os.path.join(gin_dir, "meta_rank_0.json")) as f:
                meta0 = json.load(f)
            self.assertTrue(meta0["gin_overlap"])
            self.assertTrue(meta0["cpp_profile_enabled"])
            self.assertTrue(meta0["cpp_profile_syncs_per_sampled_step"])
            self.assertTrue(meta0["gin_layout"]["dynamic_reconfigured"])
            self.assertEqual(meta0["gin_layout"]["initial_dense_order"], [0, 1])
            self.assertEqual(meta0["gin_layout"]["dense_order"], [1, 0])

            with open(os.path.join(gin_dir, "step_rank_0.jsonl")) as f:
                gin_recs = [json.loads(line) for line in f if line.strip()]
            self.assertEqual([r["step"] for r in gin_recs], [2, 3])
            self.assertEqual(gin_recs[0]["gin_summary"]["n_buckets"], 2)
            self.assertEqual(gin_recs[0]["gin_summary"]["n_late"], 1)
            self.assertEqual(gin_recs[0]["gin_summary"]["n_comm_releases"], 1)
            self.assertEqual(
                gin_recs[0]["gin_summary"]["n_empty_comm_releases"], 0
            )
            self.assertEqual(gin_recs[0]["gin_summary"]["n_sm_releases"], 1)
            self.assertEqual(
                gin_recs[0]["gin_summary"]["n_empty_sm_releases"], 1
            )

            # Verify meta & JSONL schema fields serialized for both ranks
            with open(os.path.join(base_dir, "meta_rank_0.json")) as f:
                base_meta0 = json.load(f)
            self.assertFalse(base_meta0["gin_overlap"])
            self.assertFalse(base_meta0["cpp_profile_enabled"])
            self.assertFalse(base_meta0["cpp_profile_syncs_per_sampled_step"])
            self.assertEqual(base_meta0["rank"], 0)
            self.assertEqual(base_meta0["world_size"], 2)
            self.assertEqual(len(base_meta0["buffers"]), 2)

            self.assertTrue(
                os.path.exists(os.path.join(base_dir, "step_rank_1.jsonl"))
            )
            self.assertTrue(
                os.path.exists(os.path.join(gin_dir, "step_rank_1.jsonl"))
            )
            self.assertEqual(
                gin_recs[0]["bytes"]["sync_2d_bytes"], 4 * 1024 * 1024
            )
            self.assertEqual(
                gin_recs[0]["bytes"]["sync_1d_bytes"], 2 * 1024 * 1024
            )
            self.assertIsNotNone(gin_recs[0]["phases_ms"]["gin_finish_step"])
            self.assertIsNotNone(
                gin_recs[0]["phases_ms"]["rg_extra_grad_scale"]
            )
            self.assertIsNotNone(gin_recs[0]["phases_ms"]["bwd_deepep_barrier"])

            cpp_prof = gin_recs[0]["gin_cpp_profile"]
            self.assertIsNotNone(cpp_prof)
            self.assertEqual(cpp_prof["num_buckets"], 2)
            self.assertEqual(cpp_prof["bwd_end_ms"], 20.0)
            self.assertEqual(cpp_prof["finish_end_ms"], 24.0)
            self.assertEqual(len(cpp_prof["buckets"]), 2)
            self.assertEqual(len(cpp_prof["windows"]), 2)
            self.assertAlmostEqual(
                cpp_prof["finish_cpu_ms"]["total_ms"], 1.9, places=6
            )

    def test_mixed_inner_optimizer_emits_grad_clip_and_opt_update(self):
        import paddle
        from paddle.optimizer.mixed_inner_optimizer import MixedInnerOptimizer

        class _FakeSubA:
            def _apply_optimize(self, loss, startup_program, params_grads):
                return None

        class _FakeSubB:
            def _apply_optimize(self, loss, startup_program, params_grads):
                return None

        sub_a = _FakeSubA()
        sub_b = _FakeSubB()
        p1 = paddle.create_parameter([4], "float32", name="p1")
        p2 = paddle.create_parameter([4], "float32", name="p2")
        p3 = paddle.create_parameter([4], "float32", name="p3")
        g1 = paddle.ones([4], "float32")
        g2 = paddle.ones([4], "float32")
        g3 = paddle.ones([4], "float32")

        fake_mixed = MixedInnerOptimizer.__new__(MixedInnerOptimizer)
        fake_mixed._grad_clip = lambda pg: pg
        fake_mixed._sub_opts = [sub_a, sub_b]
        fake_mixed._route = {"p1": sub_a, "p2": sub_a, "p3": sub_b}
        fake_mixed._maybe_refuse = lambda: None

        hook = get_sharding_event_hook()
        events = []
        handle = hook.register(lambda ev, pl: events.append((ev, pl)))
        try:
            fake_mixed._apply_optimize(
                None, None, [(p1, g1), (p2, g2), (p3, g3)]
            )
        finally:
            hook.unregister(handle)

        self.assertEqual(
            events,
            [
                ("grad_clip_begin", {}),
                ("grad_clip_end", {}),
                ("opt_update_begin", {"name": "_FakeSubA", "num_params": 2}),
                ("opt_update_end", {"name": "_FakeSubA", "num_params": 2}),
                ("opt_update_begin", {"name": "_FakeSubB", "num_params": 1}),
                ("opt_update_end", {"name": "_FakeSubB", "num_params": 1}),
            ],
        )

    def test_helper_fallbacks_and_inactive_guards(self):
        import sys

        import paddle
        from paddle.distributed.communication.gin_overlap import (
            grad_comm_scheduler as gcs,
        )

        # _HostEvent synchronize and unrecorded elapsed_time error
        ev_a = gin_profiler._HostEvent()
        ev_b = gin_profiler._HostEvent()
        self.assertIsNone(ev_a.synchronize())
        with self.assertRaises(RuntimeError):
            ev_a.elapsed_time(ev_b)

        # _resolve_event_cls: CUDA available, unavailable, and exception
        fake_event_cls = type("_FakeCudaEvent", (), {})
        with (
            mock.patch.object(
                paddle, "is_compiled_with_cuda", return_value=True
            ),
            mock.patch.object(
                paddle.device.cuda, "device_count", return_value=1
            ),
            mock.patch.object(paddle.device.cuda, "Event", fake_event_cls),
        ):
            self.assertIs(gin_profiler._resolve_event_cls(), fake_event_cls)

        with mock.patch.object(
            paddle, "is_compiled_with_cuda", return_value=False
        ):
            self.assertIs(
                gin_profiler._resolve_event_cls(), gin_profiler._HostEvent
            )

        with mock.patch.object(
            paddle,
            "is_compiled_with_cuda",
            side_effect=RuntimeError("cuda check failed"),
        ):
            self.assertIs(
                gin_profiler._resolve_event_cls(), gin_profiler._HostEvent
            )

        # _tensor_nbytes: None, shape+dtype fallback, and error fallback
        self.assertEqual(gin_profiler._tensor_nbytes(None), 0)
        shape_only = SimpleNamespace(shape=[3, 4], dtype="fp32")
        with mock.patch.object(
            paddle.base.core, "size_of_dtype", return_value=4
        ):
            self.assertEqual(gin_profiler._tensor_nbytes(shape_only), 48)
        self.assertEqual(gin_profiler._tensor_nbytes(object()), 0)

        # _compute_2d_sync_bytes: empty, world_size <= 1, and c2info None
        self.assertEqual(
            gin_profiler._compute_2d_sync_bytes(SimpleNamespace()), 0
        )
        opt_ws1 = SimpleNamespace(
            _rank2params_2d_by_color={"c0": {0: [_FakeTensor(8, 4)]}},
            _color_to_group_info={"c0": {"world_size": 1}},
        )
        self.assertEqual(gin_profiler._compute_2d_sync_bytes(opt_ws1), 0)
        opt_no_info = SimpleNamespace(
            _rank2params_2d_by_color={"c0": {0: [_FakeTensor(8, 4)]}},
            _color_to_group_info=None,
        )
        self.assertEqual(gin_profiler._compute_2d_sync_bytes(opt_no_info), 32)

        # _elapsed exception branch
        bad_ev = SimpleNamespace(
            elapsed_time=lambda other: (_ for _ in ()).throw(
                RuntimeError("bad event")
            )
        )
        self.assertIsNone(gin_profiler._elapsed(bad_ev, ev_b))

        # _get_rank_world: success and exception
        with (
            mock.patch.object(paddle.distributed, "get_rank", return_value=3),
            mock.patch.object(
                paddle.distributed, "get_world_size", return_value=8
            ),
        ):
            self.assertEqual(gin_profiler._get_rank_world(), (3, 8))
        with mock.patch.object(
            paddle.distributed,
            "get_rank",
            side_effect=RuntimeError("no dist"),
        ):
            self.assertEqual(gin_profiler._get_rank_world(), (0, 1))

        # _action_name exception branch
        with mock.patch.dict(
            sys.modules,
            {"paddle.distributed.fleet.utils.tensor_fusion_helper": None},
        ):
            self.assertEqual(gin_profiler._action_name(99), "99")

        # _resolve_op_masks with non-zero constants vs None fallback
        with (
            mock.patch.object(gcs, "INTRA_COPY", 1),
            mock.patch.object(gcs, "PUT", 4),
            mock.patch.object(gcs, "GATHER", 16),
            mock.patch.object(gcs, "INTRA_SUM", 2),
            mock.patch.object(gcs, "FINAL_SUM", 8),
        ):
            self.assertEqual(gin_profiler._resolve_op_masks(), (21, 10))
        with (
            mock.patch.object(gcs, "INTRA_COPY", None),
            mock.patch.object(gcs, "PUT", None),
            mock.patch.object(gcs, "GATHER", None),
            mock.patch.object(gcs, "INTRA_SUM", None),
            mock.patch.object(gcs, "FINAL_SUM", None),
        ):
            self.assertEqual(gin_profiler._resolve_op_masks(), (21, 10))

        # _mark(None, ...) and inactive early-returns
        gin_profiler._mark(None, "ignored")
        gin_profiler._pipeline_listener("forward_begin", {})
        gin_profiler._sharding_listener("clear_grad_end", {})
        gin_profiler.record_bwd_phase("dispatch", "pre")
        with mock.patch.dict(os.environ, {"GIN_PROFILE": "0"}, clear=False):
            gin_profiler.on_scheduler_built(SimpleNamespace(), object())
        gin_profiler.on_order_reconfigured(dense_order=[0])
        gin_profiler.flush(force_sync=True)

        # _flush_on_exit: pid mismatch, normal exit, and swallowed error
        gin_profiler._owner_pid = os.getpid() + 999999
        with mock.patch.object(gin_profiler, "flush") as mock_flush:
            gin_profiler._flush_on_exit()
            mock_flush.assert_not_called()

        gin_profiler._owner_pid = os.getpid()
        with mock.patch.object(gin_profiler, "flush") as mock_flush:
            gin_profiler._flush_on_exit()
            mock_flush.assert_called_once_with(force_sync=True)

        with mock.patch.object(
            gin_profiler, "flush", side_effect=RuntimeError("io err")
        ):
            gin_profiler._flush_on_exit()

        # _reset_for_test closes an open file handle and tolerates unregister errors
        closed = []
        gin_profiler._fh = SimpleNamespace(
            close=lambda: (
                closed.append(True),
                (_ for _ in ()).throw(RuntimeError("close err")),
            )
        )
        gin_profiler._pp_handle = 123
        gin_profiler._sharding_handle = 456
        with (
            mock.patch.object(
                get_pipeline_event_hook(),
                "unregister",
                side_effect=RuntimeError("pp err"),
            ),
            mock.patch.object(
                get_sharding_event_hook(),
                "unregister",
                side_effect=RuntimeError("sh err"),
            ),
        ):
            gin_profiler._reset_for_test()
        self.assertEqual(closed, [True])
        self.assertIsNone(gin_profiler._fh)

    def test_step1_deferred_drain_fallbacks_and_expert_reconfigure(self):
        class _DelayedEvent:
            """Event whose query() stays False until synchronize() is called."""

            def __init__(self, enable_timing: bool = True):
                self._t: float | None = None
                self._ready = False

            def record(self) -> None:
                self._t = time.perf_counter()

            def query(self) -> bool:
                return self._ready

            def synchronize(self) -> None:
                self._ready = True

            def elapsed_time(self, end_event) -> float:
                return (end_event._t - self._t) * 1000.0

        with tempfile.TemporaryDirectory() as tmpdir:
            sh_hook = get_sharding_event_hook()

            grp = SimpleNamespace(id=1, nranks=2, ranks=[0, 1])
            moe_grp = SimpleNamespace(id=2, nranks=2, ranks=[0, 1])

            def _raise_grp():
                raise RuntimeError("group unavailable")

            hcg_partial = SimpleNamespace(
                get_sharding_parallel_group=lambda: grp,
                get_moe_sharding_parallel_group=_raise_grp,
                get_expert_parallel_group=_raise_grp,
            )
            # Mix of GIN and non-GIN (fallback) 2D/1D buffers plus expert buffer
            b_gin_1d = SimpleNamespace(
                grad_storage=None,
                _params=[_FakeTensor(128, 4, "w0")],
                _comm_group=grp,
                _gin_bucket_index=0,
                _gin_scheduler=object(),
                _act=2,
                _dst=-1,
            )
            b_fb_1d = SimpleNamespace(
                grad_storage=_FakeTensor(64, 4, "fb1"),
                _params=[_FakeTensor(64, 4, "w_fb1")],
                _comm_group=grp,
                _gin_bucket_index=None,
                _gin_scheduler=None,
                _act=2,
                _dst=-1,
            )
            b_gin_exp = SimpleNamespace(
                grad_storage=_FakeTensor(256, 4, "g_exp"),
                _params=[_FakeTensor(256, 4, "w_exp")],
                _comm_group=moe_grp,
                _gin_bucket_index=1,
                _gin_scheduler=object(),
                _act=1,
                _dst=0,
            )
            b_fb_2d = SimpleNamespace(
                grad_storage=_FakeTensor(32, 4, "fb2"),
                _params=[_FakeTensor(32, 4, "w_fb2")],
                _comm_group=grp,
                _gin_bucket_index=None,
                _gin_scheduler=None,
                _act=1,
                _dst=0,
            )
            layout = SimpleNamespace(dense_order=[0], expert_order=[0])
            sched = _FakeScheduler(num_buckets=2)
            # Include an empty comm-only window to hit n_empty_comm
            orig_get_prof = sched.get_step_profile
            call_num = [0]

            def _custom_get_prof():
                call_num[0] += 1
                if call_num[0] == 1:
                    prof = orig_get_prof()
                    prof["windows"].append(
                        {
                            "w": 2,
                            "gpu_ms": 8.0,
                            "ops_mask": 1 | 4 | 16,
                            "intra_blocks": 0,
                            "final_blocks": 0,
                            "released": [0] * 7,
                            "blockers": [8] * 6,
                        }
                    )
                    return prof
                raise RuntimeError("cpp profile error")

            sched.get_step_profile = _custom_get_prof

            opt = SimpleNamespace(
                _hcg=hcg_partial,
                comm_buffer_2d=[b_gin_exp, b_fb_2d],
                _comm_buffer_list=[b_gin_1d, b_fb_1d],
                _sync_only_buffer_ids=set(),
                _gin_scheduler=sched,
                _gin_scheduler_state=(layout, None, None),
                comm_overlap=False,
                use_group_call_opt=False,
                comm_buffer_size_MB=256,
                _param_allgather_fuse_mb=0.0,
                _owner_partition_mb=None,
            )

            env = {
                "GIN_PROFILE": "1",
                "GIN_PROFILE_STEPS": "",
                "GIN_PROFILE_OUT": tmpdir,
                "GIN_PROFILE_CPP": "1",
            }
            with (
                mock.patch.dict(os.environ, env, clear=False),
                mock.patch.object(
                    gin_profiler, "_get_rank_world", return_value=(0, 2)
                ),
                mock.patch.object(
                    gin_profiler,
                    "_resolve_event_cls",
                    return_value=_DelayedEvent,
                ),
            ):
                # maybe_enable while _scheduler starts with profiling=False
                self.assertTrue(gin_profiler.maybe_enable(opt))
                gin_profiler._scheduler = sched
                sched.set_profiling(False)

                # Re-enter maybe_enable when active and _meta_data was cleared
                # with hcg=None to exercise _grp_info(hcg is None).
                gin_profiler._meta_data = None
                opt._hcg = None
                self.assertTrue(gin_profiler.maybe_enable(opt))
                opt._hcg = hcg_partial
                gin_profiler._dump_meta(opt)

                # Expert order reconfigure (global index >= n_dense, then local)
                gin_profiler.on_order_reconfigured(
                    dense_order=[0], expert_order=[1]
                )
                with open(os.path.join(tmpdir, "meta_rank_0.json")) as f:
                    meta = json.load(f)
                self.assertEqual(meta["gin_layout"]["expert_order"], [0])
                gin_profiler.on_order_reconfigured(expert_order=[0])

                # Step 1: no pipeline forward/backward spans (tests anchor is None
                # and reduce_gradients_begin -> record_profile_bwd_end()),
                # sh_hook.bwd_phase without post_fence / without done,
                # loss_valid span, empty opt_updates, sync_2d_bytes=0.
                sh_hook.bwd_phase("dispatch", "pre")
                time.sleep(0.0002)
                sh_hook.bwd_phase("dispatch", "post")
                sh_hook.bwd_phase("combine", "pre_fence")
                time.sleep(0.0002)
                sh_hook.bwd_phase("combine", "pre")
                time.sleep(0.0002)
                sh_hook.bwd_phase("combine", "post")

                with sh_hook.loss_valid():
                    time.sleep(0.0001)
                with sh_hook.reduce_gradients(gin_mode=True):
                    pass
                with (
                    sh_hook.optimizer_step(),
                    sh_hook.sync_params(sync_2d_bytes=0),
                    sh_hook.sync_2d_bcast(nbytes=0),
                ):
                    time.sleep(0.0001)
                with sh_hook.clear_grad():
                    pass

                # Deferred event query() is False so step 1 stays in _pending
                self.assertEqual(len(gin_profiler._pending), 1)

                # Inject an empty pending entry (done_ev is None) to hit skip
                gin_profiler._pending.append({"ev": {}})

                # Step 2: get_step_profile raises -> gin_cpp_profile=None;
                # also exercise opt_update dt=None continue and sync_2d_ms
                # elapsed fallback.
                with sh_hook.reduce_gradients(gin_mode=True):
                    pass
                with sh_hook.optimizer_step():
                    with (
                        sh_hook.apply_opt(),
                        sh_hook.opt_update("BadEvOpt", num_params=1),
                    ):
                        pass
                    # Corrupt opt_update end event so _elapsed returns None
                    s_name, ev_s, _ev_e, n_p = gin_profiler._cur[
                        "opt_update_spans"
                    ][-1]
                    gin_profiler._cur["opt_update_spans"][-1] = (
                        s_name,
                        ev_s,
                        None,
                        n_p,
                    )
                    with sh_hook.sync_params(sync_2d_bytes=64):
                        pass
                    # Corrupt sync_params_end so _elapsed returns None fallback
                    gin_profiler._cur["ev"]["sync_params_end"] = None
                with sh_hook.clear_grad():
                    pass

                gin_profiler.flush(force_sync=True)

            with open(os.path.join(tmpdir, "step_rank_0.jsonl")) as f:
                recs = [json.loads(line) for line in f if line.strip()]
            self.assertEqual([r["step"] for r in recs], [1, 2])
            self.assertFalse(recs[0]["anchor_is_prev_sync"])
            self.assertEqual(recs[0]["bytes"]["fallback_2d_cnt"], 1)
            self.assertEqual(recs[0]["bytes"]["fallback_1d_cnt"], 1)
            self.assertEqual(recs[0]["bytes"]["fallback_2d_bytes"], 32 * 4)
            self.assertEqual(recs[0]["bytes"]["fallback_1d_bytes"], 64 * 4)
            self.assertEqual(recs[0]["gin_summary"]["n_empty_comm_releases"], 1)
            self.assertIsNotNone(recs[0]["phases_ms"]["loss_valid_d2h"])
            self.assertIsNotNone(recs[0]["phases_ms"]["bwd_deepep_dispatch"])
            self.assertIsNotNone(recs[0]["phases_ms"]["bwd_deepep_barrier"])
            self.assertIsNone(recs[0]["phases_ms"]["adamw"])
            self.assertIsNone(recs[0]["phases_ms"]["opt_misc"])
            self.assertIsNone(recs[0]["wall_ms"]["grad_clip"])
            self.assertIsNone(recs[1]["gin_cpp_profile"])
            self.assertGreaterEqual(sched.bwd_end_calls, 1)

    def test_instrumentation_enabled_hook_payloads(self):
        import paddle
        from paddle.distributed.fleet.meta_optimizers import (
            mixed_sharding_optimizer,
            muon_sharding_optimizer,
        )
        from paddle.distributed.fleet.utils import tensor_fusion_helper
        from paddle.distributed.fleet.utils.tensor_fusion_helper import (
            HOOK_ACTION,
            FusedCommBuffer,
        )
        from paddle.optimizer.mixed_inner_optimizer import MixedInnerOptimizer

        hook = get_sharding_event_hook()
        events = []
        handle = hook.register(lambda ev, pl: events.append((ev, pl)))
        try:
            # 1) fused_all_gather with hook enabled (skipped + valid buckets)
            grp = SimpleNamespace(
                id=1,
                nranks=2,
                rank=0,
                ranks=[0, 1],
                process_group=SimpleNamespace(
                    all_gather=lambda s, f: SimpleNamespace(wait=lambda: None)
                ),
            )
            grp1 = SimpleNamespace(id=2, nranks=1, rank=0, ranks=[0])
            b_valid = SimpleNamespace(
                need_reduce_scale_sync=lambda: True,
                _act=HOOK_ACTION.REDUCE_SCATTER,
                _comm_group=grp,
                param_storage=paddle.zeros([8], dtype="float32"),
            )
            b_skip = SimpleNamespace(
                need_reduce_scale_sync=lambda: True,
                _act=HOOK_ACTION.REDUCE_SCATTER,
                _comm_group=grp1,
                param_storage=paddle.zeros([8], dtype="float32"),
            )
            with mock.patch.object(tensor_fusion_helper, "_all_gather_chunk"):
                tensor_fusion_helper.fused_all_gather([b_skip, b_valid], 1.0)
            self.assertEqual(
                events[-2:],
                [
                    ("sync_1d_allgather_begin", {"nbytes": 32}),
                    ("sync_1d_allgather_end", {"nbytes": 32}),
                ],
            )

            # 2) FusedCommBuffer.sync_params for sync=True and sync=False
            events.clear()
            fake_buf = SimpleNamespace(
                need_reduce_scale_sync=lambda: True,
                _act=HOOK_ACTION.REDUCE_SCATTER,
                param_storage=paddle.zeros([8], dtype="float32"),
                _comm_group=grp,
                params=[SimpleNamespace(name="p0")],
                sync_param_task=None,
            )
            FusedCommBuffer.sync_params(fake_buf, sync=True)
            param2task = {}
            FusedCommBuffer.sync_params(
                fake_buf, sync=False, param2task=param2task
            )
            self.assertIn("p0", param2task)
            self.assertEqual(
                events,
                [
                    ("sync_1d_allgather_begin", {"nbytes": 32}),
                    ("sync_1d_allgather_end", {"nbytes": 32}),
                    ("sync_1d_allgather_begin", {"nbytes": 32}),
                    ("sync_1d_allgather_end", {"nbytes": 32}),
                ],
            )

            # 3) MixedShardingOptimizer & MuonShardingOptimizer _broadcast_2d_params
            p2d = paddle.create_parameter([2, 4], "float32", name="w2d")
            r2p = {0: [p2d]}
            for cls in (
                mixed_sharding_optimizer.MixedShardingOptimizer,
                muon_sharding_optimizer.MuonShardingOptimizer,
            ):
                events.clear()
                fake_opt = cls.__new__(cls)
                with mock.patch.object(
                    paddle.distributed, "broadcast", return_value=object()
                ):
                    tasks = fake_opt._broadcast_2d_params(r2p, grp)
                self.assertEqual(len(tasks), 1)
                self.assertEqual(
                    events,
                    [
                        ("sync_2d_bcast_begin", {"nbytes": 32}),
                        ("sync_2d_bcast_end", {"nbytes": 32}),
                    ],
                )

            # 4) MixedInnerOptimizer._apply_optimize with clip_params_grads
            events.clear()
            sub = SimpleNamespace(
                _apply_optimize=lambda loss, startup_program, params_grads: None
            )
            p1 = paddle.create_parameter([4], "float32", name="p_fsdp")
            g1 = paddle.ones([4], "float32")
            fake_mixed = MixedInnerOptimizer.__new__(MixedInnerOptimizer)
            fake_mixed._grad_clip = lambda pg: pg
            fake_mixed._sub_opts = [sub]
            fake_mixed._route = {"p_fsdp": sub}
            fake_mixed._maybe_refuse = lambda: None
            fake_mixed._fsdp_params_grads = lambda ctx: (
                [(p1, g1)],
                [(p1, g1)],
            )
            with mock.patch(
                "paddle.distributed.fsdp._fsdp_context.get_fsdp_context",
                return_value=SimpleNamespace(bind_optimizer=lambda opt: None),
            ):
                fake_mixed._apply_optimize(None, None, [(p1, g1)])
            self.assertEqual(
                events,
                [
                    ("grad_clip_begin", {}),
                    ("grad_clip_end", {}),
                    (
                        "opt_update_begin",
                        {"name": "SimpleNamespace", "num_params": 1},
                    ),
                    (
                        "opt_update_end",
                        {"name": "SimpleNamespace", "num_params": 1},
                    ),
                ],
            )
        finally:
            hook.unregister(handle)

    def test_finish_step_reconfigure_updates_profiler_meta(self):
        from paddle.distributed.communication.gin_overlap import (
            grad_comm_scheduler as gcs,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            gin_profiler._reset_for_test()
            opt = _make_fake_opt(with_gin=True)
            b0 = opt._comm_buffer_list[0]
            b1 = opt.comm_buffer_2d[0]
            opt._gin_buckets = [b0, b1]

            class _FakeLayout:
                def __init__(self, dense_order, expert_order):
                    self.dense_order = list(dense_order)
                    self.expert_order = list(expert_order)
                    self.distance = ({0: 2, 1: 2}, {0: 2, 1: 2}, {})

                def with_order(self, dense_order, expert_order):
                    return _FakeLayout(dense_order, expert_order)

                def bucket_table(self):
                    return [("row0",), ("row1",)]

            reconf_calls = []
            finish_timeouts = []
            sched = _FakeScheduler()
            sched.finish_step = lambda timeout: finish_timeouts.append(timeout)
            sched.reconfigure_order = lambda **kw: reconf_calls.append(kw)
            opt._gin_scheduler = sched
            opt._gin_scheduler_state = (_FakeLayout([0, 1], []), None, None)
            world = SimpleNamespace(rank=0, ranks=[0, 1])
            opt._gin_dynamic_order_state = {
                "recorder": [1, 0],
                "world": world,
                "moe_group": None,
                "num_dense": 2,
                "num_expert": 0,
            }

            hook = get_sharding_event_hook()
            events = []
            handle = hook.register(lambda ev, pl: events.append(ev))
            env = {
                "GIN_PROFILE": "1",
                "GIN_PROFILE_STEPS": "1-2",
                "GIN_PROFILE_OUT": tmpdir,
                "GIN_PROFILE_CPP": "0",
            }
            try:
                with (
                    mock.patch.dict(os.environ, env, clear=False),
                    mock.patch.object(
                        gin_profiler, "_get_rank_world", return_value=(0, 2)
                    ),
                    mock.patch.object(
                        gin_profiler,
                        "_resolve_event_cls",
                        return_value=gin_profiler._HostEvent,
                    ),
                    mock.patch.object(
                        gcs,
                        "_sharding_configs",
                        return_value=SimpleNamespace(gin_overlap_timeout=30.0),
                    ),
                    mock.patch.object(
                        gcs.dist,
                        "broadcast_object_list",
                        lambda payload, src=0, group=None: None,
                    ),
                    mock.patch.object(
                        gcs.dist, "barrier", lambda group=None: None
                    ),
                    mock.patch.object(gcs.dist, "get_rank", lambda: 0),
                    mock.patch.object(
                        gcs.paddle.device, "synchronize", lambda: None
                    ),
                ):
                    gin_profiler.on_scheduler_built(opt, sched)
                    gcs.finish_step(opt)
            finally:
                hook.unregister(handle)

            self.assertEqual(finish_timeouts, [30.0])
            self.assertEqual(events, ["finish_step_begin", "finish_step_end"])
            self.assertEqual(len(reconf_calls), 1)
            self.assertEqual(reconf_calls[0]["dense_order"], [1, 0])
            self.assertEqual(reconf_calls[0]["expert_order"], [])
            with open(os.path.join(tmpdir, "meta_rank_0.json")) as f:
                meta = json.load(f)
            self.assertTrue(meta["gin_layout"]["dynamic_reconfigured"])
            self.assertEqual(meta["gin_layout"]["initial_dense_order"], [0, 1])
            self.assertEqual(meta["gin_layout"]["dense_order"], [1, 0])
            pos_by_idx = {b["gin_idx"]: b["order_pos"] for b in meta["buffers"]}
            self.assertEqual(pos_by_idx, {1: 0, 0: 1})

    def test_mesh2d_cpp_profile_ops_and_windows_compatible(self):
        # Mesh2D C++ step profile adds row_sum (5-tuple) and col_put (4-tuple)
        # and folds mesh2d releases into window released counts.
        sched = _FakeScheduler(num_buckets=1)
        sched.set_profiling(True)
        mesh_cpp = sched.get_step_profile()
        mesh_cpp["dense_num_nodes"] = 8
        mesh_cpp["buckets"] = [
            {
                "b": 0,
                "kind": 0,
                "shard_bytes": 1024,
                "total_bytes": 16384,
                "is_2d": False,
                "is_owner": False,
                "ready_ms": 5.0,
                "ops": {
                    "intra_copy": (5.5, 6.0, 0, 0),
                    "intra_sum": (6.1, 6.4, 0, 1, 16),
                    "put": (6.5, 7.0, 0, 2),
                    "row_sum": (7.1, 7.5, 0, 3, 64),
                    "col_put": (7.6, 8.1, 0, 4),
                    "final_sum": (8.2, 8.6, 0, 5, 64),
                },
            }
        ]
        mesh_cpp["windows"] = [
            {
                "w": 0,
                "gpu_ms": 5.4,
                "ops_mask": 1 | 4 | 16,
                "intra_blocks": 0,
                "final_blocks": 0,
                "released": [1, 0, 0, 0, 0, 0, 0],
                "blockers": [-1, 8, 7, 8, 8, 8],
            },
            {
                "w": 1,
                "gpu_ms": 7.0,
                "ops_mask": 2 | 8,
                "intra_blocks": 16,
                "final_blocks": 64,
                "released": [0, 0, 0, 0, 1, 0, 0],
                "blockers": [8, -1, 8, 8, 12, 8],
            },
            {
                "w": 2,
                "gpu_ms": 7.5,
                "ops_mask": 1 | 4 | 16,
                "intra_blocks": 0,
                "final_blocks": 0,
                "released": [0, 0, 1, 0, 0, 0, 0],
                "blockers": [-1, 8, -1, 8, 8, 8],
            },
        ]
        ev = gin_profiler._HostEvent()
        ev.record()
        step_state = {
            "step": 1,
            "gin_mode": True,
            "anchor_ev": ev,
            "anchor_wall": 0.0,
            "anchor_is_prev_sync": False,
            "ev": {"rg_enter": ev, "rg_exit": ev},
            "wall": {"rg_enter": 0.0, "rg_exit": 0.01},
            "fwd_spans": [],
            "bwd_spans": [(ev, ev)],
            "deepep_bwd": [],
            "opt_update_spans": [],
            "sync_2d_spans": [],
            "sync_1d_spans": [],
            "sync_2d_bytes_override": None,
            "fallback_2d_cnt": 0,
            "fallback_2d_bytes": 0,
            "fallback_1d_cnt": 0,
            "fallback_1d_bytes": 0,
            "gin_cpp_profile": mesh_cpp,
        }
        rec = gin_profiler._finalize_record(step_state)
        s = rec["gin_summary"]
        self.assertEqual(
            (
                s["n_buckets"],
                s["n_late"],
                s["n_comm_releases"],
                s["n_empty_comm_releases"],
                s["n_sm_releases"],
                s["n_empty_sm_releases"],
                rec["bytes"]["gin_total_bytes"],
            ),
            (1, 0, 2, 0, 1, 0, 16384),
        )
        ops = rec["gin_cpp_profile"]["buckets"][0]["ops"]
        self.assertIn("row_sum", ops)
        self.assertIn("col_put", ops)

    def test_lazy_empty_windows_and_bucket_size_limit_blocker(self):
        # 0-bucket Release() windows skip CUDA event recording (gpu_ms=None)
        # and may record blocker code 17 (BucketSizeLimit) when a bucket
        # exceeds max_bucket_bytes.
        sched = _FakeScheduler(num_buckets=2)
        sched.set_profiling(True)
        cpp = sched.get_step_profile()
        cpp["window_marks_recorded"] = 1
        cpp["windows"] = [
            {
                "w": 0,
                "gpu_ms": None,
                "ops_mask": 1 | 4 | 16,
                "intra_blocks": 0,
                "final_blocks": 0,
                "max_bucket_bytes": 1024 * 1024,
                "released": [0, 0, 0, 0, 0, 0, 0],
                "blockers": [17, 8, 7, 8, 8, 8],
            },
            {
                "w": 1,
                "gpu_ms": None,
                "ops_mask": 2 | 8,
                "intra_blocks": 16,
                "final_blocks": 64,
                "max_bucket_bytes": 0,
                "released": [0, 0, 0, 0, 0, 0, 0],
                "blockers": [8, 7, 8, 8, 7, 8],
            },
            {
                "w": 2,
                "gpu_ms": 6.25,
                "ops_mask": 1 | 4 | 16,
                "intra_blocks": 0,
                "final_blocks": 0,
                "max_bucket_bytes": 0,
                "released": [1, 0, 0, 0, 0, 0, 0],
                "blockers": [0, 8, 7, 8, 8, 8],
            },
        ]
        ev = gin_profiler._HostEvent()
        ev.record()
        step_state = {
            "step": 1,
            "gin_mode": True,
            "anchor_ev": ev,
            "anchor_wall": 0.0,
            "anchor_is_prev_sync": False,
            "ev": {"rg_enter": ev, "rg_exit": ev},
            "wall": {"rg_enter": 0.0, "rg_exit": 0.01},
            "fwd_spans": [],
            "bwd_spans": [(ev, ev)],
            "deepep_bwd": [],
            "opt_update_spans": [],
            "sync_2d_spans": [],
            "sync_1d_spans": [],
            "sync_2d_bytes_override": None,
            "fallback_2d_cnt": 0,
            "fallback_2d_bytes": 0,
            "fallback_1d_cnt": 0,
            "fallback_1d_bytes": 0,
            "gin_cpp_profile": cpp,
        }
        rec = gin_profiler._finalize_record(step_state)
        encoded = json.loads(json.dumps(rec))
        s = encoded["gin_summary"]
        self.assertEqual(s["n_comm_releases"], 2)
        self.assertEqual(s["n_empty_comm_releases"], 1)
        self.assertEqual(s["n_sm_releases"], 1)
        self.assertEqual(s["n_empty_sm_releases"], 1)
        wins = encoded["gin_cpp_profile"]["windows"]
        self.assertIsNone(wins[0]["gpu_ms"])
        self.assertEqual(wins[0]["max_bucket_bytes"], 1024 * 1024)
        self.assertEqual(wins[0]["blockers"][0], 17)
        self.assertIsNone(wins[1]["gpu_ms"])
        self.assertAlmostEqual(wins[2]["gpu_ms"], 6.25, places=6)
        self.assertEqual(encoded["gin_cpp_profile"]["window_marks_recorded"], 1)

    def test_mesh2d_put_slot_falls_back_to_col_put_blocker(self):
        # Fixed 6-slot blockers layout reports COL_PUT blocker (e.g. code 17
        # BucketSizeLimit or 10 ColCredit) in the dense/expert put slots
        # [2]/[3] once ROW_PUT finishes.
        sched = _FakeScheduler(num_buckets=2)
        sched.set_profiling(True)
        cpp = sched.get_step_profile()
        cpp["window_marks_recorded"] = 1
        cpp["windows"] = [
            {
                "w": 0,
                "gpu_ms": 2.5,
                "ops_mask": 1 | 4 | 16,
                "intra_blocks": 0,
                "final_blocks": 0,
                "max_bucket_bytes": 512 * 1024,
                "released": [0, 0, 1, 0, 0, 0, 0],
                "blockers": [-1, 8, 17, 10, 8, 8],
            },
        ]
        ev = gin_profiler._HostEvent()
        ev.record()
        step_state = {
            "step": 1,
            "gin_mode": True,
            "anchor_ev": ev,
            "anchor_wall": 0.0,
            "anchor_is_prev_sync": False,
            "ev": {"rg_enter": ev, "rg_exit": ev},
            "wall": {"rg_enter": 0.0, "rg_exit": 0.01},
            "fwd_spans": [],
            "bwd_spans": [(ev, ev)],
            "deepep_bwd": [],
            "opt_update_spans": [],
            "sync_2d_spans": [],
            "sync_1d_spans": [],
            "sync_2d_bytes_override": None,
            "fallback_2d_cnt": 0,
            "fallback_2d_bytes": 0,
            "fallback_1d_cnt": 0,
            "fallback_1d_bytes": 0,
            "gin_cpp_profile": cpp,
        }
        rec = gin_profiler._finalize_record(step_state)
        wins = json.loads(json.dumps(rec))["gin_cpp_profile"]["windows"]
        self.assertEqual(wins[0]["blockers"][2], 17)
        self.assertEqual(wins[0]["blockers"][3], 10)
        self.assertEqual(wins[0]["max_bucket_bytes"], 512 * 1024)


if __name__ == "__main__":
    unittest.main()
