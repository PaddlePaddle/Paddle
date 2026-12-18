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
    ShardingEventHook,
    get_sharding_event_hook,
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


if __name__ == "__main__":
    unittest.main()
