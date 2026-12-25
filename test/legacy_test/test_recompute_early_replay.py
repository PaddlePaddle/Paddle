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

from __future__ import annotations

import contextlib
import contextvars
import gc
import random
import threading
import unittest
import weakref
from unittest.mock import patch

try:
    from greenlet import getcurrent, greenlet
except ImportError:
    greenlet = None

import numpy as np

import paddle
from paddle.distributed.fleet.layers.mpu.random import get_rng_state_tracker
from paddle.distributed.fleet.recompute import (
    current_recompute_segment_id,
    custom_state_manager,
    is_in_recompute,
)
from paddle.distributed.fleet.recompute.recompute import (
    RECOMPUTE_SESSION_API_VERSION,
    RecomputeFunction,
    RecomputeSession,
    _rc_flatten,
    _recompute_with_scheduler,
    _RngOptions,
    detach_variable,
    recompute,
    recompute_scheduler_guard,
    switch_rng_state_tracker,
)


class _SingleScheduler:
    """Minimal scheduler test double for a single recompute segment."""

    def __init__(self):
        self.replay_fn = None
        self.suspend_fn = None
        self.backward_events = []

    def on_segment_forward(self, replay_fn, suspend_fn):
        self.replay_fn = replay_fn
        self.suspend_fn = suspend_fn
        return "seg_handle"

    @contextlib.contextmanager
    def on_segment_backward(self, handle):
        self.backward_events.append(("enter", handle))
        try:
            yield
        finally:
            self.backward_events.append(("exit", handle))


class _ChainScheduler:
    """Two-layer predecessor scheduler driven through recompute_scheduler_guard."""

    def __init__(self):
        self.tasks = []
        self.active_predecessor = None

    def on_segment_forward(self, replay_fn, suspend_fn):
        prev = self.tasks[-1] if self.tasks else None
        task = {
            "replay": replay_fn,
            "suspend": suspend_fn,
            "previous": prev,
        }
        self.tasks.append(task)
        return task

    @contextlib.contextmanager
    def on_segment_backward(self, task):
        prev_target = self.active_predecessor
        self.active_predecessor = task["previous"]
        try:
            yield
        finally:
            self.active_predecessor = prev_target


class TestReplayRNGAndEnvIsolation(unittest.TestCase):
    def setUp(self):
        self.tracker = get_rng_state_tracker()
        self.home = self.index()
        self.addCleanup(paddle.set_rng_state, paddle.get_rng_state())
        self.addCleanup(
            paddle.incubate.set_rng_state, self.home, use_index=True
        )
        self.addCleanup(self.tracker.states_.pop, "replay", None)
        self.addCleanup(self.tracker.seeds_.discard, 10137)
        self.tracker.add("replay", 10137)
        self.named = self.tracker.states_["replay"]

    @staticmethod
    def index():
        return paddle.incubate.get_rng_state(use_index=True)

    @staticmethod
    def _make_session(preserve_rng=True, preserve_ext=True, **kw):
        _, spec = _rc_flatten((), {})
        opts = _RngOptions(
            preserve_rng=preserve_rng,
            preserve_external_rng=preserve_ext,
            **kw,
        )
        return RecomputeSession(spec, opts)

    def test_api_version_exposed(self):
        self.assertEqual(RECOMPUTE_SESSION_API_VERSION, 1)

    def test_named_entry_and_nested_replay(self):
        for early in (False, True):
            with self.subTest(early=early):
                sched = _SingleScheduler()
                x = paddle.ones([16])
                x.stop_gradient = False

                def body(x):
                    y = x * paddle.rand(x.shape)
                    with self.tracker.rng_state("replay"):
                        return y * paddle.rand(x.shape)

                with self.tracker.rng_state("replay"):
                    y = _recompute_with_scheduler(
                        sched if early else None, body, x
                    )
                if early:
                    sched.replay_fn()
                y.sum().backward()
                self.assertEqual(self.index(), self.home)
                self.assertTrue(paddle.equal_all(x.grad, y).item())

    @unittest.skipIf(greenlet is None, "requires greenlet")
    def test_resume_in_different_caller_scope_and_segment_isolation(self):
        parent = getcurrent()
        token_obj = object()
        session = self._make_session()
        draws = []

        def replay():
            with (
                session.restore(segment_token=token_obj),
                self.tracker.rng_state("replay"),
            ):
                for _ in range(2):
                    self.assertTrue(is_in_recompute())
                    self.assertEqual(
                        current_recompute_segment_id(), id(token_obj)
                    )
                    draws.append(paddle.rand([16]))
                    with session.suspend():
                        parent.switch()
                    self.assertEqual(self.index(), self.named)
                    self.assertTrue(is_in_recompute())
                    self.assertEqual(
                        current_recompute_segment_id(), id(token_obj)
                    )

        task = greenlet(replay)
        task.switch()
        # While suspended on the same OS thread, recompute markers must NOT leak.
        self.assertFalse(is_in_recompute())
        self.assertIsNone(current_recompute_segment_id())
        self.assertEqual(self.index(), self.home)
        with self.tracker.rng_state("replay"):
            first = paddle.rand([16])
            task.switch()
            self.assertFalse(is_in_recompute())
            self.assertIsNone(current_recompute_segment_id())
            self.assertEqual(self.index(), self.named)
            second = paddle.rand([16])
        task.switch()
        self.assertTrue(task.dead)
        self.assertFalse(is_in_recompute())
        self.assertEqual(self.index(), self.home)
        self.assertEqual(self.tracker.states_["replay"], self.named)
        for a, b in zip(draws, (first, second)):
            self.assertTrue(paddle.equal_all(a, b).item())

    def test_worker_thread_pause_and_resume_preserves_local_no_grad(self):
        sched = _SingleScheduler()
        ready = threading.Event()
        resume = threading.Event()
        observed = []

        def body(x):
            y = x * paddle.rand(x.shape)
            if paddle.is_grad_enabled():
                with paddle.no_grad():
                    with sched.suspend_fn():
                        ready.set()
                        resume.wait()
                    # Local no_grad inside replay must survive pause/resume.
                    observed.append(paddle.is_grad_enabled())
            return y * 3

        paddle.seed(1234)
        x = paddle.ones([8])
        x.stop_gradient = False
        y = _recompute_with_scheduler(sched, body, x)

        worker = threading.Thread(target=sched.replay_fn)
        worker.start()
        self.assertTrue(ready.wait(timeout=5))
        paddle.rand([4])
        resume.set()
        worker.join(timeout=5)

        self.assertEqual(observed, [False])
        y.sum().backward()
        self.assertEqual(
            sched.backward_events,
            [("enter", "seg_handle"), ("exit", "seg_handle")],
        )
        self.assertTrue(paddle.equal_all(x.grad, y).item())

    def test_failed_resume_restores_caller_and_can_retry(self):
        session = self._make_session()
        with (
            self.assertRaisesRegex(RuntimeError, "resume failed"),
            session.restore(),
            self.tracker.rng_state("replay"),
            patch.object(
                paddle.amp,
                "auto_cast",
                side_effect=RuntimeError("resume failed"),
            ),
            session.suspend(),
        ):
            self.assertEqual(self.index(), self.home)
        self.assertFalse(is_in_recompute())
        self.assertIsNone(current_recompute_segment_id())
        self.assertEqual(self.index(), self.home)
        self.assertEqual(self.tracker.states_["replay"], self.named)
        with self.tracker.rng_state("replay"):
            with session.restore():
                self.assertEqual(self.index(), self.home)
            self.assertEqual(self.index(), self.named)

    def test_no_preservation_leaves_caller_index_alone(self):
        with self.tracker.rng_state("replay"):
            session = self._make_session(preserve_rng=False)
        with session.restore():
            self.assertEqual(self.index(), self.home)
            with session.suspend():
                self.assertEqual(self.index(), self.home)
        self.assertEqual(self.index(), self.home)


class TestRecomputeSessionAndScheduler(unittest.TestCase):
    def tearDown(self):
        custom_state_manager.custom_get_state_func = None
        custom_state_manager.custom_set_state_func = None

    def test_forward_context_for_scheduled_vs_ordinary_recompute(self):
        factor = contextvars.ContextVar("factor", default=1)
        # 1. Scheduled recompute (both early and fallback) sees forward ContextVar.
        for early in (False, True):
            sched = _SingleScheduler()
            x = paddle.ones([4])
            x.stop_gradient = False
            token = factor.set(3)
            try:
                y = _recompute_with_scheduler(
                    sched, lambda t: t * factor.get(), x
                )
            finally:
                factor.reset(token)
            if early:
                sched.replay_fn()
            y.sum().backward()
            self.assertEqual(factor.get(), 1)
            self.assertTrue(paddle.equal_all(x.grad, y).item())

        # 2. Ordinary recompute (no scheduler) preserves legacy backward ContextVar visibility.
        bwd_flag = contextvars.ContextVar("bwd_flag", default=False)
        seen_in_passes = []

        def legacy_body(t):
            seen_in_passes.append(bwd_flag.get())
            return t * 2

        x = paddle.ones([4])
        x.stop_gradient = False
        out = recompute(legacy_body, x)
        tok = bwd_flag.set(True)
        try:
            out.sum().backward()
        finally:
            bwd_flag.reset(tok)
        self.assertEqual(seen_in_passes, [False, True])

    def test_scheduler_guard_chains_layers_and_filters_ineligible_calls(self):
        chain = _ChainScheduler()

        class _WindowOp(paddle.autograd.PyLayer):
            @staticmethod
            def forward(ctx, t):
                return t * 3

            @staticmethod
            def backward(ctx, dy):
                if chain.active_predecessor is not None:
                    chain.active_predecessor["replay"]()
                return dy * 3

        calls = []

        def layer1(t):
            calls.append(("L1", paddle.is_grad_enabled()))
            # Nested inner recompute must NOT register as a top-level layer in chain.
            inner = recompute(lambda z: z * 2, t)
            return inner + 1

        def layer2(t):
            calls.append(("L2", paddle.is_grad_enabled()))
            return _WindowOp.apply(t)

        x = paddle.ones([4])
        x.stop_gradient = False
        frozen = paddle.ones([4])  # stop_gradient=True

        with recompute_scheduler_guard(chain):
            # Ineligible calls that must NOT attach to chain:
            with paddle.no_grad():
                _ = recompute(lambda z: z + 1, x)
            _ = recompute(lambda z: z + 1, frozen)
            _ = recompute(lambda z: z * 2, x, use_reentrant=False)
            _ = recompute(lambda z: z * 2, x, offload_indices=[0])
            self.assertEqual(len(chain.tasks), 0)

            # Eligible top-level reentrant layers:
            h1 = recompute(layer1, x)
            h2 = recompute(layer2, h1)
            self.assertEqual(len(chain.tasks), 2)

        calls.clear()
        h2.sum().backward()
        # L2 replays at its backward entry, then inside L2's backward window _WindowOp
        # triggers L1's early replay before L1's own backward runs.
        self.assertEqual(calls, [("L2", True), ("L1", True)])
        self.assertTrue(paddle.equal_all(x.grad, paddle.full([4], 6.0)).item())

    def test_explicit_scheduler_rejects_non_reentrant(self):
        sched = _SingleScheduler()
        x = paddle.ones([2])
        x.stop_gradient = False
        with self.assertRaisesRegex(ValueError, "use_reentrant=True"):
            _recompute_with_scheduler(
                sched, lambda t: t * 2, x, use_reentrant=False
            )

    def test_custom_state_none_value_and_failure_rollback(self):
        # 1. Legitimate None custom state at forward time must be restored to None on replay.
        stash = None
        seen_during_replay = []

        def get_stash():
            return stash

        def set_stash(val):
            nonlocal stash
            stash = val

        custom_state_manager.set_custom_get_state_func(get_stash)
        custom_state_manager.set_custom_set_state_func(set_stash)

        x = paddle.ones([4])
        x.stop_gradient = False

        def body(t):
            seen_during_replay.append(stash)
            return t * 2

        y = recompute(body, x)
        stash = 128  # Later microbatch mutates global stash
        y.sum().backward()
        self.assertEqual(seen_during_replay, [None, None])
        self.assertEqual(stash, 128)  # Caller's stash restored after backward

        # 2. Asymmetric custom callbacks raise TypeError cleanly.
        custom_state_manager.custom_set_state_func = None
        with self.assertRaisesRegex(TypeError, "together"):
            recompute(lambda t: t * 2, x)
        custom_state_manager.custom_get_state_func = None

        with (
            self.assertRaisesRegex(TypeError, "must be provided"),
            switch_rng_state_tracker(
                paddle.get_rng_state(),
                get_rng_state_tracker().get_states_tracker(),
                None,
                None,
                custom_state="non_none",
            ),
        ):
            pass

        with (
            self.assertRaisesRegex(TypeError, "together"),
            switch_rng_state_tracker(
                paddle.get_rng_state(),
                get_rng_state_tracker().get_states_tracker(),
                None,
                None,
                custom_get_state_func=lambda: None,
                custom_set_state_func=None,
            ),
        ):
            pass

        # 3. Failing custom setter rolls back built-in Paddle / NumPy / Python RNGs.
        def draw():
            return (
                paddle.rand([4]).numpy().tolist(),
                random.random(),
                np.random.rand(),
            )

        def fail_on_forward(val):
            if val == "forward":
                raise ValueError("custom restore failed")

        state_val = "forward"
        _, spec = _rc_flatten((), {})
        bad_session = RecomputeSession(
            spec,
            _RngOptions(
                True,
                True,
                custom_get_state=lambda: state_val,
                custom_set_state=fail_on_forward,
            ),
        )
        state_val = "caller"
        draw()
        ref_session = RecomputeSession(spec, _RngOptions())
        with ref_session.restore():
            expected = draw()
        with (
            self.assertRaisesRegex(ValueError, "custom restore failed"),
            bad_session.restore(),
        ):
            self.fail("replay must not run")
        self.assertEqual(draw(), expected)

    def test_default_dtype_across_suspensions_and_failed_resume(self):
        self.addCleanup(paddle.set_default_dtype, paddle.get_default_dtype())
        _, spec = _rc_flatten((), {})
        for preserve in (False, True):
            with self.subTest(preserve_rng=preserve):
                paddle.set_default_dtype("float32")
                session = RecomputeSession(
                    spec, _RngOptions(preserve_rng=preserve)
                )
                with session.restore():
                    paddle.set_default_dtype("float64")
                    with session.suspend():
                        self.assertEqual(paddle.ones([1]).dtype, paddle.float32)
                        paddle.set_default_dtype("float16")
                    self.assertEqual(paddle.ones([1]).dtype, paddle.float64)
                    paddle.set_default_dtype("float32")
                    with session.suspend():
                        self.assertEqual(paddle.ones([1]).dtype, paddle.float16)
                        paddle.set_default_dtype("float64")
                    self.assertEqual(paddle.ones([1]).dtype, paddle.float32)
                self.assertEqual(paddle.get_default_dtype(), "float64")
                with session.restore():
                    self.assertEqual(paddle.get_default_dtype(), "float32")
                self.assertEqual(paddle.get_default_dtype(), "float64")

        paddle.set_default_dtype("float32")
        session = RecomputeSession(spec)
        with (
            self.assertRaisesRegex(RuntimeError, "resume failed"),
            session.restore(),
        ):
            paddle.set_default_dtype("float64")
            with (
                patch.object(
                    paddle.amp,
                    "auto_cast",
                    side_effect=RuntimeError("resume failed"),
                ),
                session.suspend(),
            ):
                paddle.set_default_dtype("float16")
        self.assertEqual(paddle.get_default_dtype(), "float16")

    @unittest.skipIf(greenlet is None, "requires greenlet")
    def test_greenlet_replay_consumed_by_parent(self):
        parent = getcurrent()
        sched = _SingleScheduler()

        class Window(paddle.autograd.PyLayer):
            @staticmethod
            def forward(ctx, x, early):
                ctx.early = early
                return x * 2

            @staticmethod
            def backward(ctx, grad):
                if ctx.early:
                    replay = greenlet(sched.replay_fn)
                    replay.switch()
                    self.assertFalse(replay.dead)
                    self.assertFalse(paddle.is_grad_enabled())
                    self.assertFalse(is_in_recompute())
                paddle.rand([23])
                if ctx.early:
                    replay.switch()
                    self.assertTrue(replay.dead)
                    self.assertFalse(paddle.is_grad_enabled())
                return grad * 2

        def run(early):
            paddle.seed(2026)
            x = paddle.randn([16])
            w = paddle.randn([16])
            x.stop_gradient = w.stop_gradient = False
            calls, grad_hooks = [], []
            w.register_hook(
                lambda grad: grad_hooks.append(getcurrent() is parent)
            )

            def body(x):
                calls.append(paddle.is_grad_enabled())
                out = x * w * paddle.rand(x.shape)
                if early and paddle.is_grad_enabled():
                    with sched.suspend_fn():
                        parent.switch()
                return out * paddle.rand(x.shape)

            y = _recompute_with_scheduler(sched if early else None, body, x)
            Window.apply(y, early).sum().backward()
            self.assertEqual(calls, [False, True])
            self.assertEqual(grad_hooks, [True])
            return y, x.grad, w.grad, paddle.rand([16])

        for expected, actual in zip(run(False), run(True)):
            self.assertTrue(paddle.equal_all(expected, actual).item())

    def test_early_and_fallback_idempotence_and_inplace_output_safety(self):
        for early in (True, False):
            with self.subTest(early=early):
                sched = _SingleScheduler()
                x = paddle.ones([4])
                x.stop_gradient = False
                w = paddle.full_like(x, 2)
                w.stop_gradient = False
                calls = []

                def body(hidden, *, weight):
                    calls.append(paddle.is_grad_enabled())
                    return [hidden * weight, hidden * 3]

                a, b = _recompute_with_scheduler(sched, body, x, weight=w)
                with paddle.no_grad():
                    a.add_(paddle.ones_like(a))
                    if early:
                        sched.replay_fn()
                        sched.replay_fn()  # Duplicate early trigger is a no-op
                    self.assertFalse(paddle.is_grad_enabled())
                    self.assertEqual(calls, [False, True] if early else [False])
                    self.assertEqual(a.mean().item(), 3)
                (a + b).sum().backward()
                sched.replay_fn()  # Late trigger after backward is a no-op
                self.assertEqual(calls, [False, True])
                self.assertEqual(x.grad.mean().item(), 5)
                self.assertEqual(w.grad.mean().item(), 1)

    def test_public_kwargs_and_zero_cycle_gc_disabled(self):
        def run_once(use_sched):
            sched = _SingleScheduler() if use_sched else None
            x = paddle.ones([4])
            x.stop_gradient = False
            calls = []

            def body(x, *, scheduler, owner):
                calls.append((scheduler, owner))
                return x * paddle.rand(x.shape)

            with (
                recompute_scheduler_guard(sched)
                if use_sched
                else contextlib.nullcontext()
            ):
                y = recompute(body, x, scheduler="user_kw", owner=2)
            if use_sched:
                sched.replay_fn()
            y.sum().backward()
            self.assertEqual(calls, [("user_kw", 2), ("user_kw", 2)])
            self.assertTrue(paddle.equal_all(x.grad, y).item())
            return weakref.ref(x)

        was_enabled = gc.isenabled()
        gc.disable()
        try:
            self.assertIsNone(run_once(False)())
            self.assertIsNone(run_once(True)())
        finally:
            if was_enabled:
                gc.enable()

    def test_lifecycle_guards_and_error_recovery(self):
        # 1. Re-entrant replay while paused is rejected without deadlock.
        sched = _SingleScheduler()
        x = paddle.ones([4])
        x.stop_gradient = False

        def reenter_body(t):
            if paddle.is_grad_enabled():
                with (
                    sched.suspend_fn(),
                    self.assertRaisesRegex(RuntimeError, "already running"),
                ):
                    sched.replay_fn()
            return t * 2

        y = _recompute_with_scheduler(sched, reenter_body, x)
        sched.replay_fn()
        y.sum().backward()
        self.assertEqual(x.grad.mean().item(), 2)

        # 2. Failed early replay restores caller state and retries on backward.
        x2 = paddle.ones([4])
        x2.stop_gradient = False
        sched2 = _SingleScheduler()
        should_fail = True

        def flaky_body(t):
            val = t * paddle.rand(t.shape)
            if should_fail and paddle.is_grad_enabled():
                with sched2.suspend_fn():
                    paddle.rand([5])
                raise ValueError("replay failed")
            return val

        y2 = _recompute_with_scheduler(sched2, flaky_body, x2)
        with paddle.no_grad():
            with self.assertRaisesRegex(ValueError, "replay failed"):
                sched2.replay_fn()
            self.assertFalse(paddle.is_grad_enabled())
        should_fail = False
        y2.sum().backward()
        self.assertTrue(paddle.equal_all(x2.grad, y2).item())

        # 3. Backward rejects an unfinished (paused) early replay.
        if greenlet is not None:
            parent = getcurrent()
            sched3 = _SingleScheduler()
            x3 = paddle.ones([4])
            x3.stop_gradient = False

            def park_body(t):
                if paddle.is_grad_enabled():
                    with sched3.suspend_fn():
                        parent.switch()
                return t * 2

            y3 = _recompute_with_scheduler(sched3, park_body, x3)
            g = greenlet(sched3.replay_fn)
            g.switch()
            with self.assertRaisesRegex(
                (RuntimeError, OSError), "finish early replay before backward"
            ):
                y3.sum().backward()
            g.switch()

        # 4. Output count change during early replay raises TypeError.
        sched4 = _SingleScheduler()
        x4 = paddle.ones([4])
        x4.stop_gradient = False
        second = False

        def changing_outputs(t):
            nonlocal second
            if second:
                return (t * 2, t * 3)
            second = True
            return t * 2

        _ = _recompute_with_scheduler(sched4, changing_outputs, x4)
        with self.assertRaisesRegex(TypeError, "output count changed"):
            sched4.replay_fn()

        # 5. Calling suspend() outside replay or after session expiry raises RuntimeError.
        _, spec = _rc_flatten((), {})
        idle_session = RecomputeSession(spec)
        with (
            self.assertRaisesRegex(RuntimeError, "outside an active replay"),
            idle_session.suspend(),
        ):
            pass
        dead_ref = weakref.ref(idle_session)
        del idle_session
        with (
            self.assertRaisesRegex(RuntimeError, "outside an active replay"),
            RecomputeFunction._suspend_replay(dead_ref),
        ):
            pass

        # 6. Calling session.backward() before replay raises RuntimeError.
        unreplayed = RecomputeSession(spec)
        with self.assertRaisesRegex(
            RuntimeError, "has not run before backward"
        ):
            unreplayed.backward(())

    def test_without_output_style_session_sharing(self):
        """Verify output-discarding wrapper reuse (buffer refill + skip_missing_grads)."""

        class _DiscardSpanFunction(paddle.autograd.PyLayer):
            @staticmethod
            def forward(ctx, fn, owner, session, *leaves):
                ctx.set_materialize_grads(False)
                outputs = session.run_first_forward(fn, segment_token=ctx)
                session.outer_is_leaf = tuple(lf.is_leaf for lf in leaves)
                ctx.save_for_backward(*detach_variable(tuple(leaves)))
                ctx.session = session
                owner["ctx"] = ctx
                return outputs

            @staticmethod
            def backward(ctx, *output_grads):
                session = ctx.session
                ctx.session = None
                if not session.is_ready:
                    raise RuntimeError("RecomputeWithoutOutput missing replay")
                return session.backward(
                    output_grads,
                    skip_missing_grads=True,
                    require_grad_output=False,
                )

        def multi_out(a, b, unused_nonleaf):
            del unused_nonleaf
            # Return used output, unused differentiable output, and None slot.
            return a * 2, b * 3, None

        a = paddle.ones([4])
        b = paddle.ones([4])
        src = paddle.ones([4])
        for t in (a, b, src):
            t.stop_gradient = False
        nonleaf = src * 5.0

        leaves, spec = _rc_flatten((a, b, nonleaf), {})
        session = RecomputeSession(spec, _RngOptions(), capture_context=True)
        owner = {}
        out_a, out_b, out_none = _DiscardSpanFunction.apply(
            multi_out, owner, session, *leaves
        )
        self.assertIsNone(out_none)

        # Downstream saves out_a, then discards its buffer until hook fires.
        loss = (out_a * 4).sum()
        out_a._clear_data()

        def refill_hook(_grad):
            ctx = owner.pop("ctx", None)
            if ctx is None:
                return
            recomputed = ctx.session.replay(
                multi_out, ctx.saved_tensor(), segment_token=ctx
            )
            recomputed[0]._share_buffer_to(out_a)

        loss.register_hook(refill_hook)
        loss.backward()

        self.assertTrue(paddle.equal_all(a.grad, paddle.full([4], 8.0)).item())
        # b was differentiable in-segment, but out_b was unused downstream (grad=None).
        self.assertIsNone(b.grad)
        # nonleaf had an upstream producer and was unconsumed -> zero placeholder -> 0 grad at src.
        self.assertTrue(paddle.equal_all(src.grad, paddle.zeros([4])).item())


if __name__ == "__main__":
    unittest.main()
