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
    recompute,
)
from paddle.distributed.fleet.recompute.recompute import (
    RecomputeFunction,
    _rc_flatten,
    _recompute_with_replay,
    _ReplayState,
    switch_rng_state_tracker,
)


class _ReplayHook:
    """Minimal early-replay hook test double."""

    def __init__(self):
        self.replay_fn = None
        self.suspend_fn = None
        self.backward_events = []

    def register_replay(self, replay_fn, suspend_fn):
        self.replay_fn = replay_fn
        self.suspend_fn = suspend_fn

    @contextlib.contextmanager
    def backward(self):
        self.backward_events.append("enter")
        try:
            yield
        finally:
            self.backward_events.append("exit")


class TestReplayStateIsolation(unittest.TestCase):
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

    def test_named_entry_and_nested_replay(self):
        for early in (False, True):
            with self.subTest(early=early):
                hook = _ReplayHook()
                x = paddle.ones([16])
                x.stop_gradient = False

                def body(x):
                    y = x * paddle.rand(x.shape)
                    with self.tracker.rng_state("replay"):
                        return y * paddle.rand(x.shape)

                with self.tracker.rng_state("replay"):
                    y = _recompute_with_replay(hook if early else None, body, x)
                if early:
                    hook.replay_fn()
                y.sum().backward()
                self.assertEqual(self.index(), self.home)
                self.assertTrue(paddle.equal_all(x.grad, y).item())

    @unittest.skipIf(greenlet is None, "requires greenlet")
    def test_resume_in_different_caller_scope_and_segment_isolation(self):
        parent = getcurrent()
        token_obj = object()
        state = _ReplayState()
        draws = []

        def replay():
            with (
                state.restore(token_obj),
                self.tracker.rng_state("replay"),
            ):
                for _ in range(2):
                    self.assertTrue(is_in_recompute())
                    self.assertEqual(
                        current_recompute_segment_id(), id(token_obj)
                    )
                    draws.append(paddle.rand([16]))
                    with state.suspend():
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
        hook = _ReplayHook()
        ready = threading.Event()
        resume = threading.Event()
        observed = []

        def body(x):
            y = x * paddle.rand(x.shape)
            if paddle.is_grad_enabled():
                with paddle.no_grad():
                    with hook.suspend_fn():
                        ready.set()
                        resume.wait()
                    observed.append(paddle.is_grad_enabled())
            return y * 3

        paddle.seed(1234)
        x = paddle.ones([8])
        x.stop_gradient = False
        y = _recompute_with_replay(hook, body, x)

        worker = threading.Thread(target=hook.replay_fn)
        worker.start()
        self.assertTrue(ready.wait(timeout=5))
        paddle.rand([4])
        resume.set()
        worker.join(timeout=5)

        self.assertEqual(observed, [False])
        y.sum().backward()
        self.assertEqual(hook.backward_events, ["enter", "exit"])
        self.assertTrue(paddle.equal_all(x.grad, y).item())

    def test_failed_resume_restores_caller_and_can_retry(self):
        state = _ReplayState()
        with (
            self.assertRaisesRegex(RuntimeError, "resume failed"),
            state.restore(object()),
            self.tracker.rng_state("replay"),
            patch.object(
                paddle.amp,
                "auto_cast",
                side_effect=RuntimeError("resume failed"),
            ),
            state.suspend(),
        ):
            self.assertEqual(self.index(), self.home)
        self.assertFalse(is_in_recompute())
        self.assertIsNone(current_recompute_segment_id())
        self.assertEqual(self.index(), self.home)
        self.assertEqual(self.tracker.states_["replay"], self.named)
        with self.tracker.rng_state("replay"):
            with state.restore():
                self.assertEqual(self.index(), self.home)
            self.assertEqual(self.index(), self.named)

    def test_no_preservation_leaves_caller_index_alone(self):
        with self.tracker.rng_state("replay"):
            state = _ReplayState(preserve_rng_state=False)
        with state.restore():
            self.assertEqual(self.index(), self.home)
            with state.suspend():
                self.assertEqual(self.index(), self.home)
        self.assertEqual(self.index(), self.home)


class TestRecomputeFunctionCompatibilityAndEarlyReplay(unittest.TestCase):
    def tearDown(self):
        custom_state_manager.custom_get_state_func = None
        custom_state_manager.custom_set_state_func = None

    def test_direct_recompute_function_apply_signature_compatibility(self):
        """External callers invoking RecomputeFunction.apply with its original 8-arg signature must work unchanged."""
        x = paddle.randn([4, 8])
        w = paddle.randn([8, 8])
        x.stop_gradient = False
        w.stop_gradient = False

        def fn(a, b):
            return paddle.matmul(a, b) * 2.0

        leaves, spec = _rc_flatten((x, w), {})
        out = RecomputeFunction.apply(
            fn,
            True,
            True,
            [],
            lambda x=None: None,
            lambda x=None: None,
            spec,
            *leaves,
        )
        out.sum().backward()

        x_ref = x.detach().clone()
        w_ref = w.detach().clone()
        x_ref.stop_gradient = False
        w_ref.stop_gradient = False
        out_ref = fn(x_ref, w_ref)
        out_ref.sum().backward()

        self.assertTrue(paddle.equal_all(out, out_ref).item())
        self.assertTrue(paddle.equal_all(x.grad, x_ref.grad).item())
        self.assertTrue(paddle.equal_all(w.grad, w_ref.grad).item())

    def test_forward_context_for_hooked_vs_ordinary_recompute(self):
        factor = contextvars.ContextVar("factor", default=1)
        for early in (False, True):
            hook = _ReplayHook()
            x = paddle.ones([4])
            x.stop_gradient = False
            token = factor.set(3)
            try:
                y = _recompute_with_replay(hook, lambda t: t * factor.get(), x)
            finally:
                factor.reset(token)
            if early:
                hook.replay_fn()
            y.sum().backward()
            self.assertEqual(factor.get(), 1)
            self.assertTrue(paddle.equal_all(x.grad, y).item())

        # Ordinary recompute (hook=None) keeps legacy backward ContextVar visibility.
        bwd_flag = contextvars.ContextVar("bwd_flag", default=False)
        seen = []

        def legacy_body(t):
            seen.append(bwd_flag.get())
            return t * 2

        x = paddle.ones([4])
        x.stop_gradient = False
        out = recompute(legacy_body, x)
        tok = bwd_flag.set(True)
        try:
            out.sum().backward()
        finally:
            bwd_flag.reset(tok)
        self.assertEqual(seen, [False, True])

    def test_hook_ignored_under_no_grad_or_frozen_inputs_and_rejects_non_reentrant(
        self,
    ):
        x = paddle.ones([4])
        x.stop_gradient = False
        frozen = paddle.ones([4])

        hook1 = _ReplayHook()
        with paddle.no_grad():
            _ = _recompute_with_replay(hook1, lambda z: z + 1, x)
        self.assertIsNone(hook1.replay_fn)

        hook2 = _ReplayHook()
        _ = _recompute_with_replay(hook2, lambda z: z + 1, frozen)
        self.assertIsNone(hook2.replay_fn)

        hook3 = _ReplayHook()
        with self.assertRaisesRegex(ValueError, "use_reentrant=True"):
            _recompute_with_replay(
                hook3, lambda z: z * 2, x, use_reentrant=False
            )

    def test_custom_state_none_value_and_failure_rollback(self):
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
        stash = 128
        y.sum().backward()
        self.assertEqual(seen_during_replay, [None, None])
        self.assertEqual(stash, 128)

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
        bad_state = _ReplayState(
            True,
            True,
            custom_get_state_func=lambda: state_val,
            custom_set_state_func=fail_on_forward,
        )
        state_val = "caller"
        draw()
        ref_state = _ReplayState()
        with ref_state.restore():
            expected = draw()
        with (
            self.assertRaisesRegex(ValueError, "custom restore failed"),
            bad_state.restore(),
        ):
            self.fail("replay must not run")
        self.assertEqual(draw(), expected)

    def test_default_dtype_across_suspensions_and_failed_resume(self):
        self.addCleanup(paddle.set_default_dtype, paddle.get_default_dtype())
        for preserve in (False, True):
            with self.subTest(preserve_rng=preserve):
                paddle.set_default_dtype("float32")
                state = _ReplayState(preserve_rng_state=preserve)
                with state.restore():
                    paddle.set_default_dtype("float64")
                    with state.suspend():
                        self.assertEqual(paddle.ones([1]).dtype, paddle.float32)
                        paddle.set_default_dtype("float16")
                    self.assertEqual(paddle.ones([1]).dtype, paddle.float64)
                    paddle.set_default_dtype("float32")
                    with state.suspend():
                        self.assertEqual(paddle.ones([1]).dtype, paddle.float16)
                        paddle.set_default_dtype("float64")
                    self.assertEqual(paddle.ones([1]).dtype, paddle.float32)
                self.assertEqual(paddle.get_default_dtype(), "float64")
                with state.restore():
                    self.assertEqual(paddle.get_default_dtype(), "float32")
                self.assertEqual(paddle.get_default_dtype(), "float64")

        paddle.set_default_dtype("float32")
        state = _ReplayState()
        with (
            self.assertRaisesRegex(RuntimeError, "resume failed"),
            state.restore(),
        ):
            paddle.set_default_dtype("float64")
            with (
                patch.object(
                    paddle.amp,
                    "auto_cast",
                    side_effect=RuntimeError("resume failed"),
                ),
                state.suspend(),
            ):
                paddle.set_default_dtype("float16")
        self.assertEqual(paddle.get_default_dtype(), "float16")

    @unittest.skipIf(greenlet is None, "requires greenlet")
    def test_greenlet_replay_consumed_by_parent(self):
        parent = getcurrent()
        hook = _ReplayHook()

        class Window(paddle.autograd.PyLayer):
            @staticmethod
            def forward(ctx, x, early):
                ctx.early = early
                return x * 2

            @staticmethod
            def backward(ctx, grad):
                if ctx.early:
                    replay = greenlet(hook.replay_fn)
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
                    with hook.suspend_fn():
                        parent.switch()
                return out * paddle.rand(x.shape)

            y = _recompute_with_replay(hook if early else None, body, x)
            Window.apply(y, early).sum().backward()
            self.assertEqual(calls, [False, True])
            self.assertEqual(grad_hooks, [True])
            return y, x.grad, w.grad, paddle.rand([16])

        for expected, actual in zip(run(False), run(True)):
            self.assertTrue(paddle.equal_all(expected, actual).item())

    def test_early_and_fallback_idempotence_and_inplace_output_safety(self):
        for early in (True, False):
            with self.subTest(early=early):
                hook = _ReplayHook()
                x = paddle.ones([4])
                x.stop_gradient = False
                w = paddle.full_like(x, 2)
                w.stop_gradient = False
                calls = []

                def body(hidden, *, weight):
                    calls.append(paddle.is_grad_enabled())
                    return [hidden * weight, hidden * 3]

                a, b = _recompute_with_replay(hook, body, x, weight=w)
                with paddle.no_grad():
                    a.add_(paddle.ones_like(a))
                    if early:
                        hook.replay_fn()
                        hook.replay_fn()
                    self.assertFalse(paddle.is_grad_enabled())
                    self.assertEqual(calls, [False, True] if early else [False])
                    self.assertEqual(a.mean().item(), 3)
                (a + b).sum().backward()
                hook.replay_fn()
                self.assertEqual(calls, [False, True])
                self.assertEqual(x.grad.mean().item(), 5)
                self.assertEqual(w.grad.mean().item(), 1)

    def test_public_kwargs_and_zero_cycle_gc_disabled(self):
        def run_once(use_hook):
            hook = _ReplayHook() if use_hook else None
            x = paddle.ones([4])
            x.stop_gradient = False
            calls = []

            def body(x, *, hook, owner):
                calls.append((hook, owner))
                return x * paddle.rand(x.shape)

            y = (
                _recompute_with_replay(hook, body, x, hook="user_kw", owner=2)
                if use_hook
                else recompute(body, x, hook="user_kw", owner=2)
            )
            if use_hook:
                hook.replay_fn()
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
        hook = _ReplayHook()
        x = paddle.ones([4])
        x.stop_gradient = False

        def reenter_body(t):
            if paddle.is_grad_enabled():
                with (
                    hook.suspend_fn(),
                    self.assertRaisesRegex(RuntimeError, "already running"),
                ):
                    hook.replay_fn()
            return t * 2

        y = _recompute_with_replay(hook, reenter_body, x)
        hook.replay_fn()
        y.sum().backward()
        self.assertEqual(x.grad.mean().item(), 2)

        # 2. Failed early replay restores caller state and retries on backward.
        x2 = paddle.ones([4])
        x2.stop_gradient = False
        hook2 = _ReplayHook()
        should_fail = True

        def flaky_body(t):
            val = t * paddle.rand(t.shape)
            if should_fail and paddle.is_grad_enabled():
                with hook2.suspend_fn():
                    paddle.rand([5])
                raise ValueError("replay failed")
            return val

        y2 = _recompute_with_replay(hook2, flaky_body, x2)
        with paddle.no_grad():
            with self.assertRaisesRegex(ValueError, "replay failed"):
                hook2.replay_fn()
            self.assertFalse(paddle.is_grad_enabled())
        should_fail = False
        y2.sum().backward()
        self.assertTrue(paddle.equal_all(x2.grad, y2).item())

        # 3. Backward rejects an unfinished (paused) early replay.
        if greenlet is not None:
            parent = getcurrent()
            hook3 = _ReplayHook()
            x3 = paddle.ones([4])
            x3.stop_gradient = False

            def park_body(t):
                if paddle.is_grad_enabled():
                    with hook3.suspend_fn():
                        parent.switch()
                return t * 2

            y3 = _recompute_with_replay(hook3, park_body, x3)
            g = greenlet(hook3.replay_fn)
            g.switch()
            with self.assertRaisesRegex(
                (RuntimeError, OSError), "finish early replay before backward"
            ):
                y3.sum().backward()
            g.switch()

        # 4. Output count change during early replay raises TypeError.
        hook4 = _ReplayHook()
        x4 = paddle.ones([4])
        x4.stop_gradient = False
        second = False

        def changing_outputs(t):
            nonlocal second
            if second:
                return (t * 2, t * 3)
            second = True
            return t * 2

        _ = _recompute_with_replay(hook4, changing_outputs, x4)
        with self.assertRaisesRegex(TypeError, "output count changed"):
            hook4.replay_fn()

        # 5. Calling suspend() outside replay or after ctx expiry raises RuntimeError.
        idle_state = _ReplayState()
        with (
            self.assertRaisesRegex(RuntimeError, "outside an active replay"),
            idle_state.suspend(),
        ):
            pass
        tmp_obj = type("_Tmp", (), {})()
        dead_ref = weakref.ref(tmp_obj)
        del tmp_obj
        with (
            self.assertRaisesRegex(RuntimeError, "outside an active replay"),
            RecomputeFunction._suspend_replay(dead_ref),
        ):
            pass


if __name__ == "__main__":
    unittest.main()
