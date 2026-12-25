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
    RecomputeHandle,
    RecomputeState,
    current_recompute_segment_id,
    custom_state_manager,
    is_in_recompute,
    recompute,
)
from paddle.distributed.fleet.recompute.recompute import (
    RecomputeFunction,
    _rc_flatten,
    switch_rng_state_tracker,
)


class TestRecomputeStateIsolation(unittest.TestCase):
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
                handle = RecomputeHandle()
                x = paddle.ones([16])
                x.stop_gradient = False

                def body(x):
                    y = x * paddle.rand(x.shape)
                    with self.tracker.rng_state("replay"):
                        return y * paddle.rand(x.shape)

                with self.tracker.rng_state("replay"):
                    y = (
                        handle.recompute(body, x)
                        if early
                        else recompute(body, x)
                    )
                if early:
                    self.assertTrue(handle.is_bound)
                    self.assertFalse(handle.is_replayed)
                    handle.replay()
                    self.assertTrue(handle.is_replayed)
                y.sum().backward()
                self.assertEqual(self.index(), self.home)
                self.assertTrue(paddle.equal_all(x.grad, y).item())

    @unittest.skipIf(greenlet is None, "requires greenlet")
    def test_resume_in_different_caller_scope_and_segment_isolation(self):
        parent = getcurrent()
        token_obj = object()
        state = RecomputeState()
        draws = []

        def replay():
            with (
                state.restore(token_obj),
                self.tracker.rng_state("replay"),
            ):
                for _ in range(2):
                    self.assertTrue(state.is_active)
                    self.assertTrue(is_in_recompute())
                    self.assertEqual(
                        current_recompute_segment_id(), id(token_obj)
                    )
                    draws.append(paddle.rand([16]))
                    with state.pause():
                        parent.switch()
                    self.assertEqual(self.index(), self.named)
                    self.assertTrue(is_in_recompute())
                    self.assertEqual(
                        current_recompute_segment_id(), id(token_obj)
                    )

        task = greenlet(replay)
        task.switch()
        # While paused on the same OS thread, recompute markers must NOT leak.
        self.assertTrue(state.is_active)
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
        self.assertFalse(state.is_active)
        self.assertFalse(is_in_recompute())
        self.assertEqual(self.index(), self.home)
        self.assertEqual(self.tracker.states_["replay"], self.named)
        for a, b in zip(draws, (first, second)):
            self.assertTrue(paddle.equal_all(a, b).item())

    def test_worker_thread_pause_and_resume_preserves_local_no_grad(self):
        handle = RecomputeHandle()
        ready = threading.Event()
        resume = threading.Event()
        observed = []

        def body(x):
            y = x * paddle.rand(x.shape)
            if paddle.is_grad_enabled():
                with paddle.no_grad():
                    with handle.pause():
                        ready.set()
                        resume.wait()
                    observed.append(paddle.is_grad_enabled())
            return y * 3

        paddle.seed(1234)
        x = paddle.ones([8])
        x.stop_gradient = False
        y = handle.recompute(body, x)

        worker = threading.Thread(target=handle.replay)
        worker.start()
        self.assertTrue(ready.wait(timeout=5))
        self.assertTrue(handle.is_active)
        paddle.rand([4])
        resume.set()
        worker.join(timeout=5)

        self.assertFalse(handle.is_active)
        self.assertTrue(handle.is_replayed)
        self.assertEqual(observed, [False])
        y.sum().backward()
        self.assertTrue(paddle.equal_all(x.grad, y).item())

    def test_failed_resume_restores_caller_and_can_retry(self):
        state = RecomputeState()
        with (
            self.assertRaisesRegex(RuntimeError, "resume failed"),
            state.restore(object()),
            self.tracker.rng_state("replay"),
            patch.object(
                paddle.amp,
                "auto_cast",
                side_effect=RuntimeError("resume failed"),
            ),
            state.pause(),
        ):
            self.assertEqual(self.index(), self.home)
        self.assertFalse(state.is_active)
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
            state = RecomputeState(preserve_rng_state=False)
        with state.restore():
            self.assertEqual(self.index(), self.home)
            with state.pause():
                self.assertEqual(self.index(), self.home)
        self.assertEqual(self.index(), self.home)


class TestRecomputeHandleAndCompatibility(unittest.TestCase):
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

    def test_forward_context_for_handle_vs_ordinary_recompute(self):
        factor = contextvars.ContextVar("factor", default=1)
        for early in (False, True):
            handle = RecomputeHandle()
            x = paddle.ones([4])
            x.stop_gradient = False
            token = factor.set(3)
            try:
                y = handle.recompute(lambda t: t * factor.get(), x)
            finally:
                factor.reset(token)
            if early:
                handle.replay()
            y.sum().backward()
            self.assertEqual(factor.get(), 1)
            self.assertTrue(paddle.equal_all(x.grad, y).item())

        # Ordinary recompute keeps legacy backward ContextVar visibility.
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

    def test_handle_unbound_under_no_grad_or_frozen_and_rejects_non_reentrant(
        self,
    ):
        x = paddle.ones([4])
        x.stop_gradient = False
        frozen = paddle.ones([4])

        h1 = RecomputeHandle()
        with paddle.no_grad():
            _ = h1.recompute(lambda z: z + 1, x)
        self.assertFalse(h1.is_bound)
        h1.replay()  # Safe no-op

        h2 = RecomputeHandle()
        _ = h2.recompute(lambda z: z + 1, frozen)
        self.assertFalse(h2.is_bound)
        h2.replay()  # Safe no-op

        h3 = RecomputeHandle()
        with self.assertRaisesRegex(ValueError, "use_reentrant=True"):
            h3.recompute(lambda z: z * 2, x, use_reentrant=False)

        # Bound handle cannot be reused on a second segment.
        h4 = RecomputeHandle()
        _ = h4.recompute(lambda z: z * 2, x)
        with self.assertRaisesRegex(RuntimeError, "already bound"):
            h4.recompute(lambda z: z * 2, x)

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
        bad_state = RecomputeState(
            True,
            True,
            custom_get_state_func=lambda: state_val,
            custom_set_state_func=fail_on_forward,
        )
        state_val = "caller"
        draw()
        ref_state = RecomputeState()
        with ref_state.restore():
            expected = draw()
        with (
            self.assertRaisesRegex(ValueError, "custom restore failed"),
            bad_state.restore(),
        ):
            self.fail("replay must not run")
        self.assertEqual(draw(), expected)

    def test_default_dtype_across_pauses_and_failed_resume(self):
        self.addCleanup(paddle.set_default_dtype, paddle.get_default_dtype())
        for preserve in (False, True):
            with self.subTest(preserve_rng=preserve):
                paddle.set_default_dtype("float32")
                state = RecomputeState(preserve_rng_state=preserve)
                with state.restore():
                    paddle.set_default_dtype("float64")
                    with state.pause():
                        self.assertEqual(paddle.ones([1]).dtype, paddle.float32)
                        paddle.set_default_dtype("float16")
                    self.assertEqual(paddle.ones([1]).dtype, paddle.float64)
                    paddle.set_default_dtype("float32")
                    with state.pause():
                        self.assertEqual(paddle.ones([1]).dtype, paddle.float16)
                        paddle.set_default_dtype("float64")
                    self.assertEqual(paddle.ones([1]).dtype, paddle.float32)
                self.assertEqual(paddle.get_default_dtype(), "float64")
                with state.restore():
                    self.assertEqual(paddle.get_default_dtype(), "float32")
                self.assertEqual(paddle.get_default_dtype(), "float64")

        paddle.set_default_dtype("float32")
        state = RecomputeState()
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
                state.pause(),
            ):
                paddle.set_default_dtype("float16")
        self.assertEqual(paddle.get_default_dtype(), "float16")

    @unittest.skipIf(greenlet is None, "requires greenlet")
    def test_upper_layer_greenlet_chaining_with_output_grad_hooks(self):
        """Demonstrate PaddleFleet-owned greenlet + tensor grad-hook chaining without any hook in Paddle."""
        parent = getcurrent()
        active_prev = [None]

        class _FleetCoroDriver:
            def __init__(self, handle: RecomputeHandle, prev=None):
                self.handle = handle
                self.prev = prev
                self._coro = None
                self._finish = False

            def maybe_pause(self):
                if self._coro is not None and not self._finish:
                    with self.handle.pause():
                        parent.switch()

            def step(self, finish=False):
                if self.handle.is_replayed:
                    return
                self._finish = finish
                if self._coro is None:
                    if finish:
                        self.handle.replay()
                        return
                    self._coro = greenlet(self.handle.replay)
                self._coro.switch()

        class _CommOp(paddle.autograd.PyLayer):
            @staticmethod
            def forward(ctx, t):
                return t * 2.0

            @staticmethod
            def backward(ctx, dy):
                prev_drv = active_prev[0]
                if prev_drv is not None:
                    prev_drv.step(finish=False)
                paddle.rand([19])
                if prev_drv is not None:
                    prev_drv.step(finish=False)
                return dy * 2.0

        def run_pipeline(use_early: bool):
            paddle.seed(2026)
            x = paddle.randn([16])
            w0 = paddle.randn([16])
            w1 = paddle.randn([16])
            for t in (x, w0, w1):
                t.stop_gradient = False

            h0 = RecomputeHandle() if use_early else None
            h1 = RecomputeHandle() if use_early else None
            d0 = _FleetCoroDriver(h0) if use_early else None
            d1 = _FleetCoroDriver(h1, prev=d0) if use_early else None

            def layer0(inp):
                out = inp * w0 * paddle.rand(inp.shape)
                if d0 is not None and paddle.is_grad_enabled():
                    d0.maybe_pause()
                return out * paddle.rand(inp.shape)

            def layer1(inp):
                return _CommOp.apply(inp * w1 * paddle.rand(inp.shape))

            if use_early:
                a0 = h0.recompute(layer0, x)
                a1 = h1.recompute(layer1, a0)

                # Tensor grad hooks fire in C++ GradNodePyLayer BEFORE RecomputeFunction.backward!
                def _on_a1_grad(_grad):
                    d1.step(finish=True)
                    active_prev[0] = d0

                def _on_a0_grad(_grad):
                    d0.step(finish=True)
                    active_prev[0] = None

                a1.register_hook(_on_a1_grad)
                a0.register_hook(_on_a0_grad)
            else:
                a0 = recompute(layer0, x)
                a1 = recompute(layer1, a0)

            a1.sum().backward()
            return a1, x.grad, w0.grad, w1.grad, paddle.rand([16])

        for expected, actual in zip(run_pipeline(False), run_pipeline(True)):
            self.assertTrue(paddle.equal_all(expected, actual).item())

    def test_early_and_fallback_idempotence_and_inplace_output_safety(self):
        for early in (True, False):
            with self.subTest(early=early):
                handle = RecomputeHandle()
                x = paddle.ones([4])
                x.stop_gradient = False
                w = paddle.full_like(x, 2)
                w.stop_gradient = False
                calls = []

                def body(hidden, *, weight):
                    calls.append(paddle.is_grad_enabled())
                    return [hidden * weight, hidden * 3]

                a, b = handle.recompute(body, x, weight=w)
                with paddle.no_grad():
                    a.add_(paddle.ones_like(a))
                    if early:
                        handle.replay()
                        handle.replay()  # Idempotent
                    self.assertFalse(paddle.is_grad_enabled())
                    self.assertEqual(calls, [False, True] if early else [False])
                    self.assertEqual(a.mean().item(), 3)
                (a + b).sum().backward()
                handle.replay()  # Late call after backward is a safe no-op
                self.assertEqual(calls, [False, True])
                self.assertEqual(x.grad.mean().item(), 5)
                self.assertEqual(w.grad.mean().item(), 1)

    def test_public_kwargs_and_zero_cycle_gc_disabled(self):
        def run_once(use_handle):
            handle = RecomputeHandle() if use_handle else None
            x = paddle.ones([4])
            x.stop_gradient = False
            calls = []

            def body(x, *, handle, owner):
                calls.append((handle, owner))
                return x * paddle.rand(x.shape)

            y = (
                handle.recompute(body, x, handle="user_kw", owner=2)
                if use_handle
                else recompute(body, x, handle="user_kw", owner=2)
            )
            if use_handle:
                handle.replay()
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
        h1 = RecomputeHandle()
        x = paddle.ones([4])
        x.stop_gradient = False

        def reenter_body(t):
            if paddle.is_grad_enabled():
                with (
                    h1.pause(),
                    self.assertRaisesRegex(RuntimeError, "already running"),
                ):
                    h1.replay()
            return t * 2

        y = h1.recompute(reenter_body, x)
        h1.replay()
        y.sum().backward()
        self.assertEqual(x.grad.mean().item(), 2)

        # 2. Re-entering direct RecomputeState.restore() while paused is also rejected.
        st = RecomputeState()
        with (
            st.restore(),
            st.pause(),
            self.assertRaisesRegex(RuntimeError, "already running"),
            st.restore(),
        ):
            pass

        # 3. Failed early replay restores caller state and retries on backward.
        x2 = paddle.ones([4])
        x2.stop_gradient = False
        h2 = RecomputeHandle()
        should_fail = True

        def flaky_body(t):
            val = t * paddle.rand(t.shape)
            if should_fail and paddle.is_grad_enabled():
                with h2.pause():
                    paddle.rand([5])
                raise ValueError("replay failed")
            return val

        y2 = h2.recompute(flaky_body, x2)
        with paddle.no_grad():
            with self.assertRaisesRegex(ValueError, "replay failed"):
                h2.replay()
            self.assertFalse(paddle.is_grad_enabled())
        should_fail = False
        y2.sum().backward()
        self.assertTrue(paddle.equal_all(x2.grad, y2).item())

        # 4. Backward rejects an unfinished (paused) early replay.
        if greenlet is not None:
            parent = getcurrent()
            h3 = RecomputeHandle()
            x3 = paddle.ones([4])
            x3.stop_gradient = False

            def park_body(t):
                if paddle.is_grad_enabled():
                    with h3.pause():
                        parent.switch()
                return t * 2

            y3 = h3.recompute(park_body, x3)
            g = greenlet(h3.replay)
            g.switch()
            with self.assertRaisesRegex(
                (RuntimeError, OSError), "finish early replay before backward"
            ):
                y3.sum().backward()
            g.switch()

        # 5. Output count change during early replay raises TypeError.
        h4 = RecomputeHandle()
        x4 = paddle.ones([4])
        x4.stop_gradient = False
        second = False

        def changing_outputs(t):
            nonlocal second
            if second:
                return (t * 2, t * 3)
            second = True
            return t * 2

        _ = h4.recompute(changing_outputs, x4)
        with self.assertRaisesRegex(TypeError, "output count changed"):
            h4.replay()

        # 6. Calling pause() outside active replay or on unbound handle raises RuntimeError.
        idle_state = RecomputeState()
        with (
            self.assertRaisesRegex(RuntimeError, "outside an active replay"),
            idle_state.pause(),
        ):
            pass
        unbound_handle = RecomputeHandle()
        with (
            self.assertRaisesRegex(RuntimeError, "outside an active replay"),
            unbound_handle.pause(),
        ):
            pass


if __name__ == "__main__":
    unittest.main()
