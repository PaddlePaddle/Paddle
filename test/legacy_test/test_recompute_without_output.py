# Copyright (c) 2021 PaddlePaddle Authors. All Rights Reserved.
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

import contextlib
import contextvars
import random
import unittest
from unittest.mock import patch

try:
    from greenlet import getcurrent, greenlet
except ImportError:
    greenlet = None

import numpy as np

import paddle
from paddle.distributed.fleet.layers.mpu.random import get_rng_state_tracker
from paddle.distributed.fleet.recompute.recompute import (
    _recompute_with_replay,
    _ReplayState,
    recompute,
)


class _Hook:
    def register_replay(self, run_recompute_now, suspend):
        self.run_recompute_now = run_recompute_now
        self.suspend = suspend

    def backward(self):
        return contextlib.nullcontext()


class TestReplayRNGIndex(unittest.TestCase):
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
                hook = _Hook()
                x = paddle.ones([16])
                x.stop_gradient = False

                def body(x):
                    y = x * paddle.rand(x.shape)
                    with self.tracker.rng_state("replay"):
                        return y * paddle.rand(x.shape)

                with self.tracker.rng_state("replay"):
                    y = _recompute_with_replay(hook if early else None, body, x)
                if early:
                    hook.run_recompute_now()
                y.sum().backward()
                self.assertEqual(self.index(), self.home)
                self.assertTrue(paddle.equal_all(x.grad, y).item())

    @unittest.skipIf(greenlet is None, "requires greenlet")
    def test_resume_in_different_caller_scope(self):
        parent = getcurrent()
        state = _ReplayState()
        draws = []

        def replay():
            with state.restore(), self.tracker.rng_state("replay"):
                for _ in range(2):
                    draws.append(paddle.rand([16]))
                    with state.suspend():
                        parent.switch()
                    self.assertEqual(self.index(), self.named)

        task = greenlet(replay)
        task.switch()
        self.assertEqual(self.index(), self.home)
        with self.tracker.rng_state("replay"):
            first = paddle.rand([16])
            task.switch()
            self.assertEqual(self.index(), self.named)
            second = paddle.rand([16])
        task.switch()
        self.assertTrue(task.dead)
        self.assertEqual(self.index(), self.home)
        self.assertEqual(self.tracker.states_["replay"], self.named)
        for a, b in zip(draws, (first, second)):
            self.assertTrue(paddle.equal_all(a, b).item())

    def test_failed_resume_restores_caller_and_can_retry(self):
        state = _ReplayState()
        with (
            self.assertRaisesRegex(RuntimeError, "resume failed"),
            state.restore(),
            self.tracker.rng_state("replay"),
            patch.object(
                paddle.amp,
                "auto_cast",
                side_effect=RuntimeError("resume failed"),
            ),
            state.suspend(),
        ):
            self.assertEqual(self.index(), self.home)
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


class TestRecomputeEarlyReplay(unittest.TestCase):
    def test_forward_context_for_early_and_fallback_replay(self):
        factor = contextvars.ContextVar("factor", default=1)
        for early in (False, True):
            hook = _Hook()
            x = paddle.ones([4])
            x.stop_gradient = False
            token = factor.set(3)
            try:
                y = _recompute_with_replay(hook, lambda t: t * factor.get(), x)
            finally:
                factor.reset(token)
            if early:
                hook.run_recompute_now()
            y.sum().backward()
            self.assertEqual(factor.get(), 1)
            self.assertTrue(paddle.equal_all(x.grad, y).item())

    def test_failed_custom_restore_keeps_caller_rng(self):
        def draw():
            return (
                paddle.rand([4]).numpy().tolist(),
                random.random(),
                np.random.rand(),
            )

        def fail(value):
            if value == "forward":
                raise ValueError("custom restore failed")

        value = "forward"
        state = _ReplayState(True, True, lambda: value, fail)
        value = "caller"
        draw()
        with _ReplayState().restore():
            expected = draw()
        with (
            self.assertRaisesRegex(ValueError, "custom restore failed"),
            state.restore(),
        ):
            self.fail("replay must not run")
        self.assertEqual(draw(), expected)

    def test_default_dtype_across_suspensions(self):
        self.addCleanup(paddle.set_default_dtype, paddle.get_default_dtype())
        for preserve in (False, True):
            with self.subTest(preserve_rng_state=preserve):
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

    def test_default_dtype_on_failed_resume(self):
        self.addCleanup(paddle.set_default_dtype, paddle.get_default_dtype())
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
        hook = _Hook()

        class Window(paddle.autograd.PyLayer):
            @staticmethod
            def forward(ctx, x, early):
                ctx.early = early
                return x * 2

            @staticmethod
            def backward(ctx, grad):
                if ctx.early:
                    replay = greenlet(hook.run_recompute_now)
                    replay.switch()
                    self.assertFalse(replay.dead)
                    self.assertFalse(paddle.is_grad_enabled())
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
                    with hook.suspend():
                        parent.switch()
                return out * paddle.rand(x.shape)

            y = _recompute_with_replay(hook if early else None, body, x)
            Window.apply(y, early).sum().backward()
            self.assertEqual(calls, [False, True])
            self.assertEqual(grad_hooks, [True])
            return y, x.grad, w.grad, paddle.rand([16])

        for expected, actual in zip(run(False), run(True)):
            self.assertTrue(paddle.equal_all(expected, actual).item())

    def test_early_and_fallback(self):
        for early in (True, False):
            with self.subTest(early=early):
                hook = _Hook()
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
                        hook.run_recompute_now()
                        hook.run_recompute_now()
                    self.assertFalse(paddle.is_grad_enabled())
                    self.assertEqual(calls, [False, True] if early else [False])
                    self.assertEqual(a.mean().item(), 3)
                (a + b).sum().backward()
                hook.run_recompute_now()
                self.assertEqual(calls, [False, True])
                self.assertEqual(x.grad.mean().item(), 5)
                self.assertEqual(w.grad.mean().item(), 1)

    def test_public_kwargs_and_rng(self):
        x = paddle.ones([4])
        x.stop_gradient = False
        calls = []

        def body(x, owner):
            calls.append(owner)
            return x * paddle.rand(x.shape)

        y = recompute(body, x, owner=2)
        y.sum().backward()
        self.assertEqual(calls, [2, 2])
        self.assertTrue(paddle.equal_all(x.grad, y).item())

    def test_in_progress_replay_is_not_restarted(self):
        hook = _Hook()
        x = paddle.ones([4])
        x.stop_gradient = False

        def body(x):
            if paddle.is_grad_enabled():
                with (
                    hook.suspend(),
                    self.assertRaisesRegex(RuntimeError, "already running"),
                ):
                    hook.run_recompute_now()
            return x * 2

        y = _recompute_with_replay(hook, body, x)
        hook.run_recompute_now()
        y.sum().backward()
        self.assertEqual(x.grad.mean().item(), 2)

    def test_error_restores_state_and_releases_lock(self):
        x = paddle.ones([4])
        x.stop_gradient = False
        hook = _Hook()
        fail = True

        def body(x):
            value = x * paddle.rand(x.shape)
            if fail and paddle.is_grad_enabled():
                with hook.suspend():
                    paddle.rand([5])
                raise ValueError("replay failed")
            return value

        y = _recompute_with_replay(hook, body, x)
        with paddle.no_grad():
            with self.assertRaisesRegex(ValueError, "replay failed"):
                hook.run_recompute_now()
            self.assertFalse(paddle.is_grad_enabled())
        fail = False
        y.sum().backward()
        self.assertTrue(paddle.equal_all(x.grad, y).item())


if __name__ == "__main__":
    unittest.main()
