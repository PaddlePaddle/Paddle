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
import unittest

from greenlet import getcurrent, greenlet

import paddle
from paddle.distributed.fleet.recompute.recompute import (
    _recompute_with_replay,
    recompute,
)


class _Hook:
    def register_replay(self, run_recompute_now, suspend):
        self.run_recompute_now = run_recompute_now
        self.suspend = suspend

    def backward(self):
        return contextlib.nullcontext()


class TestRecomputeEarlyReplay(unittest.TestCase):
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
