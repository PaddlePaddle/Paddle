# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

import unittest

import paddle

try:
    from paddle.distributed.fleet.recompute.recompute import (
        RecomputeFunction,
        _rc_flatten,
    )
except ImportError:
    raise unittest.SkipTest("requires the Paddle early-replay primitive")


class _ReplayOwner:
    ctx = None
    outputs = None


class TestRecomputeEarlyReplay(unittest.TestCase):
    def _run(self, early_replay):
        paddle.seed(2026)
        weight = paddle.randn([4, 4])
        weight.stop_gradient = True
        value = paddle.randn([2, 4])
        value.stop_gradient = False
        calls = []
        owner = _ReplayOwner()

        def body(hidden):
            calls.append(paddle.is_grad_enabled())
            return paddle.tanh(hidden @ weight)

        leaves, spec = _rc_flatten((value,), {})
        output = RecomputeFunction.apply(
            body,
            True,
            True,
            [],
            lambda x=None: None,
            lambda x=None: None,
            owner,
            spec,
            *leaves,
        )
        owner.outputs = (output,)
        owner.ctx.share_grad_holder = False
        self.assertEqual(calls, [False])
        self.assertIsNotNone(owner.ctx)
        if early_replay:
            tracer = paddle.base.framework._dygraph_tracer()
            with paddle.no_grad():
                previous_has_grad = tracer._has_grad
                RecomputeFunction._recompute_forward(owner.ctx)
                self.assertEqual(tracer._has_grad, previous_has_grad)
            self.assertEqual(calls, [False, True])
        output.sum().backward()
        self.assertEqual(calls, [False, True])
        self.assertIsNotNone(value.grad)
        return output.detach(), value.grad.detach()

    def test_early_replay_is_consumed_by_backward(self):
        early_output, early_grad = self._run(True)
        fallback_output, fallback_grad = self._run(False)
        self.assertTrue(paddle.equal_all(early_output, fallback_output).item())
        self.assertTrue(paddle.equal_all(early_grad, fallback_grad).item())

    def test_backward_fallback_replays_without_a_hook(self):
        paddle.seed(2026)
        value = paddle.randn([2, 4])
        value.stop_gradient = False
        calls = []
        owner = _ReplayOwner()

        def body(hidden, scale=2.0):
            calls.append(paddle.is_grad_enabled())
            return hidden * scale

        leaves, spec = _rc_flatten((value,), {"scale": 3.0})
        output = RecomputeFunction.apply(
            body,
            True,
            True,
            [],
            lambda x=None: None,
            lambda x=None: None,
            owner,
            spec,
            *leaves,
        )
        owner.outputs = (output,)
        owner.ctx.share_grad_holder = False
        output.sum().backward()
        self.assertEqual(calls, [False, True])
        self.assertTrue(
            paddle.equal_all(value.grad, paddle.full_like(value, 3.0)).item()
        )


if __name__ == "__main__":
    unittest.main()
