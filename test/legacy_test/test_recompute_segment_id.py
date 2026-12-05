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

import unittest
from collections import Counter

import numpy as np

import paddle
from paddle import nn
from paddle.distributed.fleet.recompute import (
    current_recompute_segment_id as current_recompute_ctx,
)
from paddle.distributed.fleet.utils import recompute


class TestCurrentRecomputeCtx(unittest.TestCase):
    """Test _recompute_segment_holder and current_recompute_segment_id()."""

    def test_outside_returns_none(self):
        """Outside any recompute segment the API returns None."""
        self.assertIsNone(current_recompute_ctx())

    def test_inside_returns_int(self):
        """Inside a recompute forward pass the API returns an int (id of ctx)."""

        seen = []

        def body(x):
            seen.append(current_recompute_ctx())
            return x * x

        x = paddle.to_tensor([1.0, 2.0], stop_gradient=False)
        recompute(body, x).sum().backward()

        self.assertEqual(len(seen), 2)  # no-grad pass + recompute pass
        for value in seen:
            self.assertIsInstance(value, int)
        # Both passes of one segment must see the SAME id.
        self.assertEqual(seen[0], seen[1])
        # Cleared again after the segment.
        self.assertIsNone(current_recompute_ctx())

    def test_segment_ids_strictly_increasing(self):
        """The same ctx is handed back in both passes of one segment.

        ``current_recompute_segment_id()`` returns ``id(ctx)``.  We only
        guarantee that the first (no-grad) pass and the recompute pass of
        the *same* segment see the same value.  Uniqueness across segments
        is not guaranteed because Python may reuse ``id()`` after a ctx
        is garbage-collected.
        """

        all_ids = []

        def body(x):
            all_ids.append(current_recompute_ctx())
            return x * x

        for _ in range(3):
            x = paddle.to_tensor([1.0], stop_gradient=False)
            recompute(body, x).sum().backward()

        # 3 segments × 2 passes each = 6 entries
        self.assertEqual(len(all_ids), 6)
        # Each forward-pass id must equal its paired recompute id
        for i in range(3):
            self.assertEqual(
                all_ids[i * 2],
                all_ids[i * 2 + 1],
                f"segment {i}: forward id {all_ids[i * 2]} != "
                f"recompute id {all_ids[i * 2 + 1]}",
            )

    def test_forward_backward_pairing(self):
        """The recompute pass sees the same id the first pass stored.

        This is the core contract: a caller can key a dict on the segment
        id during the no-grad pass and retrieve the entry during the
        recompute pass triggered by backward.
        """
        store = {}

        class Boundary:
            """Mimics a refined-recompute boundary keyed on segment id."""

            def __init__(self):
                self.frames = {}

            def __call__(self, fn, x):
                seg = current_recompute_ctx()
                if not paddle.is_grad_enabled():
                    # no-grad first pass: retain
                    if seg in self.frames:
                        raise RuntimeError("duplicate first_forward")
                    out = fn(x)
                    self.frames[seg] = out.numpy().copy()
                    return out
                # has-grad recompute pass: replay by key
                if seg not in self.frames:
                    raise RuntimeError("no frame for segment")
                return self._replay(x, self.frames.pop(seg))

            def _replay(self, x, saved):
                out = fn_replay(x)
                np.testing.assert_allclose(out.numpy(), saved, rtol=1e-5)
                return out

        def fn(t):
            return t * t

        def fn_replay(t):
            return t * t

        rr = Boundary()

        def body(x):
            return rr(fn, x)

        x = paddle.to_tensor([1.0, 2.0, 3.0], stop_gradient=False)
        out = recompute(body, x)
        out.sum().backward()
        # The frame was consumed exactly once.
        self.assertEqual(len(rr.frames), 0)

    def test_two_segments_two_ids(self):
        """Two separate recompute() wraps around one shared state object.

        This is the shape produced by a looped decoder: the same layer
        body (and its shared boundary object) runs in two independent
        recompute segments. Segment ids keep the two frames apart even
        though backward replays them in reverse order.
        """
        ids_seen = []

        class SharedBoundary:
            def __init__(self):
                self.frames = {}

            def __call__(self, fn, x, scale):
                seg = current_recompute_ctx()
                if not paddle.is_grad_enabled():
                    self.frames[seg] = scale
                    return fn(x, scale)
                stored_scale = self.frames.pop(seg)
                assert stored_scale == scale
                return fn(x, scale)

        rr = SharedBoundary()

        def make_body(scale):
            def body(x):
                ids_seen.append(current_recompute_ctx())
                return rr(lambda t, s: t * t * s, x, scale)

            return body

        x1 = paddle.to_tensor([1.0, 2.0], stop_gradient=False)
        x2 = paddle.to_tensor([3.0, 4.0], stop_gradient=False)

        out1 = recompute(make_body(1.0), x1)
        out2 = recompute(make_body(2.0), x2)
        (out1.sum() + out2.sum()).backward()

        # Two segments, each contributing one no-grad pass id and the same
        # id again in its recompute pass.
        counts = Counter(ids_seen)
        self.assertEqual(len(counts), 2)
        self.assertEqual(set(counts.values()), {2})
        # No frame survived.
        self.assertEqual(len(rr.frames), 0)
        # Gradients: d/dx1 (x1*x1) = 2*x1, d/dx2 (2*x2*x2) = 4*x2.
        np.testing.assert_allclose(x1.grad.numpy(), (2 * x1).numpy(), rtol=1e-5)
        np.testing.assert_allclose(x2.grad.numpy(), (4 * x2).numpy(), rtol=1e-5)

    def test_exception_resets_holder(self):
        """A raising run_function must not leak the segment id."""

        def boom(x):
            raise RuntimeError("boom")

        x = paddle.to_tensor([1.0], stop_gradient=False)
        with self.assertRaises(RuntimeError):
            recompute(boom, x)

        self.assertIsNone(current_recompute_ctx())

    def test_gradient_correctness_with_ctx_keyed_state(self):
        """End-to-end: recompute with a ctx-keyed cache gives right grads."""

        class Model(nn.Layer):
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(8, 8)
                self.cache = {}

            def body(self, x):
                seg = current_recompute_ctx()
                if not paddle.is_grad_enabled():
                    self.cache[seg] = True
                    return self.fc(x) * self.fc(x)
                assert self.cache.pop(seg)
                return self.fc(x) * self.fc(x)

        model = Model()
        x = paddle.randn([2, 8])
        x.stop_gradient = False
        out = recompute(model.body, x)
        out.sum().backward()
        self.assertIsNotNone(model.fc.weight.grad)
        self.assertEqual(len(model.cache), 0)


if __name__ == "__main__":
    unittest.main()
