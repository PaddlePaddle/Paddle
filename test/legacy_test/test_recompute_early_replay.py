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


class TestRecomputeEarlyReplay(unittest.TestCase):
    def setUp(self):
        self.tracker = get_rng_state_tracker()
        self.home = self._idx()
        self.addCleanup(paddle.set_rng_state, paddle.get_rng_state())
        self.addCleanup(
            paddle.incubate.set_rng_state, self.home, use_index=True
        )
        self.addCleanup(self.tracker.states_.pop, "replay", None)
        self.addCleanup(self.tracker.seeds_.discard, 10137)
        self.tracker.add("replay", 10137)
        self.named = self.tracker.states_["replay"]

    def tearDown(self):
        custom_state_manager.custom_get_state_func = None
        custom_state_manager.custom_set_state_func = None

    @staticmethod
    def _idx():
        return paddle.incubate.get_rng_state(use_index=True)

    @staticmethod
    def _ones(n=4):
        t = paddle.ones([n])
        t.stop_gradient = False
        return t

    def _expect_cm_err(self, cm, exc, msg=""):
        with self.assertRaisesRegex(exc, msg), cm:
            pass

    def test_named_rng_and_no_preserve(self):
        for early in (False, True):
            h, x = RecomputeHandle(), self._ones(16)

            def body(t):
                y = t * paddle.rand(t.shape)
                with self.tracker.rng_state("replay"):
                    return y * paddle.rand(t.shape)

            with self.tracker.rng_state("replay"):
                y = h.recompute(body, x) if early else recompute(body, x)
            if early:
                self.assertTrue(h.is_bound and not h.is_replayed)
                h.replay()
                self.assertTrue(h.is_replayed)
            y.sum().backward()
            self.assertEqual(self._idx(), self.home)
            self.assertTrue(paddle.equal_all(x.grad, y).item())

        with self.tracker.rng_state("replay"):
            st = RecomputeState(preserve_rng_state=False)
        with st.restore(), st.pause():
            self.assertEqual(self._idx(), self.home)
        self.assertEqual(self._idx(), self.home)

    @unittest.skipIf(greenlet is None, "requires greenlet")
    def test_greenlet_pause_isolation_and_chaining(self):
        parent, tok, st, draws = getcurrent(), object(), RecomputeState(), []

        def replay():
            with st.restore(tok), self.tracker.rng_state("replay"):
                for _ in range(2):
                    self.assertTrue(st.is_active and is_in_recompute())
                    self.assertEqual(current_recompute_segment_id(), id(tok))
                    draws.append(paddle.rand([16]))
                    with st.pause():
                        parent.switch()
                    self.assertEqual(self._idx(), self.named)

        task = greenlet(replay)
        task.switch()
        self.assertTrue(st.is_active and not is_in_recompute())
        self.assertIsNone(current_recompute_segment_id())
        self.assertEqual(self._idx(), self.home)
        with self.tracker.rng_state("replay"):
            d0 = paddle.rand([16])
            task.switch()
            self.assertFalse(is_in_recompute())
            self.assertEqual(self._idx(), self.named)
            d1 = paddle.rand([16])
        task.switch()
        self.assertTrue(task.dead and not st.is_active)
        self.assertEqual(self._idx(), self.home)
        self.assertTrue(paddle.equal_all(draws[0], d0).item())
        self.assertTrue(paddle.equal_all(draws[1], d1).item())

        active = [None]

        class _Comm(paddle.autograd.PyLayer):
            @staticmethod
            def forward(ctx, t):
                return t * 2.0

            @staticmethod
            def backward(ctx, dy):
                for _ in range(2):
                    if active[0] is not None and not active[0].dead:
                        active[0].switch()
                    paddle.rand([11])
                return dy * 2.0

        def run_chain(early):
            paddle.seed(2026)
            tensors = [paddle.randn([16]) for _ in range(3)]
            for t in tensors:
                t.stop_gradient = False
            x, w0, w1 = tensors
            h0 = RecomputeHandle() if early else None

            def l0(t):
                out = t * w0 * paddle.rand(t.shape)
                if early and paddle.is_grad_enabled():
                    with h0.pause():
                        parent.switch()
                return out * paddle.rand(t.shape)

            a0 = h0.recompute(l0, x) if early else recompute(l0, x)
            a1 = recompute(
                lambda t: _Comm.apply(t * w1 * paddle.rand(t.shape)), a0
            )
            if early:

                def _on_a1(_g):
                    active[0] = greenlet(h0.replay)

                a1.register_hook(_on_a1)
            a1.sum().backward()
            return a1, x.grad, w0.grad, w1.grad, paddle.rand([16])

        for ref, act in zip(run_chain(False), run_chain(True)):
            self.assertTrue(paddle.equal_all(ref, act).item())

    def test_thread_pause_dtype_and_failed_resume(self):
        h = RecomputeHandle()
        ready, resume, seen = threading.Event(), threading.Event(), []

        def body(t):
            y = t * paddle.rand(t.shape)
            if paddle.is_grad_enabled():
                with paddle.no_grad():
                    with h.pause():
                        ready.set()
                        resume.wait()
                    seen.append(paddle.is_grad_enabled())
            return y * 3

        x = self._ones(8)
        y = h.recompute(body, x)
        th = threading.Thread(target=h.replay)
        th.start()
        self.assertTrue(ready.wait(timeout=5) and h.is_active)
        paddle.rand([4])
        resume.set()
        th.join(timeout=5)
        self.assertEqual(seen, [False])
        y.sum().backward()
        self.assertTrue(paddle.equal_all(x.grad, y).item())

        self.addCleanup(paddle.set_default_dtype, paddle.get_default_dtype())
        for preserve in (False, True):
            paddle.set_default_dtype("float32")
            st = RecomputeState(preserve_rng_state=preserve)
            with st.restore():
                paddle.set_default_dtype("float64")
                with st.pause():
                    self.assertEqual(paddle.get_default_dtype(), "float32")
                    paddle.set_default_dtype("float16")
                self.assertEqual(paddle.get_default_dtype(), "float64")
            self.assertEqual(paddle.get_default_dtype(), "float16")

        paddle.set_default_dtype("float32")
        st = RecomputeState()
        with (
            self.assertRaisesRegex(RuntimeError, "fail"),
            st.restore(object()),
            self.tracker.rng_state("replay"),
            patch.object(
                paddle.amp, "auto_cast", side_effect=RuntimeError("fail")
            ),
            st.pause(),
        ):
            paddle.set_default_dtype("float16")
        self.assertFalse(st.is_active or is_in_recompute())
        self.assertIsNone(current_recompute_segment_id())
        self.assertEqual(paddle.get_default_dtype(), "float16")
        self.assertEqual(self.tracker.states_["replay"], self.named)
        with self.tracker.rng_state("replay"), st.restore():
            self.assertEqual(self._idx(), self.home)

    def test_compat_contextvars_idempotence_and_gc_disabled(self):
        x, w = paddle.randn([4, 8]), paddle.randn([8, 8])
        x.stop_gradient = w.stop_gradient = False
        leaves, spec = _rc_flatten((x, w), {})
        out = RecomputeFunction.apply(
            paddle.matmul, True, True, [], False, None, None, spec, *leaves
        )
        out.sum().backward()
        self.assertIsNotNone(x.grad)

        cv = contextvars.ContextVar("cv", default=1)
        for early in (False, True):
            h, t = RecomputeHandle(), self._ones()
            tok = cv.set(3)
            y = h.recompute(lambda z: z * cv.get(), t)
            cv.reset(tok)
            if early:
                h.replay()
            y.sum().backward()
            self.assertTrue(paddle.equal_all(t.grad, y).item())

        seen, t = [], self._ones()
        out = recompute(lambda z: (seen.append(cv.get()), z * 2)[1], t)
        tok = cv.set(5)
        out.sum().backward()
        cv.reset(tok)
        self.assertEqual(seen, [1, 5])

        h, t, wt, calls = RecomputeHandle(), self._ones(), self._ones() * 2, []
        wt.stop_gradient = False

        def pair_fn(z, *, weight):
            calls.append(paddle.is_grad_enabled())
            return [z * weight, z * 3]

        a, b = h.recompute(pair_fn, t, weight=wt)
        with paddle.no_grad():
            a.add_(paddle.ones_like(a))
            h.replay()
            h.replay()
        (a + b).sum().backward()
        h.replay()
        self.assertEqual((calls, t.grad.mean().item()), ([False, True], 5.0))

        def check_gc(use_h):
            inp = self._ones()

            def fn_kw(z, *, handle):
                return z * paddle.rand(z.shape)

            res = (
                RecomputeHandle().recompute(fn_kw, inp, handle="kw")
                if use_h
                else recompute(fn_kw, inp, handle="kw")
            )
            res.sum().backward()
            return weakref.ref(inp)

        was_gc = gc.isenabled()
        gc.disable()
        try:
            self.assertIsNone(check_gc(False)())
            self.assertIsNone(check_gc(True)())
        finally:
            if was_gc:
                gc.enable()

    def test_custom_state_guards_and_error_recovery(self):
        stash, seen = None, []

        def set_s(v):
            nonlocal stash
            stash = v

        custom_state_manager.set_custom_get_state_func(lambda: stash)
        with self.assertRaisesRegex(TypeError, "together"):
            recompute(lambda z: z * 2, self._ones())
        custom_state_manager.set_custom_set_state_func(set_s)
        y = recompute(lambda z: (seen.append(stash), z * 2)[1], self._ones())
        stash = 99
        y.sum().backward()
        self.assertEqual((seen, stash), ([None, None], 99))
        custom_state_manager.custom_get_state_func = None
        custom_state_manager.custom_set_state_func = None

        tr, rs = self.tracker.get_states_tracker(), paddle.get_rng_state()
        for kw in ({"custom_state": "x"}, {"custom_get_state_func": int}):
            self._expect_cm_err(
                switch_rng_state_tracker(rs, tr, None, None, **kw), TypeError
            )
        with self.assertRaises(TypeError):
            RecomputeState(custom_get_state_func=int)

        def fail_fwd(v):
            if v == "fwd":
                raise ValueError("bad")

        def draw():
            return (
                float(paddle.rand([1]).item()),
                random.random(),
                np.random.rand(),
            )

        sv = "fwd"
        bad = RecomputeState(
            custom_get_state_func=lambda: sv, custom_set_state_func=fail_fwd
        )
        sv = "caller"
        draw()
        with RecomputeState().restore():
            exp = draw()
        self._expect_cm_err(bad.restore(), ValueError, "bad")
        self.assertEqual(draw(), exp)

        x, frozen = self._ones(), paddle.ones([4])
        h_ng, h_fr = RecomputeHandle(), RecomputeHandle()
        with paddle.no_grad():
            _ = h_ng.recompute(lambda z: z + 1, x)
        _ = h_fr.recompute(lambda z: z + 1, frozen)
        self.assertFalse(h_ng.is_bound or h_fr.is_bound)
        h_ng.replay()
        with self.assertRaises(ValueError):
            RecomputeHandle().recompute(lambda z: z * 2, x, use_reentrant=False)
        hb = RecomputeHandle()
        _kb = hb.recompute(lambda z: z * 2, x)
        with self.assertRaisesRegex(RuntimeError, "already bound"):
            hb.recompute(lambda z: z * 2, x)

        hr = RecomputeHandle()

        def reenter(t):
            if paddle.is_grad_enabled():
                with hr.pause():
                    self.assertRaisesRegex(
                        RuntimeError, "already running", hr.replay
                    )
            return t * 2

        yr = hr.recompute(reenter, self._ones())
        hr.replay()
        yr.sum().backward()

        st = RecomputeState()
        with st.restore(), st.pause():
            self._expect_cm_err(st.restore(), RuntimeError, "already running")

        fail_now, hf, xf = True, RecomputeHandle(), self._ones()

        def flaky(t):
            v = t * paddle.rand(t.shape)
            if fail_now and paddle.is_grad_enabled():
                with hf.pause():
                    paddle.rand([3])
                raise ValueError("boom")
            return v

        yf = hf.recompute(flaky, xf)
        with paddle.no_grad(), self.assertRaisesRegex(ValueError, "boom"):
            hf.replay()
        fail_now = False
        yf.sum().backward()
        self.assertTrue(paddle.equal_all(xf.grad, yf).item())

        if greenlet is not None:
            parent, hp = getcurrent(), RecomputeHandle()

            def park(t):
                if paddle.is_grad_enabled():
                    with hp.pause():
                        parent.switch()
                return t * 2

            yp = hp.recompute(park, self._ones())
            g = greenlet(hp.replay)
            g.switch()
            with self.assertRaisesRegex(
                (RuntimeError, OSError), "finish early replay"
            ):
                yp.sum().backward()
            g.switch()

        sec, hc = False, RecomputeHandle()

        def chg(t):
            nonlocal sec
            res = (t * 2, t * 3) if sec else t * 2
            sec = True
            return res

        _kc = hc.recompute(chg, self._ones())
        with self.assertRaisesRegex(TypeError, "output count changed"):
            hc.replay()
        del _kb, _kc

        for obj in (RecomputeState(), RecomputeHandle()):
            self._expect_cm_err(
                obj.pause(), RuntimeError, "outside an active replay"
            )


if __name__ == "__main__":
    unittest.main()
