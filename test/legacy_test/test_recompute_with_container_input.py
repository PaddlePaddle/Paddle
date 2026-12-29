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

"""Recompute parameter-scan regression: containers in the segment call.

``recompute`` (reentrant) does NOT flatten nested containers by default: a
dict / dataclass / list / tuple / namedtuple is kept by reference as a constant
slot (preserving object identity across replay and allocating no gradient-slot
buffers for its tensors). Only a top-level tuple's direct Tensor elements are
expanded. Flattening is opt-in: objects implementing
``__recompute_tree__`` are flattened by default, while generic containers opt
in via ``__recompute_flatten__ = True`` or ``recompute(..., flatten_containers=True)``.
Once flattened, every reachable grad-requiring (``stop_gradient=False``) Tensor
gets its own gradient slot while ``stop_gradient=True`` Tensors stay by
reference (no slot / ``save_for_backward`` hold, identity preserved); the
flattened path must be elementwise identical to the eager (no-recompute)
baseline, including the residual shape where a container Tensor is consumed
both inside the segment and directly in the outer loss.
"""

import dataclasses
import gc
import unittest
import weakref
from collections import namedtuple

import numpy as np

import paddle
from paddle.distributed.fleet.utils import recompute


@dataclasses.dataclass
class _IndexerCtx:
    x: paddle.Tensor
    qr: paddle.Tensor
    input_ids: paddle.Tensor | None = None


@dataclasses.dataclass
class _CoreCtx:
    layer_number: int
    indexer: _IndexerCtx | None = None
    rope: paddle.Tensor | None = None  # constant buffer, stop_gradient=True


@dataclasses.dataclass
class _CtxWithInitFalse:
    """``init=False`` field set in ``__post_init__``: ``dataclasses.replace``
    raises on it ("cannot be specified with replace()"), the copy+setattr
    rebuild must not."""

    layer_number: int
    indexer: _IndexerCtx | None = None
    cache: dict = dataclasses.field(init=False, default_factory=dict)

    def __post_init__(self):
        self.cache["n"] = self.layer_number


@dataclasses.dataclass(frozen=True, slots=True)
class _FrozenCtx:
    layer_number: int
    indexer: _IndexerCtx | None = None


@dataclasses.dataclass
class _CtxWithInitVar:
    layer_number: int
    indexer: _IndexerCtx | None = None
    factor: dataclasses.InitVar[int] = 1
    doubled: int = dataclasses.field(init=False)

    def __post_init__(self, factor):
        self.doubled = self.layer_number * factor


class _ByRef:
    """``__recompute_tree__`` demo: expose no leaves, rebuild by reference."""

    def __init__(self, t):
        self.t = t

    def __recompute_tree__(self):
        # No tensors exposed: the node is a constant slot and the replay
        # receives the same wrapper object (its tensor by reference).
        return [], lambda ts: self


class _TensorHolder:
    """``__recompute_tree__`` with a real Tensor: extract it as a leaf and
    rebuild the wrapper from the replacement tensor."""

    def __init__(self, t):
        self.t = t

    def __recompute_tree__(self):
        return [self.t], lambda ts: _TensorHolder(ts[0])


_Pair = namedtuple("_Pair", "a b")


def _seg_containers(q, k, pair, tup, lst, *, mykw):
    """Takes a namedtuple, a plain tuple, a list and a keyword-only kwarg, so
    the namedtuple / list / tuple flatten branches and the kwargs (KEYWORD_ONLY)
    path of ``_rc_flatten`` are all exercised."""
    return (
        q.sum(-1, keepdim=True)
        + k.sum(-1, keepdim=True)
        + pair.a.sum(-1, keepdim=True)
        + pair.b.sum(-1, keepdim=True)
        + tup[0].sum(-1, keepdim=True)
        + tup[1].sum(-1, keepdim=True)
        + lst[0].sum(-1, keepdim=True)
        + mykw.sum(-1, keepdim=True)
    )


def _seg_offload(q, pair, w):
    """``pair`` is a list; the flattened leaves of the call are
    ``[q, pair[0], pair[1], w]``."""
    return (
        q.sum(-1, keepdim=True)
        + pair[0].sum(-1, keepdim=True)
        + pair[1].sum(-1, keepdim=True)
        + w.sum(-1, keepdim=True)
    )


def _seg(q, k, v, core_ctx, extra, const):
    """Consumes q/k/v, container tensors (``x`` / ``qr``), a dict value and a
    namedtuple value; ``rope`` is a stop_gradient=True constant slot."""
    ic = core_ctx.indexer
    out = (
        (ic.x * q).sum(-1, keepdim=True)
        + (ic.qr * k).sum(-1, keepdim=True)
        + v
        + extra["e"] * const
    )
    out = out + _Pair(out, out).b * 0.0
    if core_ctx.rope is not None:
        out = out + core_ctx.rope[..., : out.shape[-1]] * 0.0
    return out


class TestRecomputeContainerInput(unittest.TestCase):
    def test_input_released_without_cyclic_gc(self):
        def run():
            x = paddle.to_tensor([2.0, 3.0], stop_gradient=False)
            y = recompute(
                lambda hidden_states: hidden_states.square(),
                hidden_states=x,
                preserve_rng_state=False,
            )
            y.sum().backward()
            self.assertEqual(x.grad.tolist(), [4.0, 6.0])
            return weakref.ref(x)

        was_enabled = gc.isenabled()
        gc.disable()
        try:
            ref = run()
            self.assertIsNone(ref())
        finally:
            if was_enabled:
                gc.enable()

    def _run(self, use_recompute, dual_consumer=False):
        paddle.seed(0)
        x_src = paddle.rand([2, 4, 8])
        x_src.stop_gradient = False
        qr_src = paddle.rand([2, 4, 8])
        qr_src.stop_gradient = False
        q = paddle.rand([2, 4, 8])
        q.stop_gradient = False
        k = paddle.rand([2, 4, 8])
        k.stop_gradient = False
        e = paddle.rand([2, 4, 8])
        e.stop_gradient = False
        # One producer op each, so a grad at the source proves the gradient
        # actually crossed the segment.
        x = x_src * 2.0
        qr = qr_src * 3.0
        rope = paddle.ones([2, 4, 8])  # stop_gradient=True
        core_ctx = _CoreCtx(
            layer_number=3,
            indexer=_IndexerCtx(x=x, qr=qr, input_ids=None),
            rope=rope,
        )
        extra = {"e": e, "n": 2}
        if use_recompute:
            out = recompute(
                lambda *a: _seg(*a),
                q,
                k,
                k,
                core_ctx,
                extra,
                1,
                flatten_containers=True,
            )
        else:
            out = _seg(q, k, k, core_ctx, extra, 1)
        loss = out.sum()
        if dual_consumer:
            # residual shape: x / qr also consumed directly in the outer loss
            loss = loss + (x * q).sum() + (qr * q).sum()
        loss.backward()
        return {
            "x_src": x_src.grad.numpy(),
            "qr_src": qr_src.grad.numpy(),
            "q": q.grad.numpy(),
            "k": k.grad.numpy(),
            "e": e.grad.numpy(),
        }

    def _assert_matches_eager(self, dual_consumer):
        eager = self._run(False, dual_consumer)
        rc = self._run(True, dual_consumer)
        for name in ("x_src", "qr_src", "q", "k", "e"):
            np.testing.assert_allclose(
                rc[name],
                eager[name],
                rtol=1e-5,
                atol=1e-7,
                err_msg=f"{name} recompute != eager",
            )

    def test_dataclass_dict_namedtuple_flat_matches_eager(self):
        self._assert_matches_eager(dual_consumer=False)

    def test_residual_dual_consumer_matches_eager(self):
        self._assert_matches_eager(dual_consumer=True)

    def test_stop_gradient_leaf_returns_none(self):
        paddle.seed(0)
        q = paddle.rand([2, 4, 8])
        q.stop_gradient = False
        x = paddle.rand([2, 4, 8])
        x.stop_gradient = False
        rope = paddle.ones(
            [2, 4, 8]
        )  # stop_gradient=True -> kept by reference, grad stays None
        ctx = _CoreCtx(
            layer_number=0,
            indexer=_IndexerCtx(x=x, qr=rope, input_ids=None),
            rope=rope,
        )
        out = recompute(
            lambda qq, kk, vv, cctx: (
                (cctx.indexer.x * qq).sum(-1, keepdim=True)
                + (cctx.indexer.qr * kk).sum(-1, keepdim=True)
                + vv
            ),
            q,
            q,
            q,
            ctx,
            flatten_containers=True,
        )
        out.sum().backward()
        self.assertIsNotNone(q.grad)
        self.assertIsNotNone(x.grad)
        self.assertIsNone(rope.grad)

    def test_unread_tensor_in_container_zero_grad_fallback(self):
        """An unread ``stop_gradient=False`` tensor inside a flattened
        dataclass / dict receives a zero gradient in backward (value-wise
        equivalent to eager's no contribution), and its producer gets zero
        grad. Marking the unused tensor ``stop_gradient=True`` instead leaves
        its producer with no grad at all. In both cases the read inputs still
        match the eager baseline."""

        @dataclasses.dataclass
        class _Ctx:
            read: paddle.Tensor
            unused: paddle.Tensor

        def seg(qq, cctx, extra):
            # only the `read` fields are consumed; `unused` never read
            return (
                qq.sum(-1, keepdim=True)
                + cctx.read.sum(-1, keepdim=True)
                + extra["read"].sum(-1, keepdim=True)
            )

        def run(use_recompute, unused_sg):
            paddle.seed(0)
            q_src = paddle.rand([2, 4, 8])
            q_src.stop_gradient = False
            r_src = paddle.rand([2, 4, 8])
            r_src.stop_gradient = False
            u_src = paddle.rand([2, 4, 8])
            u_src.stop_gradient = False
            # Producer ops so a grad at the source proves it crossed the
            # segment; `u_src` feeds only the unread leaf.
            q = q_src * 1.0
            r = r_src * 2.0
            u = u_src * 3.0
            u.stop_gradient = unused_sg
            ctx = _Ctx(read=r, unused=u)
            extra = {"read": r * 4.0}
            if use_recompute:
                out = recompute(
                    lambda *a: seg(*a),
                    q,
                    ctx,
                    extra,
                    flatten_containers=True,
                )
            else:
                out = seg(q, ctx, extra)
            out.sum().backward()
            return {
                "q_src": q_src.grad.numpy(),
                "r_src": r_src.grad.numpy(),
                "u_src": u_src.grad,
            }

        # stop_gradient=False + never read -> recompute falls back to a zero
        # gradient for the unused leaf; its producer gets zero grad, and the
        # read inputs still get their eager gradients.
        eager = run(use_recompute=False, unused_sg=False)
        rc = run(use_recompute=True, unused_sg=False)
        for name in ("q_src", "r_src"):
            np.testing.assert_allclose(
                rc[name],
                eager[name],
                rtol=1e-5,
                err_msg=f"{name} recompute != eager",
            )
        np.testing.assert_allclose(
            rc["u_src"].numpy(),
            np.zeros_like(eager["u_src"].numpy())
            if eager["u_src"] is not None
            else np.zeros([2, 4, 8]),
            rtol=1e-5,
            atol=1e-6,
            err_msg="unread leaf producer should receive zero grad",
        )

        # stop_gradient=True on the unused leaf: works, read grads match eager,
        # and the unused tensor's producer gets no grad
        eager = run(use_recompute=False, unused_sg=True)
        rc = run(use_recompute=True, unused_sg=True)
        for name in ("q_src", "r_src"):
            np.testing.assert_allclose(
                rc[name],
                eager[name],
                rtol=1e-5,
                atol=1e-7,
                err_msg=f"{name} recompute != eager",
            )
        self.assertIsNone(rc["u_src"])
        self.assertIsNone(eager["u_src"])

    def test_gradless_leaf_slot_matches_eager(self):
        """A ``stop_gradient=False`` leaf the segment produces no gradient for
        -- never read, read only through an internal ``.detach()`` / a
        non-differentiable op, or only reaching a ``stop_gradient=True``
        output -- returns ``None`` like eager when it is a plain leaf; with an
        upstream producer recompute falls back to a zero gradient
        (value-equivalent to eager's no contribution)."""

        def seg_unread(qq, pp):
            return qq.sum(-1, keepdim=True)

        def seg_detach(qq, pp):
            return (
                qq.sum(-1, keepdim=True)
                + pp.detach().sum(-1, keepdim=True) * 0.0
            )

        def seg_non_diff(qq, pp):
            return (
                qq.sum(-1, keepdim=True)
                + paddle.argmax(pp, axis=-1).sum().astype("float32") * 0.0
            )

        def seg_sg_output(qq, pp):
            m = pp * 0.0
            return (
                qq.sum(-1, keepdim=True),
                m.detach().sum(-1, keepdim=True),
            )

        def run(use_recompute, seg, producer):
            paddle.seed(0)
            q = paddle.rand([2, 4, 8])
            q.stop_gradient = False
            if producer:
                p_src = paddle.rand([2, 4, 8])
                p_src.stop_gradient = False
                p = p_src * 3.0
            else:
                p = paddle.rand([2, 4, 8])
                p.stop_gradient = False
            if use_recompute:
                out = recompute(lambda *a: seg(*a), q, p)
            else:
                out = seg(q, p)
            outs = out if isinstance(out, tuple) else (out,)
            outs[0].sum().backward()
            return q.grad, p.grad, (p_src.grad if producer else None)

        # plain leaf: None slot matches eager, never raises
        for name, seg in (
            ("unread", seg_unread),
            ("detach", seg_detach),
            ("non-diff", seg_non_diff),
            ("sg-output", seg_sg_output),
        ):
            with self.subTest(name=name, producer=False):
                eager_q, eager_p, _ = run(False, seg, producer=False)
                rc_q, rc_p, _ = run(True, seg, producer=False)
                np.testing.assert_allclose(
                    rc_q.numpy(), eager_q.numpy(), rtol=1e-5, atol=1e-7
                )
                self.assertIsNone(eager_p)
                self.assertIsNone(rc_p)

        # with an upstream producer the unread non-leaf input gets a zero
        # gradient (value-equivalent to eager's no contribution) instead of
        # raising / crashing the outer backward: the input itself is a
        # non-leaf so its .grad stays unset (like eager), but the zero flows
        # to its producer.
        for name, seg in (("unread", seg_unread), ("detach", seg_detach)):
            with self.subTest(name=name, producer=True):
                eager_q, eager_p, eager_ps = run(False, seg, producer=True)
                rc_q, rc_p, rc_ps = run(True, seg, producer=True)
                np.testing.assert_allclose(
                    rc_q.numpy(), eager_q.numpy(), rtol=1e-5, atol=1e-7
                )
                self.assertIsNone(eager_p)
                self.assertIsNone(
                    rc_p
                )  # non-leaf .grad stays unset, matching eager
                self.assertIsNone(eager_ps)  # eager: producer gets no grad
                self.assertIsNotNone(rc_ps)  # recompute: zero-gradient fallback
                np.testing.assert_allclose(
                    rc_ps.numpy(),
                    np.zeros_like(rc_ps.numpy()),
                    rtol=1e-5,
                    atol=1e-6,
                )

    def test_recompute_tree_byref(self):
        """A ``__recompute_tree__`` object with no leaves is a constant slot."""
        paddle.seed(0)
        q = paddle.rand([2, 4, 8])
        q.stop_gradient = False
        const = _ByRef(paddle.ones([2, 4, 8]))  # by reference, no leaf
        out = recompute(
            lambda qq, kk, vv, c: (
                qq + kk * 0.0 + vv * 0.0 + c.t[..., : qq.shape[-1]] * 0.0
            ),
            q,
            q,
            q,
            const,
        )
        out.sum().backward()
        self.assertIsNotNone(q.grad)
        self.assertIsNone(const.t.grad)

    def test_init_false_frozen_slots_initvar_dataclass(self):
        """Rebuild must survive ``init=False`` / frozen / slots / InitVar
        dataclasses: ``dataclasses.replace`` would raise on ``init=False``
        fields and re-run ``__post_init__``; the copy+setattr rebuild must
        not."""
        paddle.seed(0)
        q = paddle.rand([2, 4, 8])
        q.stop_gradient = False
        x = paddle.rand([2, 4, 8])
        x.stop_gradient = False
        qr = paddle.rand([2, 4, 8])
        qr.stop_gradient = False
        idx = _IndexerCtx(x=x, qr=qr, input_ids=None)

        def seg(qq, kk, vv, cctx):
            return (
                (cctx.indexer.x * qq).sum(-1, keepdim=True)
                + (cctx.indexer.qr * kk).sum(-1, keepdim=True)
                + vv
            )

        for ctx in (
            _CtxWithInitFalse(layer_number=3, indexer=idx),
            _FrozenCtx(layer_number=3, indexer=idx),
            _CtxWithInitVar(layer_number=3, indexer=idx),
        ):
            out = recompute(
                lambda *a: seg(*a),
                q,
                q,
                q,
                ctx,
                flatten_containers=True,
            )
            out.sum().backward()
            self.assertIsNotNone(q.grad)
            self.assertIsNotNone(x.grad)
            self.assertIsNotNone(qr.grad)
            q.clear_gradient()
            x.clear_gradient()
            qr.clear_gradient()

    def test_namedtuple_list_tuple_kwargs_match_eager(self):
        """namedtuple / list / tuple / **kwargs (including keyword-only params)
        are actually passed as recompute inputs, and gradients are compared
        elementwise against the eager baseline. Old code used to raise directly
        on KEYWORD_ONLY; this case also verifies that promise now holds."""

        def run(use_recompute):
            paddle.seed(0)
            q_src = paddle.rand([2, 4, 8])
            q_src.stop_gradient = False
            k_src = paddle.rand([2, 4, 8])
            k_src.stop_gradient = False
            nt_a = paddle.rand([2, 4, 8])
            nt_a.stop_gradient = False
            nt_b = paddle.rand([2, 4, 8])
            nt_b.stop_gradient = False
            t0 = paddle.rand([2, 4, 8])
            t0.stop_gradient = False
            t1 = paddle.rand([2, 4, 8])
            t1.stop_gradient = False
            l0 = paddle.rand([2, 4, 8])
            l0.stop_gradient = False
            kw = paddle.rand([2, 4, 8])
            kw.stop_gradient = False
            # One producer op each, so a non-zero grad at the source proves the
            # gradient actually crossed the segment.
            pair = _Pair(nt_a * 2.0, nt_b * 3.0)
            tup = (t0 * 4.0, t1 * 5.0)
            lst = [l0 * 6.0]
            mkw = kw * 7.0
            if use_recompute:
                out = recompute(
                    _seg_containers,
                    q_src,
                    k_src,
                    pair,
                    tup,
                    lst,
                    mykw=mkw,
                    flatten_containers=True,
                )
            else:
                out = _seg_containers(q_src, k_src, pair, tup, lst, mykw=mkw)
            out.sum().backward()
            return {
                name: t.grad.numpy()
                for name, t in (
                    ("q", q_src),
                    ("k", k_src),
                    ("nt_a", nt_a),
                    ("nt_b", nt_b),
                    ("t0", t0),
                    ("t1", t1),
                    ("l0", l0),
                    ("kw", kw),
                )
            }

        eager = run(use_recompute=False)
        rc = run(use_recompute=True)
        for name, eager_grad in eager.items():
            np.testing.assert_allclose(
                rc[name],
                eager_grad,
                rtol=1e-5,
                atol=1e-7,
                err_msg=f"{name} recompute != eager",
            )

    def test_dict_subclass_rebuild(self):
        """defaultdict / Counter as recompute inputs: ``type(node)(generator)``
        would raise TypeError / mis-treat them as plain elements; the
        copy+clear+rebuild-by-key path must preserve the subclass type,
        ``default_factory`` and the counts. The rebuilt objects are handed to
        ``seg`` on the backward replay, so the asserts inside ``seg`` fail if
        the rebuild drops any of these (e.g. falls back to a plain dict)."""
        from collections import Counter, defaultdict

        paddle.seed(0)
        q = paddle.rand([2, 4, 8])
        q.stop_gradient = False
        e = paddle.rand([2, 4, 8])
        e.stop_gradient = False
        dd = defaultdict(float, {"e": e, "n": 2})
        cnt = Counter({"scale": 3})

        def seg(qq, extra, counter):
            # Rebuild fidelity: subclass type, default_factory and counts must
            # survive; a missing key must still yield default_factory().
            self.assertIs(type(extra), defaultdict)
            self.assertIs(extra.default_factory, float)
            self.assertEqual(extra["n"], 2)
            self.assertEqual(extra["missing"], 0.0)
            self.assertIs(type(counter), Counter)
            self.assertEqual(counter["scale"], 3)
            return qq + extra["e"] * extra["n"] + qq * counter["scale"]

        out = recompute(seg, q, dd, cnt, flatten_containers=True)
        out.sum().backward()
        self.assertIsNotNone(q.grad)
        self.assertIsNotNone(e.grad)

    def test_recompute_tree_with_tensors(self):
        """``__recompute_tree__`` returning a real Tensor: the leaf extraction
        and rebuild path, gradients flow through the tensor inside the wrapper
        to the producer."""
        paddle.seed(0)
        q = paddle.rand([2, 4, 8])
        q.stop_gradient = False
        t_src = paddle.rand([2, 4, 8])
        t_src.stop_gradient = False
        holder = _TensorHolder(t_src * 2.0)

        def seg(qq, h):
            return qq + h.t

        out = recompute(seg, q, holder)
        out.sum().backward()
        self.assertIsNotNone(q.grad)
        self.assertIsNotNone(t_src.grad)

    def test_recompute_tree_validation(self):
        """Hook return value shape validation: not a 2-tuple / contains a
        non-Tensor / rebuild not callable must raise a TypeError naming the
        object at the recompute() entry, instead of an obscure error deep
        inside backward."""

        class _BadShape:
            def __recompute_tree__(self):
                return [1]  # not a (tensors, rebuild) 2-tuple

        class _BadMember:
            def __recompute_tree__(self):
                return ["not a tensor"], lambda ts: None  # sub has a non-Tensor

        class _BadRebuild:
            def __recompute_tree__(self):
                return [], None  # rebuild not callable

        q = paddle.rand([2, 4, 8])
        q.stop_gradient = False
        for bad in (_BadShape(), _BadMember(), _BadRebuild()):
            with self.assertRaises(TypeError) as cm:
                recompute(lambda qq, b: qq.sum(), q, bad)
            self.assertIn(type(bad).__name__, str(cm.exception))

    def test_offload_indices_nested_leaf(self):
        """``offload_indices`` are numbered by flattened leaf (see the
        docstring example ``recompute(fn, x, [y, z], w)`` -> leaves
        ``[x, y, z, w]``): when pointing at a leaf inside a container (here
        ``[2]`` = ``pair[1]``), the gradients match eager elementwise; an
        offloaded leaf with ``stop_gradient=False`` must be restored after
        being moved back in backward, otherwise its slot would return None and
        the gradient would be lost."""
        if (
            paddle.device.is_compiled_with_cuda()
            and paddle.device.cuda.device_count() == 0
        ):
            # offload forward uses pin_memory() (under CUDA builds), needs a
            # real device
            self.skipTest("offload pin_memory needs a CUDA device")

        def run(use_recompute, offload=False):
            paddle.seed(0)
            q = paddle.rand([2, 4, 8])
            q.stop_gradient = False
            a = paddle.rand([2, 4, 8])
            a.stop_gradient = False
            b = paddle.rand([2, 4, 8])
            b.stop_gradient = False
            w = paddle.rand([2, 4, 8])
            w.stop_gradient = False
            if use_recompute:
                kw = (
                    {"offload_indices": [2], "flatten_containers": True}
                    if offload
                    else {"flatten_containers": True}
                )
                out = recompute(_seg_offload, q, [a, b], w, **kw)
            else:
                out = _seg_offload(q, [a, b], w)
            out.sum().backward()
            return {
                n: t.grad for n, t in (("q", q), ("a", a), ("b", b), ("w", w))
            }

        eager = run(use_recompute=False)
        rc_off = run(use_recompute=True, offload=True)
        for name in ("q", "a", "b", "w"):
            self.assertIsNotNone(rc_off[name], f"{name} gradient lost")
            np.testing.assert_allclose(
                rc_off[name].numpy(),
                eager[name].numpy(),
                rtol=1e-5,
                atol=1e-7,
                err_msg=f"{name} offload recompute != eager",
            )

    def test_offload_indices_out_of_range_rejected(self):
        """``offload_indices`` indexes the flattened leaf list. An index that
        was valid for the old (unflattened) argument list but exceeds
        ``len(leaves)`` must raise ``ValueError`` up front, not silently no-op
        in forward then crash with IndexError in backward."""
        paddle.seed(0)
        q = paddle.rand([2, 4, 8])
        q.stop_gradient = False
        a = paddle.rand([2, 4, 8])
        a.stop_gradient = False
        w = paddle.rand([2, 4, 8])
        w.stop_gradient = False
        # leaves of recompute(_seg_offload, q, [a], w) == [q, a, w] -> 3 slots.
        with self.assertRaises(ValueError):
            recompute(
                _seg_offload,
                q,
                [a],
                w,
                offload_indices=[3],
                flatten_containers=True,
            )

    def test_default_container_not_flattened_preserves_identity(self):
        """Default (no flatten): a plain dict / dataclass is kept by reference
        across forward and backward replay instead of being rebuilt from
        leaves, so container-level state and tensor object identity survive."""
        paddle.seed(0)
        q = paddle.rand([2, 4, 8])
        q.stop_gradient = False
        e = paddle.rand([2, 4, 8])
        e.stop_gradient = False
        extra = {"e": e, "n": 2}
        seen = []

        def seg(qq, d):
            seen.append(d)
            return qq + d["e"] * d["n"]

        out = recompute(seg, q, extra)
        out.sum().backward()
        self.assertEqual(len(seen), 2)  # forward + backward replay
        self.assertIs(seen[0], seen[1])
        self.assertIsNotNone(q.grad)
        np.testing.assert_allclose(
            e.grad.numpy(),
            np.full([2, 4, 8], 2.0, dtype="float32"),
            rtol=1e-5,
            atol=1e-7,
        )

    def test_default_unread_nested_tensor_has_no_grad_slot(self):
        """Default (no flatten): an unread tensor inside an unmarked container
        is not a PyLayer leaf, so no zero-gradient fallback buffer is allocated
        and its producer receives no gradient (eager semantics)."""
        paddle.seed(0)
        q = paddle.rand([2, 4, 8])
        q.stop_gradient = False
        u_src = paddle.rand([2, 4, 8])
        u_src.stop_gradient = False
        unused = u_src * 3.0

        def seg(qq, d):
            return qq.sum(-1, keepdim=True)

        out = recompute(seg, q, {"unused": unused})
        out.sum().backward()
        self.assertIsNotNone(q.grad)
        self.assertIsNone(u_src.grad)

    def test_container_opt_in_marker(self):
        """Manual opt-in: ``__recompute_flatten__ = True`` on a dataclass class
        or a dict subclass flattens that container's tensors into leaf slots
        without a call-level flag."""

        @dataclasses.dataclass
        class _MarkedCtx:
            __recompute_flatten__ = True
            x: paddle.Tensor

        class _MarkedDict(dict):
            __recompute_flatten__ = True

        paddle.seed(0)
        q = paddle.rand([2, 4, 8])
        q.stop_gradient = False
        x_src = paddle.rand([2, 4, 8])
        x_src.stop_gradient = False
        d_src = paddle.rand([2, 4, 8])
        d_src.stop_gradient = False
        ctx = _MarkedCtx(x=x_src * 2.0)
        d = _MarkedDict(e=d_src * 3.0)

        def seg(qq, c, dd):
            return qq + c.x + dd["e"]

        out = recompute(seg, q, ctx, d)
        out.sum().backward()
        self.assertIsNotNone(q.grad)
        np.testing.assert_allclose(
            x_src.grad.numpy(),
            np.full([2, 4, 8], 2.0, dtype="float32"),
            rtol=1e-5,
            atol=1e-7,
        )
        np.testing.assert_allclose(
            d_src.grad.numpy(),
            np.full([2, 4, 8], 3.0, dtype="float32"),
            rtol=1e-5,
            atol=1e-7,
        )

    def test_flattened_container_skips_stop_gradient_leaves(self):
        """When a container is flattened, only grad-requiring tensors become
        PyLayer leaves; ``stop_gradient=True`` tensors have no gradient to
        carry and stay by reference in the rebuilt structure (same object
        across replay, no slot / ``save_for_backward`` hold)."""
        paddle.seed(0)
        q = paddle.rand([2, 4, 8])
        q.stop_gradient = False
        x_src = paddle.rand([2, 4, 8])
        x_src.stop_gradient = False
        x = x_src * 2.0
        const = paddle.ones([2, 4, 8])  # stop_gradient=True
        ctx = _CoreCtx(
            layer_number=3,
            indexer=_IndexerCtx(x=x, qr=const, input_ids=const),
            rope=const,
        )
        seen = []

        def seg(qq, cctx):
            seen.append(cctx.rope)
            seen.append(cctx.indexer.qr)
            return (
                (cctx.indexer.x * qq).sum(-1, keepdim=True)
                + cctx.rope * 0.0
                + cctx.indexer.qr * 0.0
            )

        out = recompute(seg, q, ctx, flatten_containers=True)
        out.sum().backward()
        self.assertEqual(len(seen), 4)  # forward + backward replay
        for t in seen:
            self.assertIs(t, const)
        self.assertIsNotNone(q.grad)
        self.assertIsNotNone(x_src.grad)
        self.assertIsNone(const.grad)

    def test_recompute_tree_skips_stop_gradient_leaf(self):
        """``__recompute_tree__`` exposed tensors follow the same rule: a
        ``stop_gradient=True`` tensor is rebuilt by reference, not detached
        into a leaf slot."""
        paddle.seed(0)
        q = paddle.rand([2, 4, 8])
        q.stop_gradient = False
        const = paddle.ones([2, 4, 8])  # stop_gradient=True
        holder = _TensorHolder(const)
        seen = []

        def seg(qq, h):
            seen.append(h.t)
            return qq + h.t * 0.0

        out = recompute(seg, q, holder)
        out.sum().backward()
        self.assertEqual(len(seen), 2)
        self.assertIs(seen[0], const)
        self.assertIs(seen[1], const)
        self.assertIsNotNone(q.grad)
        self.assertIsNone(const.grad)

    def test_nested_tuple_flattened_only_with_opt_in(self):
        """A plain tuple nested inside a top-level tuple is kept by reference by
        default: only the top-level tuple's direct Tensor elements become leaf
        slots, the nested tuple is not flattened. With ``flatten_containers=True``
        the nested tuple's Tensors are expanded into leaf slots too. Either way
        the gradients match the eager baseline; the difference is the leaf /
        slot count (a by-reference constant still carries gradient through the
        recompute replay, it just holds no dedicated slot)."""

        from paddle.distributed.fleet.recompute.recompute import _rc_flatten

        a = paddle.rand([2, 4, 8])
        a.stop_gradient = False
        b = paddle.rand([2, 4, 8])
        b.stop_gradient = False
        c = paddle.rand([2, 4, 8])
        c.stop_gradient = False
        # Default: only the direct top-level tuple element `a` is a leaf. The
        # single argument is the tuple (a, (b, c)); _rc_flatten takes the arg
        # tuple, so it is wrapped as ((a, (b, c)),).
        leaves, _ = _rc_flatten(((a, (b, c)),), {}, flatten_containers=False)
        self.assertEqual(len(leaves), 1)
        self.assertIs(leaves[0], a)
        # Opt-in: the nested tuple's Tensors are expanded into leaves too.
        leaves, _ = _rc_flatten(((a, (b, c)),), {}, flatten_containers=True)
        self.assertEqual(len(leaves), 3)

        def run(use_recompute, flatten):
            paddle.seed(0)
            a_src = paddle.rand([2, 4, 8])
            a_src.stop_gradient = False
            b_src = paddle.rand([2, 4, 8])
            b_src.stop_gradient = False
            c_src = paddle.rand([2, 4, 8])
            c_src.stop_gradient = False
            a = a_src * 2.0
            b = b_src * 3.0
            c = c_src * 4.0

            def seg(top):
                a_, (b_, c_) = top
                return (
                    a_.sum(-1, keepdim=True)
                    + b_.sum(-1, keepdim=True)
                    + c_.sum(-1, keepdim=True)
                )

            if use_recompute:
                out = recompute(seg, (a, (b, c)), flatten_containers=flatten)
            else:
                out = seg((a, (b, c)))
            out.sum().backward()
            return {
                "a_src": a_src.grad.numpy(),
                "b_src": b_src.grad.numpy(),
                "c_src": c_src.grad.numpy(),
            }

        eager = run(use_recompute=False, flatten=False)
        for flatten in (False, True):
            rc = run(use_recompute=True, flatten=flatten)
            for name in ("a_src", "b_src", "c_src"):
                np.testing.assert_allclose(
                    rc[name],
                    eager[name],
                    rtol=1e-5,
                    atol=1e-7,
                    err_msg=f"{name} nested-tuple(flatten={flatten}) != eager",
                )

    def test_cyclic_container_raises_value_error(self):
        """A container that directly or transitively contains itself is
        rejected with a clear ``ValueError`` when flattening is requested,
        rather than a ``RecursionError`` from unbounded recursion."""
        paddle.seed(0)
        q = paddle.rand([2, 4, 8])
        q.stop_gradient = False

        # dict that contains itself under a second key.
        d = {"q": q}
        d["self"] = d
        with self.assertRaises(ValueError):
            recompute(
                lambda qq, dd: qq + dd["q"],
                q,
                d,
                flatten_containers=True,
            )

        # list that contains itself as its own element.
        lst = [q]
        lst.append(lst)
        with self.assertRaises(ValueError):
            recompute(
                lambda qq, ll: qq + ll[0],
                q,
                lst,
                flatten_containers=True,
            )

    def test_shared_container_reachable_by_two_paths(self):
        """A container reachable through two sibling paths (a DAG) is flattened
        in both, and a Tensor shared by both paths is deduped to a single
        gradient slot (one hold, same object). Gradients match the eager
        baseline."""
        seen = []

        def run(use_recompute):
            paddle.seed(0)
            q_src = paddle.rand([2, 4, 8])
            q_src.stop_gradient = False
            s_src = paddle.rand([2, 4, 8])
            s_src.stop_gradient = False
            q = q_src * 2.0
            shared = s_src * 3.0
            box = {"v": shared}  # the same dict reachable via both elements

            def seg(qq, top):
                left, right = top
                if use_recompute:
                    seen.append((left, right))
                return (
                    qq.sum(-1, keepdim=True)
                    + left["v"].sum(-1, keepdim=True)
                    + right["v"].sum(-1, keepdim=True)
                )

            if use_recompute:
                out = recompute(seg, q, (box, box), flatten_containers=True)
            else:
                out = seg(q, (box, box))
            out.sum().backward()
            return {
                "q_src": q_src.grad.numpy(),
                "s_src": s_src.grad.numpy(),
            }

        eager = run(False)
        rc = run(True)
        for name in ("q_src", "s_src"):
            np.testing.assert_allclose(
                rc[name],
                eager[name],
                rtol=1e-5,
                atol=1e-7,
                err_msg=f"{name} shared-container recompute != eager",
            )
        # forward + backward replay: the Tensor shared by both paths is the
        # same object (deduped to a single gradient slot), not two copies.
        self.assertEqual(len(seen), 2)
        for left, right in seen:
            self.assertIs(left["v"], right["v"])

    def test_top_level_tensor_deduped_with_container_member(self):
        """A grad-requiring Tensor passed both as a top-level argument and
        inside a flattened container shares the id()-keyed dedup cache: one
        gradient slot / one hold, not two (which would double the
        save_for_backward hold for a large tensor). A ``stop_gradient=True``
        top-level Tensor still keeps its own legacy slot."""
        from paddle.distributed.fleet.recompute.recompute import _rc_flatten

        x = paddle.rand([2, 4, 8])
        x.stop_gradient = False
        # top-level arg + flattened dict member -> a single slot.
        leaves, _ = _rc_flatten((x, {"x": x}), {}, flatten_containers=True)
        self.assertEqual(len(leaves), 1)
        self.assertIs(leaves[0], x)
        # top-level arg + top-level tuple element -> still a single slot.
        leaves, _ = _rc_flatten((x, (x,)), {}, flatten_containers=True)
        self.assertEqual(len(leaves), 1)
        # stop_gradient=True top-level Tensors keep the legacy per-arg slot.
        c = paddle.ones([2, 4, 8])  # stop_gradient=True
        leaves, _ = _rc_flatten((c, c), {}, flatten_containers=False)
        self.assertEqual(len(leaves), 2)

        # End to end: gradients still match the eager baseline.

        def run(use_recompute):
            paddle.seed(0)
            x_src = paddle.rand([2, 4, 8])
            x_src.stop_gradient = False
            x = x_src * 2.0
            box = {"x": x}  # same Tensor as the top-level arg

            def seg(t, d):
                return t.sum(-1, keepdim=True) + d["x"].sum(-1, keepdim=True)

            if use_recompute:
                out = recompute(seg, x, box, flatten_containers=True)
            else:
                out = seg(x, box)
            out.sum().backward()
            return x_src.grad.numpy()

        eager = run(False)
        rc = run(True)
        np.testing.assert_allclose(
            rc, eager, rtol=1e-5, atol=1e-7, err_msg="dedup recompute != eager"
        )


if __name__ == "__main__":
    unittest.main()
