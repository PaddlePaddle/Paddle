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

import copy
import os
import random
import subprocess
import sys
import unittest
from unittest import mock

import numpy as np

import paddle
from paddle.base.framework import EagerParamBase, _current_expected_place
from paddle.distributed.fleet.recompute import RecomputeHandle, async_offload
from paddle.distributed.fleet.utils import recompute
from paddle.distributed.fleet.utils.log_util import logger


class Model(paddle.nn.Layer):
    def __init__(self, block_idx, input_size, is_last=False):
        super().__init__()
        block_name = "block_" + str(block_idx)
        self.block = paddle.nn.Sequential(
            (
                block_name + "_fc_0",
                paddle.nn.Linear(input_size, input_size, bias_attr=False),
            ),
            (block_name + "_dropout", paddle.nn.Dropout(p=0.5)),
            (block_name + "_relu_1", paddle.nn.ReLU()),
            (
                block_name + "_fc_1",
                paddle.nn.Linear(input_size, input_size, bias_attr=False),
            ),
            (block_name + "_relu_2", paddle.nn.ReLU()),
        )
        if is_last:
            self.block.add_sublayer(
                block_name + "_fc_2",
                paddle.nn.Linear(input_size, 1, bias_attr=False),
            )  # add sublayer
        else:
            self.block.add_sublayer(
                block_name + "_fc_2",
                paddle.nn.Linear(input_size, input_size, bias_attr=False),
            )  # add sublayer

    # add pos param for test kwargs of recompute.
    def forward(self, x, pos=None):
        if pos is None:
            return self.block(x)
        else:
            if isinstance(pos, tuple):
                pos = pos[0]
            return self.block(x) + pos


def get_fc_block(block_idx, input_size, is_last=False):
    return Model(block_idx, input_size, is_last=False)


class Naive_fc_net(paddle.nn.Layer):
    def __init__(
        self,
        input_size=10,
        recompute_blocks=[1, 3],
        use_fleet_sq=False,
        segments=1,
        use_raw_recompute=False,
        recompute_kwargs={},
        raise_value_error=False,
        recompute_use_kwargs_as_inputs=False,
    ):
        super().__init__()
        self.recompute_blocks = recompute_blocks
        self.recompute_kwargs = recompute_kwargs
        self.use_fleet_sq = use_fleet_sq
        self.use_raw_recompute = use_raw_recompute
        self.raise_value_error = raise_value_error
        self.segments = segments

        self.runfunc0 = get_fc_block(0, input_size, is_last=False)
        self.runfunc1 = get_fc_block(1, input_size, is_last=False)
        self.runfunc2 = get_fc_block(2, input_size, is_last=False)
        self.runfunc3 = get_fc_block(3, input_size, is_last=False)
        self.runfunc4 = get_fc_block(4, input_size, is_last=True)

        if self.use_fleet_sq and not use_raw_recompute:
            self.runfuncs = paddle.nn.Sequential(
                self.runfunc0,
                self.runfunc1,
                self.runfunc2,
                self.runfunc3,
                self.runfunc4,
            )

        self.layers = [
            self.runfunc0,
            self.runfunc1,
            self.runfunc2,
            self.runfunc3,
            self.runfunc4,
        ]

        # default segments = 2
        if use_raw_recompute:
            self.layers = [
                paddle.nn.Sequential(self.runfunc0, self.runfunc1),
                paddle.nn.Sequential(
                    self.runfunc2, self.runfunc3, self.runfunc4
                ),
            ]
        self.recompute_use_kwargs_as_inputs = recompute_use_kwargs_as_inputs

    def forward(self, inputs):
        if self.use_fleet_sq and not self.use_raw_recompute:
            return paddle.incubate.distributed.fleet.recompute_sequential(
                {"segments": self.segments}, self.runfuncs, inputs
            )

        if self.use_raw_recompute:
            inputs = recompute(self.layers[0], inputs)
            return self.layers[1](inputs)

        recompute_kwargs = copy.deepcopy(self.recompute_kwargs)

        pos = (
            recompute_kwargs.pop("pos", None)
            if not self.raise_value_error
            else None
        )
        for i in range(len(self.layers)):
            if i in self.recompute_blocks:
                if self.recompute_use_kwargs_as_inputs:
                    inputs = recompute(
                        self.layers[i], pos=pos, x=inputs, **recompute_kwargs
                    )
                else:
                    inputs = recompute(
                        self.layers[i], inputs, pos, **recompute_kwargs
                    )
            else:
                inputs = self.layers[i](inputs, pos)

        return inputs


def run_model(
    recompute_block=[],
    recompute_kwargs={},
    raise_value_error=False,
    use_fleet_sq=False,
    use_raw_recompute=False,
    segments=1,
    enable_autocast=False,
    pure_fp16=False,
    recompute_use_kwargs_as_inputs=False,
):
    gen = paddle.seed(10)
    gen.manual_seed(10)
    np.random.seed(10)
    random.seed(10)

    batch_size, input_size = 1, 10
    model = Naive_fc_net(
        input_size,
        recompute_blocks=recompute_block,
        use_fleet_sq=use_fleet_sq,
        use_raw_recompute=use_raw_recompute,
        segments=segments,
        recompute_kwargs=recompute_kwargs,
        raise_value_error=raise_value_error,
        recompute_use_kwargs_as_inputs=recompute_use_kwargs_as_inputs,
    )

    if pure_fp16:
        model = paddle.amp.decorate(models=model, level='O2')

    loss_fn = paddle.nn.MSELoss(reduction='mean')
    optimizer = paddle.optimizer.SGD(
        learning_rate=0.01, parameters=model.parameters()
    )

    if enable_autocast:
        scaler = paddle.amp.GradScaler(init_loss_scaling=4096)

    loss_ = []
    param_ = []
    grad_ = []
    for step in range(10):
        x_data = np.random.randn(batch_size, input_size).astype(np.float32)
        x = paddle.to_tensor(x_data)
        x.stop_gradient = False
        level = 'O2' if pure_fp16 else 'O1'
        with paddle.amp.auto_cast(True, level=level):
            y_pred = model(x)
            loss = y_pred.mean()
        if enable_autocast:
            scaler.scale(loss).backward()
            scaler.minimize(optimizer, loss)
        else:
            loss_.append(np.asarray(loss).tolist())
            loss.backward()
            optimizer.step()

        param_.append(np.asarray(model.parameters()[9]).tolist())
        grad_.append(np.asarray(model.parameters()[3]._grad_ivar()).tolist())

        optimizer.clear_grad()
    return loss_, param_, grad_


class TestRecompute(unittest.TestCase):
    def test_base_case(
        self,
        enable_autocast=False,
        pure_fp16=False,
        recompute_use_kwargs_as_inputs=False,
    ):
        def check_identical(loss_ref, param_ref, grad_ref, loss, param, grad):
            self.assertEqual(loss_ref, loss)
            self.assertEqual(param_ref, param)
            self.assertEqual(grad_ref, grad)

        # without recompute
        loss_ref, param_ref, grad_ref = run_model(
            recompute_block=[],
            enable_autocast=enable_autocast,
            pure_fp16=pure_fp16,
        )

        # test for recompute
        # True: PyLayer of recompute
        # False: HooK of recompute
        for flag in [True, False]:
            # recompute second block
            loss, param, grad = run_model(
                recompute_block=[1],
                enable_autocast=enable_autocast,
                pure_fp16=pure_fp16,
                recompute_kwargs={"use_reentrant": flag},
                recompute_use_kwargs_as_inputs=recompute_use_kwargs_as_inputs,
            )
            check_identical(loss_ref, param_ref, grad_ref, loss, param, grad)

            # recompute fourth block
            loss, param, grad = run_model(
                recompute_block=[3],
                enable_autocast=enable_autocast,
                pure_fp16=pure_fp16,
                recompute_kwargs={"use_reentrant": flag},
                recompute_use_kwargs_as_inputs=recompute_use_kwargs_as_inputs,
            )
            check_identical(loss_ref, param_ref, grad_ref, loss, param, grad)

            # recompute second to fourth block
            loss, param, grad = run_model(
                recompute_block=[1, 2, 3],
                enable_autocast=enable_autocast,
                pure_fp16=pure_fp16,
                recompute_kwargs={"use_reentrant": flag},
                recompute_use_kwargs_as_inputs=recompute_use_kwargs_as_inputs,
            )
            check_identical(loss_ref, param_ref, grad_ref, loss, param, grad)

            # recompute second & fourth block
            loss, param, grad = run_model(
                recompute_block=[1, 3],
                enable_autocast=enable_autocast,
                pure_fp16=pure_fp16,
                recompute_kwargs={"use_reentrant": flag},
                recompute_use_kwargs_as_inputs=recompute_use_kwargs_as_inputs,
            )
            check_identical(loss_ref, param_ref, grad_ref, loss, param, grad)

            # recompute_sequential with segments=1 using fleet
            loss, param, grad = run_model(
                recompute_block=[],
                use_fleet_sq=True,
                enable_autocast=enable_autocast,
                pure_fp16=pure_fp16,
                recompute_kwargs={"use_reentrant": flag},
                recompute_use_kwargs_as_inputs=recompute_use_kwargs_as_inputs,
            )
            check_identical(loss_ref, param_ref, grad_ref, loss, param, grad)

        # with base recompute, and segments=2
        loss_ref, param_ref, grad_ref = run_model(
            recompute_block=[],
            enable_autocast=enable_autocast,
            use_raw_recompute=True,
            pure_fp16=pure_fp16,
        )

        # recompute using paddle.incubate.distributed.fleet.recompute_sequential, segments=2
        loss, param, grad = run_model(
            recompute_block=[],
            use_fleet_sq=True,
            segments=2,
            enable_autocast=enable_autocast,
            pure_fp16=pure_fp16,
        )
        check_identical(loss_ref, param_ref, grad_ref, loss, param, grad)

    def test_fc_net_with_dropout(self):
        self.test_base_case()
        self.test_base_case(recompute_use_kwargs_as_inputs=True)

    def test_fc_net_without_restore_rng(self):
        for flag in [True, False]:
            for recompute_use_kwargs_as_inputs in [True, False]:
                loss_ref, param_ref, grad_ref = run_model(
                    recompute_block=[2],
                    recompute_kwargs={
                        "preserve_rng_state": False,
                        "use_reentrant": flag,
                    },
                    enable_autocast=True,
                    recompute_use_kwargs_as_inputs=recompute_use_kwargs_as_inputs,
                )

    def test_fc_net_with_amp(self):
        self.test_base_case(enable_autocast=True)
        self.test_base_case(
            enable_autocast=True, recompute_use_kwargs_as_inputs=True
        )

    def test_fc_net_with_fp16(self):
        self.test_base_case(enable_autocast=True, pure_fp16=True)
        self.test_base_case(
            enable_autocast=True,
            pure_fp16=True,
            recompute_use_kwargs_as_inputs=True,
        )

    def test_recompute_kwargs(self):
        paddle.set_device(
            "xpu" if paddle.base.core.is_compiled_with_xpu() else "gpu"
        )
        pos = paddle.randn(shape=[10, 10], dtype="float32")
        pos.stop_gradient = False

        kwargs = {"pos": pos, "use_reentrant": True}
        with self.assertRaises(TypeError):
            loss_ref, param_ref, grad_ref = run_model(
                recompute_block=[2],
                recompute_kwargs=kwargs,
                raise_value_error=True,
            )

        kwargs = {"pos": pos, "use_reentrant": False}
        loss_ref, param_ref, grad_ref = run_model(
            recompute_block=[2], recompute_kwargs=kwargs
        )

    def test_recompute_inputs_with_param(self):
        for flag in [True, False]:
            for recompute_use_kwargs_as_inputs in [True, False]:
                pos = paddle.randn(shape=[10, 10], dtype="float32")
                new_pos = EagerParamBase(
                    shape=pos.shape, dtype=pos.dtype, name=pos.name
                )
                pos._share_buffer_to(new_pos)
                new_pos.stop_gradient = False

                loss, param, grad = run_model(
                    recompute_block=[2, 4],
                    recompute_kwargs={"pos": new_pos, "use_reentrant": flag},
                    recompute_use_kwargs_as_inputs=recompute_use_kwargs_as_inputs,
                )

                loss_ref, param_ref, grad_ref = run_model(
                    recompute_block=[1, 2, 3],
                    recompute_kwargs={"pos": new_pos, "use_reentrant": flag},
                    recompute_use_kwargs_as_inputs=recompute_use_kwargs_as_inputs,
                )

                self.assertEqual(loss_ref, loss)
                self.assertEqual(param_ref, param)
                self.assertEqual(grad_ref, grad)

    def test_recompute_inputs_with_tuple(self):
        for flag in [True, False]:
            for recompute_use_kwargs_as_inputs in [True, False]:
                pos = paddle.randn(shape=[10, 10], dtype="float32")
                new_pos = EagerParamBase(
                    shape=pos.shape, dtype=pos.dtype, name=pos.name
                )
                pos._share_buffer_to(new_pos)
                pos.stop_gradient = False
                new_pos.stop_gradient = False

                loss, param, grad = run_model(
                    recompute_block=[2, 4],
                    recompute_kwargs={"pos": (pos,), "use_reentrant": flag},
                    recompute_use_kwargs_as_inputs=recompute_use_kwargs_as_inputs,
                )

                loss_ref, param_ref, grad_ref = run_model(
                    recompute_block=[1, 2, 3],
                    recompute_kwargs={"pos": (new_pos,), "use_reentrant": flag},
                    recompute_use_kwargs_as_inputs=recompute_use_kwargs_as_inputs,
                )

                self.assertEqual(loss_ref, loss)
                self.assertEqual(param_ref, param)
                self.assertEqual(grad_ref, grad)


class TestPreserveExternalRngState(unittest.TestCase):
    def test_preserve_external_rng_state(self):
        loss_ref, param_ref, grad_ref = run_model(recompute_block=[])

        for flag in [True, False]:
            for preserve_ext in [True, False]:
                loss, param, grad = run_model(
                    recompute_block=[1, 3],
                    recompute_kwargs={
                        "preserve_rng_state": True,
                        "preserve_external_rng_state": preserve_ext,
                        "use_reentrant": flag,
                    },
                )
                self.assertEqual(loss_ref, loss)
                self.assertEqual(param_ref, param)
                self.assertEqual(grad_ref, grad)


class RandomManager:
    def __init__(self):
        self.global_random = random.Random(11)

        custom_state_manager.set_custom_get_state_func(self.get_states)
        custom_state_manager.set_custom_set_state_func(self.set_states)

    def get_states(self):
        return self.global_random.getstate()

    def set_states(self, packed_states):
        self.global_random.setstate(packed_states)


class RandomLayer(paddle.nn.Layer):
    def __init__(self, random_handle=None):
        super().__init__()
        self.random_handle = random_handle

    def forward(self, input):
        if self.random_handle is not None:
            random_val = self.random_handle.global_random.random()
        else:
            random_val = random.random()
        return random_val * input


from paddle.distributed.fleet.recompute import custom_state_manager


class Random_fc_net(paddle.nn.Layer):
    def __init__(self, input_size, random_handle=None, use_recompute=False):
        super().__init__()
        self.use_recompute = use_recompute
        self.runfunc0 = get_fc_block(0, input_size, is_last=False)
        self.random0 = RandomLayer(random_handle)
        self.runfunc1 = get_fc_block(1, input_size, is_last=False)
        self.random1 = RandomLayer(random_handle)
        self.runfunc2 = get_fc_block(2, input_size, is_last=False)
        self.random2 = RandomLayer(random_handle)
        self.runfunc3 = get_fc_block(3, input_size, is_last=False)
        self.random3 = RandomLayer(random_handle)
        self.runfunc4 = get_fc_block(4, input_size, is_last=True)

    def forward_impl(self, input):
        o = self.runfunc0(input)
        o = self.random0(o)
        o = self.runfunc1(o)
        o = self.random1(o)
        o = self.runfunc2(o)
        o = self.random2(o)
        o = self.runfunc3(o)
        o = self.random3(o)
        o = self.runfunc4(o)
        return o

    def forward(self, input):
        if self.use_recompute:
            return recompute(self.forward_impl, input)
        else:
            return self.forward_impl(input)


class TesRandomStatesInRecompute(unittest.TestCase):
    def run_model(self, batch_size, input_size, random_handle, use_recompute):
        gen = paddle.seed(10)
        gen.manual_seed(10)
        np.random.seed(10)
        random.seed(10)
        model = Random_fc_net(
            input_size=input_size,
            random_handle=random_handle,
            use_recompute=use_recompute,
        )
        loss_fn = paddle.nn.MSELoss(reduction='mean')
        optimizer = paddle.optimizer.SGD(
            learning_rate=0.01, parameters=model.parameters()
        )
        loss_ = []
        for step in range(10):
            x_data = np.random.randn(batch_size, input_size).astype(np.float32)
            x = paddle.to_tensor(x_data)
            x.stop_gradient = False
            y_pred = model(x)
            loss = y_pred.mean()
            loss_.append(np.asarray(loss).tolist())
            loss.backward()
            optimizer.step()
            optimizer.clear_grad()
        return loss_

    def test_custom_random_manager(self):
        input_size = 1024
        batch_size = 2

        random_handle = RandomManager()

        random_handle.global_random.seed(42)
        loss_recompute = self.run_model(
            batch_size, input_size, random_handle, use_recompute=True
        )

        random_handle.global_random.seed(42)
        loss_ref = self.run_model(
            batch_size, input_size, random_handle, use_recompute=False
        )

        for loss1, loss2 in zip(loss_recompute, loss_ref):
            self.assertEqual(loss1, loss2)

    def test_normal_random(self):
        input_size = 1024
        batch_size = 2

        loss_recompute = self.run_model(
            batch_size, input_size, random_handle=None, use_recompute=True
        )
        loss_ref = self.run_model(
            batch_size, input_size, random_handle=None, use_recompute=False
        )

        for loss1, loss2 in zip(loss_recompute, loss_ref):
            self.assertEqual(loss1, loss2)


_manager = async_offload._manager

# 128 MiB fp32, so the D2H is still in flight right after forward.
_BIG = [8192, 4096]

# Each child takes ~15s; fail well inside the 120s ctest budget on a hang.
_CHILD_TIMEOUT_S = 60


def _has_cuda():
    return (
        paddle.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0
    )


def _seg(x, w):
    return paddle.tanh(x) * w + paddle.sin(w)


def _seg_one(x):
    return paddle.tanh(x) * 2.0


def _expected_seg_one_grad(x_np):
    return 2.0 * (1.0 - np.tanh(x_np) ** 2)


def _busy(n=16, size=4096):
    a = paddle.randn([size, size])
    b = paddle.randn([size, size])
    with paddle.no_grad():
        for _ in range(n):
            c = paddle.matmul(a, b)
    return c


def _pending_d2h():
    return [
        p
        for dev in _manager._devices.values()
        for p in dev.pending
        if p.kind == "d2h"
    ]


def _finish_d2h():
    for dev in _manager._devices.values():
        for p in dev.pending:
            if p.kind == "d2h":
                p.event.synchronize()
    _poll()


def _poll():
    with _manager._lock:
        _manager._poll_locked()


def _drain():
    with _manager._lock:
        for dev in _manager._devices.values():
            for p in dev.pending:
                p.event.synchronize()
        _manager._poll_locked()
        for dev in _manager._devices.values():
            dev.prefetched.clear()
            dev.forward_states.clear()
            dev.prefetch_failed = False


def _pending_gpu_ptrs(dev):
    ptrs = set()
    stack = [p.resources for p in dev.pending]
    while stack:
        r = stack.pop()
        if isinstance(r, (tuple, list)):
            stack.extend(r)
        elif r._is_initialized() and r.place.is_gpu_place():
            ptrs.add(r.data_ptr())
    return ptrs


def _reload_hit_recorder():
    hits = []
    orig = _manager.reload

    def wrapped(state, place):
        dev = _manager._devices.get(state.device_id)
        entry = dev.prefetched.get(id(state)) if dev is not None else None
        hits.append(entry is not None and entry.state_ref() is state)
        return orig(state, place)

    return hits, wrapped


class TestRecomputeAsyncOffload(unittest.TestCase):
    def setUp(self):
        if not _has_cuda():
            self.skipTest("offload_async needs a CUDA device")

    def tearDown(self):
        _drain()

    def _expected_hits(self, n_seg):
        # The first backward segment has nothing prefetched.
        return [False] + [True] * (n_seg - 1)

    def _run_chain(self, mode, dtype="float32", n_seg=4):
        paddle.seed(1)
        x0 = paddle.randn([64, 128]).astype(dtype)
        x0.stop_gradient = False
        w = paddle.randn([64, 128]).astype(dtype)
        w.stop_gradient = False
        h = x0 * 1.0
        for _ in range(n_seg):
            if mode == "none":
                h = _seg(h, w)
            else:
                # Only offload h: it is consumed by this segment alone.
                h = recompute(
                    _seg,
                    h,
                    w,
                    offload_indices=[0],
                    offload_async=(mode == "async"),
                )
        h.astype("float32").sum().backward()
        return [t.astype("float32").numpy() for t in (h, x0.grad, w.grad)]

    def test_grad_matches_bfloat16(self):
        sync = self._run_chain("sync", dtype="bfloat16", n_seg=2)
        async_ = self._run_chain("async", dtype="bfloat16", n_seg=2)
        for s, a in zip(sync, async_):
            np.testing.assert_array_equal(a, s)

    def test_flatten_containers(self):
        def fn(x, pair):
            return _seg(x, pair[0]) + pair[1] * 3.0

        def run(offload_async):
            paddle.seed(2)
            x0, w, v = (paddle.randn([32, 64]) for _ in range(3))
            for t in (x0, w, v):
                t.stop_gradient = False
            x = x0 * 1.0
            vv = v * 1.0
            out = recompute(
                fn,
                x,
                [w, vv],
                offload_indices=[0, 2],
                offload_async=offload_async,
                flatten_containers=True,
            )
            out.sum().backward()
            return [t.numpy() for t in (out, x0.grad, w.grad, v.grad)]

        for s, a in zip(run(False), run(True)):
            np.testing.assert_array_equal(a, s)

    def test_mixed_eligible_and_fallback(self):
        # c is a CPU leaf: offloaded synchronously; x goes async.
        def fn(x, c):
            return paddle.tanh(x) * c.cuda()

        def run(offload_async):
            paddle.seed(3)
            x0 = paddle.randn([16, 32])
            x0.stop_gradient = False
            c = paddle.randn([16, 32]).cpu()
            x = x0 * 1.0
            out = recompute(
                fn, x, c, offload_indices=[0, 1], offload_async=offload_async
            )
            if offload_async:
                swaps = _pending_d2h()[-1].swaps
                self.assertEqual(len(swaps), 1)
            out.sum().backward()
            return out.numpy(), x0.grad.numpy()

        for s, a in zip(run(False), run(True)):
            np.testing.assert_array_equal(a, s)

    def test_copy_is_async_and_leaf_stays_readable(self):
        x0 = paddle.randn(_BIG)
        x0.stop_gradient = False
        x = x0 * 1.0
        x_np = x.numpy()
        keep = _busy()
        out = recompute(_seg_one, x, offload_indices=[0], offload_async=True)
        pending = _pending_d2h()
        self.assertTrue(pending)
        self.assertFalse(pending[-1].event.query())
        self.assertTrue(x.place.is_gpu_place())
        np.testing.assert_array_equal((x * 1.0).numpy(), x_np)
        np.testing.assert_array_equal(x.numpy(), x_np)

        _drain()
        self.assertTrue(x.place.is_cuda_pinned_place())
        np.testing.assert_array_equal(x.numpy(), x_np)

        out.sum().backward()
        np.testing.assert_allclose(
            x0.grad.numpy(), _expected_seg_one_grad(x_np), rtol=1e-5, atol=1e-6
        )
        del keep

    def test_clear_inflight(self):
        nbytes = _BIG[0] * _BIG[1] * 4
        for clear in ("_clear_dataptr", "_clear_data"):
            with self.subTest(clear=clear):
                x0 = paddle.randn(_BIG)
                x0.stop_gradient = False
                x = x0 * 1.0
                x_np = x0.numpy()
                keep = _busy()
                out = recompute(
                    _seg_one, x, offload_indices=[0], offload_async=True
                )
                self.assertFalse(_pending_d2h()[-1].event.query())
                # Models pipeline freeing the stage input while D2H runs.
                getattr(x, clear)()
                noise = paddle.full(_BIG, 9.0)
                mem_before = paddle.device.cuda.memory_allocated()
                _drain()
                # The source is freed even when PyLayer still holds the impl.
                freed = mem_before - paddle.device.cuda.memory_allocated()
                self.assertGreaterEqual(freed, nbytes)
                self.assertFalse(x._is_initialized())

                out.sum().backward()
                np.testing.assert_allclose(
                    x0.grad.numpy(),
                    _expected_seg_one_grad(x_np),
                    rtol=1e-5,
                    atol=1e-6,
                )
                del keep, noise, out, x, x0

    def test_backward_target_block_reuse(self):
        x0 = paddle.randn(_BIG)
        x0.stop_gradient = False
        x = x0 * 1.0
        x_np = x0.numpy()
        out = recompute(_seg_one, x, offload_indices=[0], offload_async=True)
        _drain()

        paddle.device.cuda.empty_cache()
        tmp = paddle.full(_BIG, 1.0)
        keep = _busy()
        reader = tmp + 0.5  # pending reader of tmp's block
        del tmp  # the H2D target may now get this block
        out.sum().backward()
        np.testing.assert_array_equal(
            reader.numpy(), np.full(_BIG, 1.5, dtype="float32")
        )
        np.testing.assert_allclose(
            x0.grad.numpy(), _expected_seg_one_grad(x_np), rtol=1e-5, atol=1e-6
        )
        del keep

    def test_prefetch_hits_and_grad(self):
        eager = self._run_chain("none")
        sync = self._run_chain("sync")
        hits, wrapped = _reload_hit_recorder()
        with mock.patch.object(_manager, "reload", new=wrapped):
            async_ = self._run_chain("async")
        self.assertEqual(hits, self._expected_hits(4))
        for e, s, a in zip(eager, sync, async_):
            np.testing.assert_array_equal(a, s)
            np.testing.assert_allclose(a, e, rtol=1e-5, atol=1e-6)

    def test_prefetch_disabled_fallback(self):
        sync = self._run_chain("sync")
        hits, wrapped = _reload_hit_recorder()
        with (
            mock.patch.object(async_offload, "_PREFETCH_ENABLED", False),
            mock.patch.object(_manager, "reload", new=wrapped),
        ):
            async_ = self._run_chain("async")
        self.assertEqual(hits, [False] * 4)
        for s, a in zip(sync, async_):
            np.testing.assert_array_equal(a, s)

    def test_prefetch_non_lifo_fallback(self):
        place = _current_expected_place()
        a = paddle.randn([16, 32])
        b = paddle.randn([16, 32])
        a_np, b_np = a.numpy(), b.numpy()
        sa = _manager.begin_offload({0: a})
        sb = _manager.begin_offload({0: b})
        sa.d2h_done.synchronize()
        sb.d2h_done.synchronize()
        dev = _manager._devices[sa.device_id]

        ra = _manager.reload(sb, place)  # pops sb, prefetches sa
        self.assertIn(id(sa), dev.prefetched)
        self.assertIn("prefetch_h2d", [p.kind for p in dev.pending])
        np.testing.assert_array_equal(ra[0].numpy(), b_np)

        # Out-of-order reload must fall back and keep sa's prefetched entry.
        rb2 = _manager.reload(sb, place)
        self.assertIn(id(sa), dev.prefetched)
        np.testing.assert_array_equal(rb2[0].numpy(), b_np)

        ra2 = _manager.reload(sa, place)
        self.assertNotIn(id(sa), dev.prefetched)
        np.testing.assert_array_equal(ra2[0].numpy(), a_np)

    def test_reload_other_place_cleans_state(self):
        place = _current_expected_place()
        a = paddle.randn([16, 32])
        b = paddle.randn([16, 32])
        a_np, b_np = a.numpy(), b.numpy()
        sa = _manager.begin_offload({0: a})
        sb = _manager.begin_offload({0: b})
        dev = _manager._devices[sa.device_id]

        rb = _manager.reload(sb, place)  # prefetches sa
        self.assertIn(id(sa), dev.prefetched)
        np.testing.assert_array_equal(rb[0].numpy(), b_np)

        ra = _manager.reload(sa, paddle.CPUPlace())
        self.assertTrue(ra[0].place.is_cpu_place())
        np.testing.assert_array_equal(ra[0].numpy(), a_np)
        self.assertNotIn(id(sa), dev.prefetched)
        self.assertEqual(dev.forward_states, [])

        # Reloading to another place must not prefetch the predecessor.
        d = paddle.randn([16, 32])
        d_np = d.numpy()
        sc = _manager.begin_offload({0: paddle.randn([16, 32])})
        sd = _manager.begin_offload({0: d})
        rd = _manager.reload(sd, paddle.CPUPlace())
        np.testing.assert_array_equal(rd[0].numpy(), d_np)
        self.assertEqual(dev.prefetched, {})
        self.assertEqual([r() for r in dev.forward_states], [sc])

    def test_prefetch_failure_disables_for_process(self):
        sync = self._run_chain("sync")
        self._run_chain("async")  # creates the device offloader
        dev = _manager._devices[async_offload._current_gpu_id()]
        hits, wrapped = _reload_hit_recorder()
        with (
            mock.patch.object(
                dev.prefetch_stream,
                "wait_event",
                side_effect=MemoryError("injected"),
            ) as failing,
            mock.patch.object(_manager, "reload", new=wrapped),
            self.assertLogs(logger, level="WARNING") as logs,
        ):
            runs = [self._run_chain("async") for _ in range(2)]
        # One failed attempt, then no retries in later steps.
        self.assertEqual(failing.call_count, 1)
        self.assertEqual(len(logs.records), 1)
        self.assertIn("rest of this process", logs.output[0])
        # Still disabled once the failure cause is gone.
        with mock.patch.object(_manager, "reload", new=wrapped):
            runs.append(self._run_chain("async"))
        self.assertEqual(hits, [False] * 12)
        for run in runs:
            for s, a in zip(sync, run):
                np.testing.assert_array_equal(a, s)

    def test_prefetch_clear_dataptr(self):
        def run(offload_async, clear):
            paddle.seed(8)
            x0 = paddle.randn([64, 128])
            x0.stop_gradient = False
            w = paddle.randn([64, 128])
            w.stop_gradient = False
            x = x0 * 1.0
            h = recompute(
                _seg, x, w, offload_indices=[0], offload_async=offload_async
            )
            h = recompute(
                _seg, h, w, offload_indices=[0], offload_async=offload_async
            )
            if clear:
                x._clear_dataptr()
            h.sum().backward()
            return [t.numpy() for t in (h, x0.grad, w.grad)]

        sync = run(False, False)
        async_clear = run(True, True)
        for s, a in zip(sync, async_clear):
            np.testing.assert_array_equal(a, s)

    def test_prefetch_backward_target_block_reuse(self):
        def run(offload_async, reuse):
            paddle.seed(6)
            x0 = paddle.randn(_BIG)
            x0.stop_gradient = False
            w = paddle.randn(_BIG)
            w.stop_gradient = False
            h = x0 * 1.0
            for _ in range(4):
                h = recompute(
                    _seg,
                    h,
                    w,
                    offload_indices=[0],
                    offload_async=offload_async,
                )
            if offload_async:
                _finish_d2h()
            reader, keep = None, None
            if reuse:
                paddle.device.cuda.empty_cache()
                tmp = paddle.full(_BIG, 1.0)
                keep = _busy()
                reader = tmp + 0.5  # pending reader of tmp's block
                del tmp
            h.sum().backward()
            if reader is not None:
                np.testing.assert_array_equal(
                    reader.numpy(), np.full(_BIG, 1.5, dtype="float32")
                )
                del keep
            return x0.grad.numpy(), w.grad.numpy()

        sync_g = run(False, False)
        async_g = run(True, True)
        for s, a in zip(sync_g, async_g):
            np.testing.assert_array_equal(a, s)

    def test_prefetch_reused_block_waits_main_reader(self):
        place = _current_expected_place()
        paddle.device.synchronize()
        paddle.device.cuda.empty_cache()  # makes the block reuse below exact
        vals = [paddle.randn(_BIG) for _ in range(4)]
        np_vals = [v.numpy() for v in vals]
        states = [_manager.begin_offload({0: v}) for v in vals]
        dev = _manager._devices[states[0].device_id]
        _finish_d2h()

        r3 = _manager.reload(states[3], place)  # miss; prefetches states[2]
        r2 = _manager.reload(states[2], place)  # consumes target A
        np.testing.assert_array_equal(r2[0].numpy(), np_vals[2])
        ptr_a = r2[0].data_ptr()
        # A kernel's first launch under lazy module loading syncs the device.
        r2[0] + 0.5
        keep = _busy(4, 8192)
        reader = r2[0] + 0.5  # pending main-stream reader of A
        del r2
        # The prefetch for states[0] reuses A while the reader is pending.
        r1 = _manager.reload(states[1], place)
        self.assertEqual(
            dev.prefetched[id(states[0])].targets[0].data_ptr(), ptr_a
        )
        np.testing.assert_array_equal(reader.numpy(), np_vals[2] + 0.5)
        np.testing.assert_array_equal(r1[0].numpy(), np_vals[1])
        r0 = _manager.reload(states[0], place)
        np.testing.assert_array_equal(r0[0].numpy(), np_vals[0])
        del keep, r3

    def test_prefetch_dropped_target_waits_h2d(self):
        place = _current_expected_place()
        paddle.device.synchronize()
        paddle.device.cuda.empty_cache()
        vals = [paddle.randn(_BIG) for _ in range(2)]
        s0, s1 = (_manager.begin_offload({0: v}) for v in vals)
        dev = _manager._devices[s1.device_id]
        _finish_d2h()
        # A kernel's first launch under lazy module loading syncs the device.
        paddle.full(_BIG, 7.0)
        paddle.device.synchronize()
        paddle.device.cuda.empty_cache()  # leaves the target as the only fit

        keep = _busy(4, 8192)  # holds the prefetch H2D back
        r1 = _manager.reload(s1, place)  # prefetches s0
        ptr = dev.prefetched[id(s0)].targets[0].data_ptr()
        del s0
        _poll()  # drops the dead state's target with its H2D unfinished
        self.assertEqual(dev.prefetched, {})
        x = paddle.full(_BIG, 7.0)
        self.assertEqual(x.data_ptr(), ptr)
        np.testing.assert_array_equal(x.numpy(), np.full(_BIG, 7.0, "float32"))
        np.testing.assert_array_equal(r1[0].numpy(), vals[1].numpy())
        del keep

    def test_prefetch_nested_recompute(self):
        def run(offload_async):
            paddle.seed(9)
            x0 = paddle.randn([64, 128])
            x0.stop_gradient = False
            w = paddle.randn([64, 128])
            w.stop_gradient = False

            def inner(z):
                return _seg(z, w)

            def outer(h):
                z = h * 1.0
                y = recompute(
                    inner, z, offload_indices=[0], offload_async=offload_async
                )
                return paddle.tanh(y) * 2.0

            out = recompute(
                outer,
                x0 * 1.0,
                offload_indices=[0],
                offload_async=offload_async,
            )
            out.sum().backward()
            return [t.numpy() for t in (out, x0.grad, w.grad)]

        sync = run(False)
        hits, wrapped = _reload_hit_recorder()
        with mock.patch.object(_manager, "reload", new=wrapped):
            async_ = run(True)
        # Only the replayed inner segment is reloaded and it has no predecessor.
        self.assertEqual(hits, [False, False])
        for s, a in zip(sync, async_):
            np.testing.assert_array_equal(a, s)

    def test_prefetch_interleaved_1f1b(self):
        place = _current_expected_place()

        def forward_batch(n=3):
            vals = [paddle.randn([16, 32]) for _ in range(n)]
            np_vals = [v.numpy() for v in vals]
            states = [_manager.begin_offload({0: v}) for v in vals]
            return states, np_vals

        mb1 = forward_batch()
        mb2 = forward_batch()
        dev = _manager._devices[mb1[0][0].device_id]
        hits, wrapped = _reload_hit_recorder()
        got, want = [], []
        keep = _busy(4, 8192)  # keeps main-stream H2Ds unfinished
        with mock.patch.object(_manager, "reload", new=wrapped):
            for states, np_vals in (mb1, mb2):
                for state, val in zip(reversed(states), reversed(np_vals)):
                    r = _manager.reload(state, place)
                    _manager.finish_backward(state)
                    got.append(r[0])
                    want.append(val)
                if states is mb1:
                    self.assertEqual(len(dev.forward_states), 3)
        # The last reload of all in-flight microbatches frees everything.
        self.assertEqual(dev.pending, [])
        self.assertEqual(dev.prefetched, {})
        self.assertEqual(hits, [False, True, True, False, True, True])
        for g, w in zip(got, want):
            np.testing.assert_array_equal(g.numpy(), w)
        del keep

    def test_backward_releases_all_offload_buffers(self):
        def step(offload_async):
            paddle.seed(12)
            x0 = paddle.randn(_BIG)
            x0.stop_gradient = False
            w = paddle.randn(_BIG)
            w.stop_gradient = False
            h = x0 * 1.0
            for _ in range(4):
                h = recompute(
                    _seg,
                    h,
                    w,
                    offload_indices=[0],
                    offload_async=offload_async,
                )
            h.sum().backward()
            if offload_async:
                for dev in _manager._devices.values():
                    self.assertEqual(dev.pending, [])
                    self.assertEqual(dev.prefetched, {})
                    self.assertEqual(dev.forward_states, [])
            del h
            paddle.device.synchronize()
            paddle.empty([1])  # processes the allocator's deferred frees
            paddle.device.synchronize()
            return paddle.device.cuda.memory_allocated()

        sync_mem = step(False)
        async_mem = step(True)
        self.assertEqual(async_mem, sync_mem)

    def test_prefetch_evicted_target_released(self):
        place = _current_expected_place()
        vals = [paddle.randn(_BIG) for _ in range(4)]
        np_vals = [v.numpy() for v in vals]
        a1, a2, b1, b2 = (_manager.begin_offload({0: v}) for v in vals)
        dev = _manager._devices[a1.device_id]
        _finish_d2h()

        _manager.reload(b2, place)  # prefetches b1
        r = _manager.reload(a2, place)  # prefetches a1, evicting b1
        np.testing.assert_array_equal(r[0].numpy(), np_vals[1])
        self.assertNotIn(id(b1), dev.prefetched)
        live_targets = {
            t.data_ptr()
            for entry in dev.prefetched.values()
            for t in entry.targets.values()
        }
        self.assertTrue(_pending_gpu_ptrs(dev) <= live_targets)
        for state, val in ((b1, np_vals[2]), (a1, np_vals[0])):
            r = _manager.reload(state, place)
            np.testing.assert_array_equal(r[0].numpy(), val)

    def test_training_steps_match_sync(self):
        def train(offload_async):
            paddle.seed(11)
            x0 = paddle.randn([128, 128])
            x0.stop_gradient = True
            w = paddle.randn([128, 128])
            w.stop_gradient = False
            opt = paddle.optimizer.SGD(learning_rate=0.1, parameters=[w])
            losses, w_vals = [], []
            for _ in range(3):
                h = x0 * 1.0
                for _ in range(3):
                    h = recompute(
                        _seg,
                        h,
                        w,
                        offload_indices=[0],
                        offload_async=offload_async,
                    )
                loss = (h * h).sum()
                loss.backward()
                opt.step()
                opt.clear_grad()
                losses.append(float(loss.numpy()))
                w_vals.append(w.numpy().copy())
            return losses, w_vals

        sync_losses, sync_w = train(False)
        hits, wrapped = _reload_hit_recorder()
        with mock.patch.object(_manager, "reload", new=wrapped):
            async_losses, async_w = train(True)
        self.assertEqual(hits, self._expected_hits(3) * 3)
        self.assertEqual(async_losses, sync_losses)
        for s, a in zip(sync_w, async_w):
            np.testing.assert_array_equal(a, s)

    def test_early_replay_reloads_once(self):
        x0 = paddle.randn([64, 128])
        x0.stop_gradient = False
        x = x0 * 1.0
        x_np = x0.numpy()
        handle = RecomputeHandle()
        hits, wrapped = _reload_hit_recorder()
        with mock.patch.object(_manager, "reload", new=wrapped):
            out = handle.recompute(
                _seg_one, x, offload_indices=[0], offload_async=True
            )
            handle.replay()
            self.assertTrue(handle.is_replayed)
            out.sum().backward()
        # Backward reuses the replay's restored outputs: reload only once.
        self.assertEqual(hits, [False])
        np.testing.assert_allclose(
            x0.grad.numpy(), _expected_seg_one_grad(x_np), rtol=1e-5, atol=1e-6
        )

    def test_eligible(self):
        self.assertTrue(_manager.eligible(paddle.randn([4, 4])))
        self.assertFalse(_manager.eligible(paddle.randn([4, 4]).cpu()))
        self.assertFalse(_manager.eligible(paddle.zeros([0, 4])))
        strided = paddle.as_strided(paddle.randn([16]), [4, 4], [1, 4])
        if strided.is_contiguous():
            self.skipTest("stride kernels disabled")
        self.assertFalse(_manager.eligible(strided))

    def test_cuda_graph_capture_rejected(self):
        x0 = paddle.randn([8, 8])
        x0.stop_gradient = False
        with (
            mock.patch.object(
                paddle.device, "is_current_stream_capturing", return_value=True
            ),
            self.assertRaises(RuntimeError),
        ):
            recompute(
                _seg_one, x0 * 1.0, offload_indices=[0], offload_async=True
            )


class TestRecomputeAsyncOffloadAllocators(unittest.TestCase):
    """Allocator flags are read at startup, so these run in child processes."""

    def setUp(self):
        if not _has_cuda():
            self.skipTest("offload_async needs a CUDA device")

    def _run_child(self, flags, tests):
        env = dict(os.environ, **flags)
        cmd = [sys.executable, os.path.abspath(__file__), "-v"]
        cmd += [f"TestRecomputeAsyncOffload.{t}" for t in tests]
        try:
            proc = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                timeout=_CHILD_TIMEOUT_S,
            )
        except subprocess.TimeoutExpired as e:
            # On POSIX the partial output is bytes even with text=True.
            out = "".join(
                s.decode(errors="replace") if isinstance(s, bytes) else s
                for s in (e.stdout, e.stderr)
                if s
            )
            self.fail(f"child timed out after {e.timeout}s:\n{out}")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_without_stream_safe_allocator(self):
        self._run_child(
            {"FLAGS_use_stream_safe_cuda_allocator": "0"},
            tests=[
                "test_clear_inflight",
                "test_backward_target_block_reuse",
                "test_prefetch_hits_and_grad",
                "test_prefetch_reused_block_waits_main_reader",
                "test_prefetch_dropped_target_waits_h2d",
            ],
        )

    def test_with_vmm_v2_allocator(self):
        if sys.platform == "win32":
            self.skipTest("VMM v2 allocator is not built on Windows")
        self._run_child(
            {"FLAGS_use_vmm_auto_growth_best_fit_allocator_v2": "1"},
            tests=[
                "test_training_steps_match_sync",
                "test_prefetch_hits_and_grad",
            ],
        )


if __name__ == '__main__':
    unittest.main()
