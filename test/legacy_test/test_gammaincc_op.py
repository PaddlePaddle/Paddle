# Copyright (c) 2023 PaddlePaddle Authors. All Rights Reserved.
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

import numpy as np
from op_test import OpTest, get_device_place, is_custom_device
from scipy import special
from utils import static_guard

import paddle
from paddle.base import core


def ref_gammaincc(x, y):
    return special.gammaincc(x, y)


class TestGammainccOp(OpTest):
    def setUp(self):
        self.op_type = 'gammaincc'
        self.python_api = paddle.gammaincc
        self.init_dtype_type()
        self.init_shape()
        self.x = np.random.random(self.shape).astype(self.dtype) + 1
        self.y = np.random.random(self.shape).astype(self.dtype) + 1
        self.inputs = {'x': self.x, 'y': self.y}
        out = ref_gammaincc(self.x, self.y)
        self.outputs = {'out': out}

    def init_shape(self):
        self.shape = (3, 40)

    def init_dtype_type(self):
        self.dtype = np.float64

    def test_check_output(self):
        self.check_output(check_pir=True, check_symbol_infer=False)

    def test_check_grad(self):
        self.check_grad(['y'], 'out', check_pir=True)


class TestGammainccOpFp32(TestGammainccOp):
    def init_dtype_type(self):
        self.dtype = np.float32


class TestGammainccOpApi(unittest.TestCase):
    def setUp(self):
        self.shape = [2, 3, 4, 5]
        self.init_dtype_type()
        self.x_np = np.random.random(self.shape).astype(self.dtype) + 1
        self.y_np = np.random.random(self.shape).astype(self.dtype) + 1
        self.place = (
            get_device_place()
            if (core.is_compiled_with_cuda() or is_custom_device())
            else paddle.CPUPlace()
        )

    def init_dtype_type(self):
        self.dtype = "float64"

    def test_static_api(self):
        with static_guard():
            with paddle.static.program_guard(paddle.static.Program()):
                x = paddle.static.data('x', self.x_np.shape, self.x_np.dtype)
                y = paddle.static.data('y', self.y_np.shape, self.y_np.dtype)
                out = paddle.gammaincc(x, y)
                exe = paddle.static.Executor(self.place)
                (res,) = exe.run(
                    feed={'x': self.x_np, 'y': self.y_np}, fetch_list=[out]
                )
            out_ref = ref_gammaincc(self.x_np, self.y_np)
            np.testing.assert_allclose(out_ref, res, rtol=1e-6, atol=1e-6)

    def test_dygraph_api(self):
        x = paddle.to_tensor(self.x_np)
        y = paddle.to_tensor(self.y_np)
        out = paddle.gammaincc(x, y)
        out_ref = ref_gammaincc(self.x_np, self.y_np)
        np.testing.assert_allclose(out_ref, out.numpy(), rtol=1e-6, atol=1e-6)

    def test_x_le_zero_error(self):
        x = paddle.to_tensor(self.x_np)
        y = paddle.to_tensor(self.y_np)
        x[0] = -1
        self.assertRaises(ValueError, paddle.gammaincc, x, y)

    def test_a_le_zero_error(self):
        x = paddle.to_tensor(self.x_np)
        y = paddle.to_tensor(self.y_np)
        y[0] = -1
        self.assertRaises(ValueError, paddle.gammaincc, x, y)

    def test_dtype_error(self):
        with (
            static_guard(),
            # in static graph mode
            self.assertRaises(TypeError),
            paddle.static.program_guard(paddle.static.Program()),
        ):
            x = paddle.static.data(name="x", shape=self.shape, dtype="int32")
            y = paddle.static.data(name="y", shape=self.shape, dtype="int32")
            out = paddle.gammaincc(x, y)

        # in dynamic mode
        with (
            self.assertRaises(RuntimeError),
            paddle.base.dygraph.guard(),
        ):
            x = paddle.to_tensor(self.x_np, dtype="int32")
            y = paddle.to_tensor(self.y_np, dtype="int32")
            res = paddle.gammaincc(x, y)


class TestGammainccOpFp32Api(TestGammainccOpApi):
    def init_dtype_type(self):
        self.dtype = "float32"


class TestGammainccOp_ZeroSize(TestGammainccOp):
    def init_shape(self):
        self.shape = (0, 40)


class TestGammainccOp_ZeroSize2(TestGammainccOp):
    def init_shape(self):
        self.shape = (0, 0)


class TestGammainccBroadcastAndInplace(unittest.TestCase):
    def setUp(self):
        self.places = [paddle.CPUPlace()]
        if core.is_compiled_with_cuda():
            self.places.append(paddle.CUDAPlace(0))

    def test_inplace_broadcast_shape_expand_error(self):
        for place in self.places:
            with paddle.base.dygraph.guard(place):
                for y_shape in ([1, 1], [1, 2], [2, 3]):
                    x = paddle.to_tensor([2.0], dtype='float32')
                    y = paddle.ones(y_shape, dtype='float32')
                    with self.assertRaises(ValueError):
                        x.gammaincc_(y)
                    self.assertEqual(list(x.shape), [1])
                    np.testing.assert_allclose(x.numpy(), np.array([2.0]))

                    x_c = paddle.to_tensor([2.0], dtype='float32')
                    with self.assertRaises(ValueError):
                        x_c.gammainc_(y)
                    self.assertEqual(list(x_c.shape), [1])
                    np.testing.assert_allclose(x_c.numpy(), np.array([2.0]))

                x_scalar = paddle.to_tensor(2.0, dtype='float32')
                with self.assertRaises(ValueError):
                    x_scalar.gammaincc_(paddle.ones([1], dtype='float32'))
                self.assertEqual(list(x_scalar.shape), [])

                base = paddle.arange(1, 7, dtype='float32').reshape([2, 3])
                x_view = base[:, :1]
                orig_strides = list(x_view.strides)
                with self.assertRaises(ValueError):
                    x_view.gammaincc_(paddle.ones([2, 3], dtype='float32'))
                self.assertEqual(list(x_view.shape), [2, 1])
                self.assertEqual(list(x_view.strides), orig_strides)

    def test_inplace_valid_broadcast(self):
        for place in self.places:
            with paddle.base.dygraph.guard(place):
                x_np = np.array([[2.0, 3.0], [4.0, 5.0]], dtype=np.float64)
                y_np = np.array([1.0, 2.0], dtype=np.float64)
                x = paddle.to_tensor(x_np)
                y = paddle.to_tensor(y_np)
                out = x.gammaincc_(y)
                self.assertEqual(list(x.shape), [2, 2])
                np.testing.assert_allclose(
                    out.numpy(),
                    ref_gammaincc(x_np, y_np),
                    rtol=1e-6,
                    atol=1e-6,
                )

    def test_out_of_place_broadcast_forward_and_backward(self):
        for place in self.places:
            with paddle.base.dygraph.guard(place):
                for x_shape, y_shape in (
                    ((2, 1), (1, 3)),
                    ((2, 3), (3,)),
                    ((1,), (2, 3)),
                    ((), (2, 3)),
                    ((2, 3), ()),
                ):
                    x_np = np.linspace(1.5, 3.5, int(np.prod(x_shape))).reshape(
                        x_shape
                    )
                    y_np = np.linspace(1.2, 2.8, int(np.prod(y_shape))).reshape(
                        y_shape
                    )
                    x = paddle.to_tensor(x_np, dtype='float64')
                    y = paddle.to_tensor(y_np, dtype='float64')
                    y.stop_gradient = False
                    out = paddle.gammaincc(x, y)
                    np.testing.assert_allclose(
                        out.numpy(),
                        ref_gammaincc(x_np, y_np),
                        rtol=1e-6,
                        atol=1e-6,
                    )
                    out.sum().backward()
                    eps = 1e-6
                    y_grad_ref = (
                        ref_gammaincc(x_np, y_np + eps)
                        - ref_gammaincc(x_np, y_np - eps)
                    ) / (2.0 * eps)
                    while y_grad_ref.ndim > y_np.ndim:
                        y_grad_ref = y_grad_ref.sum(axis=0)
                    for axis, dim in enumerate(y_np.shape):
                        if dim == 1 and y_grad_ref.shape[axis] > 1:
                            y_grad_ref = y_grad_ref.sum(axis=axis, keepdims=True)
                    np.testing.assert_allclose(
                        y.grad.numpy(), y_grad_ref, rtol=1e-5, atol=1e-5
                    )


if __name__ == "__main__":
    unittest.main()
