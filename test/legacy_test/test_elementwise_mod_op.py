#  Copyright (c) 2019 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import random
import unittest

import numpy as np
from op_test import (
    OpTest,
    convert_float_to_uint16,
    convert_uint16_to_float,
    get_device_place,
    is_custom_device,
)
from utils import dygraph_guard, static_guard

import paddle
from paddle import base, static
from paddle.base import core


class TestElementwiseModOp(OpTest):
    def init_kernel_type(self):
        self.use_onednn = False

    def setUp(self):
        self.op_type = "elementwise_mod"
        self.python_api = paddle.remainder
        self.axis = -1
        self.init_dtype()
        self.init_input_output()
        self.init_kernel_type()
        self.init_axis()

        self.inputs = {
            'X': OpTest.np_dtype_to_base_dtype(self.x),
            'Y': OpTest.np_dtype_to_base_dtype(self.y),
        }
        self.attrs = {'axis': self.axis, 'use_onednn': self.use_onednn}
        self.outputs = {'Out': self.out}

    def test_check_output(self):
        self.check_output(check_pir=True, check_symbol_infer=False)

    def init_input_output(self):
        self.x = np.random.uniform(0, 10000, [10, 10]).astype(self.dtype)
        self.y = np.random.uniform(0, 1000, [10, 10]).astype(self.dtype)
        self.out = np.mod(self.x, self.y)

    def init_dtype(self):
        self.dtype = np.int32

    def init_axis(self):
        pass


class TestElementwiseModOp_ZeroSize1(TestElementwiseModOp):
    def init_input_output(self):
        self.x = np.random.uniform(0, 10000, [0, 1]).astype(self.dtype)
        self.y = np.random.uniform(0, 1000, [0, 1]).astype(self.dtype)
        self.out = np.mod(self.x, self.y)


class TestElementwiseModOp_ZeroSize2(TestElementwiseModOp):
    def init_input_output(self):
        self.x = np.random.uniform(0, 10000, [6, 0, 1]).astype(self.dtype)
        self.y = np.random.uniform(0, 1000, [6, 1, 0]).astype(self.dtype)
        self.out = np.mod(self.x, self.y)


class TestElementwiseModOp_ZeroSize3(TestElementwiseModOp):
    def init_input_output(self):
        self.x = np.random.uniform(0, 10000, [1, 0, 4]).astype(self.dtype)
        self.y = np.random.uniform(0, 1000, [0, 1, 4]).astype(self.dtype)
        self.out = np.mod(self.x, self.y)


class TestElementwiseModOp_ZeroDim1(TestElementwiseModOp):
    def init_input_output(self):
        self.x = np.random.uniform(0, 10000, []).astype(self.dtype)
        self.y = np.random.uniform(0, 1000, []).astype(self.dtype)
        self.out = np.mod(self.x, self.y)


class TestElementwiseModOp_ZeroDim2(TestElementwiseModOp):
    def init_input_output(self):
        self.x = np.random.uniform(0, 10000, [10, 10]).astype(self.dtype)
        self.y = np.random.uniform(0, 1000, []).astype(self.dtype)
        self.out = np.mod(self.x, self.y)


class TestElementwiseModOp_ZeroDim3(TestElementwiseModOp):
    def init_input_output(self):
        self.x = np.random.uniform(0, 10000, []).astype(self.dtype)
        self.y = np.random.uniform(0, 1000, [10, 10]).astype(self.dtype)
        self.out = np.mod(self.x, self.y)


class TestElementwiseModOp_scalar(TestElementwiseModOp):
    def init_input_output(self):
        scale_x = random.randint(0, 100000000)
        scale_y = random.randint(1, 100000000)
        self.x = (np.random.rand(2, 3, 4) * scale_x).astype(self.dtype)
        self.y = (np.random.rand(1) * scale_y + 1).astype(self.dtype)
        self.out = np.mod(self.x, self.y)


class TestElementwiseModOpFloat(TestElementwiseModOp):
    def init_dtype(self):
        self.dtype = np.float32

    def init_input_output(self):
        self.x = np.random.uniform(-1000, 1000, [10, 10]).astype(self.dtype)
        self.y = np.random.uniform(-100, 100, [10, 10]).astype(self.dtype)
        self.out = np.fmod(self.y + np.fmod(self.x, self.y), self.y)

    def test_check_output(self):
        self.check_output(check_pir=True)


@unittest.skipIf(
    not (core.is_compiled_with_cuda() or is_custom_device()),
    "core is not compiled with CUDA",
)
class TestElementwiseModFP16Op(TestElementwiseModOp):
    def init_dtype(self):
        self.dtype = np.float16

    def init_input_output(self):
        self.x = np.random.uniform(-1000, 1000, [10, 10]).astype(self.dtype)
        self.y = np.random.uniform(-100, 100, [10, 10]).astype(self.dtype)
        self.out = np.fmod(self.y + np.fmod(self.x, self.y), self.y)

    def test_check_output(self):
        self.check_output(check_pir=True)


class TestElementwiseModFP16Op_ZeroDim1(TestElementwiseModFP16Op):
    def init_input_output(self):
        self.x = np.random.uniform(0, 10000, []).astype(np.float16)
        self.y = np.random.uniform(0, 1000, []).astype(np.float16)
        self.out = np.fmod(self.y + np.fmod(self.x, self.y), self.y)


class TestElementwiseModFP16Op_ZeroDim2(TestElementwiseModFP16Op):
    def init_input_output(self):
        self.x = np.random.uniform(0, 10000, [10, 10]).astype(np.float16)
        self.y = np.random.uniform(0, 1000, []).astype(np.float16)
        self.out = np.fmod(self.y + np.fmod(self.x, self.y), self.y)


class TestElementwiseModFP16Op_ZeroDim3(TestElementwiseModFP16Op):
    def init_input_output(self):
        self.x = np.random.uniform(0, 10000, []).astype(np.float16)
        self.y = np.random.uniform(0, 1000, [10, 10]).astype(np.float16)
        self.out = np.fmod(self.y + np.fmod(self.x, self.y), self.y)


@unittest.skipIf(
    not core.is_compiled_with_cuda()
    or not core.is_bfloat16_supported(get_device_place()),
    "core is not compiled with CUDA or not support the bfloat16",
)
class TestElementwiseModBF16Op(OpTest):
    def init_kernel_type(self):
        self.use_onednn = False

    def init_input_output(self):
        self.x = np.random.uniform(0, 10000, [10, 10]).astype(np.float32)
        self.x = convert_uint16_to_float(convert_float_to_uint16(self.x))
        self.y = np.random.uniform(0, 1000, [10, 10]).astype(np.float32)
        self.y = convert_uint16_to_float(convert_float_to_uint16(self.y))
        self.out = np.fmod(self.y + np.fmod(self.x, self.y), self.y)

    def setUp(self):
        self.op_type = "elementwise_mod"
        self.python_api = paddle.remainder
        self.public_python_api = paddle.remainder
        self.axis = -1
        self.init_dtype()
        self.init_input_output()
        self.init_kernel_type()
        self.init_axis()
        self.inputs = {
            'X': convert_float_to_uint16(OpTest.np_dtype_to_base_dtype(self.x)),
            'Y': convert_float_to_uint16(OpTest.np_dtype_to_base_dtype(self.y)),
        }
        self.attrs = {'axis': self.axis, 'use_onednn': self.use_onednn}
        self.outputs = {'Out': convert_float_to_uint16(self.out)}

    def test_check_output(self):
        place = get_device_place()
        self.check_output_with_place(
            place, check_pir=True, check_symbol_infer=False
        )

    def init_dtype(self):
        self.dtype = np.uint16

    def init_axis(self):
        pass


class TestElementwiseModBF16Op_ZeroDim1(TestElementwiseModBF16Op):
    def init_input(self):
        self.x = np.random.uniform(0, 10000, []).astype("float32")
        self.x = convert_uint16_to_float(convert_float_to_uint16(self.x))
        self.y = np.random.uniform(0, 1000, []).astype("float32")
        self.y = convert_uint16_to_float(convert_float_to_uint16(self.y))
        self.out = np.fmod(self.y + np.fmod(self.x, self.y), self.y)


class TestElementwiseModOpDouble(TestElementwiseModOpFloat):
    def init_dtype(self):
        self.dtype = np.float64


class TestElementwiseModOpComplex64(unittest.TestCase):
    def test_check_output(self):
        with dygraph_guard():
            dtype = "complex64"
            a = np.array([6 + 4j]).astype(dtype)
            b = np.array([3 + 5j]).astype(dtype)
            res = np.array([-2 + 2j]).astype(dtype)

            res_pd = paddle.remainder(paddle.to_tensor(a), paddle.to_tensor(b))
            np.testing.assert_allclose(res, res_pd.numpy())

            dtype = "complex64"
            a = np.array([6 + 4j]).astype(dtype)
            b = np.array([3 + 5j]).astype(dtype)
            res = np.array([-2 + 2j]).astype(dtype)

            res_pd = paddle.remainder(paddle.to_tensor(a), paddle.to_tensor(b))
            np.testing.assert_allclose(res, res_pd.numpy())

            with base.device_guard("cpu"):
                res_pd = paddle.remainder(
                    paddle.to_tensor(a), paddle.to_tensor(b)
                )
            np.testing.assert_allclose(res, res_pd.numpy())


class TestElementwiseModOpComplex128(unittest.TestCase):
    def test_check_output(self):
        with dygraph_guard():
            dtype = "complex128"
            a = np.array([6 + 4j]).astype(dtype)
            b = np.array([3 + 5j]).astype(dtype)
            res = np.array([-2 + 2j]).astype(dtype)

            res_pd = paddle.remainder(paddle.to_tensor(a), paddle.to_tensor(b))
            np.testing.assert_allclose(res, res_pd.numpy())

            with base.device_guard("cpu"):
                res_pd = paddle.remainder(
                    paddle.to_tensor(a), paddle.to_tensor(b)
                )
            np.testing.assert_allclose(res, res_pd.numpy())


class TestElementwiseDygraph(unittest.TestCase):
    def test_dygraph_same_shape(self):
        with dygraph_guard():
            dtypes = ['int32', 'int64', 'float32', 'float64']
            places = [paddle.CPUPlace()]
            if core.is_compiled_with_cuda():
                places.append(get_device_place())
            for dtype in dtypes:
                for place in places:
                    shape = [1, 2, 3, 4, 5]
                    x_np = np.random.uniform(-1000, 1000, shape).astype(dtype)
                    y_np = np.random.uniform(-1000, 1000, shape).astype(dtype)
                    # make sure all element in y is non-zero
                    y_np[np.isclose(y_np, 0)] = -1
                    z_np = np.remainder(x_np, y_np)
                    x = paddle.to_tensor(x_np, dtype=dtype, place=place)
                    x.stop_gradient = False
                    y = paddle.to_tensor(y_np, dtype=dtype, place=place)
                    y.stop_gradient = False
                    z = paddle.remainder(x, y)
                    self.assertEqual(z.dtype, x.dtype)
                    np.testing.assert_allclose(z_np, z.numpy())

    def test_dygraph_broadcast_to_x(self):
        with dygraph_guard():
            dtypes = ['int32', 'int64', 'float32', 'float64']
            places = [paddle.CPUPlace()]
            if core.is_compiled_with_cuda():
                places.append(get_device_place())
            for dtype in dtypes:
                for place in places:
                    x_shape = [2, 3, 4, 5]
                    y_shape = [1, 1, 5]
                    x_np = np.random.uniform(-1000, 1000, x_shape).astype(dtype)
                    y_np = np.random.uniform(-1000, 1000, y_shape).astype(dtype)
                    # make sure all element in y is non-zero
                    y_np[np.isclose(y_np, 0)] = -1
                    z_np = np.remainder(x_np, y_np)

                    x = paddle.to_tensor(x_np, dtype=dtype, place=place)
                    y = paddle.to_tensor(y_np, dtype=dtype, place=place)
                    z = paddle.remainder(x, y)
                    self.assertEqual(z.dtype, x.dtype)
                    np.testing.assert_allclose(z_np, z.numpy())

    def test_dygraph_broadcast_to_y(self):
        with dygraph_guard():
            dtypes = ['int32', 'int64', 'float32', 'float64']
            places = [paddle.CPUPlace()]
            if core.is_compiled_with_cuda():
                places.append(get_device_place())
            for dtype in dtypes:
                for place in places:
                    x_shape = [1, 1, 5]
                    y_shape = [2, 3, 4, 5]
                    x_np = np.random.uniform(-1000, 1000, x_shape).astype(dtype)
                    y_np = np.random.uniform(-1000, 1000, y_shape).astype(dtype)
                    # make sure all element in y is non-zero
                    y_np[np.isclose(y_np, 0)] = -1
                    z_np = np.remainder(x_np, y_np)

                    x = paddle.to_tensor(x_np, dtype=dtype, place=place)
                    y = paddle.to_tensor(y_np, dtype=dtype, place=place)
                    z = paddle.remainder(x, y)
                    self.assertEqual(z.dtype, x.dtype)
                    np.testing.assert_allclose(z_np, z.numpy())

    def test_dygraph_broadcast_to_z(self):
        with dygraph_guard():
            dtypes = ['int32', 'int64', 'float32', 'float64']
            places = [paddle.CPUPlace()]
            if core.is_compiled_with_cuda():
                places.append(get_device_place())
            for dtype in dtypes:
                for place in places:
                    x_shape = [1, 3, 1, 5]
                    y_shape = [2, 1, 4, 1]
                    x_np = np.random.uniform(-1000, 1000, x_shape).astype(dtype)
                    y_np = np.random.uniform(-1000, 1000, y_shape).astype(dtype)
                    # make sure all element in y is non-zero
                    y_np[np.isclose(y_np, 0)] = -1
                    z_np = np.remainder(x_np, y_np)

                    x = paddle.to_tensor(x_np, dtype=dtype, place=place)
                    y = paddle.to_tensor(y_np, dtype=dtype, place=place)
                    z = paddle.remainder(x, y)
                    self.assertEqual(z.dtype, x.dtype)
                    np.testing.assert_allclose(z_np, z.numpy())

    def test_dygraph_zero_size_shape(self):
        with dygraph_guard():
            dtypes = ['int32', 'int64', 'float32', 'float64']
            places = [paddle.CPUPlace()]
            if core.is_compiled_with_cuda():
                places.append(get_device_place())
            for dtype in dtypes:
                for place in places:
                    shape = [1, 2, 0, 4, 5]
                    x_np = np.random.uniform(-1000, 1000, shape).astype(dtype)
                    y_np = np.random.uniform(-1000, 1000, shape).astype(dtype)
                    # make sure all element in y is non-zero
                    y_np[np.isclose(y_np, 0)] = -1
                    z_np = np.remainder(x_np, y_np)
                    x = paddle.to_tensor(x_np, dtype=dtype, place=place)
                    x.stop_gradient = False
                    y = paddle.to_tensor(y_np, dtype=dtype, place=place)
                    y.stop_gradient = False
                    z = paddle.remainder(x, y)
                    self.assertEqual(z.dtype, x.dtype)
                    np.testing.assert_allclose(z_np, z.numpy())

    def test_check_grad(self):
        with dygraph_guard():
            dtypes = ['int32', 'int64', 'float32', 'float64']
            places = [paddle.CPUPlace()]  # only test in cpu
            if core.is_compiled_with_cuda():
                places.append(get_device_place())
            for dtype in dtypes:
                for place in places:
                    x_shape = [2, 1, 4, 1]
                    y_shape = [1, 3, 1, 5]
                    # x_shape = y_shape
                    x_np = np.random.uniform(-1000, 1000, x_shape).astype(dtype)
                    # make sure all element in y is non-zero
                    x_np[x_np == 0] = -1
                    y_np = np.random.uniform(-1000, 1000, y_shape).astype(dtype)
                    # make sure all element in y is non-zero
                    y_np[np.isclose(y_np, 0)] = -1
                    z_np = np.remainder(x_np, y_np)

                    x = paddle.to_tensor(
                        x_np, dtype=dtype, place=place, stop_gradient=False
                    )
                    y = paddle.to_tensor(
                        y_np, dtype=dtype, place=place, stop_gradient=False
                    )
                    z = paddle.remainder(x, y)
                    self.assertEqual(z.dtype, x.dtype)
                    np.testing.assert_allclose(z_np, z.numpy())

                    v_np = np.random.uniform(-1000, 1000, z_np.shape).astype(
                        dtype
                    )
                    v = paddle.to_tensor(v_np, dtype=dtype, place=place)
                    dx = paddle.grad(z, x, v, retain_graph=True)[0]

                    dx_np = v_np
                    for dim in range(len(x_shape)):
                        if dx_np.shape[dim] > x.shape[dim]:
                            dx_np = dx_np.sum(axis=dim, keepdims=True)
                    np.testing.assert_allclose(dx_np, dx.numpy(), 5e-5)

                    dy = paddle.grad(z, y, v, retain_graph=True)[0]
                    dy_np = -v_np * np.floor_divide(x_np, y_np)
                    for dim in range(len(y_shape)):
                        if dy_np.shape[dim] > y.shape[dim]:
                            dy_np = dy_np.sum(axis=dim, keepdims=True)
                    np.testing.assert_allclose(dy_np, dy.numpy(), 5e-5)

    def test_check_grad_zero_size(self):
        with dygraph_guard():
            dtypes = ['int32', 'int64', 'float32', 'float64']
            places = [paddle.CPUPlace()]  # only test in cpu
            if core.is_compiled_with_cuda():
                places.append(get_device_place())
            shape_combinations = [
                ([0], [0]),
                ([2, 0, 4], [1]),
                ([5, 0], [1, 5, 0]),
                ([0, 4], [2, 0, 4]),
                ([1, 0, 3], [1, 0, 3]),
                ([3, 0, 2], [3, 1, 2]),
                ([5, 1, 3], [5, 0, 3]),
                ([2, 1, 0, 1], [1, 0, 1, 5]),
            ]
            for dtype in dtypes:
                for place in places:
                    for x_shape, y_shape in shape_combinations:
                        x_np = np.random.uniform(-1000, 1000, x_shape).astype(
                            dtype
                        )
                        x_np[x_np == 0] = -1
                        y_np = np.random.uniform(-1000, 1000, y_shape).astype(
                            dtype
                        )
                        y_np[np.isclose(y_np, 0)] = -1
                        z_np = np.remainder(x_np, y_np)

                        x = paddle.to_tensor(
                            x_np, dtype=dtype, place=place, stop_gradient=False
                        )
                        y = paddle.to_tensor(
                            y_np, dtype=dtype, place=place, stop_gradient=False
                        )
                        z = paddle.remainder(x, y)
                        self.assertEqual(z.dtype, x.dtype)
                        np.testing.assert_allclose(z_np, z.numpy())

                        v_np = np.random.uniform(
                            -1000, 1000, z_np.shape
                        ).astype(dtype)
                        v = paddle.to_tensor(v_np, dtype=dtype, place=place)

                        dx = paddle.grad(z, x, v, retain_graph=True)[0]
                        dx_np = np.zeros_like(dx.numpy())
                        np.testing.assert_allclose(dx_np, dx.numpy(), 5e-5)

                        dy = paddle.grad(z, y, v, retain_graph=True)[0]
                        dy_np = np.zeros_like(dy.numpy())
                        np.testing.assert_allclose(dy_np, dy.numpy(), 5e-5)


class TestRemainderOp(unittest.TestCase):
    def setUp(self):
        self.np_x1 = np.array([2, 3, 8, 7]).astype('int64')
        self.np_y1 = np.array([1, 5, 3, 3]).astype('int64')
        self.z_expected1 = np.array([0, 3, 2, 1])

        self.np_x2 = np.array([-3.3, 11.5, -2, 3.5])
        self.np_y2 = np.array([-1.2, 2.0, 3.3, -2.3])
        self.z_expected2 = np.array([-0.9, 1.5, 1.3, -1.1])

        self.np_x3 = np.array([-3, 11, -2, 3])
        self.np_y3 = np.array([-1, 2, 3, -2])
        self.z_expected3 = np.array([0, 1, 1, -1])

    def _executed_api(self, x, y, name=None):
        return paddle.remainder(x, y, name)

    def test_dygraph(self):
        with dygraph_guard():
            x = paddle.to_tensor(self.np_x1)
            y = paddle.to_tensor(self.np_y1)
            z = self._executed_api(x, y)
            np_z = z.numpy()
            self.assertEqual((np_z == self.z_expected1).all(), True)

            x = paddle.to_tensor(self.np_x2)
            y = paddle.to_tensor(self.np_y2)
            z = x % y
            np.testing.assert_allclose(self.z_expected2, z.numpy(), rtol=1e-05)

            x = paddle.to_tensor(self.np_x3, dtype="int64")
            y = paddle.to_tensor(self.np_y3, dtype="int64")
            z = x % y
            np.testing.assert_allclose(self.z_expected3, z.numpy(), rtol=1e-05)

    def test_static(self):
        with static_guard():
            mp, sp = static.Program(), static.Program()
            with static.program_guard(mp, sp):
                x1 = static.data("x1", shape=[4], dtype="int64")
                y1 = static.data("y1", shape=[4], dtype="int64")
                z1 = self._executed_api(x1, y1)

                x2 = static.data("x2", shape=[4], dtype="float64")
                y2 = static.data("y2", shape=[4], dtype="float64")
                z2 = self._executed_api(x2, y2)

                x3 = static.data("x3", shape=[4], dtype="int64")
                y3 = static.data("y3", shape=[4], dtype="int64")
                z3 = self._executed_api(x3, y3)

            exe = static.Executor()
            exe.run(sp)
            [z_np1, z_np2, z_np3] = exe.run(
                mp,
                feed={
                    "x1": self.np_x1,
                    "y1": self.np_y1,
                    "x2": self.np_x2,
                    "y2": self.np_y2,
                    "x3": self.np_x3,
                    "y3": self.np_y3,
                },
                fetch_list=[z1, z2, z3],
            )
            np.testing.assert_allclose(self.z_expected1, z_np1, rtol=1e-05)
            np.testing.assert_allclose(self.z_expected2, z_np2, rtol=1e-05)
            np.testing.assert_allclose(self.z_expected3, z_np3, rtol=1e-05)


class TestRemainderInplaceOp(TestRemainderOp):
    def _executed_api(self, x, y, name=None):
        return x.remainder_(y, name)


class TestRemainderInplaceBroadcastSuccess(unittest.TestCase):
    def init_data(self):
        self.x_numpy = np.random.rand(2, 3, 4).astype('float')
        self.y_numpy = np.random.rand(3, 4).astype('float')

    def test_broadcast_success(self):
        paddle.disable_static()
        self.init_data()
        x = paddle.to_tensor(self.x_numpy)
        y = paddle.to_tensor(self.y_numpy)
        inplace_result = x.remainder_(y)
        numpy_result = self.x_numpy % self.y_numpy
        self.assertEqual((inplace_result.numpy() == numpy_result).all(), True)
        paddle.enable_static()


class TestRemainderInplaceBroadcastSuccess2(
    TestRemainderInplaceBroadcastSuccess
):
    def init_data(self):
        self.x_numpy = np.random.rand(1, 2, 3, 1).astype('float')
        self.y_numpy = np.random.rand(3, 1).astype('float')


class TestRemainderInplaceBroadcastSuccess3(
    TestRemainderInplaceBroadcastSuccess
):
    def init_data(self):
        self.x_numpy = np.random.rand(2, 3, 1, 5).astype('float')
        self.y_numpy = np.random.rand(1, 3, 1, 5).astype('float')


@unittest.skipIf(
    not core.is_compiled_with_cuda(), "core is not compiled with CUDA"
)
class TestElementwiseModOp_Stride(OpTest):
    no_need_check_grad = True

    def setUp(self):
        self.op_type = "elementwise_mod"
        self.python_api = paddle.remainder
        self.public_python_api = paddle.remainder
        self.transpose_api = paddle.transpose
        self.as_stride_api = paddle.as_strided
        self.init_dtype()
        self.init_input_output()

        self.inputs_stride = {
            'X': OpTest.np_dtype_to_base_dtype(self.x),
            'Y': OpTest.np_dtype_to_base_dtype(self.y_trans),
        }

        self.inputs = {
            'X': OpTest.np_dtype_to_base_dtype(self.x),
            'Y': OpTest.np_dtype_to_base_dtype(self.y),
        }

        self.outputs = {'Out': self.out}

    def init_dtype(self):
        self.dtype = np.float64
        self.val_dtype = np.float64

    def test_check_output(self):
        place = get_device_place()
        self.check_strided_forward = True
        self.check_output(
            place,
        )

    def init_input_output(self):
        self.strided_input_type = "transpose"
        self.x = np.random.uniform(0.1, 1, [13, 17]).astype(self.dtype)
        self.y = np.random.uniform(0.1, 1, [13, 17]).astype(self.dtype)
        self.out = self.x % self.y
        self.perm = [1, 0]
        self.y_trans = np.transpose(self.y, self.perm)

    def test_check_gradient(self):
        pass


class TestRemainderAPICompatibility(unittest.TestCase):
    def setUp(self):
        np.random.seed(123)
        paddle.enable_static()
        self.x_shape = [5, 6]
        self.y_shape = [5, 6]
        self.dtype = 'float32'
        self.init_data()

    def init_data(self):
        self.np_x_input = np.random.randint(0, 8, self.x_shape).astype(
            self.dtype
        )
        self.np_y_input = np.random.randint(3, 9, self.y_shape).astype(
            self.dtype
        )

    def test_dygraph_Compatibility(self):
        paddle.disable_static()
        x = paddle.to_tensor(self.np_x_input)
        y = paddle.to_tensor(self.np_y_input)
        paddle_dygraph_out = []
        # Position args (args)
        out1 = paddle.remainder(x, y)
        paddle_dygraph_out.append(out1)
        # Keywords args (kwargs) for paddle
        out2 = paddle.remainder(x=x, y=y)
        paddle_dygraph_out.append(out2)
        # Keywords args for torch
        out3 = paddle.remainder(input=x, other=y)
        paddle_dygraph_out.append(out3)
        # Combined args and kwargs
        out4 = paddle.remainder(x, other=y)
        paddle_dygraph_out.append(out4)
        # Tensor method args
        out5 = x.remainder(y)
        paddle_dygraph_out.append(out5)
        # Tensor method kwargs
        out6 = x.remainder(other=y)
        paddle_dygraph_out.append(out6)
        # Numpy reference  out
        ref_out = self.np_x_input % self.np_y_input
        # Check
        for out in paddle_dygraph_out:
            np.testing.assert_allclose(ref_out, out.numpy())
        paddle.enable_static()

    def test_static_Compatibility(self):
        main = paddle.static.Program()
        startup = paddle.static.Program()
        with base.program_guard(main, startup):
            x = paddle.static.data(
                name="x", shape=self.x_shape, dtype=self.dtype
            )
            y = paddle.static.data(
                name="y", shape=self.y_shape, dtype=self.dtype
            )
            # Position args (args)
            out1 = paddle.remainder(x, y)
            # Keywords args (kwargs) for paddle
            out2 = paddle.remainder(x=x, y=y)
            # Keywords args for torch
            out3 = paddle.remainder(input=x, other=y)
            # Combined args and kwargs
            out4 = paddle.remainder(x, other=y)
            # Tensor method args
            out5 = x.remainder(y)
            # Tensor method kwargs
            out6 = x.remainder(other=y)
            exe = base.Executor(paddle.CPUPlace())
            fetches = exe.run(
                main,
                feed={"x": self.np_x_input, "y": self.np_y_input},
                fetch_list=[out1, out2, out3, out4, out5, out6],
            )
            ref_out = self.np_x_input % self.np_y_input
            for out in fetches:
                np.testing.assert_allclose(out, ref_out)


# test y is a scalar
class TestRemainderAPICompatibility1(unittest.TestCase):
    def setUp(self):
        np.random.seed(123)
        paddle.enable_static()
        self.x_shape = [5, 6]
        self.dtype = 'float32'
        self.init_data()

    def init_data(self):
        self.np_x_input = np.random.randint(0, 8, self.x_shape).astype(
            self.dtype
        )
        self.np_y_input = 2

    def test_dygraph_Compatibility(self):
        paddle.disable_static()
        x = paddle.to_tensor(self.np_x_input)
        y = self.np_y_input
        paddle_dygraph_out = []
        # Position args (args)
        out1 = paddle.remainder(x, y)
        paddle_dygraph_out.append(out1)
        # Keywords args (kwargs) for paddle
        out2 = paddle.remainder(x=x, y=y)
        paddle_dygraph_out.append(out2)
        # Keywords args for torch
        out3 = paddle.remainder(input=x, other=y)
        paddle_dygraph_out.append(out3)
        # Combined args and kwargs
        out4 = paddle.remainder(x, other=y)
        paddle_dygraph_out.append(out4)
        # Tensor method args
        out5 = x.remainder(y)
        paddle_dygraph_out.append(out5)
        # Tensor method kwargs
        out6 = x.remainder(other=y)
        paddle_dygraph_out.append(out6)
        out7 = paddle.empty([])
        paddle.remainder(x, y, out=out7)
        paddle_dygraph_out.append(out7)
        # Numpy reference  out
        ref_out = self.np_x_input % self.np_y_input
        # Check
        for out in paddle_dygraph_out:
            np.testing.assert_allclose(ref_out, out.numpy())
        paddle.enable_static()

    def test_static_Compatibility(self):
        main = paddle.static.Program()
        startup = paddle.static.Program()
        with base.program_guard(main, startup):
            x = paddle.static.data(
                name="x", shape=self.x_shape, dtype=self.dtype
            )
            y = self.np_y_input
            # Position args (args)
            out1 = paddle.remainder(x, y)
            # Keywords args (kwargs) for paddle
            out2 = paddle.remainder(x=x, y=y)
            # Keywords args for torch
            out3 = paddle.remainder(input=x, other=y)
            # Combined args and kwargs
            out4 = paddle.remainder(x, other=y)
            # Tensor method args
            out5 = x.remainder(y)
            # Tensor method kwargs
            out6 = x.remainder(other=y)
            exe = base.Executor(paddle.CPUPlace())
            fetches = exe.run(
                main,
                feed={"x": self.np_x_input, "y": self.np_y_input},
                fetch_list=[out1, out2, out3, out4, out5, out6],
            )
            ref_out = self.np_x_input % self.np_y_input
            for out in fetches:
                np.testing.assert_allclose(out, ref_out)


class TestElementwiseModOp_Stride1(TestElementwiseModOp_Stride):
    def init_input_output(self):
        self.strided_input_type = "transpose"
        self.x = np.random.uniform(0.1, 1, [20, 2, 13, 17]).astype(self.dtype)
        self.y = np.random.uniform(0.1, 1, [20, 2, 13, 17]).astype(self.dtype)
        self.out = self.x % self.y
        self.perm = [0, 1, 3, 2]
        self.y_trans = np.transpose(self.y, self.perm)


class TestElementwiseModOp_Stride2(TestElementwiseModOp_Stride):
    def init_input_output(self):
        self.strided_input_type = "transpose"
        self.x = np.random.uniform(0.1, 1, [20, 2, 13, 17]).astype(self.dtype)
        self.y = np.random.uniform(0.1, 1, [20, 2, 13, 17]).astype(self.dtype)
        self.out = self.x % self.y
        self.perm = [0, 2, 1, 3]
        self.y_trans = np.transpose(self.y, self.perm)


class TestElementwiseModOp_Stride3(TestElementwiseModOp_Stride):
    def init_input_output(self):
        self.strided_input_type = "transpose"
        self.x = np.random.uniform(0.1, 1, [20, 2, 13, 17]).astype(self.dtype)
        self.y = np.random.uniform(0.1, 1, [20, 2, 13, 1]).astype(self.dtype)
        self.out = self.x % self.y
        self.perm = [0, 1, 3, 2]
        self.y_trans = np.transpose(self.y, self.perm)


class TestElementwiseModOp_Stride4(TestElementwiseModOp_Stride):
    def init_input_output(self):
        self.strided_input_type = "transpose"
        self.x = np.random.uniform(0.1, 1, [1, 2, 13, 17]).astype(self.dtype)
        self.y = np.random.uniform(0.1, 1, [20, 2, 13, 1]).astype(self.dtype)
        self.out = self.x % self.y
        self.perm = [1, 0, 2, 3]
        self.y_trans = np.transpose(self.y, self.perm)


class TestElementwiseModOp_Stride5(TestElementwiseModOp_Stride):
    def init_input_output(self):
        self.strided_input_type = "as_stride"
        self.x = np.random.uniform(0.1, 1, [23, 10, 1, 17]).astype(self.dtype)
        self.y = np.random.uniform(0.1, 1, [23, 2, 13, 20]).astype(self.dtype)
        self.y_trans = self.y
        self.y = self.y[:, 0:1, :, 0:1]
        self.out = self.x % self.y
        self.shape_param = [23, 1, 13, 1]
        self.stride_param = [520, 260, 20, 1]


class TestElementwiseModOp_Stride_ZeroDim1(TestElementwiseModOp_Stride):
    def init_input_output(self):
        self.strided_input_type = "transpose"
        self.x = np.random.uniform(0.1, 1, []).astype(self.dtype)
        self.y = np.random.uniform(0.1, 1, [13, 17]).astype(self.dtype)
        self.out = self.x % self.y
        self.perm = [1, 0]
        self.y_trans = np.transpose(self.y, self.perm)


class TestElementwiseModOp_Stride_ZeroSize1(TestElementwiseModOp_Stride):
    def init_data(self):
        self.strided_input_type = "transpose"
        self.x = np.random.rand(1, 0, 2).astype('float32')
        self.y = np.random.rand(3, 0, 1).astype('float32')
        self.out = self.x % self.y
        self.perm = [2, 1, 0]
        self.y_trans = np.transpose(self.y, self.perm)


class TestRemainderIntTensorFloatScalar(unittest.TestCase):
    def test_float_scalar_promotes_int_tensor(self):
        for dtype in ('int8', 'int16', 'int32', 'int64', 'uint8'):
            with self.subTest(dtype=dtype):
                x = paddle.to_tensor([5, -7], dtype=dtype)
                out = paddle.remainder(x, 2.5)
                self.assertEqual(out.dtype, paddle.get_default_dtype())
                np.testing.assert_allclose(out.numpy(), [0.0, 0.5], rtol=1e-5)

    def test_float_tensor_stays_float64(self):
        x = paddle.to_tensor([5.0, -7.0], dtype='float64')
        out = paddle.remainder(x, 2.5)
        self.assertEqual(out.dtype, paddle.float64)
        np.testing.assert_allclose(out.numpy(), [0.0, 0.5], rtol=1e-5)

    def test_int_scalar_keeps_int_dtype(self):
        x = paddle.to_tensor([5, 7], dtype='int32')
        out = paddle.remainder(x, 2)
        self.assertEqual(out.dtype, paddle.int32)
        np.testing.assert_array_equal(out.numpy(), [1, 1])


if __name__ == '__main__':
    unittest.main()
