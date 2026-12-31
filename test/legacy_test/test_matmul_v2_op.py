#   Copyright (c) 2020 PaddlePaddle Authors. All Rights Reserved.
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
from op_test import (
    OpTest,
    convert_float_to_uint16,
    get_device_place,
    get_numeric_gradient,
    get_places,
    is_custom_device,
)
from testsuite import create_op

import paddle
import paddle.distributed as dist
from paddle import base
from paddle.base import core


def reference_matmul(X, Y, transpose_X=False, transpose_Y=False):
    """Reference forward implementation using np.matmul."""
    # np.matmul does not support the transpose flags, so we manually
    # transpose X and Y appropriately.
    if transpose_X:
        if X.ndim == 1:
            X = X.reshape((X.size,))
        elif X.ndim == 2:
            X = X.T
        else:
            dim = list(range(len(X.shape)))
            dim[-1], dim[len(X.shape) - 2] = dim[len(X.shape) - 2], dim[-1]
            X = np.transpose(X, tuple(dim))
    if transpose_Y:
        if Y.ndim == 1:
            Y = Y.reshape((Y.size,))
        else:
            dim = list(range(len(Y.shape)))
            dim[-1], dim[len(Y.shape) - 2] = dim[len(Y.shape) - 2], dim[-1]
            Y = np.transpose(Y, tuple(dim))

    Out = np.matmul(X, Y)
    return Out


class TestMatMulV2Op(OpTest):
    """
    case 1
    """

    def config(self):
        self.x_shape = (100,)
        self.y_shape = (100,)
        self.trans_x = False
        self.trans_y = False

    def init_kernel_type(self):
        self.dtype = "float32" if core.is_compiled_with_rocm() else "float64"

    def setUp(self):
        self.init_kernel_type()
        self.config()
        self.op_type = "matmul_v2"
        self.prim_op_type = "prim"
        self.python_api = paddle.tensor.matmul
        self.public_python_api = paddle.tensor.matmul
        if self.is_bfloat16_op():
            x = np.random.random(self.x_shape).astype(np.float32)
            y = np.random.random(self.y_shape).astype(np.float32)
        else:
            x = np.random.random(self.x_shape).astype(self.dtype)
            y = np.random.random(self.y_shape).astype(self.dtype)
            # -0.1 ~ 0.1
            x = -0.1 + 0.2 * x
            y = -0.1 + 0.2 * y
        result = reference_matmul(x, y, self.trans_x, self.trans_y)
        if self.is_bfloat16_op():
            result = result.astype(np.float32)
            self.inputs = {
                'X': convert_float_to_uint16(x),
                'Y': convert_float_to_uint16(y),
            }
            self.inputs_fp32 = {
                'X': x,
                'Y': y,
            }
        else:
            result = result.astype(self.dtype)
            self.inputs = {
                'X': x,
                'Y': y,
            }
        self.attrs = {'trans_x': self.trans_x, 'trans_y': self.trans_y}
        self.outputs = {'Out': result}

    def test_check_output(self):
        self.check_output(
            check_cinn=self.check_cinn if hasattr(self, 'check_cinn') else True,
            check_pir=True,
        )

    def test_check_grad(self):
        if core.is_compiled_with_rocm():
            self.check_grad(
                ['X', 'Y'],
                'Out',
                max_relative_error=1e-2,
                check_cinn=(
                    self.check_cinn if hasattr(self, 'check_cinn') else True
                ),
                check_pir=True,
                check_prim_pir=True,
            )
        else:
            self.check_grad(
                ['X', 'Y'],
                'Out',
                check_cinn=(
                    self.check_cinn if hasattr(self, 'check_cinn') else True
                ),
                check_pir=True,
                check_prim_pir=True,
            )


class TestMatMulOp2(TestMatMulV2Op):
    """
    case 2
    """

    def config(self):
        self.x_shape = (100,)
        self.y_shape = (1, 3, 2, 100)
        self.trans_x = False
        self.trans_y = True


class TestMatMulOp3(TestMatMulV2Op):
    """
    case 3
    """

    def config(self):
        self.x_shape = (100,)
        self.y_shape = (1, 1, 100, 2)
        self.trans_x = False
        self.trans_y = False
        self.placements = {
            'X': [dist.Shard(0)],
            'Y': [dist.Replicate()],
        }

    def test_check_grad(self):
        if core.is_compiled_with_rocm():
            self.check_grad(
                ['X', 'Y'],
                'Out',
                max_relative_error=1e-2,
                check_cinn=(
                    self.check_cinn if hasattr(self, 'check_cinn') else True
                ),
                check_pir=True,
                check_auto_parallel=True,
                check_prim_pir=True,
            )
        else:
            self.check_grad(
                ['X', 'Y'],
                'Out',
                check_cinn=(
                    self.check_cinn if hasattr(self, 'check_cinn') else True
                ),
                check_pir=True,
                check_auto_parallel=True,
                check_prim_pir=True,
            )


class TestMatMulOp4(TestMatMulV2Op):
    """
    case 4
    """

    def config(self):
        self.x_shape = (100,)
        self.y_shape = (1, 2, 100, 2)
        self.trans_x = False
        self.trans_y = False


class TestMatMulOp5(TestMatMulV2Op):
    """
    case 5
    """

    def config(self):
        self.x_shape = (1, 1, 100, 1)
        self.y_shape = (100,)
        self.trans_x = True
        self.trans_y = False


class TestMatMulOp6(TestMatMulV2Op):
    """
    case 6
    """

    def config(self):
        self.x_shape = (1, 2, 102, 1)
        self.y_shape = (102,)
        self.trans_x = True
        self.trans_y = False


class TestMatMulOp7(TestMatMulV2Op):
    """
    case 7
    """

    def config(self):
        self.x_shape = (1, 2, 1, 100)
        self.y_shape = (100,)
        self.trans_x = False
        self.trans_y = False


class TestMatMulOp8(TestMatMulV2Op):
    """
    case 8
    """

    def config(self):
        self.x_shape = (1, 1, 2, 100)
        self.y_shape = (1, 1, 100, 2)
        self.trans_x = False
        self.trans_y = False


class TestMatMulOp9(TestMatMulV2Op):
    """
    case 9
    """

    def config(self):
        self.x_shape = (1, 1, 1, 100)
        self.y_shape = (2, 1, 2, 100)
        self.trans_x = False
        self.trans_y = True


class TestMatMulOp10(TestMatMulV2Op):
    """
    case 10
    """

    def config(self):
        self.x_shape = (1, 1, 25, 4)
        self.y_shape = (1, 2, 4, 25)
        self.trans_x = False
        self.trans_y = False


class TestMatMulOp11(TestMatMulV2Op):
    """
    case 11
    """

    def config(self):
        self.x_shape = (2, 1, 2, 100)
        self.y_shape = (1, 1, 100, 2)
        self.trans_x = False
        self.trans_y = False


class TestMatMulOp12(TestMatMulV2Op):
    """
    case 12
    """

    def config(self):
        self.x_shape = (2, 1, 4, 25)
        self.y_shape = (1, 1, 4, 25)
        self.trans_x = True
        self.trans_y = False


class TestMatMulOp13(TestMatMulV2Op):
    """
    case 13
    """

    def config(self):
        self.x_shape = (2, 2, 10, 10)
        self.y_shape = (2, 2, 10, 10)
        self.trans_x = True
        self.trans_y = False


class TestMatMulOp14(TestMatMulV2Op):
    """
    case 14_1
    """

    def config(self):
        self.x_shape = (3, 1, 6, 6)
        self.y_shape = (1, 2, 6, 9)
        self.trans_x = True
        self.trans_y = False


class TestMatMulOp15(TestMatMulV2Op):
    """
    case 14_2
    """

    def config(self):
        self.x_shape = (3, 1, 6, 6)
        self.y_shape = (1, 2, 6, 9)
        self.trans_x = False
        self.trans_y = False


class TestMatMulOp16(TestMatMulV2Op):
    """
    case 16 : to check the gradient for special case
    """

    def config(self):
        self.x_shape = 100
        self.y_shape = (1, 2, 2, 100, 2)
        self.trans_x = False
        self.trans_y = False
        self.check_cinn = False


class TestMatMulOp17(TestMatMulV2Op):
    """
    case 17 : to check the gradient for special case
    """

    def config(self):
        self.x_shape = (2, 1, 100)
        self.y_shape = 100
        self.trans_x = False
        self.trans_y = False


class TestMatMulOpBroadcast1(TestMatMulV2Op):
    """
    case 14_3
    """

    def config(self):
        self.x_shape = (3, 1, 10, 10)
        self.y_shape = (1, 2, 10, 10)
        self.trans_x = True
        self.trans_y = True


class TestMatMulOpBroadcast2(TestMatMulV2Op):
    """
    case 14_4
    """

    def config(self):
        self.x_shape = (3, 1, 10, 10)
        self.y_shape = (1, 2, 10, 10)
        self.trans_x = False
        self.trans_y = True


class TestMatMulV2OpAutoParallel(OpTest):
    def config(self):
        self.x_shape = (32, 64)
        self.y_shape = (48, 32)
        self.trans_x = True
        self.trans_y = True
        self.placements = {
            'X': [dist.Shard(1)],
            'Y': [dist.Replicate()],
        }

    def init_kernel_type(self):
        self.dtype = "float32" if core.is_compiled_with_rocm() else "float64"

    def setUp(self):
        self.init_kernel_type()
        self.config()
        self.op_type = "matmul_v2"
        self.prim_op_type = "prim"
        self.python_api = paddle.tensor.matmul
        self.public_python_api = paddle.tensor.matmul
        x = np.random.random(self.x_shape).astype(self.dtype)
        y = np.random.random(self.y_shape).astype(self.dtype)
        # -0.1 ~ 0.1
        x = -0.1 + 0.2 * x
        y = -0.1 + 0.2 * y
        result = reference_matmul(x, y, self.trans_x, self.trans_y)
        self.inputs = {
            'X': x,
            'Y': y,
        }
        self.attrs = {'trans_x': self.trans_x, 'trans_y': self.trans_y}
        self.outputs = {'Out': result}

    def test_check_grad(self):
        if core.is_compiled_with_rocm():
            self.check_grad(
                ['X', 'Y'],
                'Out',
                max_relative_error=1e-2,
                check_auto_parallel=True,
            )
        else:
            self.check_grad(
                ['X', 'Y'],
                'Out',
                check_auto_parallel=True,
                check_prim_pir=True,
            )


# --------------------test matmul fp16--------------------


def create_test_fp16_class(parent, atol=0.001, max_relative_error=1.0):
    @unittest.skipIf(
        not (core.is_compiled_with_cuda() or is_custom_device()),
        "core is not compiled with CUDA",
    )
    class TestMatMulOpFp16Case(parent):
        def init_kernel_type(self):
            self.dtype = np.float16

        def test_check_output(self):
            if core.is_compiled_with_cuda() or is_custom_device():
                place = get_device_place()
                if core.is_float16_supported(place):
                    self.check_output_with_place(
                        place,
                        atol=atol,
                        check_cinn=(
                            self.check_cinn
                            if hasattr(self, 'check_cinn')
                            else True
                        ),
                        check_pir=True,
                    )

        def test_check_grad(self):
            place = get_device_place()
            if core.is_float16_supported(place):
                self.check_grad_with_place(
                    place,
                    ['X', 'Y'],
                    'Out',
                    max_relative_error=max_relative_error,
                    check_cinn=(
                        self.check_cinn if hasattr(self, 'check_cinn') else True
                    ),
                    check_pir=True,
                    check_prim_pir=True,
                )

    cls_name = "{}_{}".format(parent.__name__, "Fp16")
    TestMatMulOpFp16Case.__name__ = cls_name
    globals()[cls_name] = TestMatMulOpFp16Case


create_test_fp16_class(TestMatMulV2Op)
create_test_fp16_class(TestMatMulOp2)
create_test_fp16_class(TestMatMulOp3)
create_test_fp16_class(TestMatMulOp4)
create_test_fp16_class(TestMatMulOp5)
create_test_fp16_class(TestMatMulOp6)
create_test_fp16_class(TestMatMulOp7)
create_test_fp16_class(TestMatMulOp8)
create_test_fp16_class(TestMatMulOp9)
create_test_fp16_class(TestMatMulOp10)
create_test_fp16_class(TestMatMulOp11)
create_test_fp16_class(TestMatMulOp12)
create_test_fp16_class(TestMatMulOp13)
create_test_fp16_class(TestMatMulOp14)
create_test_fp16_class(TestMatMulOp15)
create_test_fp16_class(TestMatMulOp16)
create_test_fp16_class(TestMatMulOp17)
create_test_fp16_class(TestMatMulOpBroadcast1)
create_test_fp16_class(TestMatMulOpBroadcast2)

# --------------------test matmul bf16--------------------


def create_test_bf16_class(parent, atol=0.01):
    @unittest.skipIf(
        not (core.is_compiled_with_cuda() or is_custom_device())
        or paddle.is_compiled_with_rocm()
        or not core.is_bfloat16_supported(get_device_place()),
        "core is not compiled with CUDA and not support the bfloat16",
    )
    class TestMatMulOpBf16Case(parent):
        def get_numeric_grad(self, place, check_name):
            scope = core.Scope()
            self._check_grad_helper()
            op = create_op(
                scope, self.op_type, self.inputs, self.outputs, self.attrs
            )
            return get_numeric_gradient(
                place, scope, op, self.inputs_fp32, check_name, ['Out']
            )

        def init_kernel_type(self):
            self.dtype = np.uint16

        def test_check_output(self):
            place = get_device_place()
            self.check_output_with_place(
                place,
                atol=atol,
                check_cinn=(
                    self.check_cinn if hasattr(self, 'check_cinn') else True
                ),
                check_pir=True,
            )

        def test_check_grad_x(self):
            place = get_device_place()
            numeric_grads = self.get_numeric_grad(place, 'X')
            self.check_grad_with_place(
                place,
                ['X'],
                'Out',
                no_grad_set={'Y'},
                max_relative_error=3e-2,
                atol=3e-2,
                user_defined_grads=[numeric_grads],
                check_cinn=(
                    self.check_cinn if hasattr(self, 'check_cinn') else True
                ),
                check_pir=True,
                check_prim_pir=True,
            )

        def test_check_grad_y(self):
            place = get_device_place()
            numeric_grads = self.get_numeric_grad(place, 'Y')
            self.check_grad_with_place(
                place,
                ['Y'],
                'Out',
                no_grad_set={'X'},
                max_relative_error=3e-2,
                atol=3e-2,
                user_defined_grads=[numeric_grads],
                check_cinn=(
                    self.check_cinn if hasattr(self, 'check_cinn') else True
                ),
                check_pir=True,
                check_prim_pir=True,
            )

        def test_check_grad(self):
            pass

    cls_name = "{}_{}".format(parent.__name__, "Bf16")
    TestMatMulOpBf16Case.__name__ = cls_name
    globals()[cls_name] = TestMatMulOpBf16Case


create_test_bf16_class(TestMatMulV2Op)
create_test_bf16_class(TestMatMulOp2)
create_test_bf16_class(TestMatMulOp3)
create_test_bf16_class(TestMatMulOp4)
create_test_bf16_class(TestMatMulOp5)
create_test_bf16_class(TestMatMulOp6)
create_test_bf16_class(TestMatMulOp7)
create_test_bf16_class(TestMatMulOp8)
create_test_bf16_class(TestMatMulOp9)
create_test_bf16_class(TestMatMulOp10)
create_test_bf16_class(TestMatMulOp11)
create_test_bf16_class(TestMatMulOp12)
create_test_bf16_class(TestMatMulOp13)
create_test_bf16_class(TestMatMulOp14)
create_test_bf16_class(TestMatMulOp15)
create_test_bf16_class(TestMatMulOp16)
create_test_bf16_class(TestMatMulOp17)


class TestMatMulV2API(unittest.TestCase):
    def setUp(self):
        self.places = get_places()

    def check_static_result(self, place):
        paddle.enable_static()
        with paddle.static.program_guard(
            paddle.static.Program(), paddle.static.Program()
        ):
            input_x = paddle.static.data(
                name="input_x", shape=[4, 3], dtype="float32"
            )
            input_y = paddle.static.data(
                name="input_y", shape=[3, 4], dtype="float32"
            )

            result = paddle.matmul(input_x, input_y)

            x_np = np.random.random([4, 3]).astype("float32")
            y_np = np.random.random([3, 4]).astype("float32")

            exe = base.Executor(place)
            fetches = exe.run(
                paddle.static.default_main_program(),
                feed={"input_x": x_np, "input_y": y_np},
                fetch_list=[result],
            )
        paddle.disable_static()

    def test_static(self):
        for place in self.places:
            self.check_static_result(place=place)

    def test_dygraph(self):
        for place in self.places:
            with base.dygraph.guard(place):
                input_x = np.random.random([4, 3]).astype("float64")
                input_y = np.random.random([3, 4]).astype("float64")
                x = paddle.to_tensor(input_x)
                y = paddle.to_tensor(input_y)
                result = paddle.matmul(x, y)

    def test_dygraph_fp16(self):
        if core.is_compiled_with_cuda() or is_custom_device():
            place = get_device_place()
            if core.is_float16_supported(place):
                with base.dygraph.guard(place):
                    input_x = np.random.random([4, 3]).astype("float16")
                    input_y = np.random.random([3, 4]).astype("float16")
                    x = paddle.to_tensor(input_x)
                    y = paddle.to_tensor(input_y)
                    result = paddle.matmul(x, y)

    def test_compute_type_fp32(self):
        if core.is_compiled_with_cuda() or is_custom_device():
            place = get_device_place()
            if core.is_float16_supported(place):
                with base.dygraph.guard(place):
                    paddle.set_flags(
                        {'FLAGS_gemm_use_half_precision_compute_type': False}
                    )
                    input_x = np.random.random([2, 8, 16]).astype("float16")
                    input_y = np.random.random([2, 16, 8]).astype("float16")
                    for i in range(0, 16, 2):
                        input_x[:, :, i] += 60000
                        input_x[:, :, i + 1] -= 60000
                    input_y[:, :, :] = 1.5

                    x = paddle.to_tensor(input_x)
                    y = paddle.to_tensor(input_y)
                    result = paddle.matmul(x, y)
                    result_np = np.matmul(input_x, input_y)
                    self.assertTrue(paddle.isfinite(result)[0, 0, 0])
                    self.assertTrue(np.isfinite(result_np)[0, 0, 0])
                    np.testing.assert_array_equal(result_np, result.numpy())
                    paddle.set_flags(
                        {'FLAGS_gemm_use_half_precision_compute_type': True}
                    )

    def test_compute_type_fp16_nan(self):
        if core.is_compiled_with_cuda() or is_custom_device():
            place = get_device_place()
            if core.is_float16_supported(place):
                with base.dygraph.guard(place):
                    paddle.set_flags(
                        {'FLAGS_gemm_use_half_precision_compute_type': True}
                    )
                    input_x = np.random.random([2, 8, 16]).astype("float16")
                    input_y = np.random.random([2, 16, 8]).astype("float16")
                    for i in range(0, 16, 2):
                        input_x[:, :, i] += 60000
                        input_x[:, :, i + 1] -= 60000
                    input_y[:, :, :] = 1.5

                    x = paddle.to_tensor(input_x)
                    y = paddle.to_tensor(input_y)
                    result = paddle.matmul(x, y)
                    result_np = np.matmul(input_x, input_y)
                    self.assertFalse(
                        paddle.isfinite(result)[0, 0, 0]
                    )  # contains nan/inf
                    self.assertTrue(np.isfinite(result_np)[0, 0, 0])
                    paddle.set_flags(
                        {'FLAGS_gemm_use_half_precision_compute_type': False}
                    )


class TestComplexMatMulOp(OpTest):
    def setUp(self):
        self.op_type = "matmul_v2"
        self.python_api = paddle.tensor.matmul
        self.init_base_dtype()
        self.init_input_output()

        self.inputs = {
            'X': OpTest.np_dtype_to_base_dtype(self.x),
            'Y': OpTest.np_dtype_to_base_dtype(self.y),
        }
        self.attrs = {'axis': -1, 'use_onednn': False}
        self.outputs = {'Out': self.out}

    def init_base_dtype(self):
        self.dtype = np.complex128

    def init_input_output(self):
        self.x = np.random.random((10, 10)).astype(
            self.dtype
        ) + 1j * np.random.random((10, 10)).astype(self.dtype)
        self.y = np.random.random((10, 10)).astype(
            self.dtype
        ) + 1j * np.random.random((10, 10)).astype(self.dtype)
        self.out = np.dot(self.x, self.y)

    def test_check_output(self):
        self.check_output(check_cinn=False)

    def test_check_grad_normal(self):
        self.check_grad(
            ['X', 'Y'],
            'Out',
            check_cinn=False,
        )

    def test_check_grad_ignore_x(self):
        self.check_grad(
            ['Y'],
            'Out',
            no_grad_set=set("X"),
            check_cinn=False,
        )

    def test_check_grad_ignore_y(self):
        self.check_grad(
            ['X'],
            'Out',
            no_grad_set=set('Y'),
            check_cinn=False,
        )


class TestComplexMatMulOpBroadcast(OpTest):
    def setUp(self):
        self.op_type = "matmul_v2"
        self.python_api = paddle.tensor.matmul
        self.init_base_dtype()
        self.init_input_output()

        self.inputs = {
            'X': OpTest.np_dtype_to_base_dtype(self.x),
            'Y': OpTest.np_dtype_to_base_dtype(self.y),
        }
        self.attrs = {'axis': -1, 'use_onednn': False}
        self.outputs = {'Out': self.out}

    def init_base_dtype(self):
        self.dtype = np.complex128

    def init_input_output(self):
        self.x = np.random.random((10, 2, 5)).astype(
            self.dtype
        ) + 1j * np.random.random((10, 2, 5)).astype(self.dtype)
        self.y = np.random.random((5, 20)).astype(
            self.dtype
        ) + 1j * np.random.random((5, 20)).astype(self.dtype)
        self.out = np.dot(self.x, self.y)

    def test_check_output(self):
        self.check_output(check_cinn=False)

    def test_check_grad_normal(self):
        self.check_grad(
            ['X', 'Y'],
            'Out',
            check_cinn=False,
        )

    def test_check_grad_ignore_x(self):
        self.check_grad(
            ['Y'],
            'Out',
            no_grad_set=set("X"),
            check_cinn=False,
        )

    def test_check_grad_ignore_y(self):
        self.check_grad(
            ['X'],
            'Out',
            no_grad_set=set('Y'),
            check_cinn=False,
        )


class TestMatMulTypePromotion(TestComplexMatMulOp):
    def init_input_output(self):
        self.x = np.random.random((10, 10)).astype(self.dtype)
        self.y = np.random.random((10, 10)).astype(
            self.dtype
        ) + 1j * np.random.random((10, 10)).astype(self.dtype)
        self.out = np.dot(self.x, self.y)


class TestInt32MatmulOp(OpTest):
    def setUp(self):
        self.op_type = "matmul_v2"
        self.python_api = paddle.tensor.matmul
        self.init_base_dtype()
        self.init_input_output()

        self.inputs = {
            'X': OpTest.np_dtype_to_base_dtype(self.x),
            'Y': OpTest.np_dtype_to_base_dtype(self.y),
        }
        self.attrs = {'axis': -1, 'use_onednn': False}
        self.outputs = {'Out': self.out}

    def init_base_dtype(self):
        self.dtype = np.int32

    def init_input_output(self):
        self.x = np.random.random((10, 10)).astype(self.dtype)
        self.y = np.random.random((10, 10)).astype(self.dtype)
        self.out = np.matmul(self.x, self.y)

    def test_check_output(self):
        self.check_output(check_cinn=False, check_pir=True)


class TestInt32MatMulOpBroadcast(OpTest):
    def setUp(self):
        self.op_type = "matmul_v2"
        self.python_api = paddle.tensor.matmul
        self.init_base_dtype()
        self.init_input_output()

        self.inputs = {
            'X': OpTest.np_dtype_to_base_dtype(self.x),
            'Y': OpTest.np_dtype_to_base_dtype(self.y),
        }
        self.attrs = {'axis': -1, 'use_onednn': False}
        self.outputs = {'Out': self.out}

    def init_base_dtype(self):
        self.dtype = np.int32

    def init_input_output(self):
        self.x = np.random.random((10, 2, 5)).astype(self.dtype)
        self.y = np.random.random((5, 20)).astype(self.dtype)
        self.out = np.matmul(self.x, self.y)

    def test_check_output(self):
        self.check_output(check_cinn=False)


class TestInt64MatmulOp(OpTest):
    def setUp(self):
        self.op_type = "matmul_v2"
        self.python_api = paddle.tensor.matmul
        self.init_base_dtype()
        self.init_input_output()

        self.inputs = {
            'X': OpTest.np_dtype_to_base_dtype(self.x),
            'Y': OpTest.np_dtype_to_base_dtype(self.y),
        }
        self.attrs = {'axis': -1, 'use_onednn': False}
        self.outputs = {'Out': self.out}

    def init_base_dtype(self):
        self.dtype = np.int64

    def init_input_output(self):
        self.x = np.random.random((10, 10)).astype(self.dtype)
        self.y = np.random.random((10, 10)).astype(self.dtype)
        self.out = np.matmul(self.x, self.y)

    def test_check_output(self):
        self.check_output(check_cinn=False, check_pir=True)


class TestInt64MatMulOpBroadcast(OpTest):
    def setUp(self):
        self.op_type = "matmul_v2"
        self.python_api = paddle.tensor.matmul
        self.init_base_dtype()
        self.init_input_output()

        self.inputs = {
            'X': OpTest.np_dtype_to_base_dtype(self.x),
            'Y': OpTest.np_dtype_to_base_dtype(self.y),
        }
        self.attrs = {'axis': -1, 'use_onednn': False}
        self.outputs = {'Out': self.out}

    def init_base_dtype(self):
        self.dtype = np.int64

    def init_input_output(self):
        self.x = np.random.random((10, 2, 5)).astype(self.dtype)
        self.y = np.random.random((5, 20)).astype(self.dtype)
        self.out = np.matmul(self.x, self.y)

    def test_check_output(self):
        self.check_output(check_cinn=False)


class TestMatmulop(unittest.TestCase):
    def func_dygraph_matmul(self):
        paddle.disable_static()

        np_a = np.random.random((2, 4)).astype(np.float32)
        np_b = np.random.random((4, 2)).astype(np.float32)

        tensor_a = paddle.to_tensor(np_a, dtype="float32")
        tensor_b = paddle.to_tensor(np_b, dtype="float32")

        # normal case: tensor @ nparray
        expect_out = np_a @ np_b
        actual_out = tensor_a @ np_b
        np.testing.assert_allclose(actual_out, expect_out)

        paddle.enable_static()


class TestMatMulOp_ZeroSize(OpTest):
    def setUp(self):
        self.op_type = "matmul_v2"
        self.python_api = paddle.matmul
        self.init_input_output()

        self.inputs = {
            'X': OpTest.np_dtype_to_base_dtype(self.x),
            'Y': OpTest.np_dtype_to_base_dtype(self.y),
        }
        self.out = np.matmul(self.x, self.y)
        self.attrs = {'axis': -1, 'use_onednn': False}
        self.outputs = {'Out': self.out}

    def init_input_output(self):
        self.x = np.random.random((1, 1, 2, 3))
        self.y = np.random.random((1, 0, 3, 2))

    def test_check_output(self):
        self.check_output(check_pir=True)

    def test_check_grad(self):
        self.check_grad(
            ['X', 'Y'],
            'Out',
            check_pir=True,
        )


class TestMatMulOp_ZeroSize2(TestMatMulOp_ZeroSize):
    def init_input_output(self):
        self.x = np.random.random((0, 3, 2, 3))
        self.y = np.random.random((1, 3, 3, 2))


class TestMatMulOp_ZeroSizeDtypeMismatch(unittest.TestCase):
    """A 0-size input must not hide a dtype mismatch: it raises like a
    non-empty input does, instead of returning an all-zero tensor."""

    def test_zero_size_dtype_mismatch_raises(self):
        with base.dygraph.guard():
            x = paddle.zeros([0, 5, 6], dtype='float32')
            y = paddle.zeros([6, 7], dtype='float64')
            with self.assertRaises(ValueError):
                paddle.matmul(x, y)

    def test_non_zero_size_dtype_mismatch_raises(self):
        with base.dygraph.guard():
            x = paddle.zeros([2, 5, 6], dtype='float32')
            y = paddle.zeros([6, 7], dtype='float64')
            with self.assertRaises(ValueError):
                paddle.matmul(x, y)

    def test_zero_size_same_dtype_still_passes(self):
        with base.dygraph.guard():
            x = paddle.zeros([0, 5, 6], dtype='float32')
            y = paddle.zeros([6, 7], dtype='float32')
            self.assertEqual(paddle.matmul(x, y).shape, [0, 5, 7])


class TestMatMulOp_trans_y(TestMatMulV2Op):
    # y is 1-D and trans_y is True
    def config(self):
        self.x_shape = (2, 100)
        self.y_shape = (100,)
        self.trans_x = False
        self.trans_y = True

    def init_kernel_type(self):
        self.dtype = "float32" if core.is_compiled_with_rocm() else "float64"

    def setUp(self):
        self.init_kernel_type()
        self.config()
        self.op_type = "matmul_v2"
        self.python_api = paddle.tensor.matmul
        self.public_python_api = paddle.tensor.matmul
        x = np.random.random(self.x_shape).astype(self.dtype)
        y = np.random.random(self.y_shape).astype(self.dtype)
        # -0.1 ~ 0.1
        x = -0.1 + 0.2 * x
        y = -0.1 + 0.2 * y
        result = reference_matmul(x, y, self.trans_x, self.trans_y)
        result = result.astype(self.dtype)
        self.inputs = {
            'X': x,
            'Y': y,
        }
        self.attrs = {'trans_x': self.trans_x, 'trans_y': self.trans_y}
        self.outputs = {'Out': result}

    def test_check_output(self):
        self.check_output(
            check_pir=True,
        )

    def test_check_grad(self):
        self.check_grad(
            ['X', 'Y'],
            'Out',
            check_pir=True,
        )


class TestMatMulOp_BatchBroadcastError(unittest.TestCase):
    """Batch dims must satisfy standard broadcasting (equal, or one of them is
    1). A 0-size dim is not broadcastable against a non-zero, non-one dim."""

    def setUp(self):
        paddle.disable_static()

    def tearDown(self):
        paddle.enable_static()

    def _assert_raises(self, x_shape, y_shape):
        x = paddle.zeros(x_shape)
        y = paddle.zeros(y_shape)
        with self.assertRaises(ValueError):
            paddle.matmul(x, y)

    def test_zero_vs_nonzero(self):
        self._assert_raises([0, 4, 5], [10, 5, 6])

    def test_nonzero_vs_zero(self):
        self._assert_raises([10, 4, 5], [0, 5, 6])

    def test_mismatched_nonzero(self):
        self._assert_raises([10, 4, 5], [20, 5, 6])

    def test_zero_vs_one_allowed(self):
        out = paddle.matmul(paddle.zeros([0, 4, 5]), paddle.zeros([1, 5, 6]))
        self.assertEqual(out.shape, [0, 4, 6])

    def test_zero_vs_zero_allowed(self):
        out = paddle.matmul(paddle.zeros([0, 4, 5]), paddle.zeros([0, 5, 6]))
        self.assertEqual(out.shape, [0, 4, 6])

    def test_nonzero_vs_one_allowed(self):
        out = paddle.matmul(paddle.zeros([10, 4, 5]), paddle.zeros([1, 5, 6]))
        self.assertEqual(out.shape, [10, 4, 6])

    # --- unequal-rank batch dims (right-aligned) ---

    def test_zero_vs_nonzero_unequal_rank(self):
        # x batch [0] right-aligns against y batch [3, 10]: 0 vs 10 -> error
        self._assert_raises([0, 4, 5], [3, 10, 5, 6])

    def test_nonzero_mismatch_unequal_rank(self):
        self._assert_raises([2, 4, 5], [3, 10, 5, 6])

    def test_zero_vs_one_unequal_rank_allowed(self):
        out = paddle.matmul(paddle.zeros([0, 4, 5]), paddle.zeros([3, 1, 5, 6]))
        self.assertEqual(out.shape, [3, 0, 4, 6])

    def test_lower_rank_broadcast_allowed(self):
        out = paddle.matmul(paddle.zeros([4, 5]), paddle.zeros([3, 10, 5, 6]))
        self.assertEqual(out.shape, [3, 10, 4, 6])


class TestMatMulOp_BatchBroadcastSymbolic(unittest.TestCase):
    """The equal-rank batch loop must keep the result static when only one side
    is an unknown (-1) dim: unknown vs n (>1) -> n, unknown vs 0 -> 0,
    unknown vs 1 -> unknown."""

    def setUp(self):
        paddle.enable_static()

    def tearDown(self):
        paddle.disable_static()

    def _infer(self, x_shape, y_shape):
        main = paddle.static.Program()
        with paddle.static.program_guard(main):
            x = paddle.static.data(name='x', shape=x_shape, dtype='float32')
            y = paddle.static.data(name='y', shape=y_shape, dtype='float32')
            out = paddle.matmul(x, y)
        return list(out.shape)

    def test_unknown_vs_large(self):
        self.assertEqual(
            self._infer([-1, 8, 4, 5], [32, 8, 5, 6]), [32, 8, 4, 6]
        )

    def test_unknown_vs_zero(self):
        self.assertEqual(self._infer([-1, 8, 4, 5], [0, 8, 5, 6]), [0, 8, 4, 6])

    def test_unknown_vs_one(self):
        self.assertEqual(
            self._infer([-1, 8, 4, 5], [1, 8, 5, 6]), [-1, 8, 4, 6]
        )


class TestMatMulGradBroadcastCPUAndGPU(unittest.TestCase):
    """Regression tests for #75020: unequal-rank and multi-axis batch broadcast
    backward on CPU/GPU (including stop_gradient=True on one operand and
    ndim > 6 HandleLargeDim paths)."""

    def _places(self):
        places = [paddle.CPUPlace()]
        if paddle.is_compiled_with_cuda():
            places.append(paddle.CUDAPlace(0))
        return places

    def _check_broadcast_grad(
        self,
        x_shape,
        y_shape,
        transpose_x=False,
        transpose_y=False,
        x_stop_grad=False,
        y_stop_grad=False,
    ):
        rng = np.random.RandomState(42)
        x_np = rng.randn(*x_shape).astype("float32")
        y_np = rng.randn(*y_shape).astype("float32")

        for place in self._places():
            with paddle.base.dygraph.guard(place):
                x = paddle.to_tensor(x_np, stop_gradient=x_stop_grad)
                y = paddle.to_tensor(y_np, stop_gradient=y_stop_grad)
                out = paddle.matmul(
                    x, y, transpose_x=transpose_x, transpose_y=transpose_y
                )
                loss = out.mean()
                loss.backward()

                # Reference via explicit tile to full broadcast batch shape
                out_batch = list(out.shape[:-2])
                x_tile = [
                    out_batch[i]
                    if i < len(out_batch) - (len(x_shape) - 2)
                    or x_shape[i - (len(out_batch) - (len(x_shape) - 2))] == 1
                    else 1
                    for i in range(len(out_batch))
                ] + [1, 1]
                y_tile = [
                    out_batch[i]
                    if i < len(out_batch) - (len(y_shape) - 2)
                    or y_shape[i - (len(out_batch) - (len(y_shape) - 2))] == 1
                    else 1
                    for i in range(len(out_batch))
                ] + [1, 1]

                x_ref = paddle.to_tensor(x_np, stop_gradient=x_stop_grad)
                y_ref = paddle.to_tensor(y_np, stop_gradient=y_stop_grad)
                x_exp = paddle.tile(
                    x_ref.reshape([1] * (len(out.shape) - len(x_shape)) + list(x_shape)),
                    x_tile,
                )
                y_exp = paddle.tile(
                    y_ref.reshape([1] * (len(out.shape) - len(y_shape)) + list(y_shape)),
                    y_tile,
                )
                out_ref = paddle.matmul(
                    x_exp,
                    y_exp,
                    transpose_x=transpose_x,
                    transpose_y=transpose_y,
                )
                out_ref.mean().backward()

                np.testing.assert_allclose(
                    out.numpy(), out_ref.numpy(), rtol=1e-5, atol=1e-5
                )
                if not x_stop_grad:
                    self.assertEqual(list(x.grad.shape), list(x_shape))
                    np.testing.assert_allclose(
                        x.grad.numpy(),
                        x_ref.grad.numpy(),
                        rtol=1e-4,
                        atol=1e-4,
                    )
                if not y_stop_grad:
                    self.assertEqual(list(y.grad.shape), list(y_shape))
                    np.testing.assert_allclose(
                        y.grad.numpy(),
                        y_ref.grad.numpy(),
                        rtol=1e-4,
                        atol=1e-4,
                    )

    def test_issue_75020_repro(self):
        # Exact issue #75020 repro: x=[12, 9, 3, 7] (frozen), y=[9, 4, 7], transpose_y=True
        self._check_broadcast_grad(
            [12, 9, 3, 7],
            [9, 4, 7],
            transpose_y=True,
            x_stop_grad=True,
            y_stop_grad=False,
        )
        # Same shapes with both gradients active
        self._check_broadcast_grad(
            [12, 9, 3, 7],
            [9, 4, 7],
            transpose_y=True,
            x_stop_grad=False,
            y_stop_grad=False,
        )

    def test_unequal_rank_and_size_one_broadcast(self):
        # Equal rank with size-1 batch dim
        self._check_broadcast_grad([12, 9, 3, 7], [1, 9, 4, 7], transpose_y=True)
        # X lower rank broadcast against Y
        self._check_broadcast_grad([9, 3, 7], [12, 9, 7, 4])
        # Multi-axis unequal-rank broadcast (reduce_dim >= y.ndim)
        self._check_broadcast_grad([2, 3, 4, 5, 6], [1, 6, 7])
        self._check_broadcast_grad([2, 3, 4, 5, 6], [4, 6, 7])

    def test_large_dim_7d_broadcast(self):
        # Exercises HandleLargeDim (ndim > 6) on CPU
        self._check_broadcast_grad([2, 2, 2, 2, 2, 3, 4], [2, 4, 5])

    def test_double_and_triple_grad_unequal_rank_broadcast(self):
        rng = np.random.RandomState(7)
        x_np = rng.randn(4, 3, 2, 5).astype("float32")
        y_np = rng.randn(3, 6, 5).astype("float32")
        dout_np = rng.randn(4, 3, 2, 6).astype("float32")
        ddx_in_np = rng.randn(4, 3, 2, 5).astype("float32")
        ddy_in_np = rng.randn(3, 6, 5).astype("float32")
        tx_in_np = rng.randn(4, 3, 2, 5).astype("float32")
        ty_in_np = rng.randn(3, 6, 5).astype("float32")
        tdout_in_np = rng.randn(4, 3, 2, 6).astype("float32")

        # Analytical NumPy references for out = x @ y^T (broadcast axis 0)
        dx_ref = np.matmul(dout_np, y_np[None])
        dy_ref = np.matmul(np.swapaxes(dout_np, -1, -2), x_np).sum(axis=0)
        d2x_ref = np.matmul(dout_np, ddy_in_np[None])
        d2y_ref = np.matmul(np.swapaxes(dout_np, -1, -2), ddx_in_np).sum(axis=0)
        d2dout_ref = np.matmul(
            ddx_in_np, np.swapaxes(y_np[None], -1, -2)
        ) + np.matmul(x_np, np.swapaxes(ddy_in_np[None], -1, -2))
        d3x_ref = np.matmul(tdout_in_np, ddy_in_np[None])
        d3y_ref = np.matmul(np.swapaxes(tdout_in_np, -1, -2), ddx_in_np).sum(
            axis=0
        )
        d3dout_ref = np.matmul(
            tx_in_np, np.swapaxes(ddy_in_np[None], -1, -2)
        ) + np.matmul(ddx_in_np, np.swapaxes(ty_in_np[None], -1, -2))

        for place in self._places():
            with paddle.base.dygraph.guard(place):
                x = paddle.to_tensor(x_np, stop_gradient=False)
                y = paddle.to_tensor(y_np, stop_gradient=False)
                dout = paddle.to_tensor(dout_np, stop_gradient=False)
                ddx_in = paddle.to_tensor(ddx_in_np, stop_gradient=False)
                ddy_in = paddle.to_tensor(ddy_in_np, stop_gradient=False)
                tx_in = paddle.to_tensor(tx_in_np)
                ty_in = paddle.to_tensor(ty_in_np)
                tdout_in = paddle.to_tensor(tdout_in_np)

                out = paddle.matmul(x, y, transpose_y=True)
                dx, dy = paddle.grad(
                    [out], [x, y], grad_outputs=[dout], create_graph=True
                )
                d2x, d2y, d2dout = paddle.grad(
                    [dx, dy],
                    [x, y, dout],
                    grad_outputs=[ddx_in, ddy_in],
                    create_graph=True,
                )
                d3x, d3y, d3dout = paddle.grad(
                    [d2x, d2y, d2dout],
                    [x, y, dout],
                    grad_outputs=[tx_in, ty_in, tdout_in],
                )

                for name, got, ref in [
                    ("dx", dx, dx_ref),
                    ("dy", dy, dy_ref),
                    ("d2x", d2x, d2x_ref),
                    ("d2y", d2y, d2y_ref),
                    ("d2dout", d2dout, d2dout_ref),
                    ("d3x", d3x, d3x_ref),
                    ("d3y", d3y, d3y_ref),
                    ("d3dout", d3dout, d3dout_ref),
                ]:
                    self.assertIsNotNone(got, f"{name} unexpectedly returned None")
                    self.assertEqual(list(got.shape), list(ref.shape))
                    np.testing.assert_allclose(
                        got.numpy(), ref, rtol=1e-4, atol=1e-4
                    )


if __name__ == "__main__":
    paddle.enable_static()
    unittest.main()
