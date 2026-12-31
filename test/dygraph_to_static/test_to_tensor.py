#   Copyright (c) 2021 PaddlePaddle Authors. All Rights Reserved.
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
import warnings

import numpy
import numpy as np
from dygraph_to_static_utils import (
    Dy2StTestBase,
)

import paddle
from paddle.base import core


def case0(x):
    a = paddle.to_tensor([1.0, 2.0, 3.0], dtype="int64")

    return a


def case1(x):
    paddle.set_default_dtype("float64")
    a = paddle.to_tensor([1, 2, 3], stop_gradient=False, dtype='float32')

    return a


def case2(x):
    if core.is_compiled_with_cuda():
        place = paddle.CUDAPlace(0)
    elif core.is_compiled_with_xpu():
        place = paddle.XPUPlace(0)
    else:
        place = paddle.CPUPlace()
    a = paddle.to_tensor(
        [1.0, 2.0, 3.0], place=place, dtype="int64", stop_gradient=False
    )

    return a


def case3(x):
    paddle.set_default_dtype("float64")
    if core.is_compiled_with_cuda():
        place = paddle.CUDAPlace(0)
    elif core.is_compiled_with_xpu():
        place = paddle.XPUPlace(0)
    else:
        place = paddle.CPUPlace()
    a = paddle.to_tensor([1.0, 2.0, 3.0], place=place)

    return a


def case4(x):
    paddle.set_default_dtype("float64")
    if core.is_compiled_with_cuda():
        place = paddle.CUDAPlace(0)
    elif core.is_compiled_with_xpu():
        place = paddle.XPUPlace(0)
    else:
        place = paddle.CPUPlace()
    a = paddle.to_tensor([1], place=place)
    b = paddle.to_tensor([2.1], place=place, stop_gradient=False, dtype="int64")
    c = paddle.to_tensor([a, b, [1]], dtype="float32")

    return c


def case5(x):
    paddle.set_default_dtype("float64")
    a = paddle.to_tensor([1, 2])

    return a


def case6(x):
    na = numpy.array([1, 2], dtype='int32')
    a = paddle.to_tensor(na)

    return a


def case7(x):
    a = paddle.to_tensor(10.0)

    return a


def case8(x):
    a = paddle.to_tensor({1: 1})
    return a


def case_to_tensor_default_dtype():
    return paddle.to_tensor(1)


class TestToTensorReturnVal(Dy2StTestBase):
    def test_to_tensor_badreturn(self):
        paddle.disable_static()
        x = paddle.to_tensor([3])

        a = paddle.jit.to_static(case0)(x)
        b = case0(x)
        self.assertTrue(a.dtype == b.dtype)
        self.assertTrue(a.stop_gradient == b.stop_gradient)
        self.assertTrue(a.place._equals(b.place))

        a = paddle.jit.to_static(case1)(x)
        b = case1(x)
        self.assertTrue(a.dtype == b.dtype)
        self.assertTrue(a.stop_gradient == b.stop_gradient)
        self.assertTrue(a.place._equals(b.place))

        a = paddle.jit.to_static(case2)(x)
        b = case2(x)
        self.assertTrue(a.dtype == b.dtype)
        self.assertTrue(a.stop_gradient == b.stop_gradient)
        self.assertTrue(a.place._equals(b.place))

        a = paddle.jit.to_static(case3)(x)
        b = case3(x)
        self.assertTrue(a.dtype == b.dtype)
        self.assertTrue(a.stop_gradient == b.stop_gradient)
        self.assertTrue(a.place._equals(b.place))

        a = paddle.jit.to_static(case4)(x)
        b = case4(x)
        self.assertTrue(a.dtype == b.dtype)
        self.assertTrue(a.stop_gradient == b.stop_gradient)
        self.assertTrue(a.place._equals(b.place))

        a = paddle.jit.to_static(case5)(x)
        b = case5(x)
        self.assertTrue(a.dtype == b.dtype)
        self.assertTrue(a.stop_gradient == b.stop_gradient)
        self.assertTrue(a.place._equals(b.place))

        a = paddle.jit.to_static(case6)(x)
        b = case6(x)
        self.assertTrue(a.dtype == b.dtype)
        self.assertTrue(a.stop_gradient == b.stop_gradient)
        self.assertTrue(a.place._equals(b.place))

        a = paddle.jit.to_static(case7)(x)
        b = case7(x)
        self.assertTrue(a.dtype == b.dtype)
        self.assertTrue(a.stop_gradient == b.stop_gradient)
        self.assertTrue(a.place._equals(b.place))

    def test_to_tensor_default_dtype(self):
        a = paddle.jit.to_static(case_to_tensor_default_dtype)()
        b = case_to_tensor_default_dtype()
        self.assertTrue(a.dtype == b.dtype)
        self.assertTrue(a.stop_gradient == b.stop_gradient)
        self.assertTrue(a.place._equals(b.place))

    def test_to_tensor_err_log(self):
        paddle.disable_static()
        x = paddle.to_tensor([3])
        try:
            a = paddle.jit.to_static(case8)(x)
        except Exception as e:
            self.assertTrue(
                "Do not support transform type `<class 'dict'>` to tensor"
                in str(e)
            )


class TestStatic(Dy2StTestBase):
    def test_static(self):
        paddle.enable_static()
        main_prog = paddle.static.Program()
        startup_prog = paddle.static.Program()
        with paddle.static.program_guard(main_prog, startup_prog):
            if core.is_compiled_with_cuda():
                place = paddle.CUDAPlace(0)
            elif core.is_compiled_with_xpu():
                place = paddle.XPUPlace(0)
            else:
                place = paddle.CPUPlace()

            paddle.set_default_dtype("float64")
            x = paddle.to_tensor(
                paddle.randn([5, 2]),
                dtype='float64',
                stop_gradient=False,
                place=place,
            )

            fc_net = paddle.nn.Linear(2, 1)
            out = fc_net(x)

            sgd = paddle.optimizer.SGD()
            sgd.minimize(paddle.mean(out))

            exe = paddle.static.Executor()
            exe.run(startup_prog)
            res = exe.run(fetch_list=[x, out])


class TestInt16(Dy2StTestBase):
    def test_static(self):
        paddle.enable_static()
        data = np.array([1, 2], dtype="int16")
        x = paddle.to_tensor(data)
        self.assertEqual(x.dtype, paddle.int16)

        y = paddle.to_tensor([1, 2], dtype="int16")
        self.assertEqual(y.dtype, paddle.int16)


class TestNestedListWithTensor(Dy2StTestBase):
    def test_nested_list_with_tensor(self):
        paddle.enable_static()
        x = paddle.to_tensor(1)
        y = paddle.to_tensor([[x]])
        self.assertEqual(y.shape, [1, 1])
        self.assertEqual(y.dtype, paddle.int64)


class TestToTensorNoStorageAlias(Dy2StTestBase):
    """Regression tests for #80112: paddle.to_tensor(tensor) under to_static
    must copy instead of aliasing the input tensor's storage or mutating its
    stop_gradient attribute."""

    def test_to_tensor_from_flatten_no_alias(self):
        def fn_default(x):
            a = paddle.flatten(x)
            b = paddle.to_tensor(a)
            return a, b

        def fn_same_dtype(x):
            a = paddle.flatten(x)
            b = paddle.to_tensor(a, dtype="float32")
            return a, b

        def fn_diff_dtype(x):
            a = paddle.flatten(x)
            b = paddle.to_tensor(a, dtype="float64")
            return a, b

        with paddle.base.dygraph.guard(paddle.CPUPlace()):
            x = paddle.to_tensor([[1.0, 2.0], [3.0, 4.0]], dtype="float32")
            for fn in (fn_default, fn_same_dtype, fn_diff_dtype):
                static_fn = paddle.jit.to_static(
                    fn, full_graph=True, backend=None
                )
                a, b = static_fn(x)
                self.assertNotEqual(a.data_ptr(), b.data_ptr())
                np.testing.assert_allclose(
                    a.numpy(), np.array([1.0, 2.0, 3.0, 4.0])
                )
                np.testing.assert_allclose(
                    b.numpy(), np.array([1.0, 2.0, 3.0, 4.0])
                )
                b.fill_(99.0)
                np.testing.assert_allclose(
                    a.numpy(), np.array([1.0, 2.0, 3.0, 4.0])
                )

    def test_to_tensor_does_not_clobber_input_stop_gradient(self):
        def fn_preserve_grad(x):
            y = x * 2.0
            z = paddle.to_tensor(y)
            return y.sum() + z.sum()

        with paddle.base.dygraph.guard(paddle.CPUPlace()):
            x_eager = paddle.to_tensor([1.0, 2.0, 3.0], stop_gradient=False)
            out_eager = fn_preserve_grad(x_eager)
            out_eager.backward()

            x_static = paddle.to_tensor([1.0, 2.0, 3.0], stop_gradient=False)
            static_fn = paddle.jit.to_static(
                fn_preserve_grad, full_graph=True, backend=None
            )
            out_static = static_fn(x_static)
            out_static.backward()

            np.testing.assert_allclose(out_static.numpy(), out_eager.numpy())
            self.assertIsNotNone(x_static.grad)
            np.testing.assert_allclose(
                x_static.grad.numpy(), x_eager.grad.numpy()
            )

    def test_legacy_static_non_pir_assign_dtype_fallback(self):
        with paddle.pir_utils.OldIrGuard():
            main_prog = paddle.static.Program()
            startup_prog = paddle.static.Program()
            with paddle.static.program_guard(main_prog, startup_prog):
                block = main_prog.global_block()
                x_fp32 = block.create_var(
                    name="x_fp32",
                    shape=[2],
                    dtype=core.VarDesc.VarType.FP32,
                )
                x_fp32.stop_gradient = False
                out_fp32 = paddle.to_tensor(x_fp32, stop_gradient=True)
                self.assertNotEqual(out_fp32.name, x_fp32.name)
                self.assertEqual(out_fp32.dtype, x_fp32.dtype)
                self.assertFalse(x_fp32.stop_gradient)
                self.assertTrue(out_fp32.stop_gradient)

                for idx, vartype in enumerate(
                    (
                        core.VarDesc.VarType.FP8_E4M3FN,
                        core.VarDesc.VarType.FP8_E5M2,
                        core.VarDesc.VarType.UINT32,
                        core.VarDesc.VarType.UINT64,
                    )
                ):
                    var = block.create_var(
                        name=f"x_legacy_unsupported_{idx}",
                        shape=[2],
                        dtype=vartype,
                    )
                    var.stop_gradient = False
                    with self.assertWarns(UserWarning):
                        out_default = paddle.to_tensor(var)
                    self.assertIs(out_default, var)
                    self.assertEqual(out_default.dtype, vartype)
                    self.assertFalse(var.stop_gradient)

                    with self.assertWarns(UserWarning):
                        out_same = paddle.to_tensor(
                            var, dtype=vartype, stop_gradient=True
                        )
                    self.assertIs(out_same, var)
                    self.assertEqual(out_same.dtype, vartype)
                    self.assertFalse(var.stop_gradient)

                    var.stop_gradient = True
                    with self.assertWarns(UserWarning):
                        out_grad = paddle.to_tensor(var, stop_gradient=False)
                    self.assertIs(out_grad, var)
                    self.assertTrue(var.stop_gradient)

                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        out_match = paddle.to_tensor(var, stop_gradient=True)
                    self.assertIs(out_match, var)
                    self.assertTrue(var.stop_gradient)
                    self.assertEqual(len(caught), 0)


if __name__ == '__main__':
    unittest.main()
