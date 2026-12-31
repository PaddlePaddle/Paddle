#   Copyright (c) 2023 PaddlePaddle Authors. All Rights Reserved.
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
from op_test import OpTest, get_places
from scipy import special

import paddle

np.random.seed(42)
paddle.seed(42)


def reference_i1(x):
    return special.i1(x)


def reference_i1_grad(x, dout):
    eps = np.finfo(x.dtype).eps
    not_tiny = abs(x) > eps
    safe_x = np.where(not_tiny, x, eps)
    gradx = special.i0(safe_x) - special.i1(x) / safe_x
    gradx = np.where(not_tiny, gradx, 0.5)
    return dout * gradx


class Testi1API(unittest.TestCase):
    DTYPE = "float64"
    DATA = [0, 1, 2, 3, 4, 5]

    def setUp(self):
        self.x = np.array(self.DATA).astype(self.DTYPE)
        self.place = get_places()

    def test_api_static(self):
        def run(place):
            paddle.enable_static()
            with paddle.static.program_guard(paddle.static.Program()):
                x = paddle.static.data(
                    name="x", shape=self.x.shape, dtype=self.DTYPE
                )
                out = paddle.i1(x)
                exe = paddle.static.Executor(place)
                res = exe.run(
                    paddle.static.default_main_program(),
                    feed={"x": self.x},
                    fetch_list=[out],
                )
                out_ref = reference_i1(self.x)
                np.testing.assert_allclose(res[0], out_ref, rtol=1e-5)
            paddle.disable_static()

        for place in self.place:
            run(place)

    def test_api_dygraph(self):
        def run(place):
            paddle.disable_static(place)
            x = paddle.to_tensor(self.x)
            out = paddle.i1(x)

            out_ref = reference_i1(self.x)
            np.testing.assert_allclose(out.numpy(), out_ref, rtol=1e-5)
            paddle.enable_static()

        for place in self.place:
            run(place)

    def test_empty_input_error(self):
        for place in self.place:
            paddle.disable_static(place)
            x = None
            self.assertRaises(ValueError, paddle.i1, x)
            paddle.enable_static()


class Testi1Float32Zero2EightCase(Testi1API):
    DTYPE = "float32"
    DATA = [0, 1, 2, 3, 4, 5, 6, 7, 8]


class Testi1Float32OverEightCase(Testi1API):
    DTYPE = "float32"
    DATA = [9, 10, 11, 12, 13, 14, 15, 16, 17]


class Testi1Float64Zero2EightCase(Testi1API):
    DTYPE = "float64"
    DATA = [0, 1, 2, 3, 4, 5, 6, 7, 8]


class Testi1Float64OverEightCase(Testi1API):
    DTYPE = "float64"
    DATA = [9, 10, 11, 12, 13, 14, 15, 16, 17]


class TestI1Op(OpTest):
    # 配置 op 信息以及输入输出等参数
    def setUp(self):
        self.op_type = "i1"
        self.python_api = paddle.i1
        self.init_config()
        self.outputs = {'out': self.target}

    # 测试前向输出结果
    def test_check_output(self):
        self.check_output(check_pir=True, check_symbol_infer=False)

    # 测试反向梯度输出
    def test_check_grad(self):
        self.check_grad(
            ['x'],
            'out',
            user_defined_grads=[
                reference_i1_grad(
                    self.case,
                    1 / self.case.size,
                )
            ],
            check_pir=True,
        )

    def init_config(self):
        # 生成随机的输入数据
        zero_case = np.zeros(1).astype('float64')
        rand_case = np.random.randn(250).astype('float64')
        over_eight_case = np.random.uniform(low=8, high=9, size=250).astype(
            'float64'
        )
        self.case = np.concatenate([zero_case, rand_case, over_eight_case])
        self.inputs = {'x': self.case}
        self.target = reference_i1(self.inputs['x'])


class TestI1Op_ZeroSize(OpTest):
    def setUp(self) -> None:
        self.__class__.op_type = "i1"
        self.op_type = "i1"
        self.python_api = paddle.i1
        self.init_config()
        x = np.random.randn(3, 4, 0)
        self.inputs = {'x': x.astype(self.dtype)}
        self.attrs = {}
        self.outputs = {'out': special.i1(x)}

    def init_config(self):
        self.dtype = np.float32

    def test_check_output(self):
        self.check_output()

    def test_check_grad(self):
        self.check_grad(['x'], 'out')


class TestI1API_Compatibility(unittest.TestCase):
    DTYPE = "float64"
    DATA = [0, 1, 2, 3, 4, 5]

    def setUp(self):
        self.x = np.array(self.DATA).astype(self.DTYPE)
        self.place = get_places()

    def test_dygraph_Compatibility(self):
        def run(place):
            paddle.disable_static(place)
            x = paddle.to_tensor(self.x)
            paddle_dygraph_out = []
            # Position args (args)
            out1 = paddle.i1(x)
            paddle_dygraph_out.append(out1)
            # Key words args (kwargs) for paddle
            out2 = paddle.i1(x=x)
            paddle_dygraph_out.append(out2)
            # Key words args for torch
            out3 = paddle.i1(input=x)
            paddle_dygraph_out.append(out3)
            # Tensor method kwargs
            out4 = x.i1()
            paddle_dygraph_out.append(out4)
            # Test out
            out5 = paddle.empty([])
            paddle.i1(x, out=out5)
            paddle_dygraph_out.append(out5)
            # scipy reference  out
            ref_out = reference_i1(self.x)
            # Check
            for out in paddle_dygraph_out:
                np.testing.assert_allclose(out.numpy(), ref_out, rtol=1e-5)
            paddle.enable_static()

        for place in self.place:
            run(place)

    def test_static_Compatibility(self):
        def run(place):
            paddle.enable_static()
            with paddle.static.program_guard(paddle.static.Program()):
                x = paddle.static.data(
                    name="x", shape=self.x.shape, dtype=self.DTYPE
                )
                # Position args (args)
                out1 = paddle.i1(x)
                # Key words args (kwargs) for paddle
                out2 = paddle.i1(x=x)
                # Key words args for torch
                out3 = paddle.i1(input=x)
                # Tensor method args
                out4 = x.i1()

                exe = paddle.static.Executor(place)
                fetches = exe.run(
                    paddle.static.default_main_program(),
                    feed={"x": self.x},
                    fetch_list=[out1, out2, out3, out4],
                )
                ref_out = reference_i1(self.x)
                for out in fetches:
                    np.testing.assert_allclose(out, ref_out, rtol=1e-5)
            paddle.disable_static()

        for place in self.place:
            run(place)


class Testi1LargeFiniteInputCase(unittest.TestCase):
    def setUp(self):
        self.place = get_places()

    def _ref_large_i1_and_grad(self, x_np, out_grad_np):
        x64 = x_np.astype(np.float64)
        ax = np.abs(x64)
        half_exp = np.exp(ax * 0.5)
        i1_ref = np.copysign(
            half_exp * np.abs(special.i1e(ax)) * half_exp, x64
        )
        i0_ref = half_exp * special.i0e(ax) * half_exp
        grad_ref = (i0_ref - i1_ref / x64) * out_grad_np.astype(np.float64)
        return i1_ref.astype(x_np.dtype), grad_ref.astype(x_np.dtype)

    def _check_cases(self):
        return [
            (
                "float64",
                np.array([713.0, -713.0, 713.9, 713.0], dtype="float64"),
                np.array([1.0, 1.0, 1.0, 0.0], dtype="float64"),
                1e-13,
            ),
            (
                "float32",
                np.array([90.0, -90.0, 91.5, 90.0], dtype="float32"),
                np.array([1.0, 1.0, 1.0, 0.0], dtype="float32"),
                1e-5,
            ),
        ]

    def test_api_dygraph(self):
        for place in self.place:
            with paddle.base.dygraph.guard(place):
                for dtype, x_np, out_grad_np, rtol in self._check_cases():
                    expected_out, expected_grad = self._ref_large_i1_and_grad(
                        x_np, out_grad_np
                    )
                    x = paddle.to_tensor(x_np, stop_gradient=False)
                    out_grad = paddle.to_tensor(out_grad_np)
                    out = paddle.i1(x)
                    (x_grad,) = paddle.grad(out, x, grad_outputs=out_grad)
                    self.assertTrue(np.isfinite(out.numpy()).all())
                    self.assertTrue(np.isfinite(x_grad.numpy()).all())
                    np.testing.assert_allclose(
                        out.numpy(), expected_out, rtol=rtol, atol=0.0
                    )
                    np.testing.assert_allclose(
                        x_grad.numpy(), expected_grad, rtol=rtol, atol=0.0
                    )

                inf_x = paddle.to_tensor(
                    np.array([np.inf, -np.inf], dtype="float64"),
                    stop_gradient=False,
                )
                inf_out = paddle.i1(inf_x)
                (inf_grad,) = paddle.grad(
                    inf_out, inf_x, grad_outputs=paddle.ones_like(inf_out)
                )
                self.assertTrue(np.isposinf(inf_out.numpy()[0]))
                self.assertTrue(np.isneginf(inf_out.numpy()[1]))
                self.assertTrue(np.isposinf(inf_grad.numpy()).all())

                for dtype, ovf_vals in [
                    ("float64", [715.0, -715.0, 1000.0]),
                    ("float32", [93.0, -93.0, 120.0]),
                ]:
                    ovf_x = paddle.to_tensor(
                        np.array(ovf_vals, dtype=dtype), stop_gradient=False
                    )
                    ovf_out = paddle.i1(ovf_x)
                    (ovf_grad,) = paddle.grad(
                        ovf_out, ovf_x, grad_outputs=paddle.ones_like(ovf_out)
                    )
                    self.assertTrue(np.isposinf(ovf_grad.numpy()).all())

    def test_api_static(self):
        for place in self.place:
            for dtype, x_np, out_grad_np, rtol in self._check_cases():
                expected_out, expected_grad = self._ref_large_i1_and_grad(
                    x_np, out_grad_np
                )
                paddle.enable_static()
                try:
                    main = paddle.static.Program()
                    start = paddle.static.Program()
                    with paddle.static.program_guard(main, start):
                        x = paddle.static.data(
                            name="x", shape=list(x_np.shape), dtype=dtype
                        )
                        x.stop_gradient = False
                        out_grad = paddle.static.data(
                            name="out_grad",
                            shape=list(out_grad_np.shape),
                            dtype=dtype,
                        )
                        out = paddle.i1(x)
                        (x_grad,) = paddle.static.gradients(out, x, out_grad)
                    exe = paddle.static.Executor(place)
                    exe.run(start)
                    out_res, grad_res = exe.run(
                        main,
                        feed={"x": x_np, "out_grad": out_grad_np},
                        fetch_list=[out, x_grad],
                    )
                finally:
                    paddle.disable_static()
                self.assertTrue(np.isfinite(out_res).all())
                self.assertTrue(np.isfinite(grad_res).all())
                np.testing.assert_allclose(
                    out_res, expected_out, rtol=rtol, atol=0.0
                )
                np.testing.assert_allclose(
                    grad_res, expected_grad, rtol=rtol, atol=0.0
                )


if __name__ == "__main__":
    unittest.main()
