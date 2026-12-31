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
from unittest import mock

import numpy as np
from op_test import get_device_place, get_places, paddle_static_guard

import paddle
from paddle import base

paddle.enable_static()


class TestHypotAPI(unittest.TestCase):
    def setUp(self):
        self.x_shape = [10, 10]
        self.y_shape = [10, 1]
        self.x_np = np.random.uniform(-10, 10, self.x_shape).astype(np.float32)
        self.y_np = np.random.uniform(-10, 10, self.y_shape).astype(np.float32)

    def test_static_graph(self):
        paddle.enable_static()
        startup_program = base.Program()
        train_program = base.Program()
        with base.program_guard(startup_program, train_program):
            x = paddle.static.data(
                name='input1', dtype='float32', shape=self.x_shape
            )
            y = paddle.static.data(
                name='input2', dtype='float32', shape=self.y_shape
            )
            out = paddle.hypot(x, y)

            place = get_device_place()
            exe = base.Executor(place)
            res = exe.run(
                base.default_main_program(),
                feed={'input1': self.x_np, 'input2': self.y_np},
                fetch_list=[out],
            )
            np_out = np.hypot(self.x_np, self.y_np)
            np.testing.assert_allclose(res[0], np_out, atol=1e-5, rtol=1e-5)
            paddle.disable_static()

    def test_dygraph(self):
        paddle.disable_static()
        x = paddle.to_tensor(self.x_np)
        y = paddle.to_tensor(self.y_np)
        result = paddle.hypot(x, y)
        np.testing.assert_allclose(
            np.hypot(self.x_np, self.y_np), result.numpy(), rtol=1e-05
        )

        paddle.enable_static()

    def test_error(self):
        x = paddle.to_tensor(self.x_np)
        y = 3.8
        self.assertRaises(TypeError, paddle.hypot, x, y)
        self.assertRaises(TypeError, paddle.hypot, y, x)


class TestHypotAPIBroadCast(TestHypotAPI):
    def setUp(self):
        self.x_np = np.arange(6).astype(np.float32)
        self.y_np = np.array([20]).astype(np.float32)
        self.x_shape = [6]
        self.y_shape = [1]


class TestHypotAPI3(TestHypotAPI):
    def setUp(self):
        self.x_shape = []
        self.y_shape = []
        self.x_np = np.random.uniform(-10, 10, self.x_shape).astype(np.float32)
        self.y_np = np.random.uniform(-10, 10, self.y_shape).astype(np.float32)


class TestHypotAPI4(TestHypotAPI):
    def setUp(self):
        self.x_shape = [1]
        self.y_shape = [1]
        self.x_np = np.random.uniform(-10, 10, self.x_shape).astype(np.float32)
        self.y_np = np.random.uniform(-10, 10, self.y_shape).astype(np.float32)


class TestHypotOverflowAndEdgeCases(unittest.TestCase):
    def test_dygraph_overflow_underflow_special_and_grad(self):
        x_large = np.asarray(
            [1e200, 1e300, 1e308, 1e200, 0.0, -1e200], dtype=np.float64
        )
        y_large = np.asarray(
            [1e200, 1e300, 1e308, 1.0, 1e300, -1e200], dtype=np.float64
        )
        expected_large = np.hypot(x_large, y_large)

        x_tiny = np.asarray([1e-200, 1e-300, 0.0], dtype=np.float64)
        y_tiny = np.asarray([1e-200, 0.0, 0.0], dtype=np.float64)
        expected_tiny = np.hypot(x_tiny, y_tiny)

        x_f32 = np.asarray([1e20, 1e38, 1e-25, 0.0], dtype=np.float32)
        y_f32 = np.asarray([1e20, 1e38, 1e-25, 0.0], dtype=np.float32)
        expected_f32 = np.hypot(x_f32, y_f32)

        x_special = np.asarray(
            [np.inf, np.nan, -np.inf, np.inf, np.nan, 0.0], dtype=np.float64
        )
        y_special = np.asarray(
            [np.nan, np.inf, np.nan, 1.0, 1.0, np.nan], dtype=np.float64
        )
        expected_special = np.hypot(x_special, y_special)

        for place in get_places():
            with base.dygraph.guard(place):
                # Large float64 inputs (issue #79620)
                tx = paddle.to_tensor(x_large)
                ty = paddle.to_tensor(y_large)
                res = paddle.hypot(tx, ty)
                np.testing.assert_allclose(
                    res.numpy(), expected_large, rtol=1e-12, atol=0.0
                )
                self.assertTrue(np.all(np.isfinite(res.numpy())))

                # Underflow float64 and large/tiny float32
                res_tiny = paddle.hypot(
                    paddle.to_tensor(x_tiny), paddle.to_tensor(y_tiny)
                )
                np.testing.assert_allclose(
                    res_tiny.numpy(), expected_tiny, rtol=1e-12, atol=0.0
                )
                res_f32 = paddle.hypot(
                    paddle.to_tensor(x_f32), paddle.to_tensor(y_f32)
                )
                np.testing.assert_allclose(
                    res_f32.numpy(), expected_f32, rtol=1e-5, atol=0.0
                )

                # IEEE-754 special values (hypot(inf, nan) == +inf)
                res_spec = paddle.hypot(
                    paddle.to_tensor(x_special), paddle.to_tensor(y_special)
                ).numpy()
                np.testing.assert_array_equal(
                    np.isinf(res_spec), np.isinf(expected_special)
                )
                np.testing.assert_array_equal(
                    np.isnan(res_spec), np.isnan(expected_special)
                )

                # Integer inputs without int32/int64 square overflow
                xi = paddle.to_tensor([2000000000, 50000, 3], dtype="int32")
                yi = paddle.to_tensor([2000000000, 50000, 4], dtype="int32")
                res_i = paddle.hypot(xi, yi)
                np.testing.assert_allclose(
                    res_i.numpy(),
                    np.hypot(
                        np.array([2000000000, 50000, 3], dtype=np.float32),
                        np.array([2000000000, 50000, 4], dtype=np.float32),
                    ),
                    rtol=1e-5,
                )
                xi64 = paddle.to_tensor([2000000000, 3], dtype="int64")
                yi64 = paddle.to_tensor([2000000000, 4], dtype="int64")
                res_i64 = paddle.hypot(xi64, yi64)
                np.testing.assert_allclose(
                    res_i64.numpy(),
                    np.hypot(
                        np.array([2000000000, 3], dtype=np.float32),
                        np.array([2000000000, 4], dtype=np.float32),
                    ),
                    rtol=1e-5,
                )

                # Empty tensor
                ex = paddle.zeros([0, 3], dtype="float64")
                ey = paddle.zeros([0, 3], dtype="float64")
                self.assertEqual(list(paddle.hypot(ex, ey).shape), [0, 3])

                # In-place hypot_ overflow-free on float64, float32, and mixed
                x_inp = paddle.to_tensor(x_large)
                y_inp = paddle.to_tensor(y_large)
                out_inp = paddle.hypot_(x_inp, y_inp)
                self.assertIs(out_inp, x_inp)
                self.assertEqual(x_inp.dtype, paddle.float64)
                np.testing.assert_allclose(
                    x_inp.numpy(), expected_large, rtol=1e-12, atol=0.0
                )

                x_inp_f32 = paddle.to_tensor(x_f32)
                y_inp_f32 = paddle.to_tensor(y_f32)
                out_inp_f32 = paddle.hypot_(x_inp_f32, y_inp_f32)
                self.assertIs(out_inp_f32, x_inp_f32)
                self.assertEqual(x_inp_f32.dtype, paddle.float32)
                np.testing.assert_allclose(
                    x_inp_f32.numpy(), expected_f32, rtol=1e-5, atol=0.0
                )

                x_inp_mix = paddle.to_tensor(
                    [2000000000.0, 3.0], dtype="float64"
                )
                y_inp_mix = paddle.to_tensor([2000000000, 4], dtype="int32")
                out_inp_mix = paddle.hypot_(x_inp_mix, y_inp_mix)
                self.assertIs(out_inp_mix, x_inp_mix)
                self.assertEqual(x_inp_mix.dtype, paddle.float64)
                np.testing.assert_allclose(
                    x_inp_mix.numpy(),
                    np.hypot(
                        np.array([2000000000.0, 3.0], dtype=np.float64),
                        np.array([2000000000.0, 4.0], dtype=np.float64),
                    ),
                    rtol=1e-12,
                    atol=0.0,
                )

                # In-place hypot_ rejects non-floating targets (e.g. int32/int64
                # overflow where hypot(2e9, 2e9) ~ 2.83e9 overflows int32)
                # without mutating x.
                for int_dtype, vals_x, vals_y in (
                    ("int32", [2000000000, 3], [2000000000, 4]),
                    ("int64", [2000000000, 3], [2000000000, 4]),
                    ("bool", [True, False], [True, True]),
                ):
                    x_bad = paddle.to_tensor(vals_x, dtype=int_dtype)
                    y_bad = paddle.to_tensor(vals_y, dtype=int_dtype)
                    orig = x_bad.numpy().copy()
                    with self.assertRaises(TypeError):
                        paddle.hypot_(x_bad, y_bad)
                    np.testing.assert_array_equal(x_bad.numpy(), orig)

                x_bad_mix = paddle.to_tensor([3], dtype="int32")
                with self.assertRaises(TypeError):
                    paddle.hypot_(
                        x_bad_mix, paddle.to_tensor([4.0], dtype="float32")
                    )
                np.testing.assert_array_equal(
                    x_bad_mix.numpy(), np.array([3], dtype=np.int32)
                )

                # In-place hypot_ broadcast shape mismatch guard
                x_shape_bad = paddle.to_tensor([1.0], dtype="float64")
                with self.assertRaises(ValueError):
                    paddle.hypot_(
                        x_shape_bad,
                        paddle.to_tensor([1.0, 2.0], dtype="float64"),
                    )
                np.testing.assert_array_equal(
                    x_shape_bad.numpy(), np.array([1.0], dtype=np.float64)
                )

                # Backward finite gradients on large, zero, and normal inputs
                gx = paddle.to_tensor(
                    [1e200, 1e-200, 3.0, 0.0],
                    dtype="float64",
                    stop_gradient=False,
                )
                gy = paddle.to_tensor(
                    [1e200, 1e-200, -4.0, 0.0],
                    dtype="float64",
                    stop_gradient=False,
                )
                gout = paddle.hypot(gx, gy)
                gout.sum().backward()
                inv_sqrt2 = 1.0 / np.sqrt(2.0)
                np.testing.assert_allclose(
                    gx.grad.numpy(),
                    np.array([inv_sqrt2, inv_sqrt2, 0.6, 0.0], dtype=np.float64),
                    rtol=1e-12,
                    atol=1e-12,
                )
                np.testing.assert_allclose(
                    gy.grad.numpy(),
                    np.array(
                        [inv_sqrt2, inv_sqrt2, -0.8, 0.0], dtype=np.float64
                    ),
                    rtol=1e-12,
                    atol=1e-12,
                )

    def test_static_graph_large_float64(self):
        x_large = np.asarray(
            [1e200, 1e300, 1e308, 1e200, 0.0, -1e200], dtype=np.float64
        )
        y_large = np.asarray(
            [1e200, 1e300, 1e308, 1.0, 1e300, -1e200], dtype=np.float64
        )
        expected_large = np.hypot(x_large, y_large)
        for place in get_places():
            with (
                paddle_static_guard(),
                base.program_guard(base.Program(), base.Program()),
            ):
                x = paddle.static.data(
                    name="x_large", shape=[6], dtype="float64"
                )
                y = paddle.static.data(
                    name="y_large", shape=[6], dtype="float64"
                )
                out = paddle.hypot(x, y)
                exe = base.Executor(place)
                res = exe.run(
                    base.default_main_program(),
                    feed={"x_large": x_large, "y_large": y_large},
                    fetch_list=[out],
                )
                np.testing.assert_allclose(
                    res[0], expected_large, rtol=1e-12, atol=0.0
                )

    def test_int_default_dtype_float16_and_zero_d_scalar(self):
        orig_dtype = paddle.get_default_dtype()
        try:
            paddle.set_default_dtype("float16")
            for place in get_places():
                with base.dygraph.guard(place):
                    x_int = paddle.to_tensor([2000000000], dtype="int32")
                    y_int = paddle.to_tensor([2000000000], dtype="int32")
                    res = paddle.hypot(x_int, y_int)
                    self.assertEqual(res.dtype, paddle.float32)
                    self.assertTrue(np.all(np.isfinite(res.numpy())))
                    np.testing.assert_allclose(
                        res.numpy(),
                        np.hypot(
                            np.array([2000000000], dtype=np.float32),
                            np.array([2000000000], dtype=np.float32),
                        ),
                        rtol=1e-5,
                        atol=0.0,
                    )

                    sx = paddle.to_tensor(3.0, dtype="float32")
                    sy = paddle.to_tensor(4.0, dtype="float32")
                    sres = paddle.hypot(sx, sy)
                    self.assertEqual(list(sres.shape), [])
                    np.testing.assert_allclose(sres.numpy(), 5.0, rtol=1e-5)
        finally:
            paddle.set_default_dtype(orig_dtype)

    def test_real_scaled_fallback_path(self):
        x_np = np.asarray(
            [1e200, 1e308, 1e-300, 0.0, np.inf, np.nan], dtype=np.float64
        )
        y_np = np.asarray(
            [1e200, 1e308, 1e-300, 0.0, np.nan, np.inf], dtype=np.float64
        )
        expected = np.hypot(x_np, y_np)
        with mock.patch(
            "paddle.tensor.math._can_use_complex_hypot", return_value=False
        ):
            for place in get_places():
                with base.dygraph.guard(place):
                    res = paddle.hypot(
                        paddle.to_tensor(x_np), paddle.to_tensor(y_np)
                    ).numpy()
                    np.testing.assert_allclose(
                        res[:4], expected[:4], rtol=1e-12, atol=0.0
                    )
                    np.testing.assert_array_equal(
                        np.isinf(res), np.isinf(expected)
                    )
                    np.testing.assert_array_equal(
                        np.isnan(res), np.isnan(expected)
                    )

                    gx = paddle.to_tensor(
                        [1e200, 3.0, 0.0],
                        dtype="float64",
                        stop_gradient=False,
                    )
                    gy = paddle.to_tensor(
                        [1e200, -4.0, 0.0],
                        dtype="float64",
                        stop_gradient=False,
                    )
                    paddle.hypot(gx, gy).sum().backward()
                    inv_sqrt2 = 1.0 / np.sqrt(2.0)
                    np.testing.assert_allclose(
                        gx.grad.numpy(),
                        np.array([inv_sqrt2, 0.6, 0.0], dtype=np.float64),
                        rtol=1e-12,
                        atol=1e-12,
                    )
                    np.testing.assert_allclose(
                        gy.grad.numpy(),
                        np.array([inv_sqrt2, -0.8, 0.0], dtype=np.float64),
                        rtol=1e-12,
                        atol=1e-12,
                    )


if __name__ == "__main__":
    unittest.main()
