# Copyright (c) 2020 PaddlePaddle Authors. All Rights Reserved.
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
from op_test import get_device_place, get_places, is_custom_device

import paddle
import paddle.nn.functional as F
from paddle import base


class LinearTestCase(unittest.TestCase):
    def setUp(self):
        self.dtype = 'float32'
        self.input = np.ones((3, 1, 2)).astype(self.dtype)
        self.weight = np.ones((2, 2)).astype(self.dtype)
        self.bias = np.ones(2).astype(self.dtype)
        self.place = get_device_place()

    def functional(self, place):
        paddle.disable_static(place)
        input = paddle.to_tensor(self.input)
        weight = paddle.to_tensor(self.weight)
        bias = paddle.to_tensor(self.bias)
        out = F.linear(input, weight, bias)
        return out.numpy()

    def paddle_nn_layer(self, place):
        paddle.disable_static(place)
        input = paddle.to_tensor(self.input)
        weight_attr = base.ParamAttr(
            name="linear_weight",
            learning_rate=1.0,
            trainable=False,
            regularizer=None,
            initializer=paddle.nn.initializer.Constant(value=1.0),
        )
        bias_attr = base.ParamAttr(
            name="linear_bias",
            learning_rate=1.0,
            trainable=False,
            regularizer=None,
            initializer=paddle.nn.initializer.Constant(value=1.0),
        )
        linear = paddle.nn.Linear(
            2, 2, weight_attr=weight_attr, bias_attr=bias_attr
        )
        y = linear(input)
        return y.numpy()

    def numpy_cal(self):
        res = np.matmul(self.input, self.weight) + self.bias
        return res

    def test_error(self, place=paddle.CPUPlace()):
        res_f = self.functional(place)
        res_nn = self.paddle_nn_layer(place)
        res_np = self.numpy_cal()
        np.testing.assert_array_almost_equal(res_f, res_nn)
        np.testing.assert_array_almost_equal(res_nn, res_np)

    def test_weight_init(self):
        if not (paddle.is_compiled_with_cuda() or is_custom_device()):
            return
        paddle.seed(100)
        linear = paddle.nn.Linear(
            2,
            3,
            weight_attr=paddle.nn.initializer.Normal(0, 1.0),
            bias_attr=False,
        )
        paddle.nn.utils._stride_column(linear.weight)
        expect = [
            [1.4349908, -0.8099171, -2.64788],
            [-1.4981681, -1.1784115, -0.023253186],
        ]
        np.testing.assert_allclose(linear.weight.numpy(), expect, rtol=1e-05)

        linear = paddle.nn.Linear(2, 3)
        expect = [
            [0.73261100, 0.43836895, 0.07908206],
            [0.85075015, -1.04724526, 0.64371765],
        ]
        np.testing.assert_allclose(linear.weight.numpy(), expect, rtol=1e-05)


class TestLinearAPI_ZeroSize(unittest.TestCase):
    def init_dtype(self):
        self.dtype = 'float32'

    def setUp(self):
        self.init_dtype()
        self.input = np.random.random((3, 2)).astype(self.dtype)
        self.weight = np.random.random((2, 0)).astype(self.dtype)
        self.place = get_places()

    # test dynamic graph api.
    def test_dygraph_api(self):
        def run(place):
            paddle.disable_static(place)
            input = paddle.to_tensor(self.input)
            input.stop_gradient = False
            weight = paddle.to_tensor(self.weight)
            weight.stop_gradient = False
            out = paddle.nn.functional.linear(input, weight)
            out_ref = np.random.random((3, 0)).astype(self.dtype)
            np.testing.assert_allclose(out_ref, out.numpy())
            paddle.sum(out).backward()
            np.testing.assert_allclose(input.grad.shape, input.shape)
            paddle.enable_static()

        for place in self.place:
            run(place)


class TestLinearV2CPU(unittest.TestCase):
    def test_zero_k(self):
        # Call linear_v2 directly so CPU-only builds do not use legacy linear.
        with base.dygraph.guard(paddle.CPUPlace()):
            x = paddle.empty([4, 0], dtype='float32')
            w = paddle.empty([0, 16], dtype='float32')
            bias_data = np.arange(-8, 8, dtype='float32') + 0.5
            bias = paddle.to_tensor(bias_data)
            out = paddle._C_ops.linear_v2(x, w, bias, False)

        np.testing.assert_array_equal(
            out.numpy(), np.broadcast_to(bias_data, (4, 16))
        )


class TestAccuracyCompatible(unittest.TestCase):
    def init_dtype(self):
        self.dtype = 'float32'

    def setUp(self):
        self.init_dtype()
        batch = 128
        input_features = 512
        output_features = 256
        paddle.set_flags({"FLAGS_use_accuracy_compatible_kernel": True})
        self.input = np.random.random((batch, input_features)).astype(
            self.dtype
        )
        self.weight = np.random.random(
            (input_features, output_features)
        ).astype(self.dtype)
        self.bias = np.random.random(output_features).astype(self.dtype)

    # test dynamic graph api.
    def test_compat(self):
        if (
            paddle.get_flags("FLAGS_use_legacy_linear")[
                "FLAGS_use_legacy_linear"
            ]
            or not paddle.is_compiled_with_cuda()
            or not paddle.framework.in_dynamic_or_pir_mode()
        ):
            # legacy_linear or non-cuda device does not support array equal.
            return
        else:
            input = paddle.to_tensor(self.input)
            weight = paddle.to_tensor(self.weight)
            bias = paddle.to_tensor(self.bias)
            # Assume that functional linear with FLAGS_use_legacy_linear=True
            # is array equal to compat linear with transposed weight
            compat_linear_result = paddle.compat.nn.functional.linear(
                input, weight.T.contiguous(), bias
            )
            func_linear_w_flag_result = paddle.nn.functional.linear(
                input, weight, bias
            )
            np.testing.assert_array_equal(
                compat_linear_result, func_linear_w_flag_result
            )


class TestLinearV2EmptyBiasGrad(unittest.TestCase):
    # An explicitly passed bias with 0 elements still needs a [0] gradient,
    # unlike bias=None. Call linear_v2 directly because F.linear dispatches
    # to the legacy linear op on CPU-only builds.
    def setUp(self):
        self.places = get_places()

    def run_linear_v2(
        self, place, x_shape, w_shape, transpose_weight, bias_stop_gradient
    ):
        paddle.disable_static(place)
        x = paddle.rand(x_shape)
        w = paddle.rand(w_shape)
        b = paddle.rand([0])
        x.stop_gradient = False
        w.stop_gradient = False
        b.stop_gradient = bias_stop_gradient
        out = paddle._C_ops.linear_v2(x, w, b, transpose_weight)
        return x, w, b, out

    def test_empty_bias_grad(self):
        for place in self.places:
            for x_shape in ([4, 8], [2, 3, 8], [0, 8]):
                for w_shape, transpose_weight in (
                    ([8, 0], False),
                    ([0, 8], True),
                ):
                    x, w, b, out = self.run_linear_v2(
                        place, x_shape, w_shape, transpose_weight, False
                    )
                    x_grad, w_grad, b_grad = paddle.grad(out.sum(), [x, w, b])
                    self.assertIsNotNone(b_grad)
                    self.assertEqual(b_grad.shape, [0])
                    self.assertEqual(b_grad.dtype, b.dtype)
                    self.assertEqual(w_grad.shape, w_shape)
                    np.testing.assert_array_equal(
                        x_grad.numpy(), np.zeros(x_shape, dtype='float32')
                    )
                    paddle.enable_static()

    def test_empty_bias_stop_gradient(self):
        for place in self.places:
            x, w, b, out = self.run_linear_v2(
                place, [4, 8], [8, 0], False, True
            )
            out.sum().backward()
            self.assertIsNone(b.grad)
            self.assertEqual(x.grad.shape, [4, 8])
            paddle.enable_static()


if __name__ == "__main__":
    unittest.main()
