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
from utils import dygraph_guard, static_guard

import paddle
from paddle import base
from paddle.base import core


def group_norm_naive_for_general_dimension(
    x, scale, bias, epsilon, groups, channel_last=False
):
    # original version group norm only support 4-D tensor
    # this function generalizes to support different dimensions tensor (>= 2-D)
    if channel_last:
        shape = list(range(x.ndim))
        shape.insert(1, shape.pop(-1))
        x = x.transpose(shape)
    input_shape = x.shape
    N, C = x.shape[0], x.shape[1]
    G = groups
    if 0 in x.shape:
        # output will reshape to input_shape
        x = x.reshape((N * G, 0))
    else:
        x = x.reshape((N * G, -1))
    mean = np.mean(x, axis=1, keepdims=True)
    var = np.var(x, axis=1, keepdims=True)
    output = (x - mean) / np.sqrt(var + epsilon)
    output = output.reshape(input_shape) * scale.reshape(
        [-1] + [1] * (x.ndim - 2)
    ) + bias.reshape([-1] + [1] * (x.ndim - 2))
    if channel_last:
        shape = list(range(output.ndim))
        shape.insert(len(shape), shape.pop(1))
        output = output.transpose(shape)
    return output


class TestGroupNormAPIV2_With_General_Dimensions(unittest.TestCase):
    def test_numerical_accuracy(self):
        paddle.disable_static()
        shapes = [
            (2, 6),
            (2, 6, 4),
            (2, 6, 4, 4),
            (2, 6, 6, 6, 2),
            (2, 6, 6, 6, 2, 3),
        ]
        np.random.seed(10)
        for place in get_places():
            for shape in shapes:
                scale = np.array([1]).astype("float32")
                bias = np.array([0]).astype("float32")
                data = np.random.random(shape).astype("float32")
                expect_res1 = group_norm_naive_for_general_dimension(
                    data, scale, bias, epsilon=1e-5, groups=6
                )
                expect_res2 = group_norm_naive_for_general_dimension(
                    data, scale, bias, epsilon=1e-5, groups=2
                )

                gn1 = paddle.nn.GroupNorm(num_channels=6, num_groups=6)
                gn2 = paddle.nn.GroupNorm(num_channels=6, num_groups=2)
                data_pd = paddle.to_tensor(data)
                result1 = gn1(data_pd).numpy()
                result2 = gn2(data_pd).numpy()
                np.testing.assert_allclose(result1, expect_res1, atol=1e-5)
                np.testing.assert_allclose(result2, expect_res2, atol=1e-5)


class TestGroupNormAPIV2_With_NCL(unittest.TestCase):
    def test_numerical_accuracy(self):
        paddle.disable_static()
        shape = (2, 6, 4)
        np.random.seed(10)

        for place in get_places():
            paddle.disable_static(place)
            scale = np.array([1]).astype("float32")
            bias = np.array([0]).astype("float32")
            data = np.random.random(shape).astype("float32")
            expect_res1 = group_norm_naive_for_general_dimension(
                data, scale, bias, epsilon=1e-5, groups=6
            )
            expect_res2 = group_norm_naive_for_general_dimension(
                data, scale, bias, epsilon=1e-5, groups=2
            )

            gn1 = paddle.nn.GroupNorm(
                num_channels=6, num_groups=6, data_format='NCL'
            )
            gn2 = paddle.nn.GroupNorm(
                num_channels=6, num_groups=2, data_format='NCL'
            )
            data_pd = paddle.to_tensor(data)
            result1 = gn1(data_pd).numpy()
            result2 = gn2(data_pd).numpy()
            np.testing.assert_allclose(result1, expect_res1, atol=1e-5)
            np.testing.assert_allclose(result2, expect_res2, atol=1e-5)


class TestGroupNormAPIV2_With_NCDHW(unittest.TestCase):
    def test_numerical_accuracy(self):
        paddle.disable_static()
        shape = (2, 6, 4, 2, 2)
        np.random.seed(10)
        for place in get_places():
            paddle.disable_static(place)
            scale = np.array([1]).astype("float32")
            bias = np.array([0]).astype("float32")
            data = np.random.random(shape).astype("float32")
            expect_res1 = group_norm_naive_for_general_dimension(
                data, scale, bias, epsilon=1e-5, groups=6
            )
            expect_res2 = group_norm_naive_for_general_dimension(
                data, scale, bias, epsilon=1e-5, groups=2
            )

            gn1 = paddle.nn.GroupNorm(
                num_channels=6, num_groups=6, data_format='NCDHW'
            )
            gn2 = paddle.nn.GroupNorm(
                num_channels=6, num_groups=2, data_format='NCDHW'
            )
            data_pd = paddle.to_tensor(data)
            result1 = gn1(data_pd).numpy()
            result2 = gn2(data_pd).numpy()
            np.testing.assert_allclose(result1, expect_res1, atol=1e-5)
            np.testing.assert_allclose(result2, expect_res2, atol=1e-5)


class TestGroupNormAPIV2_With_NLC(unittest.TestCase):
    def test_numerical_accuracy(self):
        paddle.disable_static()
        shape = (2, 4, 6)
        np.random.seed(10)
        places = [base.CPUPlace()]
        if (
            core.is_compiled_with_cuda() or is_custom_device()
        ) and core.op_support_gpu("group_norm"):
            places.append(get_device_place())

        for place in places:
            paddle.disable_static(place)
            scale = np.array([1]).astype("float32")
            bias = np.array([0]).astype("float32")
            data = np.random.random(shape).astype("float32")
            expect_res1 = group_norm_naive_for_general_dimension(
                data, scale, bias, epsilon=1e-5, groups=6, channel_last=True
            )
            expect_res2 = group_norm_naive_for_general_dimension(
                data, scale, bias, epsilon=1e-5, groups=2, channel_last=True
            )

            gn1 = paddle.nn.GroupNorm(
                num_channels=6, num_groups=6, data_format='NLC'
            )
            gn2 = paddle.nn.GroupNorm(
                num_channels=6, num_groups=2, data_format='NLC'
            )
            data_pd = paddle.to_tensor(data)
            result1 = gn1(data_pd).numpy()
            result2 = gn2(data_pd).numpy()
            np.testing.assert_allclose(result1, expect_res1, atol=1e-5)
            np.testing.assert_allclose(result2, expect_res2, atol=1e-5)


class TestGroupNormAPIV2_With_NHWC(unittest.TestCase):
    def test_numerical_accuracy(self):
        paddle.disable_static()
        shape = (2, 4, 2, 6)
        np.random.seed(10)
        for place in get_places():
            paddle.disable_static(place)
            scale = np.array([1]).astype("float32")
            bias = np.array([0]).astype("float32")
            data = np.random.random(shape).astype("float32")
            expect_res1 = group_norm_naive_for_general_dimension(
                data, scale, bias, epsilon=1e-5, groups=6, channel_last=True
            )
            expect_res2 = group_norm_naive_for_general_dimension(
                data, scale, bias, epsilon=1e-5, groups=2, channel_last=True
            )

            gn1 = paddle.nn.GroupNorm(
                num_channels=6, num_groups=6, data_format='NHWC'
            )
            gn2 = paddle.nn.GroupNorm(
                num_channels=6, num_groups=2, data_format='NHWC'
            )
            data_pd = paddle.to_tensor(data)
            result1 = gn1(data_pd).numpy()
            result2 = gn2(data_pd).numpy()
            np.testing.assert_allclose(result1, expect_res1, atol=1e-5)
            np.testing.assert_allclose(result2, expect_res2, atol=1e-5)


class TestGroupNormAPIV2_With_NDHWC(unittest.TestCase):
    def test_numerical_accuracy(self):
        paddle.disable_static()
        shape = (2, 4, 2, 2, 6)
        np.random.seed(10)
        for place in get_places():
            paddle.disable_static(place)
            scale = np.array([1]).astype("float32")
            bias = np.array([0]).astype("float32")
            data = np.random.random(shape).astype("float32")
            expect_res1 = group_norm_naive_for_general_dimension(
                data, scale, bias, epsilon=1e-5, groups=6, channel_last=True
            )
            expect_res2 = group_norm_naive_for_general_dimension(
                data, scale, bias, epsilon=1e-5, groups=2, channel_last=True
            )

            gn1 = paddle.nn.GroupNorm(
                num_channels=6, num_groups=6, data_format='NDHWC'
            )
            gn2 = paddle.nn.GroupNorm(
                num_channels=6, num_groups=2, data_format='NDHWC'
            )
            data_pd = paddle.to_tensor(data)
            result1 = gn1(data_pd).numpy()
            result2 = gn2(data_pd).numpy()
            np.testing.assert_allclose(result1, expect_res1, atol=1e-5)
            np.testing.assert_allclose(result2, expect_res2, atol=1e-5)


class TestGroupNormAPIV2_With_General_Dimensions_fp16(unittest.TestCase):
    def test_numerical_accuracy(self):
        # fp16 only supported in cuda
        if not (core.is_compiled_with_cuda() or is_custom_device()):
            return
        paddle.disable_static()
        shapes = [
            (2, 6, 4),
            (2, 6, 4, 4),
            (2, 6, 6, 6, 2),
            (2, 6, 6, 6, 2, 3),
            (2, 6, 6, 6, 256, 3),
        ]
        np.random.seed(10)
        for place in get_places():
            for shape in shapes:
                scale = np.array([1]).astype("float32")
                bias = np.array([0]).astype("float32")
                data = np.random.random(shape).astype("float32")
                expect_res1 = group_norm_naive_for_general_dimension(
                    data, scale, bias, epsilon=1e-5, groups=6
                )
                expect_res2 = group_norm_naive_for_general_dimension(
                    data, scale, bias, epsilon=1e-5, groups=2
                )

                gn1 = paddle.nn.GroupNorm(num_channels=6, num_groups=6)
                gn2 = paddle.nn.GroupNorm(num_channels=6, num_groups=2)
                paddle.assign(paddle.cast(gn1.weight, 'float16'), gn1.weight)
                paddle.assign(paddle.cast(gn1.bias, 'float16'), gn1.bias)
                paddle.assign(paddle.cast(gn2.weight, 'float16'), gn2.weight)
                paddle.assign(paddle.cast(gn2.bias, 'float16'), gn2.bias)

                data_pd = paddle.to_tensor(data.astype('float16'))
                result1 = gn1(data_pd).numpy()
                result2 = gn2(data_pd).numpy()
                np.testing.assert_allclose(
                    result1, expect_res1, rtol=1e-2, atol=1e-3
                )
                np.testing.assert_allclose(
                    result2, expect_res2, rtol=1e-2, atol=1e-3
                )


class TestGroupNormAPIV2_With_NCL_fp16(unittest.TestCase):
    def test_numerical_accuracy(self):
        if not (core.is_compiled_with_cuda() or is_custom_device()):
            return
        paddle.disable_static()
        shape = (2, 6, 4)
        np.random.seed(10)
        for place in get_places():
            paddle.disable_static(place)
            scale = np.array([1]).astype("float32")
            bias = np.array([0]).astype("float32")
            data = np.random.random(shape).astype("float32")
            expect_res1 = group_norm_naive_for_general_dimension(
                data, scale, bias, epsilon=1e-5, groups=6
            )
            expect_res2 = group_norm_naive_for_general_dimension(
                data, scale, bias, epsilon=1e-5, groups=2
            )

            gn1 = paddle.nn.GroupNorm(
                num_channels=6, num_groups=6, data_format='NCL'
            )
            gn2 = paddle.nn.GroupNorm(
                num_channels=6, num_groups=2, data_format='NCL'
            )
            paddle.assign(paddle.cast(gn1.weight, 'float16'), gn1.weight)
            paddle.assign(paddle.cast(gn1.bias, 'float16'), gn1.bias)
            paddle.assign(paddle.cast(gn2.weight, 'float16'), gn2.weight)
            paddle.assign(paddle.cast(gn2.bias, 'float16'), gn2.bias)

            data_pd = paddle.to_tensor(data.astype('float16'))
            result1 = gn1(data_pd).numpy()
            result2 = gn2(data_pd).numpy()
            np.testing.assert_allclose(
                result1, expect_res1, rtol=1e-2, atol=1e-3
            )
            np.testing.assert_allclose(
                result2, expect_res2, rtol=1e-2, atol=1e-3
            )


class TestGroupNormAPIV2_With_NCDHW_fp16(unittest.TestCase):
    def test_numerical_accuracy(self):
        if not (core.is_compiled_with_cuda() or is_custom_device()):
            return
        paddle.disable_static()
        shape = (2, 6, 4, 2, 2)
        np.random.seed(10)
        for place in get_places():
            paddle.disable_static(place)
            scale = np.array([1]).astype("float32")
            bias = np.array([0]).astype("float32")
            data = np.random.random(shape).astype("float32")
            expect_res1 = group_norm_naive_for_general_dimension(
                data, scale, bias, epsilon=1e-5, groups=6
            )
            expect_res2 = group_norm_naive_for_general_dimension(
                data, scale, bias, epsilon=1e-5, groups=2
            )

            gn1 = paddle.nn.GroupNorm(
                num_channels=6, num_groups=6, data_format='NCDHW'
            )
            gn2 = paddle.nn.GroupNorm(
                num_channels=6, num_groups=2, data_format='NCDHW'
            )
            paddle.assign(paddle.cast(gn1.weight, 'float16'), gn1.weight)
            paddle.assign(paddle.cast(gn1.bias, 'float16'), gn1.bias)
            paddle.assign(paddle.cast(gn2.weight, 'float16'), gn2.weight)
            paddle.assign(paddle.cast(gn2.bias, 'float16'), gn2.bias)

            data_pd = paddle.to_tensor(data.astype('float16'))
            result1 = gn1(data_pd).numpy()
            result2 = gn2(data_pd).numpy()
            np.testing.assert_allclose(
                result1, expect_res1, rtol=1e-2, atol=1e-2
            )
            np.testing.assert_allclose(
                result2, expect_res2, rtol=1e-2, atol=1e-2
            )


class TestGroupNormAPIV2_With_NLC_fp16(unittest.TestCase):
    def test_numerical_accuracy(self):
        if not (core.is_compiled_with_cuda() or is_custom_device()):
            return
        paddle.disable_static()
        shape = (2, 4, 6)
        np.random.seed(10)
        for place in get_places():
            paddle.disable_static(place)
            scale = np.array([1]).astype("float32")
            bias = np.array([0]).astype("float32")
            data = np.random.random(shape).astype("float32")
            expect_res1 = group_norm_naive_for_general_dimension(
                data, scale, bias, epsilon=1e-5, groups=6, channel_last=True
            )
            expect_res2 = group_norm_naive_for_general_dimension(
                data, scale, bias, epsilon=1e-5, groups=2, channel_last=True
            )

            gn1 = paddle.nn.GroupNorm(
                num_channels=6, num_groups=6, data_format='NLC'
            )
            gn2 = paddle.nn.GroupNorm(
                num_channels=6, num_groups=2, data_format='NLC'
            )
            paddle.assign(paddle.cast(gn1.weight, 'float16'), gn1.weight)
            paddle.assign(paddle.cast(gn1.bias, 'float16'), gn1.bias)
            paddle.assign(paddle.cast(gn2.weight, 'float16'), gn2.weight)
            paddle.assign(paddle.cast(gn2.bias, 'float16'), gn2.bias)

            data_pd = paddle.to_tensor(data.astype('float16'))
            result1 = gn1(data_pd).numpy()
            result2 = gn2(data_pd).numpy()
            np.testing.assert_allclose(
                result1, expect_res1, rtol=1e-2, atol=1e-3
            )
            np.testing.assert_allclose(
                result2, expect_res2, rtol=1e-2, atol=1e-3
            )


class TestGroupNormAPIV2_With_NHWC_fp16(unittest.TestCase):
    def test_numerical_accuracy(self):
        if not (core.is_compiled_with_cuda() or is_custom_device()):
            return
        paddle.disable_static()
        shape = (2, 4, 2, 6)
        np.random.seed(10)
        for place in get_places():
            paddle.disable_static(place)
            scale = np.array([1]).astype("float32")
            bias = np.array([0]).astype("float32")
            data = np.random.random(shape).astype("float32")
            expect_res1 = group_norm_naive_for_general_dimension(
                data, scale, bias, epsilon=1e-5, groups=6, channel_last=True
            )
            expect_res2 = group_norm_naive_for_general_dimension(
                data, scale, bias, epsilon=1e-5, groups=2, channel_last=True
            )

            gn1 = paddle.nn.GroupNorm(
                num_channels=6, num_groups=6, data_format='NHWC'
            )
            gn2 = paddle.nn.GroupNorm(
                num_channels=6, num_groups=2, data_format='NHWC'
            )
            paddle.assign(paddle.cast(gn1.weight, 'float16'), gn1.weight)
            paddle.assign(paddle.cast(gn1.bias, 'float16'), gn1.bias)
            paddle.assign(paddle.cast(gn2.weight, 'float16'), gn2.weight)
            paddle.assign(paddle.cast(gn2.bias, 'float16'), gn2.bias)

            data_pd = paddle.to_tensor(data.astype('float16'))
            result1 = gn1(data_pd).numpy()
            result2 = gn2(data_pd).numpy()
            np.testing.assert_allclose(
                result1, expect_res1, rtol=1e-2, atol=1e-3
            )
            np.testing.assert_allclose(
                result2, expect_res2, rtol=1e-2, atol=1e-3
            )


class TestGroupNormAPIV2_With_NDHWC_fp16(unittest.TestCase):
    def test_numerical_accuracy(self):
        if not (core.is_compiled_with_cuda() or is_custom_device()):
            return
        paddle.disable_static()
        shape = (2, 4, 2, 2, 6)
        np.random.seed(10)
        for place in get_places():
            paddle.disable_static(place)
            scale = np.array([1]).astype("float32")
            bias = np.array([0]).astype("float32")
            data = np.random.random(shape).astype("float32")
            expect_res1 = group_norm_naive_for_general_dimension(
                data, scale, bias, epsilon=1e-5, groups=6, channel_last=True
            )
            expect_res2 = group_norm_naive_for_general_dimension(
                data, scale, bias, epsilon=1e-5, groups=2, channel_last=True
            )

            gn1 = paddle.nn.GroupNorm(
                num_channels=6, num_groups=6, data_format='NDHWC'
            )
            gn2 = paddle.nn.GroupNorm(
                num_channels=6, num_groups=2, data_format='NDHWC'
            )
            paddle.assign(paddle.cast(gn1.weight, 'float16'), gn1.weight)
            paddle.assign(paddle.cast(gn1.bias, 'float16'), gn1.bias)
            paddle.assign(paddle.cast(gn2.weight, 'float16'), gn2.weight)
            paddle.assign(paddle.cast(gn2.bias, 'float16'), gn2.bias)

            data_pd = paddle.to_tensor(data.astype('float16'))
            result1 = gn1(data_pd).numpy()
            result2 = gn2(data_pd).numpy()
            np.testing.assert_allclose(
                result1, expect_res1, rtol=1e-2, atol=1e-2
            )
            np.testing.assert_allclose(
                result2, expect_res2, rtol=1e-2, atol=1e-2
            )


class TestGroupNormAPIV2_ZeroSize(unittest.TestCase):
    def test_numerical_accuracy(self):
        paddle.disable_static()
        shape_groups = [
            [(2, 4, 3, 2, 0), 4],
            [(0, 1, 0, 0, 1), 1],
        ]
        np.random.seed(10)
        for place in get_places():
            paddle.disable_static(place)
            for shape_group in shape_groups:
                shape = shape_group[0]
                group = shape_group[1]
                scale = np.array([1]).astype("float32")
                bias = np.array([0]).astype("float32")
                data = np.random.random(shape).astype("float32")
                expect_res1 = group_norm_naive_for_general_dimension(
                    data,
                    scale,
                    bias,
                    epsilon=1e-5,
                    groups=group,
                )

                data_pd = paddle.to_tensor(data)
                data_pd.stop_gradient = False
                scale_ = paddle.ones(
                    shape[1]
                )  # shape[1] is the number of channels
                scale_.stop_gradient = False
                bias_ = paddle.zeros(shape[1])
                bias_.stop_gradient = False
                result1 = paddle.nn.functional.group_norm(
                    data_pd,
                    group,
                    data_format='NCDHW',
                    weight=scale_,
                    bias=bias_,
                )
                np.testing.assert_allclose(
                    result1.numpy(), expect_res1, atol=1e-5
                )

                loss = paddle.sum(result1)
                loss.backward()
                np.testing.assert_allclose(
                    data_pd.grad.shape,
                    data_pd.shape,
                )
                # If batch is 0, scale grad is 0, or else nan.
                if data_pd.shape[0] == 0:
                    scale2 = paddle.zeros(scale_.shape)
                else:
                    scale2 = paddle.full(scale_.shape, paddle.nan)
                np.testing.assert_allclose(scale_.grad.numpy(), scale2.numpy())
                np.testing.assert_allclose(
                    bias_.grad.numpy(), paddle.zeros(bias_.shape).numpy()
                )


class TestGroupNormDimException(unittest.TestCase):
    def test_exception(self):
        with paddle.pir_utils.OldIrGuard():

            def test_empty_input_static_API():
                x = paddle.to_tensor([], dtype='float32')
                paddle.static.nn.group_norm(x, 3)

            self.assertRaises(ValueError, test_empty_input_static_API)

            def test_one_dim_input_static_API():
                x = paddle.randn((3,), dtype='float32')
                paddle.static.nn.group_norm(x, 3)

            self.assertRaises(ValueError, test_one_dim_input_static_API)


class TestGroupNormWithOptionalgradX(unittest.TestCase):
    def test_group_norm_cpu_with_optional_grad(self):
        with dygraph_guard():
            origin_device = paddle.device.get_device()
            paddle.device.set_device("cpu")
            x = paddle.randn([16, 32])
            x.stop_gradient = False
            gpn = paddle.nn.GroupNorm(num_groups=8, num_channels=32)
            y = gpn(x)
            dw_ref, db_ref, dx_ref = paddle.grad(y, [gpn.weight, gpn.bias, x])
            try:
                dw, db, dx = (
                    paddle.grad(y, gpn.weight)[0],
                    paddle.grad(y, gpn.bias)[0],
                    paddle.grad(y, x)[0],
                )
            except Exception as e:
                raise e
            finally:
                paddle.device.set_device(origin_device)
            np.testing.assert_equal(dw.numpy(), dw_ref.numpy())
            np.testing.assert_equal(db.numpy(), db_ref.numpy())
            np.testing.assert_equal(dx.numpy(), dx_ref.numpy())

    def test_group_norm_cpu_with_optional_grad_nhwc(self):
        with dygraph_guard():
            origin_device = paddle.device.get_device()
            paddle.device.set_device("cpu")
            x = paddle.randn([4, 32, 32, 32])
            x.stop_gradient = False
            gpn = paddle.nn.GroupNorm(
                num_groups=8, num_channels=32, data_format="NHWC"
            )
            y = gpn(x)
            dw_ref, db_ref, dx_ref = paddle.grad(y, [gpn.weight, gpn.bias, x])
            try:
                dw, db, dx = (
                    paddle.grad(y, gpn.weight)[0],
                    paddle.grad(y, gpn.bias)[0],
                    paddle.grad(y, x)[0],
                )
            except Exception as e:
                raise e
            finally:
                paddle.device.set_device(origin_device)
            np.testing.assert_equal(dw.numpy(), dw_ref.numpy())
            np.testing.assert_equal(db.numpy(), db_ref.numpy())
            np.testing.assert_equal(dx.numpy(), dx_ref.numpy())


class TestGroupNormParam(unittest.TestCase):
    def setUp(self):
        self.x_tensor = paddle.randn([2, 6, 4, 4], dtype='float32')
        self.weight_tensor = paddle.randn([6], dtype='float32')
        self.bias_tensor = paddle.randn([6], dtype='float32')

    def test_alias_input_for_x(self):
        """test parameter alias input/x"""
        out_with_input = paddle.nn.functional.group_norm(
            input=self.x_tensor,
            num_groups=3,
            weight=self.weight_tensor,
            bias=self.bias_tensor,
            eps=1e-5,
        )
        out_with_x = paddle.nn.functional.group_norm(
            x=self.x_tensor,
            num_groups=3,
            weight=self.weight_tensor,
            bias=self.bias_tensor,
            eps=1e-5,
        )

        np.testing.assert_array_equal(
            out_with_input.numpy(), out_with_x.numpy()
        )

    def test_params_consistency(self):
        """test both paddle and torch formats works."""
        out_old = paddle.nn.functional.group_norm(
            self.x_tensor,
            3,
            1e-5,
            weight=self.weight_tensor,
            bias=self.bias_tensor,
        )

        out_new = paddle.nn.functional.group_norm(
            x=self.x_tensor,
            num_groups=3,
            weight=self.weight_tensor,
            bias=self.bias_tensor,
            eps=1e-5,
        )

        np.testing.assert_array_equal(out_old.numpy(), out_new.numpy())

    def test_params_1(self):
        """test all args with torch format"""
        try:
            out = paddle.nn.functional.group_norm(
                self.x_tensor,
                3,
                self.weight_tensor,
                self.bias_tensor,
                1e-5,
            )
            self.assertTrue(True, "Function call succeeded without error")
        except Exception as e:
            self.fail(f"Function raised an unexpected exception: {e}")

    def test_params_2(self):
        """test all kwargs with torch format"""
        try:
            out = paddle.nn.functional.group_norm(
                input=self.x_tensor,
                num_groups=3,
                weight=self.weight_tensor,
                bias=self.bias_tensor,
                epsilon=1e-5,
            )
            self.assertTrue(True, "Function call succeeded without error")
        except Exception as e:
            self.fail(f"Function raised an unexpected exception: {e}")

    def test_params_3(self):
        """test of passing both args and kwargs parameters"""
        try:
            out1 = paddle.nn.functional.group_norm(
                self.x_tensor,
                3,
                weight=self.weight_tensor,
                bias=self.bias_tensor,
                epsilon=1e-5,
            )
            out2 = paddle.nn.functional.group_norm(
                self.x_tensor,
                3,
                1e-5,
                weight=self.weight_tensor,
                bias=self.bias_tensor,
            )
            self.assertTrue(True, "Function call succeeded without error")
        except Exception as e:
            self.fail(f"Function raised an unexpected exception: {e}")

    def test_params_4(self):
        """test default parameters"""
        try:
            out1 = paddle.nn.functional.group_norm(
                self.x_tensor,
                3,
                self.weight_tensor,
            )
            out2 = paddle.nn.functional.group_norm(self.x_tensor, 3, 1e-5)
            self.assertTrue(True, "Function call succeeded without error")
        except Exception as e:
            self.fail(f"Function raised an unexpected exception: {e}")

    def test_params_5(self):
        """test duplicate parameters"""
        with self.assertRaises(TypeError):
            out_1 = paddle.nn.functional.group_norm(
                x=self.x_tensor,
                input=self.x_tensor,
                num_groups=3,
            )
        with self.assertRaises(TypeError):
            out_2 = paddle.nn.functional.group_norm(
                self.x_tensor,
                input=self.x_tensor,
                num_groups=3,
            )


class TestGroupNormAPIV2_Param_Dygraph(unittest.TestCase):
    def setUp(self):
        paddle.disable_static()
        self.num_groups = 8
        self.num_channels = 16
        self.x_shape = [2, self.num_channels, 4, 4]
        self.param_shape = [self.num_channels]
        self.places = get_places()

    def _check_params(self, weight, bias, expected_weight, expected_bias):
        self.assertIsNotNone(weight)
        self.assertIsNotNone(bias)
        self.assertEqual(weight.shape, self.param_shape)
        self.assertEqual(bias.shape, self.param_shape)
        self.assertTrue(paddle.allclose(weight, expected_weight).item())
        self.assertTrue(paddle.allclose(bias, expected_bias).item())

    def test_affine_true(self):
        """test that when affine=True, weight and bias parameters are created."""
        for p in self.places:
            with base.dygraph.guard(p):
                layer = paddle.nn.GroupNorm(
                    num_groups=self.num_groups,
                    num_channels=self.num_channels,
                    epsilon=1e-05,
                    affine=True,
                )

                layer_old = paddle.nn.GroupNorm(
                    num_groups=self.num_groups,
                    num_channels=self.num_channels,
                    epsilon=1e-05,
                )

                expected_weight = paddle.ones(self.param_shape)
                expected_bias = paddle.zeros(self.param_shape)

                self._check_params(
                    layer.weight, layer.bias, expected_weight, expected_bias
                )
                self._check_params(
                    layer_old.weight,
                    layer_old.bias,
                    expected_weight,
                    expected_bias,
                )

                x_tensor = paddle.randn(self.x_shape)
                out = layer(x_tensor)
                out_old = layer_old(x_tensor)
                self.assertTrue(paddle.allclose(out, out_old).item())

    def test_affine_false(self):
        """test that when affine=False, no learnable parameters are created."""
        for p in self.places:
            with base.dygraph.guard(p):
                layer = paddle.nn.GroupNorm(
                    num_groups=self.num_groups,
                    num_channels=self.num_channels,
                    affine=False,
                )

                self.assertIsNone(layer.weight)
                self.assertIsNone(layer.bias)

                layer_old = paddle.nn.GroupNorm(
                    num_groups=self.num_groups,
                    num_channels=self.num_channels,
                    weight_attr=False,
                    bias_attr=False,
                )

                self.assertIsNone(layer_old.weight)
                self.assertIsNone(layer_old.bias)

                x_tensor = paddle.randn(self.x_shape)
                out = layer(x_tensor)
                out_old = layer_old(x_tensor)
                self.assertTrue(paddle.allclose(out, out_old).item())

    def test_alias(self):
        """test parameter alias epsilon/eps"""
        for p in self.places:
            with base.dygraph.guard(p):
                layer_epsilon = paddle.nn.GroupNorm(
                    num_groups=self.num_groups,
                    num_channels=self.num_channels,
                    epsilon=1e-5,
                )
                layer_eps = paddle.nn.GroupNorm(
                    num_groups=self.num_groups,
                    num_channels=self.num_channels,
                    eps=1e-5,
                )

                x_tensor = paddle.randn(self.x_shape)
                out_epsilon = layer_epsilon(x_tensor)
                out_eps = layer_eps(x_tensor)
                self.assertTrue(paddle.allclose(out_epsilon, out_eps).item())

    def test_errors(self):
        """test parameters with errors"""
        for p in self.places:
            with base.dygraph.guard(p), self.assertRaises(TypeError):
                layer = paddle.nn.GroupNorm(
                    self.num_groups,
                    self.num_channels,
                    1e-05,
                    True,
                    "cpu",
                    paddle.float32,
                )


class TestGroupNormAPIV2_Param_Static(unittest.TestCase):
    def setUp(self):
        paddle.enable_static()
        self.num_groups = 8
        self.num_channels = 16
        self.x_shape = [2, self.num_channels, 4, 4]
        self.param_shape = [self.num_channels]
        self.places = get_places()

    def _run_group_norm_static(self, device, **kwargs):
        expected_w = kwargs.pop('expected_w', True)
        expected_b = kwargs.pop('expected_b', True)
        expected_out = kwargs.pop('expected_out', True)
        x_np = kwargs.pop('x_np', None)

        with static_guard():
            main = base.Program()
            start = base.Program()
            with (
                base.unique_name.guard(),
                base.program_guard(main, start),
            ):
                layer = paddle.nn.GroupNorm(
                    num_groups=self.num_groups,
                    num_channels=self.num_channels,
                    **kwargs,
                )
                if expected_w:
                    assert layer.weight is not None
                else:
                    assert layer.weight is None
                if expected_b:
                    assert layer.bias is not None
                else:
                    assert layer.bias is None

                y_var = None
                if expected_out:
                    x_var = paddle.static.data("input", self.x_shape)
                    y_var = layer(x_var)

            exe = base.Executor(device)
            exe.run(start)

            fetch_list = []
            if expected_w:
                fetch_list.append(layer.weight)
            if expected_b:
                fetch_list.append(layer.bias)
            if expected_out:
                fetch_list.append(y_var)
            fetched_arrays = exe.run(
                main,
                feed={'input': x_np} if expected_out else {},
                fetch_list=fetch_list,
            )
            return fetched_arrays

    def _check_params(self, weight_np, bias_np, expected_weight, expected_bias):
        assert weight_np.shape == tuple(self.param_shape)
        assert bias_np.shape == tuple(self.param_shape)
        np.testing.assert_allclose(weight_np, expected_weight)
        np.testing.assert_allclose(bias_np, expected_bias)

    def _check_outs(self, out1_np, out2_np):
        assert out1_np.shape == tuple(self.x_shape)
        assert out2_np.shape == tuple(self.x_shape)
        np.testing.assert_allclose(out1_np, out2_np)

    def test_static_affine_true(self):
        """test that when affine=True, weight and bias parameters are created."""
        for p in self.places:
            x_np = np.random.randn(*self.x_shape).astype("float32")
            w_new, b_new, out_new = self._run_group_norm_static(
                device=p,
                epsilon=1e-05,
                affine=True,
                x_np=x_np,
            )
            w_old, b_old, out_old = self._run_group_norm_static(
                device=p,
                epsilon=1e-05,
                x_np=x_np,
            )
            expected_weight = np.ones(self.param_shape)
            expected_bias = np.zeros(self.param_shape)
            self._check_params(w_new, b_new, expected_weight, expected_bias)
            self._check_params(w_old, b_old, expected_weight, expected_bias)
            self._check_outs(out_new, out_old)

    def test_static_affine_false(self):
        """test that when affine=False, no learnable parameters are created."""
        for p in self.places:
            x_np = np.random.randn(*self.x_shape).astype("float32")
            (out_new,) = self._run_group_norm_static(
                device=p,
                affine=False,
                expected_w=False,
                expected_b=False,
                x_np=x_np,
            )
            (out_old,) = self._run_group_norm_static(
                device=p,
                weight_attr=False,
                bias_attr=False,
                expected_w=False,
                expected_b=False,
                x_np=x_np,
            )
            self._check_outs(out_new, out_old)

    def test_static_alias(self):
        """test parameter alias epsilon/eps"""
        for p in self.places:
            x_np = np.random.randn(*self.x_shape).astype("float32")
            w_new, b_new, out_new = self._run_group_norm_static(
                device=p,
                eps=1e-05,
                x_np=x_np,
            )
            w_old, b_old, out_old = self._run_group_norm_static(
                device=p,
                epsilon=1e-05,
                x_np=x_np,
            )
            self._check_outs(out_new, out_old)

    def test_static_errors(self):
        """test parameters with errors"""
        for p in self.places:
            with static_guard():
                main = base.Program()
                start = base.Program()
                with (
                    base.unique_name.guard(),
                    base.program_guard(main, start),
                    self.assertRaises(TypeError),
                ):
                    paddle.nn.GroupNorm(
                        self.num_groups,
                        self.num_channels,
                        1e-05,
                        True,
                        "cpu",
                        paddle.float32,
                    )


class TestGroupNormNHWCSumCollectiveBarrier(unittest.TestCase):
    @unittest.skipUnless(core.is_compiled_with_cuda(), "Requires CUDA")
    def test_c_per_block_480_and_tail_blocks_dygraph(self):
        # Covers cPerBlock == 480 (threads 240..255 inactive in <256, 2>),
        # partial tail blocks (ci >= c), and single-channel tail blocks.
        cases = [
            (2, 4, 4, 960, 32),
            (1, 2, 4, 1920, 32),
            (2, 3, 3, 192, 32),
            (2, 3, 3, 192, 192),
        ]
        np.random.seed(2026)
        with base.dygraph.guard(base.CUDAPlace(0)):
            for n, h, w, c, groups in cases:
                with self.subTest(shape=(n, h, w, c), groups=groups):
                    x_np = np.random.randn(n, h, w, c).astype("float32")
                    scale_np = np.array([1.0], dtype="float32")
                    bias_np = np.array([0.0], dtype="float32")
                    ref = group_norm_naive_for_general_dimension(
                        x_np,
                        scale_np,
                        bias_np,
                        epsilon=1e-5,
                        groups=groups,
                        channel_last=True,
                    )
                    x = paddle.to_tensor(x_np.astype("float16"))
                    weight = paddle.ones([c], dtype="float16")
                    bias = paddle.zeros([c], dtype="float16")
                    out = paddle.nn.functional.group_norm(
                        x,
                        num_groups=groups,
                        epsilon=1e-5,
                        weight=weight,
                        bias=bias,
                        data_format="NHWC",
                    )
                    np.testing.assert_allclose(
                        out.numpy().astype("float32"),
                        ref,
                        rtol=1e-2,
                        atol=1e-2,
                    )

    @unittest.skipUnless(core.is_compiled_with_cuda(), "Requires CUDA")
    def test_c_per_block_480_static(self):
        np.random.seed(2026)
        n, h, w, c, groups = 2, 2, 4, 960, 32
        x_np = np.random.randn(n, h, w, c).astype("float32")
        scale_np = np.array([1.0], dtype="float32")
        bias_np = np.array([0.0], dtype="float32")
        ref = group_norm_naive_for_general_dimension(
            x_np,
            scale_np,
            bias_np,
            epsilon=1e-5,
            groups=groups,
            channel_last=True,
        )
        with static_guard():
            main = base.Program()
            start = base.Program()
            with base.program_guard(main, start):
                x = paddle.static.data(
                    name="x", shape=[n, h, w, c], dtype="float16"
                )
                weight = paddle.ones([c], dtype="float16")
                bias = paddle.zeros([c], dtype="float16")
                out = paddle.nn.functional.group_norm(
                    x,
                    num_groups=groups,
                    epsilon=1e-5,
                    weight=weight,
                    bias=bias,
                    data_format="NHWC",
                )
            exe = base.Executor(base.CUDAPlace(0))
            exe.run(start)
            (res,) = exe.run(
                main,
                feed={"x": x_np.astype("float16")},
                fetch_list=[out],
            )
            np.testing.assert_allclose(
                res.astype("float32"), ref, rtol=1e-2, atol=1e-2
            )


if __name__ == '__main__':
    unittest.main()
