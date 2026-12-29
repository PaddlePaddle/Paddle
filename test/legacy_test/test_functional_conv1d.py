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

import unittest
from unittest import TestCase

import numpy as np
from op_test import get_places

import paddle
import paddle.base.dygraph as dg
import paddle.nn.functional as F


class TestFunctionalConv1DError(TestCase):
    def setUp(self):
        self.input = []
        self.filter = []
        self.bias = None
        self.padding = 0
        self.stride = 1
        self.dilation = 1
        self.groups = 1
        self.data_format = "NCL"

    def dygraph_case(self):
        with dg.guard():
            x = paddle.to_tensor(self.input, dtype=paddle.float32)
            w = paddle.to_tensor(self.filter, dtype=paddle.float32)
            b = (
                None
                if self.bias is None
                else paddle.to_tensor(self.bias, dtype=paddle.float32)
            )
            y = F.conv1d(
                x,
                w,
                b,
                padding=self.padding,
                stride=self.stride,
                dilation=self.dilation,
                groups=self.groups,
                data_format=self.data_format,
            )

    def test_exception(self):
        with self.assertRaises(ValueError):
            self.dygraph_case()


class TestFunctionalConv1DErrorCase1(TestFunctionalConv1DError):
    def setUp(self):
        self.input = np.random.randn(1, 3, 3)
        self.filter = np.random.randn(3, 3, 1)
        self.bias = None
        self.padding = 0
        self.stride = 1
        self.dilation = 1
        self.groups = 0
        self.data_format = "NCL"


class TestFunctionalConv1D_CPU_FP16(TestCase):
    def setUp(self):
        self.padding = 0
        self.stride = 1
        self.dilation = 1
        self.groups = 1
        self.data_format = "NCL"

    def test_cpu_fp16(self):
        with dg.guard(paddle.CPUPlace()):
            x = paddle.ones([1, 1, 1])
            w = paddle.ones([1, 1, 1]).astype(paddle.float16)
            b = paddle.ones([1]).astype(paddle.float16)
            y = F.conv1d(
                x,
                w,
                b,
                padding=self.padding,
                stride=self.stride,
                dilation=self.dilation,
                groups=self.groups,
                data_format=self.data_format,
            )
            np.testing.assert_allclose(y.numpy(), [[[2]]])


class TestFunctionalConv1D_ZeroSize(TestCase):
    def init_data(self):
        self.input = np.random.randn(0, 1, 2)
        self.filter = np.random.randn(1, 1, 2)
        self.np_out = np.zeros([0, 1, 1])

    def setUp(self):
        self.init_data()
        self.bias = None
        self.padding = 0
        self.stride = 1
        self.dilation = 1
        self.groups = 1
        self.data_format = "NCL"
        self.places = get_places()

    def test_dygraph(self):
        for place in self.places:
            with dg.guard(place):
                input = paddle.to_tensor(self.input)
                input.stop_gradient = False
                filter = paddle.to_tensor(self.filter)
                filter.stop_gradient = False
                y = F.conv1d(
                    input,
                    filter,
                    self.bias,
                    padding=self.padding,
                    stride=self.stride,
                    dilation=self.dilation,
                    groups=self.groups,
                    data_format=self.data_format,
                )
                np.testing.assert_allclose(y.numpy(), self.np_out)
                loss = y.sum()
                loss.backward()
                np.testing.assert_allclose(input.grad.shape, input.shape)
                np.testing.assert_allclose(filter.grad, np.zeros(filter.shape))


class TestFunctionalConv1D_ZeroSize2(TestFunctionalConv1D_ZeroSize):
    def init_data(self):
        self.input = np.random.randn(0, 0, 2)
        self.filter = np.random.randn(1, 0, 2)
        self.np_out = np.zeros([0, 0, 1])


class TestFunctionalConv1D_ZeroKernelError(TestCase):
    """kernel_size=0 should raise InvalidArgument, not crash with CUDA error."""

    def _assert_raises(self, x_shape, w_shape, **kwargs):
        places = get_places()
        for place in places:
            with dg.guard(place):
                x = paddle.randn(x_shape)
                w = paddle.to_tensor(
                    np.random.randn(*w_shape).astype('float32')
                )
                with self.assertRaises(ValueError):
                    F.conv1d(x, w, **kwargs)

    def test_depthwise_zero_kernel(self):
        # depthwise path (groups == in_channels), kernel_size=0
        self._assert_raises(
            [13, 64, 1007],
            [64, 1, 0],
            padding=3,
            stride=1,
            dilation=1,
            groups=64,
            data_format='NCL',
        )

    def test_depthwise_zero_kernel_small(self):
        # smaller depthwise, kernel_size=0, NCL
        self._assert_raises(
            [2, 3, 4],
            [6, 1, 0],
            padding=0,
            stride=2,
            dilation=1,
            groups=3,
            data_format='NCL',
        )

    def test_depthwise_zero_kernel_nlc(self):
        # NLC data format, kernel_size=0
        self._assert_raises(
            [13, 7, 32],
            [32, 1, 0],
            padding=1,
            stride=1,
            dilation=1,
            groups=32,
            data_format='NLC',
        )

    def test_depthwise_zero_kernel_float64(self):
        places = get_places()
        for place in places:
            with dg.guard(place):
                x = paddle.randn([2, 3, 4]).cast('float64')
                w = paddle.to_tensor(np.random.randn(6, 1, 0).astype('float64'))
                with self.assertRaises(ValueError):
                    F.conv1d(x, w, padding=0, stride=2, groups=3)


class TestFunctionalConv1D_SpatialZeroError(TestCase):
    """A 0-size length dim whose padded input is smaller than the kernel must
    raise InvalidArgument (align with PyTorch)."""

    def _assert_raises(self, x_shape, w_shape, **kwargs):
        for place in get_places():
            with dg.guard(place):
                x = paddle.to_tensor(
                    np.random.random(x_shape).astype('float32')
                )
                w = paddle.to_tensor(
                    np.random.random(w_shape).astype('float32')
                )
                with self.assertRaises(ValueError):
                    F.conv1d(x, w, **kwargs)

    def test_length_zero(self):
        # L=0, padding=1, kernel=3 -> padded 2 < 3
        self._assert_raises([1, 128, 0], [768, 128, 3], padding=1)

    def test_length_zero_stride2(self):
        # stride truncation would otherwise yield a bogus non-empty output
        self._assert_raises([1, 768, 0], [768, 768, 3], padding=1, stride=2)


class TestFunctionalConv1DAccuracyCompatibleNLC(TestCase):
    def setUp(self):
        self.old_flag = paddle.get_flags(
            ['FLAGS_use_accuracy_compatible_kernel']
        )

    def tearDown(self):
        paddle.set_flags(self.old_flag)

    def _check_nlc_matches_ncl(self, groups):
        np.random.seed(2026)
        in_channels = 4
        out_channels = 4
        x_ncl_np = np.random.randn(2, in_channels, 9).astype('float32')
        x_nlc_np = np.transpose(x_ncl_np, [0, 2, 1])
        w_np = np.random.randn(out_channels, in_channels // groups, 3).astype(
            'float32'
        )
        b_np = np.random.randn(out_channels).astype('float32')

        for place in get_places():
            with dg.guard(place):
                paddle.set_flags({'FLAGS_use_accuracy_compatible_kernel': True})
                x_ncl = paddle.to_tensor(x_ncl_np)
                x_nlc = paddle.to_tensor(x_nlc_np)
                w = paddle.to_tensor(w_np)
                b = paddle.to_tensor(b_np)

                y_ncl = F.conv1d(
                    x_ncl,
                    w,
                    b,
                    stride=1,
                    padding=1,
                    groups=groups,
                    data_format='NCL',
                )
                y_nlc = F.conv1d(
                    x_nlc,
                    w,
                    b,
                    stride=1,
                    padding=1,
                    groups=groups,
                    data_format='NLC',
                )
                np.testing.assert_allclose(
                    y_nlc.numpy(),
                    np.transpose(y_ncl.numpy(), [0, 2, 1]),
                    rtol=1e-5,
                    atol=1e-5,
                )

    def test_nlc_regular(self):
        self._check_nlc_matches_ncl(groups=1)

    def test_nlc_depthwise(self):
        self._check_nlc_matches_ncl(groups=4)


if __name__ == "__main__":
    unittest.main()
