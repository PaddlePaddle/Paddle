# Copyright (c) 2023 PaddlePaddle Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import unittest

import numpy as np
from scipy.integrate import cumulative_trapezoid
from test_trapezoid import (
    Testfp16Trapezoid,
    TestTrapezoidAPI,
    TestTrapezoidError,
)

import paddle


class TestCumulativeTrapezoidAPI(TestTrapezoidAPI):
    def set_api(self):
        self.ref_api = cumulative_trapezoid
        self.paddle_api = paddle.cumulative_trapezoid


class TestCumulativeTrapezoidWithX(TestCumulativeTrapezoidAPI):
    def set_args(self):
        self.y = np.array([[2, 4, 8], [3, 5, 9]]).astype('float32')
        self.x = np.array([[1, 2, 3], [3, 4, 5]]).astype('float32')
        self.dx = None
        self.axis = -1


class TestCumulativeTrapezoidAxis(TestCumulativeTrapezoidAPI):
    def set_args(self):
        self.y = np.array([[2, 4, 8], [3, 5, 9]]).astype('float32')
        self.x = None
        self.dx = 1.0
        self.axis = 0


class TestCumulativeTrapezoidWithDx(TestCumulativeTrapezoidAPI):
    def set_args(self):
        self.y = np.array([[2, 4, 8], [3, 5, 9]]).astype('float32')
        self.x = None
        self.dx = 3.0
        self.axis = -1


class TestCumulativeTrapezoidfloat64(TestCumulativeTrapezoidAPI):
    def set_args(self):
        self.y = np.array([[2, 4, 8], [3, 5, 9]]).astype('float64')
        self.x = np.array([[1, 2, 3], [3, 4, 5]]).astype('float64')
        self.dx = None
        self.axis = -1


class TestCumulativeTrapezoidWithOutDxX(TestCumulativeTrapezoidAPI):
    def set_args(self):
        self.y = np.array([[2, 4, 8], [3, 5, 9]]).astype('float64')
        self.x = None
        self.dx = None
        self.axis = -1


class TestCumulativeTrapezoidBroadcast(TestCumulativeTrapezoidAPI):
    def set_args(self):
        self.y = np.random.random((3, 3, 4)).astype('float32')
        self.x = np.random.random(3).astype('float32')
        self.dx = None
        self.axis = 1


class TestCumulativeTrapezoidLowerRankX(TestCumulativeTrapezoidAPI):
    # x has fewer dimensions than y and is broadcast along the last axis
    def set_args(self):
        self.y = np.random.random((3, 2, 4)).astype('float32')
        self.x = np.random.random((2, 4)).astype('float32')
        self.dx = None
        self.axis = -1

    def get_output(self):
        x = np.broadcast_to(
            self.x.reshape((1,) * (self.y.ndim - self.x.ndim) + self.x.shape),
            self.y.shape,
        )
        self.output = self.ref_api(y=self.y, x=x, dx=self.dx, axis=self.axis)


class TestCumulativeTrapezoidSingletonDimX(TestCumulativeTrapezoidAPI):
    # x has the same rank as y and broadcasts along a size-1 dimension
    def set_args(self):
        self.y = np.random.random((3, 2, 4)).astype('float32')
        self.x = np.random.random((3, 1, 4)).astype('float32')
        self.dx = None
        self.axis = -1

    def get_output(self):
        x = np.broadcast_to(self.x, self.y.shape)
        self.output = self.ref_api(y=self.y, x=x, dx=self.dx, axis=self.axis)


class TestCumulativeTrapezoidLowerRankXAxis1(TestCumulativeTrapezoidAPI):
    # lower-rank x broadcast along a middle axis (pads then diffs along axis=1)
    def set_args(self):
        self.y = np.random.random((3, 2, 4)).astype('float32')
        self.x = np.random.random((2, 4)).astype('float32')
        self.dx = None
        self.axis = 1

    def get_output(self):
        x = np.broadcast_to(
            self.x.reshape((1,) * (self.y.ndim - self.x.ndim) + self.x.shape),
            self.y.shape,
        )
        self.output = self.ref_api(y=self.y, x=x, dx=self.dx, axis=self.axis)


class TestCumulativeTrapezoidInvalidXAxisLength(unittest.TestCase):
    def test_mismatch(self):
        y = paddle.to_tensor(np.random.random((3, 3, 4)).astype('float32'))
        x = paddle.to_tensor(np.random.random((2, 4)).astype('float32'))
        with self.assertRaises(ValueError):
            paddle.cumulative_trapezoid(y, x=x, axis=1)


    def test_1d_mismatch(self):
        y = paddle.to_tensor(np.random.random((3, 4)).astype('float32'))
        x = paddle.to_tensor(np.random.random(2).astype('float32'))
        with self.assertRaises(ValueError):
            paddle.cumulative_trapezoid(y, x=x, axis=-1)

class TestCumulativeTrapezoidAxis1(TestCumulativeTrapezoidAPI):
    def set_args(self):
        self.y = np.random.random((3, 3, 4)).astype('float32')
        self.x = None
        self.dx = 1
        self.axis = 1


class TestCumulativeTrapezoidError(TestTrapezoidError):
    def set_api(self):
        self.paddle_api = paddle.cumulative_trapezoid


class Testfp16CumulativeTrapezoid(Testfp16Trapezoid):
    def set_api(self):
        self.paddle_api = paddle.cumulative_trapezoid
        self.ref_api = cumulative_trapezoid


class TestCumulativeTrapezoidZeroSizeTensorCase1(TestCumulativeTrapezoidAPI):
    def set_args(self):
        self.y = np.random.random((3, 3, 0)).astype('float32')
        self.x = np.random.random(3).astype('float32')
        self.dx = None
        self.axis = 0


class TestCumulativeTrapezoidZeroSizeTensorCase2(TestCumulativeTrapezoidAPI):
    def set_args(self):
        self.y = np.random.random((1, 3, 3)).astype('float32')
        self.x = np.random.random((0, 3, 3)).astype('float32')
        self.dx = None
        self.axis = -1


class TestCumulativeTrapezoidStaticUnknownAxis(unittest.TestCase):
    def test_unknown_integration_axis(self):
        # y has a known integration-axis length (2) while x stays dynamic
        # ([-1]): the length check is skipped and the result stays correct.
        paddle.enable_static()
        with paddle.static.program_guard(
            paddle.static.Program(), paddle.static.Program()
        ):
            y = paddle.static.data(
                name='y_fixed_axis', shape=[2, 3, 4], dtype='float32'
            )
            x = paddle.static.data(
                name='x_dynamic', shape=[-1, 3, 4], dtype='float32'
            )
            out = paddle.cumulative_trapezoid(y, x=x, axis=0)
            exe = paddle.static.Executor(paddle.CPUPlace())
            y_np = np.random.random((2, 3, 4)).astype('float32')
            x_np = np.random.random((2, 3, 4)).astype('float32')
            res = exe.run(
                paddle.static.default_main_program(),
                feed={'y_fixed_axis': y_np, 'x_dynamic': x_np},
                fetch_list=[out],
            )[0]
        ref = cumulative_trapezoid(y=y_np, x=x_np, dx=None, axis=0)
        np.testing.assert_allclose(res, ref, rtol=1e-05)

    def test_known_shape_mismatch(self):
        # Known static shapes take the validation branch and must raise.
        paddle.enable_static()
        with paddle.static.program_guard(
            paddle.static.Program(), paddle.static.Program()
        ):
            y = paddle.static.data(
                name='y_fixed', shape=[2, 3, 4], dtype='float32'
            )
            x = paddle.static.data(
                name='x_fixed', shape=[1, 3, 4], dtype='float32'
            )
            with self.assertRaises(ValueError):
                paddle.cumulative_trapezoid(y, x=x, axis=0)


if __name__ == '__main__':
    paddle.enable_static()
    unittest.main()
