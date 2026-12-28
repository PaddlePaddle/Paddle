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
    check_out_dtype,
    get_device_place,
    get_places,
    is_custom_device,
    paddle_static_guard,
)

import paddle
import paddle.nn.functional as F
from paddle import base
from paddle.base import core


def adaptive_start_index(index, input_size, output_size):
    return int(np.floor(index * input_size / output_size))


def adaptive_end_index(index, input_size, output_size):
    return int(np.ceil((index + 1) * input_size / output_size))


def adaptive_pool3d_forward(
    x, output_size, adaptive=True, data_format='NCDHW', pool_type='max'
):
    N = x.shape[0]
    C, D, H, W = (
        [x.shape[1], x.shape[2], x.shape[3], x.shape[4]]
        if data_format == 'NCDHW'
        else [x.shape[4], x.shape[1], x.shape[2], x.shape[3]]
    )

    if isinstance(output_size, int) or output_size is None:
        H_out = output_size
        W_out = output_size
        D_out = output_size
        output_size = [D_out, H_out, W_out]
    else:
        D_out, H_out, W_out = output_size

    if output_size[0] is None:
        output_size[0] = D
        D_out = D
    if output_size[1] is None:
        output_size[1] = H
        H_out = H
    if output_size[2] is None:
        output_size[2] = W
        W_out = W

    out = (
        np.zeros((N, C, D_out, H_out, W_out))
        if data_format == 'NCDHW'
        else np.zeros((N, D_out, H_out, W_out, C))
    )
    if x.size == 0:
        return out

    for k in range(D_out):
        d_start = adaptive_start_index(k, D, output_size[0])
        d_end = adaptive_end_index(k, D, output_size[0])

        for i in range(H_out):
            h_start = adaptive_start_index(i, H, output_size[1])
            h_end = adaptive_end_index(i, H, output_size[1])

            for j in range(W_out):
                w_start = adaptive_start_index(j, W, output_size[2])
                w_end = adaptive_end_index(j, W, output_size[2])

                if data_format == 'NCDHW':
                    x_masked = x[
                        :, :, d_start:d_end, h_start:h_end, w_start:w_end
                    ]
                    if pool_type == 'avg':
                        field_size = (
                            (d_end - d_start)
                            * (h_end - h_start)
                            * (w_end - w_start)
                        )
                        out[:, :, k, i, j] = (
                            np.sum(x_masked, axis=(2, 3, 4)) / field_size
                        )
                    elif pool_type == 'max':
                        out[:, :, k, i, j] = np.max(x_masked, axis=(2, 3, 4))

                elif data_format == 'NDHWC':
                    x_masked = x[
                        :, d_start:d_end, h_start:h_end, w_start:w_end, :
                    ]
                    if pool_type == 'avg':
                        field_size = (
                            (d_end - d_start)
                            * (h_end - h_start)
                            * (w_end - w_start)
                        )
                        out[:, k, i, j, :] = (
                            np.sum(x_masked, axis=(1, 2, 3)) / field_size
                        )
                    elif pool_type == 'max':
                        out[:, k, i, j, :] = np.max(x_masked, axis=(1, 2, 3))
    return out


class TestAdaptiveMaxPool3DAPI(unittest.TestCase):
    def setUp(self):
        self.x_np = np.random.random([2, 3, 5, 7, 7]).astype("float32")
        self.res_1_np = adaptive_pool3d_forward(
            x=self.x_np, output_size=[3, 3, 3], pool_type="max"
        )

        self.res_2_np = adaptive_pool3d_forward(
            x=self.x_np, output_size=5, pool_type="max"
        )

        self.res_3_np = adaptive_pool3d_forward(
            x=self.x_np, output_size=[2, 3, 5], pool_type="max"
        )

        self.res_4_np = adaptive_pool3d_forward(
            x=self.x_np,
            output_size=[3, 3, 3],
            pool_type="max",
            data_format="NDHWC",
        )

        self.res_5_np = adaptive_pool3d_forward(
            x=self.x_np, output_size=[None, 3, None], pool_type="max"
        )

    def test_static_graph(self):
        for use_cuda in (
            [False, True]
            if (core.is_compiled_with_cuda() or is_custom_device())
            else [False]
        ):
            place = get_device_place() if use_cuda else paddle.CPUPlace()
            paddle.enable_static()
            x = paddle.static.data(
                name="x", shape=[2, 3, 5, 7, 7], dtype="float32"
            )

            out_1 = paddle.nn.functional.adaptive_max_pool3d(
                x=x, output_size=[3, 3, 3]
            )

            out_2 = paddle.nn.functional.adaptive_max_pool3d(x=x, output_size=5)

            out_3 = paddle.nn.functional.adaptive_max_pool3d(
                x=x, output_size=[2, 3, 5]
            )

            # out_4 = paddle.nn.functional.adaptive_max_pool3d(
            #    x=x, output_size=[3, 3, 3], data_format="NDHWC")

            out_5 = paddle.nn.functional.adaptive_max_pool3d(
                x=x, output_size=[None, 3, None]
            )

            exe = paddle.static.Executor(place=place)
            [res_1, res_2, res_3, res_5] = exe.run(
                base.default_main_program(),
                feed={"x": self.x_np},
                fetch_list=[out_1, out_2, out_3, out_5],
            )

            np.testing.assert_allclose(res_1, self.res_1_np)

            np.testing.assert_allclose(res_2, self.res_2_np)

            np.testing.assert_allclose(res_3, self.res_3_np)

            # np.testing.assert_allclose(res_4, self.res_4_np)

            np.testing.assert_allclose(res_5, self.res_5_np)

    def test_dynamic_graph(self):
        for use_cuda in (
            [False, True]
            if (core.is_compiled_with_cuda() or is_custom_device())
            else [False]
        ):
            place = get_device_place() if use_cuda else paddle.CPUPlace()
            paddle.disable_static(place=place)
            x = paddle.to_tensor(self.x_np)

            out_1 = paddle.nn.functional.adaptive_max_pool3d(
                x=x, output_size=[3, 3, 3]
            )

            out_2 = paddle.nn.functional.adaptive_max_pool3d(x=x, output_size=5)

            out_3 = paddle.nn.functional.adaptive_max_pool3d(
                x=x, output_size=[2, 3, 5]
            )

            # out_4 = paddle.nn.functional.adaptive_max_pool3d(
            #    x=x, output_size=[3, 3, 3], data_format="NDHWC")

            out_5 = paddle.nn.functional.adaptive_max_pool3d(
                x=x, output_size=[None, 3, None]
            )

            # test @param_two_alias(["x", "input"], ["return_mask", "return_indices"])
            out_6 = paddle.nn.functional.adaptive_max_pool3d(
                input=x, output_size=[None, 3, None], return_indices=False
            )

            np.testing.assert_allclose(out_1.numpy(), self.res_1_np)

            np.testing.assert_allclose(out_2.numpy(), self.res_2_np)

            np.testing.assert_allclose(out_3.numpy(), self.res_3_np)

            # np.testing.assert_allclose(out_4.numpy(), self.res_4_np)

            np.testing.assert_allclose(out_5.numpy(), self.res_5_np)
            np.testing.assert_allclose(out_6.numpy(), self.res_5_np)


class TestAdaptiveMaxPool3DClassAPI(unittest.TestCase):
    def setUp(self):
        self.x_np = np.random.random([2, 3, 5, 7, 7]).astype("float32")
        self.res_1_np = adaptive_pool3d_forward(
            x=self.x_np, output_size=[3, 3, 3], pool_type="max"
        )

        self.res_2_np = adaptive_pool3d_forward(
            x=self.x_np, output_size=5, pool_type="max"
        )

        self.res_3_np = adaptive_pool3d_forward(
            x=self.x_np, output_size=[2, 3, 5], pool_type="max"
        )

        # self.res_4_np = adaptive_pool3d_forward(
        #     x=self.x_np,
        #     output_size=[3, 3, 3],
        #     pool_type="max",
        #     data_format="NDHWC")

        self.res_5_np = adaptive_pool3d_forward(
            x=self.x_np, output_size=[None, 3, None], pool_type="max"
        )

    def test_static_graph(self):
        for use_cuda in (
            [False, True]
            if (core.is_compiled_with_cuda() or is_custom_device())
            else [False]
        ):
            place = get_device_place() if use_cuda else paddle.CPUPlace()
            paddle.enable_static()
            x = paddle.static.data(
                name="x", shape=[2, 3, 5, 7, 7], dtype="float32"
            )

            adaptive_max_pool = paddle.nn.AdaptiveMaxPool3D(
                output_size=[3, 3, 3]
            )
            out_1 = adaptive_max_pool(x=x)

            adaptive_max_pool = paddle.nn.AdaptiveMaxPool3D(output_size=5)
            out_2 = adaptive_max_pool(x=x)

            adaptive_max_pool = paddle.nn.AdaptiveMaxPool3D(
                output_size=[2, 3, 5]
            )
            out_3 = adaptive_max_pool(x=x)

            #     adaptive_max_pool = paddle.nn.AdaptiveMaxPool3D(
            #         output_size=[3, 3, 3], data_format="NDHWC")
            #     out_4 = adaptive_max_pool(x=x)

            adaptive_max_pool = paddle.nn.AdaptiveMaxPool3D(
                output_size=[None, 3, None]
            )
            out_5 = adaptive_max_pool(x=x)

            exe = paddle.static.Executor(place=place)
            [res_1, res_2, res_3, res_5] = exe.run(
                base.default_main_program(),
                feed={"x": self.x_np},
                fetch_list=[out_1, out_2, out_3, out_5],
            )

            np.testing.assert_allclose(res_1, self.res_1_np)

            np.testing.assert_allclose(res_2, self.res_2_np)

            np.testing.assert_allclose(res_3, self.res_3_np)

            #     assert np.allclose(res_4, self.res_4_np)

            np.testing.assert_allclose(res_5, self.res_5_np)

    def test_dynamic_graph(self):
        for use_cuda in (
            [False, True]
            if (core.is_compiled_with_cuda() or is_custom_device())
            else [False]
        ):
            place = get_device_place() if use_cuda else paddle.CPUPlace()
            paddle.disable_static(place=place)
            x = paddle.to_tensor(self.x_np)

            adaptive_max_pool = paddle.nn.AdaptiveMaxPool3D(
                output_size=[3, 3, 3]
            )
            out_1 = adaptive_max_pool(x=x)

            adaptive_max_pool = paddle.nn.AdaptiveMaxPool3D(output_size=5)
            out_2 = adaptive_max_pool(x=x)

            adaptive_max_pool = paddle.nn.AdaptiveMaxPool3D(
                output_size=[2, 3, 5]
            )
            out_3 = adaptive_max_pool(x=x)

            #     adaptive_max_pool = paddle.nn.AdaptiveMaxPool3D(
            #         output_size=[3, 3, 3], data_format="NDHWC")
            #     out_4 = adaptive_max_pool(x=x)

            adaptive_max_pool = paddle.nn.AdaptiveMaxPool3D(
                output_size=[None, 3, None]
            )
            out_5 = adaptive_max_pool(x=x)

            adaptive_max_pool = paddle.nn.AdaptiveMaxPool3d(
                output_size=[3, 3, 3],
                return_indices=True,
            )
            self.assertEqual(adaptive_max_pool.return_indices, True)
            adaptive_max_pool.return_indices = False
            out_6 = adaptive_max_pool(input=x)

            np.testing.assert_allclose(out_1.numpy(), self.res_1_np)

            np.testing.assert_allclose(out_2.numpy(), self.res_2_np)

            np.testing.assert_allclose(out_3.numpy(), self.res_3_np)

            #     assert np.allclose(out_4.numpy(), self.res_4_np)

            np.testing.assert_allclose(out_5.numpy(), self.res_5_np)

            np.testing.assert_allclose(out_6.numpy(), self.res_1_np)


class TestOutDtype(unittest.TestCase):
    def test_max_pool(self):
        api_fn = F.adaptive_max_pool3d
        shape = [1, 3, 32, 32, 32]
        check_out_dtype(
            api_fn,
            in_specs=[(shape,)],
            expect_dtypes=['float32', 'float64'],
            output_size=16,
        )


class TestAdaptiveMaxPool3D_ZeroSize(unittest.TestCase):
    def setUp(self):
        self.x_np = np.random.random([0, 3, 5, 7, 7]).astype("float32")
        self.res_1_np = adaptive_pool3d_forward(
            x=self.x_np, output_size=[3, 3, 3], pool_type="max"
        )

    def test_static_graph(self):
        for use_cuda in (
            [False, True]
            if (core.is_compiled_with_cuda() or is_custom_device())
            else [False]
        ):
            place = get_device_place() if use_cuda else paddle.CPUPlace()
            paddle.enable_static()
            x = paddle.static.data(
                name="x", shape=[0, 3, 5, 7, 7], dtype="float32"
            )

            out_1 = paddle.nn.functional.adaptive_max_pool3d(
                x=x, output_size=[3, 3, 3]
            )

            exe = paddle.static.Executor(place=place)
            [
                res_1,
            ] = exe.run(
                base.default_main_program(),
                feed={"x": self.x_np},
                fetch_list=[
                    out_1,
                ],
            )

            np.testing.assert_allclose(res_1, self.res_1_np)

    def test_dynamic_graph(self):
        for use_cuda in (
            [False, True]
            if (core.is_compiled_with_cuda() or is_custom_device())
            else [False]
        ):
            place = get_device_place() if use_cuda else paddle.CPUPlace()
            paddle.disable_static(place=place)
            x = paddle.to_tensor(self.x_np)

            out_1 = paddle.nn.functional.adaptive_max_pool3d(
                x=x, output_size=[3, 3, 3]
            )

            np.testing.assert_allclose(out_1.numpy(), self.res_1_np)

    def test_grad(self):
        for use_cuda in (
            [False, True]
            if (core.is_compiled_with_cuda() or is_custom_device())
            else [False]
        ):
            place = get_device_place() if use_cuda else paddle.CPUPlace()
            paddle.disable_static(place=place)
            x = paddle.to_tensor(self.x_np)
            x.stop_gradient = False
            out_1 = paddle.nn.functional.adaptive_max_pool3d(
                x=x, output_size=[3, 3, 3]
            )
            loss = paddle.sum(out_1)
            loss.backward()
            np.testing.assert_allclose(x.grad.shape, x.shape)


class TestAdaptiveMaxPool3DInvalidOutputSize(unittest.TestCase):
    def test_dygraph_invalid_and_valid_output_size(self):
        x_np = np.array(
            [
                [
                    [
                        [[1.0, 8.0, 3.0, 4.0], [5.0, 2.0, 7.0, 6.0]],
                        [[9.0, 10.0, 15.0, 12.0], [13.0, 14.0, 11.0, 16.0]],
                    ]
                ]
            ],
            dtype="float32",
        )
        w_np = np.arange(1.0, 9.0, dtype="float32").reshape([1, 1, 2, 1, 4])
        expected_out = np.array(
            [[[[[5.0, 8.0, 7.0, 6.0]], [[13.0, 14.0, 15.0, 16.0]]]]],
            dtype="float32",
        )
        expected_mask = np.array(
            [[[[[4, 1, 6, 7]], [[12, 13, 10, 15]]]]], dtype="int32"
        )
        expected_grad = np.array(
            [
                [
                    [
                        [[0.0, 2.0, 0.0, 0.0], [1.0, 0.0, 3.0, 4.0]],
                        [[0.0, 0.0, 7.0, 0.0], [5.0, 6.0, 0.0, 8.0]],
                    ]
                ]
            ],
            dtype="float32",
        )

        for place in get_places():
            with base.dygraph.guard(place):
                x = paddle.to_tensor(x_np, stop_gradient=False)
                out, mask = F.adaptive_max_pool3d(
                    x, output_size=[None, 1, None], return_mask=True
                )
                np.testing.assert_allclose(out.numpy(), expected_out)
                np.testing.assert_array_equal(mask.numpy(), expected_mask)
                (out * paddle.to_tensor(w_np)).sum().backward()
                np.testing.assert_allclose(x.grad.numpy(), expected_grad)

                for bad_size in (
                    0,
                    [0, 1, 1],
                    [1, 0, 1],
                    [1, 1, 0],
                    [-2, 1, 1],
                    [1, -2, 1],
                    [1, 1, -2],
                ):
                    with self.assertRaises(ValueError):
                        F.adaptive_max_pool3d(x, output_size=bad_size)
                    with self.assertRaises(ValueError):
                        F.adaptive_max_pool3d(
                            x, output_size=bad_size, return_mask=True
                        )

                empty_x = paddle.zeros([0, 1, 2, 2, 2], dtype="float32")
                out_empty = F.adaptive_max_pool3d(
                    empty_x, output_size=[1, 1, 1]
                )
                self.assertEqual(list(out_empty.shape), [0, 1, 1, 1, 1])
                with self.assertRaises(ValueError):
                    F.adaptive_max_pool3d(empty_x, output_size=[0, 1, 1])

    def test_static_dynamic_spatial_dim_and_invalid_output_size(self):
        x_np = np.array(
            [
                [
                    [
                        [[1.0, 8.0, 3.0, 4.0], [5.0, 2.0, 7.0, 6.0]],
                        [[9.0, 10.0, 15.0, 12.0], [13.0, 14.0, 11.0, 16.0]],
                    ]
                ]
            ],
            dtype="float32",
        )
        w_np = np.arange(1.0, 9.0, dtype="float32").reshape([1, 1, 2, 1, 4])
        expected_out = np.array(
            [[[[[5.0, 8.0, 7.0, 6.0]], [[13.0, 14.0, 15.0, 16.0]]]]],
            dtype="float32",
        )
        expected_mask = np.array(
            [[[[[4, 1, 6, 7]], [[12, 13, 10, 15]]]]], dtype="int32"
        )
        expected_grad = np.array(
            [
                [
                    [
                        [[0.0, 2.0, 0.0, 0.0], [1.0, 0.0, 3.0, 4.0]],
                        [[0.0, 0.0, 7.0, 0.0], [5.0, 6.0, 0.0, 8.0]],
                    ]
                ]
            ],
            dtype="float32",
        )

        x_np_alt = np.array(
            [[[[[6.0, 2.0, 4.0], [1.0, 9.0, 3.0]]]]], dtype="float32"
        )
        w_np_alt = np.array([[[[[2.0, 3.0, 4.0]]]]], dtype="float32")
        expected_out_alt = np.array([[[[[6.0, 9.0, 4.0]]]]], dtype="float32")
        expected_mask_alt = np.array([[[[[0, 4, 2]]]]], dtype="int32")
        expected_grad_alt = np.array(
            [[[[[2.0, 0.0, 4.0], [0.0, 3.0, 0.0]]]]], dtype="float32"
        )

        for place in get_places():
            with (
                paddle_static_guard(),
                base.program_guard(base.Program(), base.Program()),
            ):
                x = paddle.static.data(
                    name="x", shape=[-1, 1, -1, 2, -1], dtype="float32"
                )
                for bad_size in (
                    [0, 1, 1],
                    [1, 0, 1],
                    [1, 1, 0],
                    [-2, 1, 1],
                    [1, -2, 1],
                    [1, 1, -2],
                ):
                    with self.assertRaises(ValueError):
                        F.adaptive_max_pool3d(x, output_size=bad_size)

            with (
                paddle_static_guard(),
                base.program_guard(base.Program(), base.Program()),
            ):
                x = paddle.static.data(
                    name="x", shape=[-1, 1, -1, 2, -1], dtype="float32"
                )
                x.stop_gradient = False
                w = paddle.static.data(
                    name="w", shape=[-1, 1, -1, 1, -1], dtype="float32"
                )
                out, mask = F.adaptive_max_pool3d(
                    x, output_size=[None, 1, None], return_mask=True
                )
                grad_x = paddle.static.gradients(paddle.sum(out * w), [x])[0]
                exe = base.Executor(place)

                res_out, res_mask, res_grad = exe.run(
                    base.default_main_program(),
                    feed={"x": x_np, "w": w_np},
                    fetch_list=[out, mask, grad_x],
                )
                np.testing.assert_allclose(res_out, expected_out)
                np.testing.assert_array_equal(res_mask, expected_mask)
                np.testing.assert_allclose(res_grad, expected_grad)

                res_out_alt, res_mask_alt, res_grad_alt = exe.run(
                    base.default_main_program(),
                    feed={"x": x_np_alt, "w": w_np_alt},
                    fetch_list=[out, mask, grad_x],
                )
                np.testing.assert_allclose(res_out_alt, expected_out_alt)
                np.testing.assert_array_equal(res_mask_alt, expected_mask_alt)
                np.testing.assert_allclose(res_grad_alt, expected_grad_alt)

                with self.assertRaises(ValueError):
                    exe.run(
                        base.default_main_program(),
                        feed={
                            "x": np.zeros([1, 1, 0, 2, 3], dtype="float32"),
                            "w": np.zeros([1, 1, 0, 1, 3], dtype="float32"),
                        },
                        fetch_list=[out],
                    )


if __name__ == '__main__':
    unittest.main()
