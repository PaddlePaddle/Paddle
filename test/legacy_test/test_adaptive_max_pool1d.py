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
from op_test import check_out_dtype, get_places, paddle_static_guard

import paddle
import paddle.nn.functional as F
from paddle import base


def adaptive_start_index(index, input_size, output_size):
    return int(np.floor(index * input_size / output_size))


def adaptive_end_index(index, input_size, output_size):
    return int(np.ceil((index + 1) * input_size / output_size))


def max_pool1D_forward_naive(
    x,
    ksize,
    strides,
    paddings,
    global_pool=0,
    ceil_mode=False,
    exclusive=False,
    adaptive=False,
    data_type=np.float64,
):
    N, C, L = x.shape
    if global_pool == 1:
        ksize = [L]
    if adaptive:
        L_out = ksize[0]
    else:
        L_out = (
            (L - ksize[0] + 2 * paddings[0] + strides[0] - 1) // strides[0] + 1
            if ceil_mode
            else (L - ksize[0] + 2 * paddings[0]) // strides[0] + 1
        )

    out = np.zeros((N, C, L_out))
    if x.size == 0:
        return out
    for i in range(L_out):
        if adaptive:
            r_start = adaptive_start_index(i, L, ksize[0])
            r_end = adaptive_end_index(i, L, ksize[0])
        else:
            r_start = np.max((i * strides[0] - paddings[0], 0))
            r_end = np.min((i * strides[0] + ksize[0] - paddings[0], L))
        x_masked = x[:, :, r_start:r_end]

        out[:, :, i] = np.max(x_masked, axis=(2))
    return out


class TestPool1D_API(unittest.TestCase):
    def setUp(self):
        np.random.seed(123)
        self.places = get_places()

    def check_adaptive_max_dygraph_results(self, place):
        with base.dygraph.guard(place):
            input_np = np.random.random([2, 3, 32]).astype("float32")
            input = paddle.to_tensor(input_np)
            result = F.adaptive_max_pool1d(input, output_size=16)

            result_np = max_pool1D_forward_naive(
                input_np, ksize=[16], strides=[0], paddings=[0], adaptive=True
            )
            np.testing.assert_allclose(result.numpy(), result_np, rtol=1e-05)
            # test @param_two_alias(["x", "input"], ["return_mask", "return_indices"])
            # test output_size with tuple
            result = F.adaptive_max_pool1d(
                input=input, output_size=(16,), return_indices=False
            )
            np.testing.assert_allclose(result.numpy(), result_np, rtol=1e-05)

            # test output_size with list
            result = F.adaptive_max_pool1d(
                input=input,
                output_size=[
                    16,
                ],
                return_indices=False,
            )
            np.testing.assert_allclose(result.numpy(), result_np, rtol=1e-05)

            ada_max_pool1d_dg = paddle.nn.layer.AdaptiveMaxPool1D(
                output_size=16
            )
            result = ada_max_pool1d_dg(input)
            np.testing.assert_allclose(result.numpy(), result_np, rtol=1e-05)

            # test output_size with tuple
            ada_max_pool1d_dg = paddle.nn.layer.AdaptiveMaxPool1D(
                output_size=(16,)
            )
            result = ada_max_pool1d_dg(input)
            np.testing.assert_allclose(result.numpy(), result_np, rtol=1e-05)

            # test output_size with list
            ada_max_pool1d_dg = paddle.nn.layer.AdaptiveMaxPool1D(
                output_size=[
                    16,
                ]
            )
            result = ada_max_pool1d_dg(input)
            np.testing.assert_allclose(result.numpy(), result_np, rtol=1e-05)

            ada_max_pool1d_dg = paddle.nn.AdaptiveMaxPool1d(
                output_size=16,
                return_indices=True,
            )
            self.assertEqual(ada_max_pool1d_dg.return_indices, True)
            ada_max_pool1d_dg.return_indices = False
            result = ada_max_pool1d_dg(input)
            np.testing.assert_allclose(result.numpy(), result_np, rtol=1e-05)

    def check_adaptive_max_static_results(self, place):
        with (
            paddle_static_guard(),
            base.program_guard(base.Program(), base.Program()),
        ):
            input = paddle.static.data(
                name="input", shape=[2, 3, 32], dtype="float32"
            )
            result = F.adaptive_max_pool1d(input, output_size=16)

            input_np = np.random.random([2, 3, 32]).astype("float32")
            result_np = max_pool1D_forward_naive(
                input_np,
                ksize=[16],
                strides=[2],
                paddings=[0],
                adaptive=True,
            )

            exe = base.Executor(place)
            fetches = exe.run(
                base.default_main_program(),
                feed={"input": input_np},
                fetch_list=[result],
            )
            np.testing.assert_allclose(fetches[0], result_np, rtol=1e-05)

    def test_adaptive_max_pool1d(self):
        for place in self.places:
            self.check_adaptive_max_dygraph_results(place)
            self.check_adaptive_max_static_results(place)


class TestOutDtype(unittest.TestCase):
    def test_max_pool(self):
        api_fn = F.adaptive_max_pool1d
        shape = [1, 3, 32]
        check_out_dtype(
            api_fn,
            in_specs=[(shape,)],
            expect_dtypes=['float32', 'float64'],
            output_size=16,
        )


class TestPool1D_API_ZeroSize(unittest.TestCase):
    def setUp(self):
        np.random.seed(123)
        self.places = get_places()

    def check_adaptive_max_dygraph_results(self, place):
        with base.dygraph.guard(place):
            input_np = np.random.random([0, 3, 32]).astype("float32")
            input = paddle.to_tensor(input_np)
            result = F.adaptive_max_pool1d(input, output_size=16)

            result_np = max_pool1D_forward_naive(
                input_np, ksize=[16], strides=[0], paddings=[0], adaptive=True
            )
            np.testing.assert_allclose(result.numpy(), result_np, rtol=1e-05)

            ada_max_pool1d_dg = paddle.nn.layer.AdaptiveMaxPool1D(
                output_size=16
            )
            result = ada_max_pool1d_dg(input)
            np.testing.assert_allclose(result.numpy(), result_np, rtol=1e-05)

    def check_adaptive_max_static_results(self, place):
        with (
            paddle_static_guard(),
            base.program_guard(base.Program(), base.Program()),
        ):
            input = paddle.static.data(
                name="input", shape=[0, 3, 32], dtype="float32"
            )
            result = F.adaptive_max_pool1d(input, output_size=16)

            input_np = np.random.random([0, 3, 32]).astype("float32")
            result_np = max_pool1D_forward_naive(
                input_np,
                ksize=[16],
                strides=[2],
                paddings=[0],
                adaptive=True,
            )

            exe = base.Executor(place)
            fetches = exe.run(
                base.default_main_program(),
                feed={"input": input_np},
                fetch_list=[result],
            )
            np.testing.assert_allclose(fetches[0], result_np, rtol=1e-05)

    def check_grad(self, place):
        with base.dygraph.guard(place):
            input_np = np.random.random([0, 3, 32]).astype("float32")
            input = paddle.to_tensor(input_np)
            input.stop_gradient = False
            result = F.adaptive_max_pool1d(input, output_size=16)
            loss = paddle.sum(result)
            loss.backward()
            np.testing.assert_allclose(input.grad.shape, input.shape)

    def test_adaptive_max_pool1d(self):
        for place in self.places:
            self.check_adaptive_max_dygraph_results(place)
            self.check_adaptive_max_static_results(place)
            self.check_grad(place)


class TestAdaptiveMaxPool1DInvalidOutputSize(unittest.TestCase):
    def test_dygraph_invalid_and_valid_output_size(self):
        x_np = np.array([[[1.0, 4.0, 2.0, 3.0]]], dtype="float32")
        w_np = np.array([[[2.0, 5.0]]], dtype="float32")
        expected_out = np.array([[[4.0, 3.0]]], dtype="float32")
        expected_mask = np.array([[[1, 3]]], dtype="int32")
        expected_grad = np.array([[[0.0, 2.0, 0.0, 5.0]]], dtype="float32")

        for place in get_places():
            with base.dygraph.guard(place):
                x = paddle.to_tensor(x_np, stop_gradient=False)
                out, mask = F.adaptive_max_pool1d(
                    x, output_size=2, return_mask=True
                )
                np.testing.assert_allclose(out.numpy(), expected_out)
                np.testing.assert_array_equal(mask.numpy(), expected_mask)
                (out * paddle.to_tensor(w_np)).sum().backward()
                np.testing.assert_allclose(x.grad.numpy(), expected_grad)

                for bad_size in (0, [0], [-2]):
                    with self.assertRaises(ValueError):
                        F.adaptive_max_pool1d(x, output_size=bad_size)
                    with self.assertRaises(ValueError):
                        F.adaptive_max_pool1d(
                            x, output_size=bad_size, return_mask=True
                        )

                empty_x = paddle.zeros([0, 1, 2], dtype="float32")
                out_empty = F.adaptive_max_pool1d(empty_x, output_size=1)
                self.assertEqual(list(out_empty.shape), [0, 1, 1])
                for bad_size in (0, -2):
                    with self.assertRaises(ValueError):
                        F.adaptive_max_pool1d(empty_x, output_size=bad_size)

    def test_static_invalid_and_dynamic_spatial_dim(self):
        x_np = np.array([[[1.0, 4.0, 2.0, 3.0]]], dtype="float32")
        w_np = np.array([[[2.0, 5.0]]], dtype="float32")
        expected_out = np.array([[[4.0, 3.0]]], dtype="float32")
        expected_mask = np.array([[[1, 3]]], dtype="int32")
        expected_grad = np.array([[[0.0, 2.0, 0.0, 5.0]]], dtype="float32")

        for place in get_places():
            with (
                paddle_static_guard(),
                base.program_guard(base.Program(), base.Program()),
            ):
                x = paddle.static.data(
                    name="x", shape=[-1, 1, -1], dtype="float32"
                )
                for bad_size in (0, -2):
                    with self.assertRaises(ValueError):
                        F.adaptive_max_pool1d(x, output_size=bad_size)

            with (
                paddle_static_guard(),
                base.program_guard(base.Program(), base.Program()),
            ):
                x = paddle.static.data(
                    name="x", shape=[-1, 1, -1], dtype="float32"
                )
                x.stop_gradient = False
                w = paddle.static.data(
                    name="w", shape=[-1, 1, 2], dtype="float32"
                )
                out, mask = F.adaptive_max_pool1d(
                    x, output_size=2, return_mask=True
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


if __name__ == '__main__':
    unittest.main()
