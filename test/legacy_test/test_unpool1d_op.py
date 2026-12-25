#   Copyright (c) 2022 PaddlePaddle Authors. All Rights Reserved.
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
from paddle.base import core

paddle.enable_static()
paddle.seed(2022)


def _unpool_output_size(x, kernel_size, stride, padding, output_size):
    input_size = x.shape
    default_size = []
    for d in range(len(kernel_size)):
        default_size.append(
            (input_size[-len(kernel_size) + d] - 1) * stride[d]
            + kernel_size[d]
            - 2 * padding[d]
        )
    if output_size is None:
        ret = default_size
    else:
        ret = output_size
    return ret


def unpool1dmax_forward_naive(
    input, indices, ksize, strides, paddings, output_size
):
    s0, s1, s2 = input.shape
    output_size = _unpool_output_size(
        input, ksize, strides, paddings, output_size
    )
    out_lsize = output_size[0]
    out = np.zeros((s0, s1, out_lsize))
    for nidx in range(s0):
        for cidx in range(s1):
            for l in range(s2):
                index = indices[nidx, cidx, l]
                lidx = index % out_lsize
                out[nidx, cidx, lidx] = input[nidx, cidx, l]

    return out


class TestUnpool1DOpAPI_dygraph(unittest.TestCase):
    def test_case(self):
        for place in get_places():
            paddle.disable_static()
            input_data = np.random.rand(1, 3, 16)
            input_x = paddle.to_tensor(input_data)
            output, indices = F.max_pool1d(
                input_x, kernel_size=2, stride=2, return_mask=True
            )
            output_unpool = F.max_unpool1d(
                output, indices, kernel_size=2, stride=2
            )
            expected_output_unpool = unpool1dmax_forward_naive(
                output.numpy(), indices.numpy(), [2], [2], [0], [16]
            )
            np.testing.assert_allclose(
                output_unpool.numpy(), expected_output_unpool, rtol=1e-05
            )

        paddle.enable_static()


class TestUnpool1DOpAPI_dygraph2(unittest.TestCase):
    def test_case(self):
        for place in get_places():
            paddle.disable_static()
            input_data = np.random.rand(1, 3, 16)
            input_x = paddle.to_tensor(input_data)
            output, indices = F.max_pool1d(
                input_x, kernel_size=2, stride=2, return_mask=True
            )
            output_unpool = F.max_unpool1d(
                output, indices, kernel_size=2, stride=None
            )
            expected_output_unpool = unpool1dmax_forward_naive(
                output.numpy(), indices.numpy(), [2], [2], [0], [16]
            )
            np.testing.assert_allclose(
                output_unpool.numpy(), expected_output_unpool, rtol=1e-05
            )

        paddle.enable_static()


class TestUnpool1DOpAPI_dygraph3(unittest.TestCase):
    def test_case(self):
        for place in get_places():
            paddle.disable_static()
            input_data = np.random.rand(1, 3, 16)
            input_x = paddle.to_tensor(input_data)
            Pool1d = paddle.nn.MaxPool1D(
                kernel_size=2, stride=2, return_mask=True
            )
            UnPool1d = paddle.nn.MaxUnPool1D(kernel_size=2, stride=2)

            output, indices = Pool1d(input_x)
            output_unpool = UnPool1d(output, indices)
            expected_output_unpool = unpool1dmax_forward_naive(
                output.numpy(), indices.numpy(), [2], [2], [0], [16]
            )
            np.testing.assert_allclose(
                output_unpool.numpy(), expected_output_unpool, rtol=1e-05
            )

        paddle.enable_static()


class TestUnpool1DOpAPI_dygraph4(unittest.TestCase):
    def test_case(self):
        for place in get_places():
            paddle.disable_static()
            input_data = np.arange(3 * 16).reshape([1, 3, 16]).astype("float32")
            input_x = paddle.to_tensor(input_data)
            output, indices = F.max_pool1d(
                input_x, kernel_size=2, stride=2, return_mask=True
            )
            output_unpool = F.max_unpool1d(
                output.astype("int64"),
                indices,
                kernel_size=2,
                stride=2,
                output_size=input_x.shape,
            )
            expected_output_unpool = unpool1dmax_forward_naive(
                output.numpy(), indices.numpy(), [2], [2], [0], [16]
            )
            np.testing.assert_allclose(
                output_unpool.numpy(), expected_output_unpool, rtol=1e-05
            )

        paddle.enable_static()


class TestUnpool1DOpAPI_dygraph5(unittest.TestCase):
    def test_case(self):
        for place in get_places():
            paddle.disable_static()
            input_data = np.arange(3 * 16).reshape([1, 3, 16]).astype("float32")
            input_x = paddle.to_tensor(input_data)
            output, indices = F.max_pool1d(
                input_x, kernel_size=2, stride=2, return_mask=True
            )
            output_unpool = F.max_unpool1d(
                output.astype("int64"),
                indices,
                kernel_size=2,
                stride=2,
                output_size=tuple(input_x.shape),
            )
            expected_output_unpool = unpool1dmax_forward_naive(
                output.numpy(), indices.numpy(), [2], [2], [0], [16]
            )
            np.testing.assert_allclose(
                output_unpool.numpy(), expected_output_unpool, rtol=1e-05
            )

        paddle.enable_static()


class TestUnpool1DOpAPI_static(unittest.TestCase):
    def test_case(self):
        paddle.enable_static()
        for place in get_places():
            with paddle.static.program_guard(
                paddle.static.Program(), paddle.static.Program()
            ):
                input_data = np.array(
                    [[[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]]]
                ).astype("float32")
                x = paddle.static.data(
                    name='x', shape=[1, 3, 4], dtype='float32'
                )
                output, indices = F.max_pool1d(
                    x, kernel_size=2, stride=2, return_mask=True
                )
                output_unpool = F.max_unpool1d(
                    output, indices, kernel_size=2, stride=None
                )

                exe = paddle.static.Executor(place)
                fetches = exe.run(
                    feed={"x": input_data},
                    fetch_list=[output_unpool],
                    return_numpy=True,
                )
                pool1d_out_np = np.array(
                    [[[2.0, 4.0], [6.0, 8.0], [10.0, 12.0]]]
                ).astype("float32")
                indices_np = np.array([[[1, 3], [1, 3], [1, 3]]]).astype(
                    "int32"
                )
                expected_output_unpool = unpool1dmax_forward_naive(
                    pool1d_out_np, indices_np, [2], [2], [0], [4]
                )
                np.testing.assert_allclose(
                    fetches[0], expected_output_unpool, rtol=1e-05
                )


class TestUnpool1DOpAPI_ZeroSize(unittest.TestCase):
    def test_case(self):
        for place in get_places():
            paddle.disable_static()
            input_data = np.random.random([1, 3, 0])
            input_x = paddle.to_tensor(input_data)
            input_x.stop_gradient = False
            output, indices = F.max_pool1d(
                input_x, kernel_size=2, stride=2, return_mask=True
            )
            output_unpool = F.max_unpool1d(
                output,
                indices,
                kernel_size=2,
                stride=2,
                output_size=tuple(input_x.shape),
            )
            expected_output_unpool = unpool1dmax_forward_naive(
                output.numpy(), indices.numpy(), [2], [2], [0], [0]
            )
            np.testing.assert_allclose(
                output_unpool.numpy(), expected_output_unpool, rtol=1e-05
            )

            loss = paddle.sum(output_unpool)
            loss.backward()
            np.testing.assert_allclose(input_x.grad.shape, input_x.shape)
        paddle.enable_static()


class TestUnpool1DOpAPI_Compatibility(unittest.TestCase):
    def setUp(self) -> None:
        paddle.disable_static()
        input_np = np.random.rand(1, 3, 16)
        input_x = paddle.to_tensor(input_np)
        Pool1d = paddle.nn.MaxPool1D(kernel_size=2, stride=2, return_mask=True)
        self.output, self.indices = Pool1d(input_x)
        self.expected_output_unpool = unpool1dmax_forward_naive(
            self.output.numpy(), self.indices.numpy(), [2], [2], [0], [16]
        )

    def test_MaxPool1D_API(self):
        # test class alias paddle.nn.MaxUnpool1d
        max_unpool_1d = paddle.nn.MaxUnpool1d(
            kernel_size=2, stride=2, output_size=(1, 3, 16)
        )
        output_unpool = max_unpool_1d(x=self.output, indices=self.indices)
        np.testing.assert_allclose(
            output_unpool.numpy(), self.expected_output_unpool, rtol=1e-05
        )

        # test func alias
        output_unpool = max_unpool_1d(input=self.output, indices=self.indices)
        np.testing.assert_allclose(
            output_unpool.numpy(), self.expected_output_unpool, rtol=1e-05
        )

        # test output_size argument
        max_unpool_1d = paddle.nn.MaxUnpool1d(kernel_size=2, stride=2)
        output_unpool = max_unpool_1d(
            input=self.output, indices=self.indices, output_size=(1, 3, 16)
        )
        np.testing.assert_allclose(
            output_unpool.numpy(), self.expected_output_unpool, rtol=1e-05
        )


class TestUnpool1DOpFP16BF16Dygraph(unittest.TestCase):
    def _run_dtype(self, place, dtype):
        with paddle.base.dygraph.guard(place):
            x_np = np.random.randint(1, 8, [2, 3, 4]).astype("float32")
            indices_np = np.broadcast_to(
                np.array([0, 3, 4, 7], dtype="int64"), [2, 3, 4]
            ).copy()
            grad_out_np = np.random.randint(1, 6, [2, 3, 8]).astype("float32")
            x = paddle.to_tensor(x_np, dtype=dtype, stop_gradient=False)
            indices = paddle.to_tensor(indices_np, dtype="int64")
            out = F.max_unpool1d(x, indices, kernel_size=2, stride=2)
            expected_out = unpool1dmax_forward_naive(
                x_np, indices_np, [2], [2], [0], [8]
            ).astype("float32")
            np.testing.assert_allclose(
                out.astype("float32").numpy(),
                expected_out,
                rtol=1e-3,
                atol=1e-3,
            )
            grad_out = paddle.to_tensor(grad_out_np, dtype=dtype)
            out.backward(grad_out)
            self.assertIsNotNone(x.grad)
            expected_grad = np.take_along_axis(grad_out_np, indices_np, axis=-1)
            np.testing.assert_allclose(
                x.grad.astype("float32").numpy(),
                expected_grad,
                rtol=1e-3,
                atol=1e-3,
            )
            x0 = paddle.zeros([0, 3, 4], dtype=dtype)
            x0.stop_gradient = False
            idx0 = paddle.zeros([0, 3, 4], dtype="int64")
            out0 = F.max_unpool1d(x0, idx0, kernel_size=2, stride=2)
            self.assertEqual(list(out0.shape), [0, 3, 8])
            out0.sum().backward()
            self.assertIsNotNone(x0.grad)
            self.assertEqual(list(x0.grad.shape), [0, 3, 4])

    def test_cpu_fp16_bf16(self):
        for dtype in ["float16", "bfloat16"]:
            self._run_dtype(paddle.CPUPlace(), dtype)

    def test_gpu_fp16_bf16(self):
        if core.is_compiled_with_cuda() or is_custom_device():
            place = get_device_place()
            if core.is_float16_supported(place):
                self._run_dtype(place, "float16")
            if core.is_bfloat16_supported(place):
                self._run_dtype(place, "bfloat16")


if __name__ == '__main__':
    unittest.main()
