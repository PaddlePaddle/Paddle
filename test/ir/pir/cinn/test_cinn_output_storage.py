# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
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

import paddle
from paddle.base.framework import flag_guard


@unittest.skipUnless(
    paddle.is_compiled_with_cuda() and paddle.is_compiled_with_cinn(),
    "CINN output storage tests require CUDA and CINN",
)
class TestCinnOutputStorage(unittest.TestCase):
    def setUp(self):
        self.addCleanup(paddle.set_device, paddle.get_device())
        paddle.set_device("gpu:0")

    def check_output_storage(
        self, func, shapes, dtype="float32", input_spec=None
    ):
        for enable_cse in (False, True):
            with (
                self.subTest(enable_cse=enable_cse),
                flag_guard("FLAGS_enable_cse_in_dy2st", enable_cse),
            ):
                static_func = paddle.jit.to_static(
                    func,
                    input_spec=input_spec,
                    full_graph=True,
                    backend="CINN",
                )
                for shape in shapes:
                    with self.subTest(shape=shape, dtype=dtype):
                        values = np.arange(
                            1, np.prod(shape, dtype=np.int64) + 1, dtype=dtype
                        ).reshape(shape)
                        x = paddle.to_tensor(values)
                        expected = [
                            y.numpy().copy()
                            for y in paddle.utils.flatten(func(x))
                        ]
                        outputs = paddle.utils.flatten(static_func(x))
                        self.assertEqual(len(outputs), len(expected))
                        self.assert_independent_storage(
                            [*outputs, x], [*expected, values]
                        )

    def assert_independent_storage(self, tensors, expected):
        pointers = [tensor.data_ptr() for tensor in tensors]
        self.assertEqual(
            len(set(pointers)),
            len(pointers),
            "Independent outputs and input must have distinct storage",
        )
        for tensor, reference in zip(tensors, expected):
            np.testing.assert_allclose(
                tensor.numpy(), reference, rtol=1e-6, atol=1e-7
            )

        # Mutate outputs and input to check isolation in both directions.
        for index, tensor in enumerate(tensors):
            tensor.fill_(100 + index)
            expected[index] = np.full_like(expected[index], 100 + index)
            for actual, reference in zip(tensors, expected):
                np.testing.assert_allclose(
                    actual.numpy(), reference, rtol=1e-6, atol=1e-7
                )

    def test_clone(self):
        def func(x):
            return x.clone()

        self.check_output_storage(func, shapes=[(), (3,), (2, 3)])

    def test_independent_clones(self):
        def func(x):
            return x.clone(), x.clone()

        for dtype in ("float32", "int64"):
            self.check_output_storage(func, shapes=[(3,)], dtype=dtype)

    def test_independent_clones_dynamic_shape(self):
        def func(x):
            return x.clone(), x.clone()

        self.check_output_storage(
            func,
            shapes=[(2, 3), (5, 3), (2, 3)],
            input_spec=[paddle.static.InputSpec([None, 3], "float32")],
        )

    def test_assign(self):
        def func(x):
            return paddle.assign(x), paddle.assign(x)

        self.check_output_storage(func, shapes=[(2, 3)])

    def test_repeated_sin(self):
        def func(x):
            return paddle.sin(x), paddle.sin(x)

        self.check_output_storage(func, shapes=[(3,), (2, 3)])

    def test_repeated_sin_dynamic_shape(self):
        def func(x):
            return paddle.sin(x), paddle.sin(x)

        self.check_output_storage(
            func,
            shapes=[(2, 3), (5, 3), (2, 3)],
            input_spec=[paddle.static.InputSpec([None, 3], "float32")],
        )

    def test_clone_backward(self):
        def func(x):
            return x.clone(), x.clone()

        for enable_cse in (False, True):
            with (
                self.subTest(enable_cse=enable_cse),
                flag_guard("FLAGS_enable_cse_in_dy2st", enable_cse),
            ):
                x = paddle.to_tensor(
                    [1.0, 2.0, 3.0], dtype="float32", stop_gradient=False
                )
                static_func = paddle.jit.to_static(
                    func, full_graph=True, backend="CINN"
                )
                a, b = static_func(x)
                (2 * a + 3 * b).sum().backward()
                np.testing.assert_array_equal(x.grad.numpy(), [5.0] * 3)
                with paddle.no_grad():
                    self.assert_independent_storage(
                        [a, b, x],
                        [np.array([1.0, 2.0, 3.0], dtype="float32")] * 3,
                    )


if __name__ == "__main__":
    unittest.main()
