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


class TestIndexPutBoundsValidation(unittest.TestCase):
    """Regression tests for #80007: reject excessive indices and incompatible
    value broadcast shapes cleanly on both CPU and GPU without aborting."""

    def _places(self):
        places = [paddle.CPUPlace()]
        if paddle.is_compiled_with_cuda():
            places.append(paddle.CUDAPlace(0))
        return places

    def test_issue_80007_excessive_indices_and_incompatible_value(self):
        for place in self._places():
            with paddle.base.dygraph.guard(place):
                valid = paddle.index_put_(
                    paddle.zeros([1]),
                    [paddle.to_tensor([0], dtype="int64")],
                    paddle.ones([1]),
                )
                np.testing.assert_allclose(valid.numpy(), np.ones([1]))

                with self.assertRaises(ValueError):
                    paddle.index_put_(
                        paddle.zeros([1]),
                        [
                            paddle.to_tensor([0], dtype="int64"),
                            paddle.to_tensor([0], dtype="int64"),
                        ],
                        paddle.ones([3]),
                    )

                with self.assertRaises(ValueError):
                    paddle.index_put(
                        paddle.zeros([1]),
                        [
                            paddle.to_tensor([0], dtype="int64"),
                            paddle.to_tensor([0], dtype="int64"),
                        ],
                        paddle.ones([1]),
                    )

    def test_excessive_bool_indices_and_zero_dim_input(self):
        for place in self._places():
            with paddle.base.dygraph.guard(place):
                with self.assertRaises(ValueError):
                    paddle.index_put(
                        paddle.zeros([2]),
                        [paddle.ones([2, 2], dtype="bool")],
                        paddle.ones([1]),
                    )

                with self.assertRaises(ValueError):
                    paddle.index_put(
                        paddle.zeros([2]),
                        [paddle.zeros([2, 2], dtype="bool")],
                        paddle.ones([1]),
                    )

                with self.assertRaises(ValueError):
                    paddle.index_put(
                        paddle.to_tensor(0.0),
                        [paddle.to_tensor([0], dtype="int64")],
                        paddle.ones([1]),
                    )

    def test_incompatible_value_broadcast_shape(self):
        for place in self._places():
            with paddle.base.dygraph.guard(place):
                with self.assertRaises(ValueError):
                    paddle.index_put_(
                        paddle.zeros([4]),
                        [paddle.to_tensor([0, 1], dtype="int64")],
                        paddle.ones([3]),
                    )

                with self.assertRaises(ValueError):
                    paddle.index_put(
                        paddle.zeros([4]),
                        [paddle.to_tensor([0], dtype="int64")],
                        paddle.ones([2, 1]),
                    )

    def test_empty_integer_indices_no_crash(self):
        for place in self._places():
            with paddle.base.dygraph.guard(place):
                x = paddle.to_tensor([1.0, 2.0, 3.0], stop_gradient=False)
                idx = paddle.empty([0], dtype="int64")
                val = paddle.to_tensor([5.0], stop_gradient=False)
                out = paddle.index_put(x, [idx], val)
                np.testing.assert_allclose(out.numpy(), [1.0, 2.0, 3.0])
                out.sum().backward()
                np.testing.assert_allclose(x.grad.numpy(), [1.0, 1.0, 1.0])
                np.testing.assert_allclose(val.grad.numpy(), [0.0])

    def test_static_dynamic_shape_allowed_and_excessive_rejected(self):
        with paddle.pir_utils.IrGuard():
            main_prog = paddle.static.Program()
            start_prog = paddle.static.Program()
            with paddle.static.program_guard(main_prog, start_prog):
                x_dyn = paddle.static.data(
                    name="x_dyn", shape=[-1, 4], dtype="float32"
                )
                idx_dyn = paddle.static.data(
                    name="idx_dyn", shape=[-1], dtype="int64"
                )
                val_dyn = paddle.static.data(
                    name="val_dyn", shape=[-1, 4], dtype="float32"
                )
                out = paddle.index_put(x_dyn, [idx_dyn], val_dyn)
                self.assertEqual(list(out.shape), [-1, 4])

                x_1d = paddle.static.data(
                    name="x_1d", shape=[-1], dtype="float32"
                )
                with self.assertRaises(ValueError):
                    paddle.index_put(x_1d, [idx_dyn, idx_dyn], val_dyn)


if __name__ == "__main__":
    unittest.main()
