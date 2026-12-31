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
from paddle.framework import core


@unittest.skipIf(
    not core.is_compiled_with_cuda() or core.is_compiled_with_rocm(),
    "requires CUDA (deterministic CUDA path is not built on ROCm)",
)
class TestRoiAlignDeterministic(unittest.TestCase):
    """Coverage for the deterministic RoIAlign CUDA backward.

    When FLAGS_cudnn_deterministic is enabled, roi_align_grad_kernel.cu sorts
    the per-pixel contributions and accumulates them in a fixed order, so
    repeated backward runs are bitwise identical. The result still matches the
    default atomic accumulation path within float tolerance.
    """

    def setUp(self):
        np.random.seed(0)
        self._old_flags = paddle.get_flags(["FLAGS_cudnn_deterministic"])
        self.boxes = paddle.to_tensor(
            np.array(
                [[1.0, 1.0, 5.0, 5.0], [2.0, 2.0, 6.0, 6.0]],
                dtype="float32",
            )
        )
        self.boxes_num = paddle.to_tensor([1, 1], dtype="int32")
        self.x_shape = [2, 3, 8, 8]

    def tearDown(self):
        if hasattr(self, "_old_flags"):
            paddle.set_flags(self._old_flags)

    def _backward_grad(self, deterministic, sampling_ratio, aligned):
        paddle.set_flags({"FLAGS_cudnn_deterministic": deterministic})
        paddle.seed(0)
        x = paddle.randn(self.x_shape, dtype="float32")
        x.stop_gradient = False
        out = paddle.vision.ops.roi_align(
            x,
            self.boxes,
            self.boxes_num,
            output_size=(3, 3),
            spatial_scale=1.0,
            sampling_ratio=sampling_ratio,
            aligned=aligned,
        )
        out.sum().backward()
        return x.grad.numpy()

    def test_deterministic_backward_bitwise_stable(self):
        for sampling_ratio in (0, 2):
            for aligned in (False, True):
                with self.subTest(sampling_ratio=sampling_ratio, aligned=aligned):
                    grad1 = self._backward_grad(True, sampling_ratio, aligned)
                    grad2 = self._backward_grad(True, sampling_ratio, aligned)
                    self.assertTrue(
                        np.array_equal(grad1, grad2),
                        "deterministic roi_align backward is not bitwise stable",
                    )

    def test_deterministic_matches_default_accumulation(self):
        for sampling_ratio in (0, 2):
            for aligned in (False, True):
                with self.subTest(sampling_ratio=sampling_ratio, aligned=aligned):
                    grad_det = self._backward_grad(True, sampling_ratio, aligned)
                    grad_plain = self._backward_grad(False, sampling_ratio, aligned)
                    np.testing.assert_allclose(
                        grad_det,
                        grad_plain,
                        rtol=1e-4,
                        atol=1e-5,
                        err_msg="deterministic path diverges from default path",
                    )


if __name__ == "__main__":
    unittest.main()
