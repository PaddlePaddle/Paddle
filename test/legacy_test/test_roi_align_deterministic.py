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
        if not paddle.is_compiled_with_cuda() or paddle.is_compiled_with_rocm():
            self.skipTest("requires CUDA (non-ROCm)")
        np.random.seed(0)
        self._old_flags = paddle.get_flags(["FLAGS_cudnn_deterministic"])
        self._old_device = paddle.get_device()
        paddle.set_device("gpu:0")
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
        if hasattr(self, "_old_device"):
            paddle.set_device(self._old_device)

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




class TestRoiAlignDeterministicMinRepro(unittest.TestCase):
    """Minimal repro: det=1 must be bitwise reproducible and match CPU."""

    def setUp(self):
        if not paddle.is_compiled_with_cuda() or paddle.is_compiled_with_rocm():
            self.skipTest("requires CUDA (non-ROCm)")
        self._old_flags = paddle.get_flags(["FLAGS_cudnn_deterministic"])
        self._old_device = paddle.get_device()
        paddle.set_device("gpu:0")
        rs = np.random.RandomState(0)
        self.x_np = rs.rand(2, 4, 16, 16).astype("float32")
        self.boxes_np = np.array(
            [[0.0, 0.0, 12.0, 12.0], [2.0, 2.0, 10.0, 14.0]], dtype="float32"
        )
        self.g_np = rs.rand(2, 4, 8, 8).astype("float32")

    def tearDown(self):
        paddle.set_flags(self._old_flags)
        paddle.set_device(self._old_device)

    def _grad(self, place):
        paddle.set_device(place)
        x = paddle.to_tensor(self.x_np)
        x.stop_gradient = False
        y = paddle.vision.ops.roi_align(
            x,
            paddle.to_tensor(self.boxes_np),
            paddle.to_tensor([1, 1], dtype="int32"),
            (8, 8),
            1.0,
            1,
            False,
        )
        if place == "gpu":
            paddle.device.cuda.synchronize()
        y.backward(paddle.to_tensor(self.g_np))
        if place == "gpu":
            paddle.device.cuda.synchronize()
        return x.grad.numpy()

    def test_det1_min_repro_20_repeats(self):
        paddle.set_flags({"FLAGS_cudnn_deterministic": True})
        grads = [self._grad("gpu") for _ in range(20)]
        for g in grads[1:]:
            np.testing.assert_array_equal(grads[0], g)

    def test_det1_matches_cpu(self):
        paddle.set_flags({"FLAGS_cudnn_deterministic": True})
        gpu = self._grad("gpu")
        cpu = self._grad("cpu")
        np.testing.assert_allclose(gpu, cpu, rtol=1e-5, atol=1e-6)

if __name__ == "__main__":
    unittest.main()
