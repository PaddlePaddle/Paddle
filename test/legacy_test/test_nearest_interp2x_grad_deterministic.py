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


class TestNearestInterp2xGradDeterministic(unittest.TestCase):
    """FP32 NCHW nearest 2x backward must match the CPU reference exactly.

    The generic GPU kernel accumulates the four output gradients of one input
    pixel with atomicAdd, so the accumulation order changes between runs and
    the result differs from CPU in the last bits.
    """

    def setUp(self):
        if not paddle.is_compiled_with_cuda():
            self.skipTest("requires CUDA")
        paddle.set_device("gpu:0")
        np.random.seed(2026)
        self.shape = [2, 256, 64, 64]
        self.x_np = np.random.random(self.shape).astype("float32")
        self.g_np = np.random.random(
            [2, 256, 128, 128]).astype("float32")

    def _gpu_grad(self):
        x = paddle.to_tensor(self.x_np, stop_gradient=False)
        y = paddle.nn.functional.interpolate(
            x, scale_factor=2.0, mode="nearest")
        (y * paddle.to_tensor(self.g_np)).sum().backward()
        return x.grad.numpy()

    def _cpu_grad(self):
        paddle.set_device("cpu")
        x = paddle.to_tensor(self.x_np, stop_gradient=False)
        y = paddle.nn.functional.interpolate(
            x, scale_factor=2.0, mode="nearest")
        (y * paddle.to_tensor(self.g_np)).sum().backward()
        ref = x.grad.numpy()
        paddle.set_device("gpu:0")
        return ref

    def test_grad_matches_cpu_exactly(self):
        paddle.set_flags({"FLAGS_cudnn_deterministic": True})
        paddle.set_device("gpu:0")
        got = self._gpu_grad()
        ref = self._cpu_grad()
        self.assertTrue(
            np.array_equal(got, ref),
            msg="nearest 2x grad differs from CPU, max abs err = {}".format(
                float(np.max(np.abs(got - ref)))))

    def test_repeated_grad_is_bitwise_identical(self):
        paddle.set_flags({"FLAGS_cudnn_deterministic": True})
        paddle.set_device("gpu:0")
        grads = [self._gpu_grad() for _ in range(10)]
        for g in grads[1:]:
            self.assertTrue(np.array_equal(grads[0], g))


    def test_det1_repeats_are_bitwise_identical(self):
        paddle.set_flags({"FLAGS_cudnn_deterministic": True})
        try:
            paddle.set_device("gpu:0")
            grads = [self._gpu_grad() for _ in range(20)]
            for g in grads[1:]:
                self.assertTrue(np.array_equal(grads[0], g))
        finally:
            paddle.set_flags({"FLAGS_cudnn_deterministic": False})

    def test_det0_matches_cpu_within_tolerance(self):
        paddle.set_flags({"FLAGS_cudnn_deterministic": False})
        try:
            paddle.set_device("gpu:0")
            got = self._gpu_grad()
            ref = self._cpu_grad()
            np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-6)
        finally:
            paddle.set_flags({"FLAGS_cudnn_deterministic": False})

class TestNearestInterpOtherPathsUnchanged(unittest.TestCase):
    """Non 2x / NHWC paths keep using the original kernel."""

    def setUp(self):
        if not paddle.is_compiled_with_cuda():
            self.skipTest("requires CUDA")
        paddle.set_device("gpu:0")
        np.random.seed(7)

    def test_scale3_nhwc_close_to_cpu(self):
        x_np = np.random.random([2, 16, 16, 256]).astype("float32")
        g_np = np.random.random([2, 48, 48, 256]).astype("float32")
        x = paddle.to_tensor(x_np, stop_gradient=False)
        y = paddle.nn.functional.interpolate(
            x, scale_factor=3.0, mode="nearest", data_format="NHWC")
        (y * paddle.to_tensor(g_np)).sum().backward()
        got = x.grad.numpy()

        paddle.set_device("cpu")
        xc = paddle.to_tensor(x_np, stop_gradient=False)
        yc = paddle.nn.functional.interpolate(
            xc, scale_factor=3.0, mode="nearest", data_format="NHWC")
        (yc * paddle.to_tensor(g_np)).sum().backward()
        ref = xc.grad.numpy()
        paddle.set_device("gpu:0")
        np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-6)

if __name__ == "__main__":
    unittest.main()
