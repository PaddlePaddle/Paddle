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
from paddle.distributed.fleet.recompute import recompute
from paddle.jit.dy2static.pir_partial_program import replace_run_impl_guard
from paddle.jit.dy2static.utils import Backend
from paddle.jit.sot.opcode_translator.executor.executor_cache import (
    OpcodeExecutorCache,
)
from paddle.jit.sot.utils import min_graph_size_guard, strict_mode_guard
from paddle.jit.sot.utils.envs import ENV_SOT_ENABLE_COMPILE_TIME_LIMIT
from paddle.utils.environments import EnvironmentVariableGuard

SOT_AVAILABLE = callable(getattr(paddle.framework.core, "set_eval_frame", None))
GPU_AVAILABLE = (
    paddle.base.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0
)


def segment(x, weight, depth):
    for _ in range(depth):
        x = paddle.nn.functional.relu(paddle.matmul(x, weight))
    return x


def eager_reference(device, arrays, depth):
    paddle.set_device(device)
    tensors = [
        paddle.to_tensor(array, stop_gradient=False) for array in arrays
    ]
    y = segment(*tensors, depth)
    y.sum().backward()
    return (
        y.numpy().copy(),
        tensors[0].grad.numpy().copy(),
        tensors[1].grad.numpy().copy(),
    )


@unittest.skipUnless(SOT_AVAILABLE, "requires SOT eval-frame support")
class TestRunProgramSavedHooks(unittest.TestCase):
    def setUp(self):
        if not paddle.framework.use_pir_api():
            self.skipTest("requires PIR mode")
        device = paddle.get_device()
        self.addCleanup(paddle.set_device, device)
        self.addCleanup(OpcodeExecutorCache().clear)
        OpcodeExecutorCache().clear()
        paddle.set_device("cpu")

    def test_native_segment_routes_saved_hooks(self):
        with (
            min_graph_size_guard(0),
            strict_mode_guard(False),
            EnvironmentVariableGuard(ENV_SOT_ENABLE_COMPILE_TIME_LIMIT, False),
        ):
            self.check_native_segment_routes_saved_hooks()

    def check_native_segment_routes_saved_hooks(self):
        depth = 4
        arrays = [
            np.arange(32 * 16, dtype="float32").reshape(32, 16) / 512,
            np.eye(16, dtype="float32") * 0.9,
        ]
        expected = eager_reference("cpu", arrays, depth)
        compiled = paddle.jit.to_static(
            segment, full_graph=False, backend=Backend.PHI
        )
        packs, unpacks, native_counts = [], [], []

        def pack(tensor):
            packs.append(tuple(tensor.shape))
            return tensor.numpy().copy()

        def unpack(array):
            unpacks.append(tuple(array.shape))
            return paddle.to_tensor(array)

        def observe(run_impl, inputs, parameters, attrs):
            before = len(packs)
            result = run_impl(inputs, parameters, attrs)
            native_counts.append(len(packs) - before)
            return result

        tensors = [
            paddle.to_tensor(array, stop_gradient=False) for array in arrays
        ]
        with replace_run_impl_guard(observe):
            with paddle.autograd.saved_tensors_hooks(pack, unpack):
                y = compiled(*tensors, depth)
            y.sum().backward()
        # Backward-needed saves of the native run_program segment must pass
        # through the active saved_tensors_hooks like eager saves do.
        self.assertTrue(native_counts and native_counts[0] > 0, native_counts)
        self.assertEqual(packs, unpacks)
        self.assertGreater(len(packs), 0)
        for actual, want in zip(
            (y.numpy(), tensors[0].grad.numpy(), tensors[1].grad.numpy()),
            expected,
        ):
            np.testing.assert_array_equal(actual, want)

    @unittest.skipUnless(GPU_AVAILABLE, "requires GPU")
    def test_recompute_releases_compiled_forward_activations(self):
        paddle.set_device("gpu:0")
        compiled = paddle.jit.to_static(
            segment, full_graph=False, backend=Backend.PHI
        )

        def run(checkpoint):
            x = paddle.ones([4096, 256], dtype="float32") * 0.1
            weight = paddle.eye(256, dtype="float32") * 0.9
            x.stop_gradient = weight.stop_gradient = False
            cuda = paddle.device.cuda
            cuda.synchronize()
            baseline = cuda.memory_allocated()
            cuda.reset_max_memory_allocated()
            if checkpoint:
                y = recompute(compiled, x, weight, 16, use_reentrant=False)
            else:
                y = compiled(x, weight, 16)
            cuda.synchronize()
            live = cuda.memory_allocated() - baseline
            peak = cuda.max_memory_allocated() - baseline
            y.sum().backward()
            cuda.synchronize()
            return (
                live,
                peak,
                y.numpy().copy(),
                x.grad.numpy().copy(),
                weight.grad.numpy().copy(),
            )

        run(False)
        run(True)
        plain = run(False)
        checked = run(True)
        # Recompute must release forward activations held by the native
        # segment; the plain compiled path legitimately keeps them.
        self.assertLess(checked[0], plain[0])
        for actual, want in zip(
            (checked[2], checked[3], checked[4]),
            (plain[2], plain[3], plain[4]),
        ):
            np.testing.assert_allclose(actual, want, rtol=1e-5, atol=1e-5)

    def test_plain_compiled_path_without_hooks_is_unchanged(self):
        depth = 4
        arrays = [
            np.arange(32 * 16, dtype="float32").reshape(32, 16) / 512,
            np.eye(16, dtype="float32") * 0.9,
        ]
        expected = eager_reference("cpu", arrays, depth)
        compiled = paddle.jit.to_static(
            segment, full_graph=False, backend=Backend.PHI
        )
        tensors = [
            paddle.to_tensor(array, stop_gradient=False) for array in arrays
        ]
        y = compiled(*tensors, depth)
        y.sum().backward()
        for actual, want in zip(
            (y.numpy(), tensors[0].grad.numpy(), tensors[1].grad.numpy()),
            expected,
        ):
            np.testing.assert_array_equal(actual, want)

    @unittest.skipUnless(GPU_AVAILABLE, "requires GPU")
    def test_native_segment_saved_hooks_retain_graph(self):
        with (
            min_graph_size_guard(0),
            strict_mode_guard(False),
            EnvironmentVariableGuard(ENV_SOT_ENABLE_COMPILE_TIME_LIMIT, False),
        ):
            self.check_native_segment_saved_hooks_retain_graph()

    def check_native_segment_saved_hooks_retain_graph(self):
        depth = 4
        arrays = [
            np.arange(32 * 16, dtype="float32").reshape(32, 16) / 512,
            np.eye(16, dtype="float32") * 0.9,
        ]
        expected = eager_reference("cpu", arrays, depth)
        compiled = paddle.jit.to_static(
            segment, full_graph=False, backend=Backend.PHI
        )
        packs, unpacks, native_counts = [], [], []

        def pack(tensor):
            packs.append(tuple(tensor.shape))
            return tensor.numpy().copy()

        def unpack(array):
            unpacks.append(tuple(array.shape))
            return paddle.to_tensor(array)

        def observe(run_impl, inputs, parameters, attrs):
            before = len(packs)
            result = run_impl(inputs, parameters, attrs)
            native_counts.append(len(packs) - before)
            return result

        tensors = [
            paddle.to_tensor(array, stop_gradient=False) for array in arrays
        ]
        with replace_run_impl_guard(observe):
            with paddle.autograd.saved_tensors_hooks(pack, unpack):
                y = compiled(*tensors, depth)
        loss = y.sum()
        loss.backward(retain_graph=True)
        dx1 = tensors[0].grad.numpy().copy()
        dw1 = tensors[1].grad.numpy().copy()
        tensors[0].clear_gradient()
        tensors[1].clear_gradient()
        loss.backward()
        dx2 = tensors[0].grad.numpy().copy()
        dw2 = tensors[1].grad.numpy().copy()

        self.assertTrue(native_counts and native_counts[0] > 0, native_counts)
        for actual, want in zip(
            (dx1, dw1, dx2, dw2),
            (
                expected[1],
                expected[2],
                expected[1],
                expected[2],
            ),
        ):
            np.testing.assert_allclose(actual, want, rtol=1e-5, atol=1e-6)

    def check_recompute_retain_graph(self, depth):
        arrays = [
            np.arange(32 * 16, dtype="float32").reshape(32, 16) / 512,
            np.eye(16, dtype="float32") * 0.9,
        ]
        expected = eager_reference("cpu", arrays, depth)
        compiled = paddle.jit.to_static(
            segment, full_graph=False, backend=Backend.PHI
        )

        def run():
            tensors = [
                paddle.to_tensor(array, stop_gradient=False)
                for array in arrays
            ]
            y = recompute(compiled, *tensors, depth, use_reentrant=False)
            loss = y.sum()
            loss.backward(retain_graph=True)
            first = [t.grad.numpy().copy() for t in tensors]
            for t in tensors:
                t.clear_gradient()
            loss.backward()
            second = [t.grad.numpy().copy() for t in tensors]
            return first, second

        first, second = run()
        for actual, want in zip(
            first + second,
            (expected[1], expected[2], expected[1], expected[2]),
        ):
            np.testing.assert_allclose(actual, want, rtol=1e-5, atol=1e-6)

    @unittest.skipUnless(GPU_AVAILABLE, "requires GPU")
    def test_recompute_saved_hooks_retain_graph(self):
        with (
            min_graph_size_guard(0),
            strict_mode_guard(False),
            EnvironmentVariableGuard(ENV_SOT_ENABLE_COMPILE_TIME_LIMIT, False),
        ):
            self.check_recompute_retain_graph(4)

    @unittest.skipUnless(GPU_AVAILABLE, "requires GPU")
    def test_eager_retain_graph_is_unchanged(self):
        depth = 4
        arrays = [
            np.arange(32 * 16, dtype="float32").reshape(32, 16) / 512,
            np.eye(16, dtype="float32") * 0.9,
        ]
        expected = eager_reference("cpu", arrays, depth)
        tensors = [
            paddle.to_tensor(array, stop_gradient=False) for array in arrays
        ]
        y = segment(*tensors, depth)
        loss = y.sum()
        loss.backward(retain_graph=True)
        first = [t.grad.numpy().copy() for t in tensors]
        for t in tensors:
            t.clear_gradient()
        loss.backward()
        second = [t.grad.numpy().copy() for t in tensors]
        for actual, want in zip(
            first + second,
            (expected[1], expected[2], expected[1], expected[2]),
        ):
            np.testing.assert_allclose(actual, want, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
