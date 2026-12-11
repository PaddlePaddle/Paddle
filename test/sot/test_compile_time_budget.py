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
from paddle.jit.dy2static.pir_partial_program import replace_run_impl_guard
from paddle.jit.dy2static.utils import Backend
from paddle.jit.sot.opcode_translator.executor.executor_cache import (
    OpcodeExecutorCache,
)
from paddle.jit.sot.utils import min_graph_size_guard, strict_mode_guard
from paddle.jit.sot.utils.envs import ENV_SOT_ENABLE_COMPILE_TIME_LIMIT
from paddle.utils.environments import EnvironmentVariableGuard

SOT_AVAILABLE = callable(getattr(paddle.framework.core, "set_eval_frame", None))


def toy_function(x):
    return x * 2 + 1


@unittest.skipUnless(SOT_AVAILABLE, "requires SOT eval-frame support")
class TestCompileTimeBudget(unittest.TestCase):
    def setUp(self):
        if not paddle.framework.use_pir_api():
            self.skipTest("requires PIR mode")
        device = paddle.get_device()
        self.addCleanup(paddle.set_device, device)
        cache = OpcodeExecutorCache()
        self.addCleanup(cache.clear)
        cache.clear()
        paddle.set_device("cpu")

    def run_toy(self):
        executions = []

        def observe(run_impl, inputs, parameters, attrs):
            result = run_impl(inputs, parameters, attrs)
            executions.append(True)
            return result

        with (
            min_graph_size_guard(0),
            strict_mode_guard(False),
            replace_run_impl_guard(observe),
        ):
            compiled = paddle.jit.to_static(
                toy_function, full_graph=False, backend=Backend.PHI
            )
            x = paddle.to_tensor(np.array([1.0, 2.0], dtype="float32"))
            y = compiled(x)
        np.testing.assert_array_equal(y.numpy(), np.array([3.0, 5.0]))
        return len(executions)

    def test_budget_exhausted_first_compile_runs_eager(self):
        # A code object seen for the first time must respect the total
        # compile time budget; otherwise models with many functions keep
        # paying unlimited first compiles after the budget is exhausted.
        with (
            EnvironmentVariableGuard(ENV_SOT_ENABLE_COMPILE_TIME_LIMIT, True),
        ):
            OpcodeExecutorCache().compile_time_stats[
                toy_function.__code__
            ] = OpcodeExecutorCache.MAX_COMPILE_TIME_TOTAL
            self.assertEqual(self.run_toy(), 0)
            self.assertNotIn(toy_function.__code__, OpcodeExecutorCache().cache)

    def test_budget_remaining_first_compile_executes(self):
        OpcodeExecutorCache().compile_time_stats.clear()
        with EnvironmentVariableGuard(ENV_SOT_ENABLE_COMPILE_TIME_LIMIT, True):
            self.assertEqual(self.run_toy(), 1)
            self.assertIn(toy_function.__code__, OpcodeExecutorCache().cache)


if __name__ == "__main__":
    unittest.main()
