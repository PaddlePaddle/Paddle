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
"""Python surface of the dual-end (evictable) VMM large pool.

The pool itself is only built when
FLAGS_use_virtual_memory_auto_growth_evictable_end is set before the first
allocation, which cannot be done from inside a running test process. These
tests therefore cover the parts that are independent of it: the statistics
snapshot and the eviction / query hook entry points.
"""

import platform
import unittest

import paddle
from paddle.base import libpaddle


def _skip() -> bool:
    return (
        (not paddle.is_compiled_with_cuda())
        or paddle.is_compiled_with_rocm()
        or platform.system() == "Windows"
    )


@unittest.skipIf(_skip(), "dual-end VMM pool is CUDA only")
class TestDualEndStatsAndHooks(unittest.TestCase):
    def test_stats_is_a_dict(self):
        stats = libpaddle._dual_end_stats(False)
        self.assertIsInstance(stats, dict)
        # No dual-end pool is built unless the flag is on, but the number of
        # pools is always reported.
        self.assertIn("pools", stats)
        for key, value in stats.items():
            self.assertIsInstance(key, str)
            self.assertIsInstance(value, float)

    def test_stats_reset_accepts_both_values(self):
        self.assertIsInstance(libpaddle._dual_end_stats(True), dict)
        self.assertIsInstance(libpaddle._dual_end_stats(reset=False), dict)

    def test_set_and_clear_evict_hook(self):
        calls = []
        libpaddle._set_dual_end_evict_hook(
            lambda ptr: calls.append(ptr) or True
        )
        # Replacing and clearing must not raise; with the pool disabled the
        # hook is simply never called.
        libpaddle._set_dual_end_evict_hook(None)
        self.assertEqual(calls, [])

    def test_live_is_all_false_without_a_pool(self):
        # No dual-end pool exists in this process, so no address is live.
        live = libpaddle._dual_end_live([0, 1, 1 << 20])
        self.assertEqual(live, [False, False, False])

    def test_live_accepts_an_empty_list(self):
        self.assertEqual(libpaddle._dual_end_live([]), [])

    def test_repro_output_hooks_and_logging(self):
        libpaddle._repro_allowlist_end()
        libpaddle._repro_log_enable(True)
        libpaddle._repro_output_region(True)
        try:
            libpaddle._repro_take_allocs()
            libpaddle._repro_take_saved()

            x = paddle.randn([4, 4])
            x.stop_gradient = False
            y = paddle.sin(x)
            z = paddle.sum(y)

            allocs = libpaddle._repro_take_allocs()
            saved = libpaddle._repro_take_saved()
            names = libpaddle._repro_op_names()
            self.assertGreater(len(allocs), 0)
            self.assertGreater(len(saved), 0)
            self.assertIn("sin", names)
            sin_id = libpaddle._repro_op_id("sin")
            self.assertGreater(sin_id, 0)
            self.assertEqual(names[sin_id], "sin")

            libpaddle._repro_allowlist_begin([(sin_id, 0, 0)])
            _ = paddle.sin(x)
            libpaddle._repro_allowlist_end()
            _ = z
        finally:
            libpaddle._repro_allowlist_end()
            libpaddle._repro_output_region(False)
            libpaddle._repro_log_enable(False)


if __name__ == "__main__":
    unittest.main()
