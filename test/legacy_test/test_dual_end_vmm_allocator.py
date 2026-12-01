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
tests therefore cover the parts that are independent of it: the
``vmm_evictable()`` placement scope (a thread-local tag read by the pool), the
statistics snapshot and the eviction / query hook and routing entry points.
"""

import platform
import unittest

import paddle
from paddle.base import core, libpaddle


def _skip() -> bool:
    return (
        (not paddle.is_compiled_with_cuda())
        or paddle.is_compiled_with_rocm()
        or platform.system() == "Windows"
    )


@unittest.skipIf(_skip(), "dual-end VMM pool is CUDA only")
class TestVmmEvictableScope(unittest.TestCase):
    def tearDown(self):
        # Leave the tag off even if an assertion fired inside a scope.
        self.assertFalse(core.vmm_prefer_evictable())

    def test_default_is_off(self):
        self.assertFalse(core.vmm_prefer_evictable())

    def test_enter_and_exit(self):
        with core.vmm_evictable():
            self.assertTrue(core.vmm_prefer_evictable())
        self.assertFalse(core.vmm_prefer_evictable())

    def test_explicit_enable_true(self):
        with core.vmm_evictable(True):
            self.assertTrue(core.vmm_prefer_evictable())
        self.assertFalse(core.vmm_prefer_evictable())

    def test_disable_inside_enabled_scope(self):
        with core.vmm_evictable():
            self.assertTrue(core.vmm_prefer_evictable())
            with core.vmm_evictable(False):
                self.assertFalse(core.vmm_prefer_evictable())
            # The enclosing scope is restored, not reset to the default.
            self.assertTrue(core.vmm_prefer_evictable())
        self.assertFalse(core.vmm_prefer_evictable())

    def test_nesting(self):
        with core.vmm_evictable():
            with core.vmm_evictable():
                self.assertTrue(core.vmm_prefer_evictable())
            self.assertTrue(core.vmm_prefer_evictable())
        self.assertFalse(core.vmm_prefer_evictable())

    def test_exception_safe(self):
        with self.assertRaises(RuntimeError), core.vmm_evictable():
            self.assertTrue(core.vmm_prefer_evictable())
            raise RuntimeError("boom")
        self.assertFalse(core.vmm_prefer_evictable())

    def test_exit_does_not_suppress(self):
        scope = core.vmm_evictable()
        scope.__enter__()
        self.assertTrue(core.vmm_prefer_evictable())
        self.assertFalse(scope.__exit__(None, None, None))
        self.assertFalse(core.vmm_prefer_evictable())

    def test_allocation_inside_scope_works(self):
        # The tag only picks a placement; with the pool disabled (the default)
        # allocation must behave exactly as outside the scope.
        with core.vmm_evictable():
            x = paddle.ones([64, 64], dtype="float32")
        self.assertEqual(float(x.sum()), 64 * 64)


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

    def test_route_window(self):
        libpaddle._dual_end_route_begin([0, 2])
        log = libpaddle._dual_end_route_end()
        self.assertIsInstance(log, list)
        # Without a dual-end pool no request is routed, so the log is empty.
        self.assertEqual(log, [])

    def test_route_window_with_size_occurrences(self):
        libpaddle._dual_end_route_begin(ordinals=[], size_occ=[(1024, 0)])
        self.assertEqual(libpaddle._dual_end_route_end(), [])


if __name__ == "__main__":
    unittest.main()
