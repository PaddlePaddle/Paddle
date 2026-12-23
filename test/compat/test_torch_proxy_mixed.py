# Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.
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

import pathlib
import sys
import unittest

import paddle
from paddle.compat.proxy import ProxyModule

sys.path.append(str(pathlib.Path(__file__).parent / "fake_modules"))
sys.path.append(str(pathlib.Path(__file__).parent / "fake_torch_modules"))


def _reset_scoped_torch_proxy():
    finder = paddle.compat.proxy.SCOPED_TORCH_PROXY_FINDER
    while finder in sys.meta_path:
        sys.meta_path.remove(finder)
    with finder._lock:
        finder._scope = frozenset()
        finder._scoped_extension_paths.clear()
        finder.drop_proxy_table()


class TestTorchProxyMixRealTorch(unittest.TestCase):
    def check_is_not_proxy(self):
        import torch
        from torch.nn.functional import relu

        self.assertNotIsInstance(torch, ProxyModule)
        self.assertIsNot(paddle.nn.functional.relu, relu)

    def check_is_proxy(self):
        import torch
        from torch.nn.functional import relu

        self.assertIsInstance(torch, ProxyModule)
        self.assertIs(paddle.nn.functional.relu, relu)

    def test_nested_torch_proxy(self):
        self.check_is_not_proxy()
        with paddle.use_compat_guard(enable=True):
            self.check_is_proxy()

            with paddle.use_compat_guard(enable=False):
                self.check_is_not_proxy()

                with paddle.use_compat_guard(enable=True):
                    self.check_is_proxy()
                    with paddle.use_compat_guard(enable=True):
                        self.check_is_proxy()
                    with paddle.use_compat_guard(enable=False):
                        self.check_is_not_proxy()

                self.check_is_not_proxy()

            self.check_is_proxy()

        self.check_is_not_proxy()

    def test_level2_does_not_proxy_torch(self):
        import torch
        from torch.nn.functional import relu

        original_torch = torch
        original_relu = relu
        self.check_is_not_proxy()
        paddle.enable_compat(level=2)
        try:
            self.check_is_not_proxy()
            import torch
            from torch.nn.functional import relu

            self.assertIs(torch, original_torch)
            self.assertIs(relu, original_relu)
        finally:
            paddle.disable_compat()
        self.check_is_not_proxy()

    def test_local_enabled_module_import(self):
        self.check_is_not_proxy()
        with paddle.use_compat_guard(
            enable=True, scope={"torch_proxy_local_enabled_module"}
        ):
            self.check_is_not_proxy()
        self.check_is_not_proxy()

    def test_blocked_module_import(self):
        self.check_is_not_proxy()
        paddle.compat.extend_torch_proxy_blocked_modules(
            {"torch_proxy_blocked_module"}
        )
        with paddle.use_compat_guard(enable=True):
            import torch_proxy_blocked_module  # noqa: F401

            self.check_is_proxy()
        self.check_is_not_proxy()

    def test_blocked_module_inside_local_enabled_proxy_import(self):
        self.check_is_not_proxy()
        paddle.compat.extend_torch_proxy_blocked_modules(
            {"torch_proxy_blocked_module"}
        )
        with paddle.use_compat_guard(
            enable=True, scope={"torch_proxy_local_enabled_module"}
        ):
            import torch_proxy_blocked_module  # noqa: F401

            self.check_is_not_proxy()
        self.check_is_not_proxy()

    def test_lexical_scope_preserves_real_torch_and_type_hints(self):
        if paddle.compat.proxy._use_legacy_scoped_proxy():
            self.skipTest(
                "Legacy scoped proxy evicts real torch from sys.modules"
            )
        import typing

        import torch as real_torch

        before = {
            k: id(v)
            for k, v in sys.modules.items()
            if k == "torch" or k.startswith("torch.")
        }
        try:
            with paddle.use_compat_guard(
                enable=True, scope={"torch_proxy_local_enabled_package"}
            ):
                from torch_proxy_local_enabled_package import submodule

                self.assertIs(submodule.use_torch_compat_api(), paddle.randn)
                # Real torch stays intact in sys.modules (symptom B fixed).
                self.assertIs(sys.modules["torch"], real_torch)
                hints = typing.get_type_hints(real_torch.nn.Module.__init__)
                self.assertIsInstance(hints, dict)
            after = {
                k: id(v)
                for k, v in sys.modules.items()
                if k == "torch" or k.startswith("torch.")
            }
            self.assertEqual(before, after)
            # Out-of-scope code still sees the real torch through global
            # importlib.import_module("torch") and sys.modules["torch"].
            import importlib

            self.assertIs(importlib.import_module("torch"), real_torch)
            self.assertIs(sys.modules["torch"], real_torch)
        finally:
            _reset_scoped_torch_proxy()
            for name in list(sys.modules):
                if (
                    name == "torch_proxy_local_enabled_package"
                    or name.startswith("torch_proxy_local_enabled_package.")
                ):
                    del sys.modules[name]

    def test_scoped_blocked_torch_imports(self):
        P = paddle.compat.proxy
        if P._use_legacy_scoped_proxy():
            self.skipTest("Lexical scoped import invariant")
        import torch._dynamo as real_dynamo
        import torch.nn as real_nn

        finder = P.SCOPED_TORCH_PROXY_FINDER
        P._register_compat_override()
        finder.extend_scope({"fake_scoped_mod"})
        finder._refresh_scoped_builtins()
        g = {
            "__name__": "fake_scoped_mod",
            "__builtins__": finder._scoped_builtins,
        }
        blocked_modules = set(P.TORCH_PROXY_BLOCKED_MODULES)
        try:
            # 1. Unblocked name missing from paddle raises ImportError.
            with self.assertRaises(ImportError):
                exec("from torch import _dynamo", g)

            paddle.compat.extend_torch_proxy_blocked_modules({"torch._dynamo"})
            # 2. Direct `import torch.<blocked>` returns the real submodule.
            exec("import torch._dynamo as d", g)
            self.assertIs(g["d"], real_dynamo)

            # 3. Mixed from-import returns real blocked + proxied unblocked.
            exec("from torch import _dynamo, nn", g)
            self.assertIs(g["_dynamo"], real_dynamo)
            self.assertIsInstance(g["nn"], ProxyModule)

            paddle.compat.extend_torch_proxy_blocked_modules(
                {"torch.nn", "torch.no_such_blocked_attr"}
            )
            # 4. Blocked name also on paddle is not shadowed by proxy.
            exec("from torch import nn", g)
            self.assertIs(g["nn"], real_nn)
            self.assertNotIsInstance(g["nn"], ProxyModule)

            # 5. Blocked name missing from real torch raises ImportError.
            with self.assertRaises(ImportError):
                exec("from torch import no_such_blocked_attr", g)
        finally:
            P.TORCH_PROXY_BLOCKED_MODULES.clear()
            P.TORCH_PROXY_BLOCKED_MODULES.update(blocked_modules)
            _reset_scoped_torch_proxy()

    def test_scoped_sys_and_importlib_resolve_proxy_while_real_torch_preserved(
        self,
    ):
        P = paddle.compat.proxy
        if P._use_legacy_scoped_proxy():
            self.skipTest("Lexical scoped import invariant")
        import importlib

        import torch as real_torch
        import torch._dynamo as real_dynamo

        finder = P.SCOPED_TORCH_PROXY_FINDER
        P._register_compat_override()
        finder.extend_scope({"fake_scoped_mixed"})
        finder._refresh_scoped_builtins()
        g = {
            "__name__": "fake_scoped_mixed",
            "__builtins__": finder._scoped_builtins,
        }
        blocked_modules = set(P.TORCH_PROXY_BLOCKED_MODULES)
        try:
            paddle.compat.extend_torch_proxy_blocked_modules({"torch._dynamo"})
            exec(
                "import sys, importlib\n"
                "m_sys = sys.modules['torch']\n"
                "m_sys_get = sys.modules.get('torch.nn')\n"
                "m_imp = importlib.import_module('torch')\n"
                "spec_torch = importlib.util.find_spec('torch')\n"
                "sentinel = object()\n"
                "sys.modules['torch'] = sentinel\n"
                "after_set = sys.modules['torch']\n"
                "sys.modules['torch'] = m_sys\n"
                "blocked_sys = sys.modules.get('torch._dynamo')\n"
                "blocked_imp = importlib.import_module('torch._dynamo')\n"
                "blocked_spec = importlib.util.find_spec('torch._dynamo')\n",
                g,
            )
            self.assertIsInstance(g["m_sys"], ProxyModule)
            self.assertIsNot(g["m_sys"], real_torch)
            self.assertIsInstance(g["m_sys_get"], ProxyModule)
            self.assertIs(g["m_imp"], g["m_sys"])
            self.assertIsNotNone(g["spec_torch"])
            self.assertEqual(
                type(g["spec_torch"].loader).__name__, "TorchProxyLoader"
            )
            self.assertIs(g["after_set"], g["sentinel"])

            # Blocked torch submodule falls through to real torch even in scope.
            self.assertIs(g["blocked_sys"], real_dynamo)
            self.assertIs(g["blocked_imp"], real_dynamo)
            self.assertIsNotNone(g["blocked_spec"])
            self.assertNotEqual(
                type(g["blocked_spec"].loader).__name__, "TorchProxyLoader"
            )

            # Out-of-scope global sys.modules and importlib remain untouched.
            self.assertIs(sys.modules["torch"], real_torch)
            self.assertIs(importlib.import_module("torch"), real_torch)
        finally:
            P.TORCH_PROXY_BLOCKED_MODULES.clear()
            P.TORCH_PROXY_BLOCKED_MODULES.update(blocked_modules)
            _reset_scoped_torch_proxy()

    def test_concurrent_use_compat_guard_preserves_real_torch(self):
        import threading

        import torch as real_torch

        P = paddle.compat.proxy
        entered_both = threading.Barrier(2)
        a_exited = threading.Event()
        state = {}

        def worker_a():
            with paddle.use_compat_guard(silent=True):
                entered_both.wait()
            a_exited.set()

        def worker_b():
            with paddle.use_compat_guard(silent=True):
                entered_both.wait()
                a_exited.wait(timeout=5)
                import torch

                state["b_proxy"] = isinstance(torch, ProxyModule)
                state["finder_present"] = P.TORCH_PROXY_FINDER in sys.meta_path

        ta = threading.Thread(target=worker_a)
        tb = threading.Thread(target=worker_b)
        ta.start()
        tb.start()
        ta.join()
        tb.join()

        self.assertTrue(state["b_proxy"])
        self.assertTrue(state["finder_present"])
        self.assertNotIn(P.TORCH_PROXY_FINDER, sys.meta_path)
        self.assertIs(sys.modules["torch"], real_torch)


if __name__ == "__main__":
    unittest.main()
