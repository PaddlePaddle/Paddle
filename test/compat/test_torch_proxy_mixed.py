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
        finder._proxy_table.clear()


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
            # Known gap documented by design: importlib.import_module("torch")
            # and sys.modules["torch"] still return the real torch.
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


if __name__ == "__main__":
    unittest.main()
