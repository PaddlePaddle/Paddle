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

import importlib
import pathlib
import sys
import unittest
from typing import Optional
from unittest.mock import MagicMock

import numpy as np

import paddle
from paddle.compat.proxy import create_fake_class, create_fake_function

sys.path.append(str(pathlib.Path(__file__).parent / "fake_modules"))


def _reset_scoped_torch_proxy():
    finder = paddle.compat.proxy.SCOPED_TORCH_PROXY_FINDER
    while finder in sys.meta_path:
        sys.meta_path.remove(finder)
    with finder._lock:
        finder._scope.clear()
        finder._proxy_table.clear()


def use_torch_inside_inner_function():
    import torch

    return torch.sin(torch.tensor([0.0, 1.0, 2.0])).numpy()


class TestTorchProxy(unittest.TestCase):
    def test_enable_compat(self):
        with self.assertRaises(ModuleNotFoundError):
            import torch

        paddle.enable_compat()
        import torch

        self.assertIs(torch.sin, paddle.sin)

        import torch.nn

        self.assertIs(torch.nn.Conv2d, paddle.nn.Conv2d)

        import torch.nn.functional

        self.assertIs(torch.nn.functional.sigmoid, paddle.nn.functional.sigmoid)

        with self.assertRaises(ModuleNotFoundError):
            import torch.nonexistent_module

        paddle.disable_compat()
        with self.assertRaises(ModuleNotFoundError):
            import torch
        with self.assertRaises(ModuleNotFoundError):
            import torch.nn
        with self.assertRaises(ModuleNotFoundError):
            import torch.nn.functional

    def test_use_compat_guard(self):
        with self.assertRaises(ModuleNotFoundError):
            import torch
        with paddle.use_compat_guard():
            import torch

            self.assertIs(torch.sin, paddle.sin)
        with self.assertRaises(ModuleNotFoundError):
            import torch

        with paddle.use_compat_guard():
            import torch

            self.assertIs(torch.cos, paddle.cos)
            with paddle.use_compat_guard(enable=False):
                with self.assertRaises(ModuleNotFoundError):
                    import torch
                with paddle.use_compat_guard(enable=True):
                    import torch

        with self.assertRaises(ModuleNotFoundError):
            import torch

    @paddle.use_compat_guard()
    def test_use_torch_inside_inner_function(self):
        result = use_torch_inside_inner_function()

        np.testing.assert_allclose(
            result, np.sin([0.0, 1.0, 2.0]), atol=1e-6, rtol=1e-6
        )


class TestTorchProxyBlockedModule(unittest.TestCase):
    def test_blocked_module(self):
        with paddle.use_compat_guard():
            with self.assertRaises(ModuleNotFoundError):
                import torch._dynamo.allow_in_graph  # noqa: F401

            with self.assertRaises(AttributeError):
                import torch_proxy_blocked_module

            paddle.compat.extend_torch_proxy_blocked_modules(
                {"torch_proxy_blocked_module"}
            )
            import torch_proxy_blocked_module

            # Use torch specific function out of execute module stage
            torch_proxy_blocked_module.use_torch_specific_fn()


class TestTorchProxyLocalEnabledModule(unittest.TestCase):
    def tearDown(self):
        _reset_scoped_torch_proxy()

    def test_local_enabled_module(self):
        with self.assertRaises(ModuleNotFoundError):
            import torch_proxy_local_enabled_module

        paddle.enable_compat(scope="torch_proxy_local_enabled_module")
        with self.assertRaises(ModuleNotFoundError):
            import torch  # noqa: F401

        import torch_proxy_local_enabled_module

        torch_proxy_local_enabled_module.use_torch_compat_api()
        _reset_scoped_torch_proxy()
        paddle.compat.proxy.TORCH_PROXY_FINDER._globally_enabled = False
        paddle.compat.proxy.TORCH_PROXY_FINDER._local_enabled_scope = set()
        if paddle.compat.proxy.TORCH_PROXY_FINDER in sys.meta_path:
            paddle.disable_compat()

    def test_local_enabled_package_submodule(self):
        with paddle.use_compat_guard(scope="torch_proxy_local_enabled_package"):
            from torch_proxy_local_enabled_package import submodule

            self.assertIs(submodule.use_torch_compat_api(), paddle.randn)


class TestTorchProxySpecLookupReentrancy(unittest.TestCase):
    """A name in the enabled scope must be resolved by a single lookup."""

    PACKAGE = "torch_proxy_local_enabled_package"

    def tearDown(self):
        _reset_scoped_torch_proxy()
        self._forget_package()

    def _forget_package(self):
        for name in list(sys.modules):
            if name == self.PACKAGE or name.startswith(f"{self.PACKAGE}."):
                del sys.modules[name]

    def _count_lookups(self, name, importer):
        if paddle.compat.proxy._use_legacy_scoped_proxy():
            finder = paddle.compat.proxy.TORCH_PROXY_FINDER
            finder_cls = type(finder)
            original = finder_cls._find_spec_for_specific_module
            lookups = []

            def counting(self_, fullname, *args, **kwargs):
                lookups.append(fullname)
                return original(self_, fullname, *args, **kwargs)

            finder_cls._find_spec_for_specific_module = counting
            try:
                with paddle.use_compat_guard(scope=self.PACKAGE):
                    sys.meta_path.insert(0, finder)
                    registrations = sys.meta_path.count(finder)
                    try:
                        importer()
                    finally:
                        sys.meta_path.remove(finder)
            finally:
                finder_cls._find_spec_for_specific_module = original
            return lookups.count(name), registrations

        finder = paddle.compat.proxy.SCOPED_TORCH_PROXY_FINDER
        original = finder.find_spec
        lookups = []

        def counting(fullname, path, target=None):
            lookups.append(fullname)
            return original(fullname, path, target)

        finder.find_spec = counting
        try:
            with paddle.use_compat_guard(scope=self.PACKAGE):
                # Repeated enable_compat(scope=...) is idempotent: only one
                # scoped finder lives in sys.meta_path, and it only delegates
                # to finders registered after itself so it never re-enters.
                paddle.enable_compat(scope=self.PACKAGE)
                registrations = sys.meta_path.count(finder)
                importer()
        finally:
            finder.find_spec = original
        return lookups.count(name), registrations

    def test_missing_submodule_is_looked_up_once_per_registration(self):
        missing = f"{self.PACKAGE}.no_such_submodule"

        def importer():
            with self.assertRaises(ModuleNotFoundError):
                importlib.import_module(missing)

        lookups, registrations = self._count_lookups(missing, importer)
        self.assertEqual(lookups, registrations)
        if not paddle.compat.proxy._use_legacy_scoped_proxy():
            self.assertEqual(registrations, 1)

    def test_existing_submodule_is_looked_up_once_and_still_proxied(self):
        name = f"{self.PACKAGE}.submodule"
        imported = {}

        def importer():
            self._forget_package()
            imported["module"] = importlib.import_module(name)

        try:
            lookups, _ = self._count_lookups(name, importer)
            self.assertEqual(lookups, 1)
            module = imported["module"]
            self.assertTrue(
                module.__dict__.get(
                    paddle.compat.proxy.MAGIC_ENABLED_MODULE_ATTR
                )
            )
        finally:
            self._forget_package()


class TestTorchProxyUseMockedModule(unittest.TestCase):
    def test_use_mocked_module(self):
        # Define mocked torch before use torch proxy
        mocked_torch = MagicMock()
        sys.modules["torch"] = mocked_torch
        with paddle.use_compat_guard(scope=set()):
            import torch

            # torch proxy should not affect mocked torch,
            # because the `import torch` not under the enabled scope
            self.assertIs(torch, mocked_torch)

        self.assertIs(torch, mocked_torch)


class TestOverrideTorchModule(unittest.TestCase):
    @paddle.use_compat_guard()
    def test_relu(self):
        import torch

        self.assertIs(torch.relu, paddle.nn.functional.relu)

    @paddle.use_compat_guard()
    def test_torch_version_class(self):
        import torch

        self.assertIs(torch.TorchVersion, paddle.PaddleVersion)
        self.assertIsInstance(torch.__version__, paddle.PaddleVersion)

    @paddle.use_compat_guard()
    def test_access_compat_functions_by_getattr(self):
        import torch

        self.assertIs(torch.nn.Unfold, paddle.compat.nn.Unfold)
        self.assertIs(torch.nn.Linear, paddle.compat.nn.Linear)

    @paddle.use_compat_guard()
    def test_access_compat_functions_by_import(self):
        from torch.nn.functional import linear, softmax

        self.assertIs(softmax, paddle.compat.nn.functional.softmax)
        self.assertIs(linear, paddle.compat.nn.functional.linear)

    @paddle.use_compat_guard()
    def test_access_compat_distributed_functions(self):
        import torch.distributed as dist

        self.assertIs(
            dist.all_to_all_single,
            paddle.compat.distributed.all_to_all_single,
        )
        # Non-overridden attributes still come from paddle.distributed.
        self.assertIs(dist.alltoall_single, paddle.distributed.alltoall_single)


class TestFakeInterface(unittest.TestCase):
    def test_fake_interface(self):
        FakeGenerator = create_fake_class(
            "torch.Generator",
            {"manual_seed": create_fake_function("manual_seed")},
        )

        fake_gen = FakeGenerator()
        self.assertTrue(hasattr(fake_gen, "manual_seed"))


class TestDeviceAsTypeHints(unittest.TestCase):
    @paddle.use_compat_guard()
    def test_device_as_type_hints(self):
        import torch

        # TODO: Remove Optional[...] coverage once Python 3.10 support is dropped.
        def fn(x: Optional[torch.device]):  # noqa: UP045
            return x

        self.assertTrue(callable(torch.device))
        self.assertEqual(
            fn.__annotations__["x"],
            Optional[torch.device],  # noqa: UP045
        )
        cpu_device = torch.device("cpu")
        self.assertEqual(str(cpu_device), "cpu")
        self.assertEqual(
            torch.device.is_compiled_with_xpu(),
            paddle.device.is_compiled_with_xpu(),
        )


class TestLexicalScopedTorchProxy(unittest.TestCase):
    """Invariants for the lexically bound scoped proxy."""

    def tearDown(self):
        _reset_scoped_torch_proxy()

    def test_repeated_enable_is_idempotent(self):
        if paddle.compat.proxy._use_legacy_scoped_proxy():
            self.skipTest("Legacy scoped proxy stacks finders")
        finder = paddle.compat.proxy.SCOPED_TORCH_PROXY_FINDER
        paddle.enable_compat(scope={"pkg_a"})
        paddle.enable_compat(scope={"pkg_b"})
        paddle.enable_compat(scope={"pkg_a"})
        self.assertEqual(sys.meta_path.count(finder), 1)
        self.assertNotIn(paddle.compat.proxy.TORCH_PROXY_FINDER, sys.meta_path)
        self.assertEqual(finder.scope, {"pkg_a", "pkg_b"})

    def test_from_torch_import_missing_submodule_raises_import_error(self):
        if paddle.compat.proxy._use_legacy_scoped_proxy():
            self.skipTest("Lexical scoped import invariant")
        finder = paddle.compat.proxy.SCOPED_TORCH_PROXY_FINDER
        paddle.compat.proxy._register_compat_override()
        finder.extend_scope({"fake_scoped_mod"})
        finder._refresh_scoped_builtins()
        g = {
            "__name__": "fake_scoped_mod",
            "__builtins__": finder._scoped_builtins,
            paddle.compat.proxy.MAGIC_ENABLED_MODULE_ATTR: True,
        }
        with self.assertRaises(ImportError):
            exec("from torch import backends", g)

    def test_from_torch_import_missing_submodule_error_is_rewritten(self):
        if paddle.compat.proxy._use_legacy_scoped_proxy():
            self.skipTest("Lexical scoped import invariant")
        finder = paddle.compat.proxy.SCOPED_TORCH_PROXY_FINDER
        paddle.compat.proxy._register_compat_override()
        finder.extend_scope({"fake_scoped_mod"})
        finder._refresh_scoped_builtins()
        g = {
            "__name__": "fake_scoped_mod",
            "__builtins__": finder._scoped_builtins,
            paddle.compat.proxy.MAGIC_ENABLED_MODULE_ATTR: True,
        }

        def fake_build(fullname, table):
            if fullname == "torch.missing_submodule":
                raise ModuleNotFoundError(
                    f"No module named {fullname!r}", name=fullname
                )
            return object()

        with (
            unittest.mock.patch.object(
                finder, "_build_scoped_proxy", fake_build
            ),
            self.assertRaises(ImportError) as cm,
        ):
            exec("from torch import missing_submodule", g)
        self.assertEqual(
            str(cm.exception),
            "cannot import name 'missing_submodule' from 'torch'",
        )

    def test_from_torch_import_propagates_unrelated_missing_dependency(self):
        if paddle.compat.proxy._use_legacy_scoped_proxy():
            self.skipTest("Lexical scoped import invariant")
        finder = paddle.compat.proxy.SCOPED_TORCH_PROXY_FINDER
        paddle.compat.proxy._register_compat_override()
        finder.extend_scope({"fake_scoped_mod"})
        finder._refresh_scoped_builtins()
        g = {
            "__name__": "fake_scoped_mod",
            "__builtins__": finder._scoped_builtins,
            paddle.compat.proxy.MAGIC_ENABLED_MODULE_ATTR: True,
        }

        def fake_build(fullname, table):
            if fullname == "torch.missing_submodule":
                # The paddle module body failed on a dependency unrelated to
                # the requested torch submodule.
                raise ModuleNotFoundError(
                    "No module named 'unrelated_dependency'",
                    name="unrelated_dependency",
                )
            return object()

        with (
            unittest.mock.patch.object(
                finder, "_build_scoped_proxy", fake_build
            ),
            self.assertRaises(ModuleNotFoundError) as cm,
        ):
            exec("from torch import missing_submodule", g)
        self.assertEqual(cm.exception.name, "unrelated_dependency")

    def test_override_generation_sync(self):
        if paddle.compat.proxy._use_legacy_scoped_proxy():
            self.skipTest("Lexical scoped proxy generation invariant")
        P = paddle.compat.proxy
        finder = P.SCOPED_TORCH_PROXY_FINDER
        P._register_compat_override()
        finder.extend_scope({"gen_pkg"})
        finder._refresh_scoped_builtins()
        g_a = {
            "__name__": "gen_pkg.a",
            "__builtins__": finder._scoped_builtins,
            P.MAGIC_ENABLED_MODULE_ATTR: True,
        }
        exec("import torch", g_a)
        sentinel = object()
        key = "torch._test_lexical_override_sentinel"
        try:
            P._extend_torch_proxy_overrides(
                {key: P.RawOverriddenAttribute(sentinel)}
            )
            g_b = {
                "__name__": "gen_pkg.b",
                "__builtins__": finder._scoped_builtins,
                P.MAGIC_ENABLED_MODULE_ATTR: True,
            }
            exec("import torch", g_b)
            self.assertIs(
                g_b["torch"]._test_lexical_override_sentinel, sentinel
            )
            self.assertIsNot(g_a["torch"], g_b["torch"])
        finally:
            P.GLOBAL_OVERRIDES.pop(key, None)
            finder.drop_proxy_table()

    def test_disable_compat_keeps_scope_persistent(self):
        if paddle.compat.proxy._use_legacy_scoped_proxy():
            self.skipTest("Lexical scope persistence invariant")
        finder = paddle.compat.proxy.SCOPED_TORCH_PROXY_FINDER
        paddle.enable_compat(scope={"persistent_pkg"})
        paddle.enable_compat()
        paddle.disable_compat()
        self.assertNotIn(paddle.compat.proxy.TORCH_PROXY_FINDER, sys.meta_path)
        self.assertIn(finder, sys.meta_path)
        self.assertIn("persistent_pkg", finder.scope)


if __name__ == "__main__":
    unittest.main()
