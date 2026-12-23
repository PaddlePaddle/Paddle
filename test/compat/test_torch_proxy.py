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
import os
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
        finder._scope = frozenset()
        finder._scoped_extension_paths.clear()
        finder.drop_proxy_table()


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


@unittest.mock.patch.dict(
    os.environ, {"PADDLE_COMPAT_LEGACY_SCOPED_PROXY": "1"}
)
class TestTorchProxySpecLookupReentrancy(unittest.TestCase):
    """A name in the enabled scope must be resolved by a single lookup."""

    PACKAGE = "torch_proxy_local_enabled_package"

    def tearDown(self):
        self._forget_package()

    def _forget_package(self):
        for name in list(sys.modules):
            if name == self.PACKAGE or name.startswith(f"{self.PACKAGE}."):
                del sys.modules[name]

    def _count_lookups(self, name, importer):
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
                # The duplicate registration nested guards leave behind. Without
                # it, disabling the proxy really does take the finder out of the
                # lookup and nothing can fan out.
                sys.meta_path.insert(0, finder)
                registrations = sys.meta_path.count(finder)
                try:
                    importer()
                finally:
                    sys.meta_path.remove(finder)
        finally:
            finder_cls._find_spec_for_specific_module = original
        return lookups.count(name), registrations

    def test_missing_submodule_is_looked_up_once_per_registration(self):
        missing = f"{self.PACKAGE}.no_such_submodule"

        def importer():
            with self.assertRaises(ModuleNotFoundError):
                importlib.import_module(missing)

        lookups, registrations = self._count_lookups(missing, importer)
        self.assertEqual(lookups, registrations)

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

    def setUp(self):
        if paddle.compat.proxy._use_legacy_scoped_proxy():
            self.skipTest("Lexical scoped proxy invariant")

    def tearDown(self):
        _reset_scoped_torch_proxy()

    def _make_scoped_globals(self, name="fake_scoped_mod", scope=None, **extra):
        P = paddle.compat.proxy
        finder = P.SCOPED_TORCH_PROXY_FINDER
        P._register_compat_override()
        finder.extend_scope({scope or name})
        finder._refresh_scoped_builtins()
        return {
            "__name__": name,
            "__builtins__": finder._scoped_builtins,
            **extra,
        }

    # Repeated enable_compat(scope=...) is idempotent with one scoped finder,
    # and global disable_compat() keeps lexical scopes intact.
    def test_enable_and_disable_compat_lifecycle(self):
        P = paddle.compat.proxy
        finder = P.SCOPED_TORCH_PROXY_FINDER
        paddle.enable_compat(scope={"pkg_a"})
        paddle.enable_compat(scope={"pkg_b"})
        paddle.enable_compat(scope={"pkg_a"})
        self.assertEqual(sys.meta_path.count(finder), 1)
        self.assertNotIn(P.TORCH_PROXY_FINDER, sys.meta_path)
        self.assertEqual(finder.scope, {"pkg_a", "pkg_b"})

        paddle.enable_compat()
        paddle.disable_compat()
        self.assertNotIn(P.TORCH_PROXY_FINDER, sys.meta_path)
        self.assertIn(finder, sys.meta_path)
        self.assertEqual(finder.scope, {"pkg_a", "pkg_b"})

    # Verify missing-submodule ImportError raising, error rewriting, and
    # propagation of unrelated ModuleNotFoundError during `from torch import`.
    def test_from_torch_import_missing_submodule_errors(self):
        finder = paddle.compat.proxy.SCOPED_TORCH_PROXY_FINDER
        g = self._make_scoped_globals()

        # 1. Missing paddle counterpart (`backends`) raises ImportError.
        with self.assertRaises(ImportError):
            exec("from torch import backends", g)

        # 2. ModuleNotFoundError for the requested submodule is rewritten.
        def fake_build_missing(fullname, table):
            if fullname == "torch.missing_submodule":
                raise ModuleNotFoundError(
                    f"No module named {fullname!r}", name=fullname
                )
            return object()

        with (
            unittest.mock.patch.object(
                finder, "_build_scoped_proxy", fake_build_missing
            ),
            self.assertRaises(ImportError) as cm,
        ):
            exec("from torch import missing_submodule", g)
        self.assertEqual(
            str(cm.exception),
            "cannot import name 'missing_submodule' from 'torch'",
        )

        # 3. Unrelated ModuleNotFoundError inside paddle propagates as-is.
        def fake_build_unrelated(fullname, table):
            if fullname == "torch.missing_submodule":
                raise ModuleNotFoundError(
                    "No module named 'unrelated_dependency'",
                    name="unrelated_dependency",
                )
            return object()

        with (
            unittest.mock.patch.object(
                finder, "_build_scoped_proxy", fake_build_unrelated
            ),
            self.assertRaises(ModuleNotFoundError) as cm,
        ):
            exec("from torch import missing_submodule", g)
        self.assertEqual(cm.exception.name, "unrelated_dependency")

    # Updating GLOBAL_OVERRIDES invalidates cached scoped proxies so later
    # imports pick up the new override while earlier bindings stay unchanged.
    def test_override_generation_sync(self):
        P = paddle.compat.proxy
        finder = P.SCOPED_TORCH_PROXY_FINDER
        g_a = self._make_scoped_globals("gen_pkg.a", scope="gen_pkg")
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
            }
            exec("import torch", g_b)
            self.assertIs(
                g_b["torch"]._test_lexical_override_sentinel, sentinel
            )
            self.assertIsNot(g_a["torch"], g_b["torch"])
        finally:
            P.GLOBAL_OVERRIDES.pop(key, None)
            finder.drop_proxy_table()

    # Verify dotted, from, and star torch imports resolve through scoped
    # proxies (overridden and pass-through) without touching sys.modules.
    def test_import_forms_resolve_proxies(self):
        P = paddle.compat.proxy
        g = self._make_scoped_globals()
        exec(
            "import torch.nn.functional as F\n"
            "import torch.nn.functional\n"
            "from torch.nn import functional as nn_f\n"
            "from torch.nn.functional import linear, relu, softmax\n",
            g,
        )
        self.assertIsInstance(g["torch"], P.ProxyModule)
        self.assertIsInstance(g["F"], P.ProxyModule)
        self.assertIs(g["torch"].nn.functional, g["F"])
        self.assertIs(g["F"].softmax, paddle.compat.nn.functional.softmax)
        self.assertIs(g["F"].sigmoid, paddle.nn.functional.sigmoid)
        self.assertIsInstance(g["nn_f"], P.ProxyModule)
        self.assertIs(g["nn_f"].softmax, paddle.compat.nn.functional.softmax)
        self.assertIs(g["linear"], paddle.compat.nn.functional.linear)
        self.assertIs(g["softmax"], paddle.compat.nn.functional.softmax)
        self.assertIs(g["relu"], paddle.nn.functional.relu)

        g_star = self._make_scoped_globals()
        exec("from torch import *", g_star)
        self.assertIs(g_star["sin"], paddle.sin)
        self.assertNotIsInstance(sys.modules.get("torch"), P.ProxyModule)

    # Non-torch and relative imports (including `from .torch import ...`)
    # bypass the proxy and delegate to builtins.__import__.
    def test_non_torch_and_relative_imports_delegate_to_builtins(self):
        import math
        import types

        fake_pkg = types.ModuleType("fake_rel_pkg")
        fake_pkg.__path__ = []
        fake_sibling = types.ModuleType("fake_rel_pkg.torch")
        marker = object()
        fake_sibling.marker = marker

        sys.modules["fake_rel_pkg"] = fake_pkg
        sys.modules["fake_rel_pkg.torch"] = fake_sibling
        try:
            g = self._make_scoped_globals(
                "fake_rel_pkg.mod",
                scope="fake_rel_pkg",
                __package__="fake_rel_pkg",
            )
            exec(
                "import math\n"
                "from . import torch as rel_torch\n"
                "from .torch import marker\n",
                g,
            )
            self.assertIs(g["math"], math)
            self.assertIs(g["rel_torch"], fake_sibling)
            self.assertIs(g["marker"], marker)
        finally:
            sys.modules.pop("fake_rel_pkg.torch", None)
            sys.modules.pop("fake_rel_pkg", None)

    # In find_spec, a blocked consumer submodule is not wrapped even when its
    # parent is in scope, and a missing submodule raises ModuleNotFoundError.
    def test_find_spec_blocked_consumer_and_missing_submodule(self):
        P = paddle.compat.proxy
        finder = P.SCOPED_TORCH_PROXY_FINDER
        pkg_name = "torch_proxy_local_enabled_package"
        sub_name = f"{pkg_name}.submodule"
        blocked_modules = set(P.TORCH_PROXY_BLOCKED_MODULES)

        def _forget():
            for name in list(sys.modules):
                if name == pkg_name or name.startswith(f"{pkg_name}."):
                    del sys.modules[name]

        _forget()
        try:
            paddle.enable_compat(
                scope={pkg_name},
                blocked_modules={sub_name},
            )
            # 1. Blocked consumer submodule stays unwrapped in parent scope.
            pkg = importlib.import_module(pkg_name)
            sub = sys.modules[sub_name]
            self.assertIs(pkg.__builtins__, finder._scoped_builtins)
            self.assertIsNot(sub.__builtins__, finder._scoped_builtins)
            self.assertNotIn(P.MAGIC_ENABLED_MODULE_ATTR, sub.__dict__)

            # 2. Missing submodule in scope raises ModuleNotFoundError.
            with self.assertRaises(ModuleNotFoundError):
                importlib.import_module(f"{pkg_name}.no_such_submodule")
        finally:
            _forget()
            P.TORCH_PROXY_BLOCKED_MODULES.clear()
            P.TORCH_PROXY_BLOCKED_MODULES.update(blocked_modules)

    def test_scoped_sys_modules_reads_and_lazy_proxy(self):
        P = paddle.compat.proxy
        g = self._make_scoped_globals()
        exec(
            "import sys, types\n"
            "from sys import modules as imported_modules\n"
            "m_get = sys.modules.get('torch')\n"
            "has_torch = 'torch' in sys.modules\n"
            "m_idx = sys.modules['torch']\n"
            "m_nn = sys.modules.get('torch.nn')\n"
            "m_missing = sys.modules.get('torch.no_such_submodule')\n"
            "has_missing = 'torch.no_such_submodule' in sys.modules\n"
            "is_dict = isinstance(sys.modules, dict)\n"
            "is_truthy = bool(sys.modules)\n"
            "is_module = isinstance(sys, types.ModuleType)\n"
            "same_modules = sys.modules is imported_modules\n"
            "sys_ver = sys.version\n"
            "snap = sys.modules.copy()\n"
            "has_in_keys = 'torch' in list(sys.modules.keys())\n"
            "has_sys_self = sys.modules.get('sys') is not None\n",
            g,
        )
        self.assertIsInstance(g["m_get"], P.ProxyModule)
        self.assertTrue(g["has_torch"])
        self.assertIs(g["m_idx"], g["m_get"])
        self.assertIs(g["m_idx"].sin, paddle.sin)
        self.assertIsInstance(g["m_nn"], P.ProxyModule)
        self.assertIsNone(g["m_missing"])
        self.assertFalse(g["has_missing"])
        self.assertTrue(g["is_dict"])
        self.assertTrue(g["is_truthy"])
        self.assertTrue(g["is_module"])
        self.assertTrue(g["same_modules"])
        self.assertEqual(g["sys_ver"], sys.version)
        self.assertIs(g["snap"]["torch"], g["m_get"])
        self.assertTrue(g["has_in_keys"])
        self.assertTrue(g["has_sys_self"])
        self.assertNotIsInstance(sys.modules.get("torch"), P.ProxyModule)

        with self.assertRaises(KeyError):
            exec("import sys; _ = sys.modules['torch.no_such_submodule']", g)

    def test_scoped_sys_modules_ignores_global_none_sentinel(self):
        P = paddle.compat.proxy
        g = self._make_scoped_globals()
        had_torch = "torch" in sys.modules
        prev_torch = sys.modules.get("torch")
        sys.modules["torch"] = None
        try:
            exec(
                "import sys, importlib\n"
                "m = sys.modules.get('torch')\n"
                "present = 'torch' in sys.modules\n"
                "spec = importlib.util.find_spec('torch')\n",
                g,
            )
            self.assertIsInstance(g["m"], P.ProxyModule)
            self.assertTrue(g["present"])
            self.assertIsNotNone(g["spec"])
            self.assertEqual(g["spec"].name, "torch")
            # Out-of-scope global sentinel remains untouched.
            self.assertIn("torch", sys.modules)
            self.assertIsNone(sys.modules["torch"])
        finally:
            if had_torch:
                sys.modules["torch"] = prev_torch
            else:
                sys.modules.pop("torch", None)

    def test_scoped_sys_modules_write_and_delete_isolation(self):
        P = paddle.compat.proxy
        g = self._make_scoped_globals()
        sentinel = object()
        g["sentinel"] = sentinel
        exec(
            "import sys, importlib\n"
            "old = sys.modules.get('torch')\n"
            "sys.modules['torch'] = sentinel\n"
            "overridden_sys = sys.modules['torch']\n"
            "overridden_imp = importlib.import_module('torch')\n"
            "sys.modules['torch'] = old\n"
            "restored = sys.modules['torch']\n"
            "del sys.modules['torch']\n"
            "after_del_in = 'torch' in sys.modules\n"
            "after_del_get = sys.modules.get('torch')\n"
            "pop_default = sys.modules.pop('torch', 'fallback')\n"
            "import torch\n"
            "after_reimport = sys.modules.get('torch')\n"
            "popped = sys.modules.pop('torch')\n"
            "after_pop_in = 'torch' in sys.modules\n",
            g,
        )
        self.assertIsInstance(g["old"], P.ProxyModule)
        self.assertIs(g["overridden_sys"], sentinel)
        self.assertIs(g["overridden_imp"], sentinel)
        self.assertIs(g["restored"], g["old"])
        self.assertFalse(g["after_del_in"])
        self.assertIsNone(g["after_del_get"])
        self.assertEqual(g["pop_default"], "fallback")
        self.assertIsInstance(g["after_reimport"], P.ProxyModule)
        self.assertIs(g["popped"], g["after_reimport"])
        self.assertFalse(g["after_pop_in"])
        self.assertNotIn("torch", sys.modules)

    def test_scoped_importlib_and_find_spec(self):
        import importlib.machinery as real_machinery
        import importlib.util as real_util

        P = paddle.compat.proxy
        g = self._make_scoped_globals()
        exec(
            "import importlib\n"
            "spec_without_util_import = importlib.util.find_spec('torch')\n"
            "import importlib.metadata\n"
            "spec_after_metadata = importlib.util.find_spec('torch')\n"
            "import importlib.machinery\n"
            "spec_after_machinery = importlib.util.find_spec('torch.nn')\n"
            "ext_loader = importlib.machinery.ExtensionFileLoader\n"
            "spec_missing = importlib.util.find_spec('torch.no_such_sub')\n"
            "import importlib.util as ilu\n"
            "spec_alias = ilu.find_spec('torch')\n"
            "from importlib.util import find_spec, spec_from_file_location\n"
            "spec_from = find_spec('torch')\n"
            "from importlib import import_module\n"
            "mod_torch = import_module('torch')\n"
            "mod_nn = importlib.import_module('torch.nn')\n"
            "sys_mod = importlib.import_module('sys')\n"
            "mod_sys_torch = sys_mod.modules.get('torch')\n",
            g,
        )
        self.assertIsNotNone(g["spec_without_util_import"])
        self.assertEqual(g["spec_without_util_import"].name, "torch")
        self.assertIsNotNone(g["spec_after_metadata"])
        self.assertIsNotNone(g["spec_after_machinery"])
        self.assertEqual(g["spec_after_machinery"].name, "torch.nn")
        self.assertIs(g["ext_loader"], real_machinery.ExtensionFileLoader)
        self.assertIsNone(g["spec_missing"])
        self.assertIsNotNone(g["spec_alias"])
        self.assertIsNotNone(g["spec_from"])
        self.assertIs(
            g["spec_from_file_location"], real_util.spec_from_file_location
        )
        self.assertIsInstance(g["mod_torch"], P.ProxyModule)
        self.assertIsInstance(g["mod_nn"], P.ProxyModule)
        self.assertIs(g["mod_sys_torch"], g["mod_torch"])
        self.assertNotIsInstance(sys.modules.get("torch"), P.ProxyModule)

    def test_triton_driver_pattern_and_concurrent_use_compat_guard(self):
        import threading
        import warnings

        P = paddle.compat.proxy
        g = self._make_scoped_globals()
        # Simulate Triton 3.8 CudaDriver check inside an in-scope module
        # while an out-of-scope thread inspects global sys.modules.
        exec(
            "import sys\n"
            "def detect_torch():\n"
            "    return sys.modules.get('torch')\n",
            g,
        )
        results = {}
        barrier = threading.Barrier(2)

        def in_scope_worker():
            barrier.wait()
            results["in_scope"] = g["detect_torch"]()

        def out_of_scope_worker():
            barrier.wait()
            results["out_of_scope"] = sys.modules.get("torch")

        t_in = threading.Thread(target=in_scope_worker)
        t_out = threading.Thread(target=out_of_scope_worker)
        t_in.start()
        t_out.start()
        t_in.join()
        t_out.join()

        self.assertIsInstance(results["in_scope"], P.ProxyModule)
        self.assertIsNone(results["out_of_scope"])

        # Concurrent global use_compat_guard threads: Thread A exits before
        # Thread B, yet compat stays active until Thread B also exits, and a
        # UserWarning is emitted on concurrent entry.
        entered_both = threading.Barrier(2)
        a_exited = threading.Event()
        guard_results = {}

        def guard_thread_a():
            with paddle.use_compat_guard():
                entered_both.wait()
            a_exited.set()

        def guard_thread_b():
            with paddle.use_compat_guard():
                entered_both.wait()
                a_exited.wait(timeout=5)
                guard_results["b_still_active"] = (
                    P.TORCH_PROXY_FINDER in sys.meta_path
                )
                import torch

                guard_results["b_torch_is_proxy"] = isinstance(
                    torch, P.ProxyModule
                )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ta = threading.Thread(target=guard_thread_a)
            tb = threading.Thread(target=guard_thread_b)
            ta.start()
            tb.start()
            ta.join()
            tb.join()

        guard_warnings = [
            str(w.message)
            for w in caught
            if issubclass(w.category, UserWarning)
        ]
        self.assertTrue(guard_results["b_still_active"])
        self.assertTrue(guard_results["b_torch_is_proxy"])
        self.assertTrue(
            any("concurrent threads" in msg for msg in guard_warnings),
            f"Expected concurrent thread warning, got {guard_warnings}",
        )
        self.assertNotIn(P.TORCH_PROXY_FINDER, sys.meta_path)
        self.assertNotIsInstance(sys.modules.get("torch"), P.ProxyModule)


if __name__ == "__main__":
    unittest.main()
