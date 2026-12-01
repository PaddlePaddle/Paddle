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
import warnings
from typing import Optional
from unittest import mock
from unittest.mock import MagicMock

import numpy as np

import paddle
from paddle.compat.proxy import create_fake_class, create_fake_function

sys.path.append(str(pathlib.Path(__file__).parent / "fake_modules"))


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
    def test_local_enabled_module(self):
        with self.assertRaises(ModuleNotFoundError):
            import torch_proxy_local_enabled_module

        paddle.enable_compat(scope="torch_proxy_local_enabled_module")
        with self.assertRaises(ModuleNotFoundError):
            import torch  # noqa: F401

        import torch_proxy_local_enabled_module

        torch_proxy_local_enabled_module.use_torch_compat_api()
        paddle.compat.proxy.TORCH_PROXY_FINDER._globally_enabled = False
        paddle.compat.proxy.TORCH_PROXY_FINDER._local_enabled_scope = set()
        paddle.disable_compat()

    def test_local_enabled_package_submodule(self):
        with paddle.use_compat_guard(scope="torch_proxy_local_enabled_package"):
            from torch_proxy_local_enabled_package import submodule

            self.assertIs(submodule.use_torch_compat_api(), paddle.randn)


class TestTorchProxyIdentityAttrs(unittest.TestCase):
    """Type-identity attributes must not leak paddle stand-ins to readers
    outside the proxy scope.

    Third-party libraries (e.g. cuda.tile's C extension) recognize torch by
    reading ``sys.modules['torch'].Tensor``. If that attribute is
    ``paddle.Tensor``, every paddle tensor is mistaken for a torch tensor
    downstream, breaking C-level type-identity checks.
    """

    def setUp(self):
        # Other tests in this file may leave compat enabled (e.g. when an
        # environment with a real torch installed trips their
        # ModuleNotFoundError expectations); start from a clean state.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            paddle.disable_compat()
        sys.modules.pop("torch", None)

    def tearDown(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            paddle.disable_compat()
        sys.modules.pop("torch", None)

    def test_tensor_identity_isolated_from_bystanders(self):
        import importlib.util

        import paddle.compat.proxy as proxy_mod

        paddle.enable_compat(scope="torch_proxy_identity_reader")
        try:
            # Import the scoped reader first: its name matches the enabled
            # scope, so it is loaded by SpecificModuleLoader, whose guard
            # teardown restores the real torch into sys.modules on exit.
            import torch_proxy_identity_reader

            # Install the proxy directly: a scoped module's lazy `import torch`
            # may legitimately resolve to the real torch restored in
            # sys.modules by an earlier test's guard teardown, which would
            # make this test's outcome depend on suite ordering.
            sys.modules.pop("torch", None)
            spec = proxy_mod.TORCH_PROXY_FINDER._find_spec_for_torch_module(
                "torch"
            )
            proxy = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(proxy)
            sys.modules["torch"] = proxy

            # The scoped (marked) module must see paddle.Tensor.
            self.assertIs(
                torch_proxy_identity_reader.read_torch_tensor(), paddle.Tensor
            )
            self.assertIsInstance(proxy, proxy_mod.ProxyModule)
            # 'Tensor' must be served frame-aware, never snapshotted.
            self.assertNotIn("Tensor", proxy.__dict__)

            # Bystander view (this test module is not proxy-scoped): the
            # real torch.Tensor when a real torch is cached, an
            # AttributeError when it is not -- never paddle.Tensor. Both
            # branches are pinned deterministically via patch.dict so that
            # neither depends on whether the environment has a real torch.
            import types

            fake_real_torch = types.ModuleType("torch")
            fake_real_torch.Tensor = type("Tensor", (), {})
            with mock.patch.dict(
                proxy_mod.TORCH_MODULES_CACHE, {"torch": fake_real_torch}
            ):
                self.assertIs(proxy.Tensor, fake_real_torch.Tensor)
            with mock.patch.dict(
                proxy_mod.TORCH_MODULES_CACHE, {}, clear=True
            ):
                with self.assertRaises(AttributeError):
                    _ = proxy.Tensor
                # Scoped readers are unaffected by the empty cache.
                self.assertIs(
                    torch_proxy_identity_reader.read_torch_tensor(),
                    paddle.Tensor,
                )
        finally:
            sys.modules.pop("torch", None)
            paddle.disable_compat()


class TestTorchProxySpecLookupReentrancy(unittest.TestCase):
    """A name in the enabled scope must be resolved by a single lookup.

    ``_find_spec_for_specific_module`` looks up the real spec with
    ``importlib.util.find_spec`` while the proxy is disabled, which is what is
    meant to keep the finder out of its own lookup. That only holds while the
    finder is registered once: ``enable_compat`` appends it to ``sys.meta_path``
    unconditionally, so nested guards leave duplicates behind, while
    ``disable_compat`` drops a single occurrence. With a duplicate left in place
    the lookup re-enters the finder for the very same name and starts over, and
    a name that has no spec at all never converges, so the lookups fan out --
    each one sweeping all of ``sys.modules`` to toggle the proxy.
    """

    PACKAGE = "torch_proxy_local_enabled_package"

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
        # Every registered copy of the finder is asked once and none of them
        # restarts the resolution. Without the reentrancy guard the lookups
        # compound instead: 2 registrations were measured to cost 4 lookups,
        # 3 cost 15 and 4 cost 64.
        self.assertEqual(lookups, registrations)

    def test_existing_submodule_is_looked_up_once_and_still_proxied(self):
        name = f"{self.PACKAGE}.submodule"
        imported = {}

        def importer():
            self._forget_package()
            imported["module"] = importlib.import_module(name)

        try:
            lookups, _ = self._count_lookups(name, importer)
            # The first registration resolves it, so the duplicate is never
            # reached and the module is still loaded through the proxy loader.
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


if __name__ == "__main__":
    unittest.main()
