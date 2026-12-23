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

import importlib
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import types
import unittest
from unittest import mock

import paddle
from paddle.compat.proxy import ProxyModule
from paddle.utils.cpp_extension import extension_utils


def _reset_scoped_torch_proxy():
    finder = paddle.compat.proxy.SCOPED_TORCH_PROXY_FINDER
    while finder in sys.meta_path:
        sys.meta_path.remove(finder)
    with finder._lock:
        finder._scope = frozenset()
        finder._scoped_extension_paths.clear()
        finder.drop_proxy_table()


class TestScopedCImportDispatch(unittest.TestCase):
    """Unit tests for ``paddle.compat.proxy._scoped_c_import``."""

    def setUp(self):
        if paddle.compat.proxy._use_legacy_scoped_proxy():
            self.skipTest("Lexical scoped proxy invariant")
        _reset_scoped_torch_proxy()

    def tearDown(self):
        _reset_scoped_torch_proxy()

    def test_non_torch_relative_and_disabled_return_none(self):
        P = paddle.compat.proxy
        self.assertIsNone(P._scoped_c_import("torch", return_leaf=True))

        paddle.enable_compat(scope={"fake_c_pkg"})
        self.assertIsNone(P._scoped_c_import("math", return_leaf=True))
        self.assertIsNone(
            P._scoped_c_import("torch", level=1, return_leaf=True)
        )
        # Out-of-scope caller gets None (fallback to __real_PyImport_*).
        self.assertIsNone(
            P._scoped_c_import(
                "torch",
                caller_path="/nonexistent/out_of_scope.so",
                return_leaf=True,
            )
        )

    def test_lexical_caller_path_dispatch_and_return_forms(self):
        P = paddle.compat.proxy
        finder = P.SCOPED_TORCH_PROXY_FINDER
        paddle.enable_compat(scope={"fake_c_pkg"})
        fake_so = "/tmp/fake_scoped_c_ext_for_unit_test.so"
        finder._record_scoped_origin(fake_so)

        # return_leaf=True matches PyImport_ImportModule / PyImport_Import.
        m_root = P._scoped_c_import(
            "torch", caller_path=fake_so, return_leaf=True
        )
        m_nn = P._scoped_c_import(
            "torch.nn", caller_path=fake_so, return_leaf=True
        )
        self.assertIsInstance(m_root, ProxyModule)
        self.assertIsInstance(m_nn, ProxyModule)
        self.assertEqual(m_root.__name__, "torch")
        self.assertEqual(m_nn.__name__, "torch.nn")

        # return_leaf=False matches PyImport_ImportModuleLevel[Object].
        level_root = P._scoped_c_import(
            "torch.nn", fromlist=None, caller_path=fake_so, return_leaf=False
        )
        self.assertIs(level_root, m_root)

        level_leaf = P._scoped_c_import(
            "torch.nn",
            fromlist=("functional",),
            caller_path=fake_so,
            return_leaf=False,
        )
        self.assertIs(level_leaf, m_nn)
        self.assertIsInstance(level_leaf.functional, ProxyModule)

        # Blocked torch submodule falls back to __real_PyImport_*.
        blocked_backup = set(P.TORCH_PROXY_BLOCKED_MODULES)
        try:
            paddle.compat.extend_torch_proxy_blocked_modules({"torch._dynamo"})
            self.assertIsNone(
                P._scoped_c_import(
                    "torch._dynamo", caller_path=fake_so, return_leaf=True
                )
            )
        finally:
            P.TORCH_PROXY_BLOCKED_MODULES.clear()
            P.TORCH_PROXY_BLOCKED_MODULES.update(blocked_backup)

        # Global sys.modules["torch"] = None sentinel does not break C proxy.
        had_torch = "torch" in sys.modules
        prev_torch = sys.modules.get("torch")
        sys.modules["torch"] = None
        try:
            m_after_none = P._scoped_c_import(
                "torch", caller_path=fake_so, return_leaf=True
            )
            self.assertIs(m_after_none, m_root)
            self.assertIsNone(sys.modules["torch"])
        finally:
            if had_torch:
                sys.modules["torch"] = prev_torch
            else:
                sys.modules.pop("torch", None)

    def test_globals_active_loading_and_call_stack_matching(self):
        P = paddle.compat.proxy
        finder = P.SCOPED_TORCH_PROXY_FINDER
        paddle.enable_compat(scope={"fake_c_pkg"})

        # 1. globals dict marked in-scope (e.g. Cython module globals).
        scoped_g = {
            "__name__": "fake_c_pkg.sub",
            P.MAGIC_ENABLED_MODULE_ATTR: True,
        }
        self.assertIsInstance(
            P._scoped_c_import(
                "torch", globals_dict=scoped_g, return_leaf=True
            ),
            ProxyModule,
        )

        # Blocked globals module falls back even if name matches parent scope.
        blocked_backup = set(P.TORCH_PROXY_BLOCKED_MODULES)
        try:
            paddle.compat.extend_torch_proxy_blocked_modules(
                {"fake_c_pkg.blocked_sub"}
            )
            blocked_g = {"__name__": "fake_c_pkg.blocked_sub"}
            self.assertIsNone(
                P._scoped_c_import(
                    "torch", globals_dict=blocked_g, return_leaf=True
                )
            )
        finally:
            P.TORCH_PROXY_BLOCKED_MODULES.clear()
            P.TORCH_PROXY_BLOCKED_MODULES.update(blocked_backup)

        # 2. Thread-local active-loading stack (PyInit_* inside create_module).
        stack = finder._active_loading_stack()
        stack.append("fake_c_pkg")
        try:
            self.assertIsInstance(
                P._scoped_c_import("torch", return_leaf=True), ProxyModule
            )
        finally:
            stack.pop()

        # 3. Runtime call from an in-scope Python frame into a helper .so.
        g = {
            "__name__": "fake_c_pkg.runtime_caller",
            "__builtins__": finder._scoped_builtins,
            P.MAGIC_ENABLED_MODULE_ATTR: True,
            "_c_import": P._scoped_c_import,
        }
        exec("res = _c_import('torch', return_leaf=True)", g)
        self.assertIsInstance(g["res"], ProxyModule)


class TestCppExtensionPyImportWrapInjection(unittest.TestCase):
    """Unit tests for ``extension_utils`` source and linker flag injection."""

    def test_ensure_source_writes_and_preserves_mtime(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p1 = extension_utils._ensure_compat_pyimport_wrap_source(tmpdir)
            self.assertTrue(os.path.isfile(p1))
            with open(p1, encoding="utf-8") as f:
                content = f.read()
            for sym in extension_utils._COMPAT_PYIMPORT_WRAP_SYMBOLS:
                self.assertIn(f"__wrap_{sym}", content)
                self.assertIn(f"__real_{sym}", content)
            self.assertIn('visibility("hidden")', content)

            mtime1 = os.stat(p1).st_mtime_ns
            p2 = extension_utils._ensure_compat_pyimport_wrap_source(tmpdir)
            self.assertEqual(p1, p2)
            self.assertEqual(os.stat(p2).st_mtime_ns, mtime1)

    def test_inject_on_linux_idempotent_and_env_switch(self):
        class _DummyExt:
            def __init__(self):
                self.name = "dummy_ext"
                self.sources = ("dummy.cc",)
                self.extra_link_args = None

        with tempfile.TemporaryDirectory() as tmpdir:
            ext = _DummyExt()
            with (
                mock.patch.object(extension_utils, "OS_NAME", "linux"),
                mock.patch.dict(os.environ, {}, clear=False),
            ):
                os.environ.pop("PADDLE_COMPAT_DISABLE_C_IMPORT_WRAP", None)
                self.assertTrue(
                    extension_utils._inject_compat_pyimport_wrap(ext, tmpdir)
                )
                src_count = len(ext.sources)
                link_count = len(ext.extra_link_args)
                self.assertEqual(src_count, 2)
                self.assertTrue(
                    ext.sources[-1].endswith(
                        extension_utils._COMPAT_PYIMPORT_WRAP_FILENAME
                    )
                )
                wrap_flags = (
                    extension_utils._get_compat_pyimport_wrap_link_args()
                )
                for flag in wrap_flags:
                    self.assertIn(flag, ext.extra_link_args)

                # Second call must be idempotent.
                self.assertTrue(
                    extension_utils._inject_compat_pyimport_wrap(ext, tmpdir)
                )
                self.assertEqual(len(ext.sources), src_count)
                self.assertEqual(len(ext.extra_link_args), link_count)

            # Disabled via env var.
            ext_disabled = _DummyExt()
            with (
                mock.patch.object(extension_utils, "OS_NAME", "linux"),
                mock.patch.dict(
                    os.environ,
                    {"PADDLE_COMPAT_DISABLE_C_IMPORT_WRAP": "1"},
                    clear=False,
                ),
            ):
                self.assertFalse(
                    extension_utils._inject_compat_pyimport_wrap(
                        ext_disabled, tmpdir
                    )
                )
                self.assertEqual(len(ext_disabled.sources), 1)
                self.assertIsNone(ext_disabled.extra_link_args)

            # Skipped on non-Linux platforms.
            for platform_name in ("darwin", "win32"):
                ext_nonlinux = _DummyExt()
                with mock.patch.object(
                    extension_utils, "OS_NAME", platform_name
                ):
                    self.assertFalse(
                        extension_utils._inject_compat_pyimport_wrap(
                            ext_nonlinux, tmpdir
                        )
                    )
                    self.assertEqual(len(ext_nonlinux.sources), 1)


def _find_linux_cxx_compiler():
    if not sys.platform.startswith("linux"):
        return None
    include_dir = sysconfig.get_path("include")
    if not include_dir or not os.path.isfile(
        os.path.join(include_dir, "Python.h")
    ):
        return None
    for candidate in (
        os.environ.get("CXX"),
        "g++",
        "c++",
        "clang++",
    ):
        if candidate and shutil.which(candidate):
            return candidate
    return None


_TEST_EXT_CPP = r"""
#include <Python.h>

static PyObject* g_init_torch = nullptr;

static PyObject* fn_import_torch(PyObject* self, PyObject* args) {
  (void)self;
  (void)args;
  return PyImport_ImportModule("torch");
}

static PyObject* fn_import_torch_nn(PyObject* self, PyObject* args) {
  (void)self;
  (void)args;
  return PyImport_ImportModule("torch.nn");
}

static PyObject* fn_import_torch_via_import(PyObject* self, PyObject* args) {
  (void)self;
  (void)args;
  PyObject* name = PyUnicode_FromString("torch");
  if (name == nullptr) return nullptr;
  PyObject* mod = PyImport_Import(name);
  Py_DECREF(name);
  return mod;
}

static PyObject* fn_import_torch_level_root(PyObject* self, PyObject* args) {
  (void)self;
  (void)args;
  PyObject* name = PyUnicode_FromString("torch.nn");
  if (name == nullptr) return nullptr;
  PyObject* mod =
      PyImport_ImportModuleLevelObject(name, nullptr, nullptr, nullptr, 0);
  Py_DECREF(name);
  return mod;
}

static PyObject* fn_import_torch_level_fromlist(PyObject* self,
                                                PyObject* args) {
  (void)self;
  (void)args;
  PyObject* name = PyUnicode_FromString("torch.nn");
  PyObject* fromlist = Py_BuildValue("(s)", "functional");
  if (name == nullptr || fromlist == nullptr) {
    Py_XDECREF(name);
    Py_XDECREF(fromlist);
    return nullptr;
  }
  PyObject* mod =
      PyImport_ImportModuleLevelObject(name, nullptr, nullptr, fromlist, 0);
  Py_DECREF(name);
  Py_DECREF(fromlist);
  return mod;
}

static PyObject* fn_import_torch_dynamo(PyObject* self, PyObject* args) {
  (void)self;
  (void)args;
  return PyImport_ImportModule("torch._dynamo");
}

static PyObject* fn_import_math(PyObject* self, PyObject* args) {
  (void)self;
  (void)args;
  return PyImport_ImportModule("math");
}

static PyMethodDef kMethods[] = {
    {"import_torch", fn_import_torch, METH_NOARGS, nullptr},
    {"import_torch_nn", fn_import_torch_nn, METH_NOARGS, nullptr},
    {"import_torch_via_import", fn_import_torch_via_import, METH_NOARGS,
     nullptr},
    {"import_torch_level_root", fn_import_torch_level_root, METH_NOARGS,
     nullptr},
    {"import_torch_level_fromlist", fn_import_torch_level_fromlist, METH_NOARGS,
     nullptr},
    {"import_torch_dynamo", fn_import_torch_dynamo, METH_NOARGS, nullptr},
    {"import_math", fn_import_math, METH_NOARGS, nullptr},
    {nullptr, nullptr, 0, nullptr},
};

static struct PyModuleDef kModuleDef = {
    PyModuleDef_HEAD_INIT,
    EXT_MOD_NAME_STR,
    nullptr,
    -1,
    kMethods,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

PyMODINIT_FUNC EXT_INIT_FN_NAME(void) {
  PyObject* m = PyModule_Create(&kModuleDef);
  if (m == nullptr) return nullptr;
  g_init_torch = PyImport_ImportModule("torch");
  if (g_init_torch == nullptr) {
    Py_DECREF(m);
    return nullptr;
  }
  if (PyModule_AddObject(m, "init_torch", g_init_torch) < 0) {
    Py_DECREF(g_init_torch);
    Py_DECREF(m);
    return nullptr;
  }
  return m;
}
"""


class TestCppExtensionPyImportWrapCompiled(unittest.TestCase):
    """End-to-end Linux compiled C++ test for ``--wrap=PyImport_*``."""

    def setUp(self):
        if paddle.compat.proxy._use_legacy_scoped_proxy():
            self.skipTest("Lexical scoped proxy invariant")
        self.cxx = _find_linux_cxx_compiler()
        if self.cxx is None:
            self.skipTest("Linux C++ compiler or Python.h unavailable")
        _reset_scoped_torch_proxy()

    def tearDown(self):
        _reset_scoped_torch_proxy()

    def _build_wrapped_ext(self, build_dir: str, mod_name: str) -> str:
        ext_src = os.path.join(build_dir, f"{mod_name}.cc")
        with open(ext_src, "w", encoding="utf-8") as f:
            f.write(_TEST_EXT_CPP)
        wrap_src = extension_utils._ensure_compat_pyimport_wrap_source(
            build_dir
        )
        ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
        so_path = os.path.join(build_dir, f"{mod_name}{ext_suffix}")
        include_dir = sysconfig.get_path("include")
        cmd = [
            self.cxx,
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            f"-I{include_dir}",
            f'-DEXT_MOD_NAME_STR="{mod_name}"',
            f"-DEXT_INIT_FN_NAME=PyInit_{mod_name}",
            ext_src,
            wrap_src,
            "-o",
            so_path,
            *extension_utils._get_compat_pyimport_wrap_link_args(),
        ]
        subprocess.run(cmd, check=True)
        return so_path

    def test_compiled_wrapped_extensions_scoped_vs_unscoped(self):
        import math

        P = paddle.compat.proxy
        scoped_name = "_paddle_test_scoped_c_wrap_ext"
        unscoped_name = "_paddle_test_unscoped_c_wrap_ext"

        # Install synthetic real torch modules to verify zero global pollution.
        saved_torch = {
            k: sys.modules[k]
            for k in list(sys.modules)
            if k == "torch" or k.startswith("torch.")
        }
        fake_real_torch = types.ModuleType("torch")
        fake_real_torch.__path__ = []
        fake_real_dynamo = types.ModuleType("torch._dynamo")
        fake_real_torch._dynamo = fake_real_dynamo
        sys.modules["torch"] = fake_real_torch
        sys.modules["torch._dynamo"] = fake_real_dynamo

        blocked_backup = set(P.TORCH_PROXY_BLOCKED_MODULES)
        with tempfile.TemporaryDirectory() as tmpdir:
            self._build_wrapped_ext(tmpdir, scoped_name)
            self._build_wrapped_ext(tmpdir, unscoped_name)
            sys.path.insert(0, tmpdir)
            try:
                paddle.compat.extend_torch_proxy_blocked_modules(
                    {"torch._dynamo"}
                )
                paddle.enable_compat(scope={scoped_name})

                scoped_mod = importlib.import_module(scoped_name)
                unscoped_mod = importlib.import_module(unscoped_name)

                # 1. PyInit_* single-phase init hits Paddle proxy.
                self.assertIsInstance(scoped_mod.init_torch, ProxyModule)
                self.assertIsNot(scoped_mod.init_torch, fake_real_torch)

                # 2. Subsequent runtime C-API calls from out-of-scope caller
                #    still resolve to Paddle proxy via lexical .so path match.
                self.assertIs(scoped_mod.import_torch(), scoped_mod.init_torch)
                self.assertIs(
                    scoped_mod.import_torch_via_import(), scoped_mod.init_torch
                )
                nn_mod = scoped_mod.import_torch_nn()
                self.assertIsInstance(nn_mod, ProxyModule)
                self.assertEqual(nn_mod.__name__, "torch.nn")

                self.assertIs(
                    scoped_mod.import_torch_level_root(), scoped_mod.init_torch
                )
                self.assertIs(scoped_mod.import_torch_level_fromlist(), nn_mod)

                # 3. Blocked torch submodule and non-torch imports fall back.
                self.assertIs(
                    scoped_mod.import_torch_dynamo(), fake_real_dynamo
                )
                self.assertIs(scoped_mod.import_math(), math)

                # 4. Out-of-scope wrapped .so still sees real torch.
                self.assertIs(unscoped_mod.init_torch, fake_real_torch)
                self.assertIs(unscoped_mod.import_torch(), fake_real_torch)

                # 5. Global sys.modules["torch"] was never mutated.
                self.assertIs(sys.modules["torch"], fake_real_torch)
            finally:
                sys.path.remove(tmpdir)
                sys.modules.pop(scoped_name, None)
                sys.modules.pop(unscoped_name, None)
                P.TORCH_PROXY_BLOCKED_MODULES.clear()
                P.TORCH_PROXY_BLOCKED_MODULES.update(blocked_backup)
                for k in list(sys.modules):
                    if k == "torch" or k.startswith("torch."):
                        del sys.modules[k]
                sys.modules.update(saved_torch)


if __name__ == "__main__":
    unittest.main()
