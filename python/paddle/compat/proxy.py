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

from __future__ import annotations

import builtins
import enum
import importlib
import importlib.abc
import importlib.util
import inspect
import os
import sys
import threading
import types
import warnings
from contextlib import contextmanager
from functools import cache
from typing import TYPE_CHECKING, Any, Literal

from .api_dispatch import (
    _PADDLE_NAMESPACE_SAVED,
    _apply_paddle_namespace_aliases,
    _iter_compat_modules,
    _restore_paddle_namespace_aliases,
)

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable
    from typing import TypeAlias

    _ScopeType: TypeAlias = str | Iterable[str] | None


def warning_about_fake_interface(name: str):
    warnings.warn(
        f"The interface '{name}' is a fake implementation for torch compatibility. "
        "It does not have the actual functionality of PyTorch. "
        "Please refer to the PaddlePaddle documentation for equivalent functionality.",
        category=UserWarning,
        stacklevel=2,
    )


def create_fake_class(name, attrs: dict[str, Any]):
    """Create a fake class with the given name and attributes."""
    new_fn = lambda *args, **kwargs: warning_about_fake_interface(name)
    attrs["__init__"] = new_fn
    return type(name, (), attrs)


def create_fake_function(name):
    """Create a fake function with the given name and implementation."""
    fn = lambda *args, **kwargs: warning_about_fake_interface(name)
    fn.__name__ = name
    return fn


class OverriddenAttribute:
    def get_value(self):
        raise NotImplementedError


class LazyImportOverriddenAttribute(OverriddenAttribute):
    def __init__(self, full_name: str):
        self._full_name = full_name

    def get_value(self):
        parts = self._full_name.split(".")
        root_module = importlib.import_module(parts[0])
        result = root_module
        for part in parts[1:]:
            result = getattr(result, part)
        return result


class RawOverriddenAttribute(OverriddenAttribute):
    def __init__(self, value: Any):
        self._value = value

    def get_value(self):
        return self._value


class ProxyModule(types.ModuleType):
    def __init__(
        self,
        original_module: types.ModuleType,
        proxy_name: str,
        overrides: dict[str, OverriddenAttribute],
    ):
        super().__init__(proxy_name)
        self._original_module = original_module
        self._proxy_name = proxy_name
        self._overrides = overrides

    def __getattr__(self, name: str) -> Any:
        if name in self._overrides:
            return self._overrides[name].get_value()
        return getattr(self._original_module, name)


class CallableProxyModule(ProxyModule):
    """
    Preserve callability for modules whose type defines ``__call__``.

    ``callable(obj)`` does not consult ``obj.__getattr__("__call__")``. It checks the
    type-level call slot instead, so callable modules need a dedicated proxy subtype.
    """

    def __call__(self, *args, **kwargs):
        return self._original_module(*args, **kwargs)


def _create_proxy_module(
    original_module: types.ModuleType,
    proxy_name: str,
    overrides: dict[str, OverriddenAttribute],
) -> ProxyModule:
    """Wrap callable modules with a callable proxy and plain modules with ProxyModule."""
    if callable(original_module):
        return CallableProxyModule(original_module, proxy_name, overrides)
    return ProxyModule(original_module, proxy_name, overrides)


GLOBAL_OVERRIDES: dict[str, OverriddenAttribute] = {
    "torch.relu": LazyImportOverriddenAttribute("paddle.nn.functional.relu"),
    "torch.TorchVersion": LazyImportOverriddenAttribute(
        "paddle.paddle_version.PaddleVersion"
    ),
}

# Holds two kinds of entries, matched by the same prefix rule but consumed by
# different call sites:
#   * a consumer package name (e.g. `tvm_ffi`): the scoped finder refuses to
#     inject scoped builtins into it, so it loads normally and its internal
#     `import torch` keeps resolving to the real torch.
#   * a `torch.*` target name (e.g. `torch.utils.hipify`): a module that *is*
#     in scope still gets the real submodule for that name instead of a proxy,
#     which is how callers work around `torch.*` names that have no `paddle.*`
#     counterpart.
TORCH_PROXY_BLOCKED_MODULES = {
    "tvm_ffi",
}

MAGIC_DISABLED_MODULE_ATTR: str = "__disable_torch_proxy__"
MAGIC_ENABLED_MODULE_ATTR: str = "__enable_torch_proxy__"


def _extend_torch_proxy_overrides(
    overrides: dict[str, OverriddenAttribute],
) -> None:
    GLOBAL_OVERRIDES.update(overrides)
    # Each proxy snapshots ``GLOBAL_OVERRIDES`` when it is created and the
    # scoped finder caches built proxies in its private table, so an overrides
    # update is invisible to any proxy already built. Drop that cache so the
    # next in-scope ``import torch*`` rebuilds against the updated overrides;
    # modules that already bound a proxy keep the old one, mirroring the global
    # finder's "take effect at import time" behavior. This is load-bearing for
    # callers that extend overrides after proxies exist (e.g. registering a new
    # alias), which would otherwise silently serve stale cached proxies.
    finder = globals().get("SCOPED_TORCH_PROXY_FINDER")
    if finder is not None:
        finder.drop_proxy_table()


@cache
def _register_compat_override():
    """Populate ``GLOBAL_OVERRIDES`` with the ``paddle.compat.torch.*`` aliases.

    This is a generic "fill the override table" step, independent of how
    ``enable_compat`` is implemented: it reads the static set of compat modules
    and feeds them to ``_extend_torch_proxy_overrides`` (which updates
    ``GLOBAL_OVERRIDES`` and invalidates the scoped proxy cache). Both proxy
    builders -- the global finder and the scoped finder -- read the same table,
    so each path only needs to ensure this has run before the first proxy is
    created.
    """
    compat_overrides = {}
    for module in _iter_compat_modules():
        torch_module_name = module.__name__.replace("paddle.compat", "torch", 1)
        for attr_name in module.__all__:
            if attr_name.startswith("_"):
                continue
            paddle_attr = getattr(module, attr_name)
            torch_attr_name = f"{torch_module_name}.{attr_name}"
            compat_overrides[torch_attr_name] = RawOverriddenAttribute(
                paddle_attr
            )
    _extend_torch_proxy_overrides(compat_overrides)


def _is_specific_module_or_its_submodule(name: str, module: str) -> bool:
    return name == module or name.startswith(f"{module}.")


def _is_torch_module(name: str) -> bool:
    return _is_specific_module_or_its_submodule(name, "torch")


def _is_torch_proxy_local_enabled_module(
    name: str, scope: Iterable[str]
) -> bool:
    for enabled_module in scope:
        if _is_specific_module_or_its_submodule(name, enabled_module):
            return True
    return False


def _is_torch_proxy_blocked_module(name: str) -> bool:
    for blocked_module in TORCH_PROXY_BLOCKED_MODULES:
        if _is_specific_module_or_its_submodule(name, blocked_module):
            return True
    return False


def _is_called_by_module_with_specific_dunder_attr(dunder_attr: str) -> bool:
    frame = inspect.currentframe()
    while frame is not None:
        if frame.f_globals.get(dunder_attr):
            return True
        frame = frame.f_back
    return False


def _is_called_by_torch_proxy_blocked_module():
    return _is_called_by_module_with_specific_dunder_attr(
        MAGIC_DISABLED_MODULE_ATTR
    )


def _is_called_by_torch_proxy_local_enabled_module():
    return _is_called_by_module_with_specific_dunder_attr(
        MAGIC_ENABLED_MODULE_ATTR
    )


class TorchProxyMetaFinder:
    """
    PyTorch compatibility layer for PaddlePaddle.

    This class provides a way to `import torch` but actually loads PaddlePaddle.

    Inspired by the setuptools _distutils_hack.
    """

    _local_enabled_scope: set[str]
    _globally_enabled: bool

    def __init__(self, scope: set[str] | None = None):
        self._set_scope(scope)
        # Names whose spec is currently being resolved by
        # `_find_spec_for_specific_module`. Thread local, because imports made
        # from different threads resolve independently.
        self._resolving = threading.local()

    def _resolving_names(self) -> set[str]:
        names = getattr(self._resolving, "names", None)
        if names is None:
            names = set()
            self._resolving.names = names
        return names

    def _set_scope(self, scope: set[str] | None):
        self._local_enabled_scope = scope or set()
        self._globally_enabled = scope is None

    def find_spec(self, fullname, path, target=None):
        # `_find_spec_for_specific_module` looks up the real spec with
        # `importlib.util.find_spec`, which re-enters this finder for the very
        # same name. Answering again restarts the whole lookup, and for a name
        # that has no spec at all it never converges, so the lookups fan out
        # instead of returning: a single probe for a missing submodule of a
        # scoped package was measured to expand into more than 13000 calls,
        # each one paying a full `sys.modules` sweep to toggle the proxy.
        # Step aside and let the outer call finish the lookup.
        if fullname in self._resolving_names():
            return None

        if _is_torch_proxy_blocked_module(fullname):
            return self._find_spec_for_torch_proxy_blocked_module(fullname)

        if _is_torch_proxy_local_enabled_module(
            fullname, self._local_enabled_scope
        ):
            return self._find_spec_for_torch_proxy_local_enabled_module(
                fullname
            )

        if not _is_torch_module(fullname):
            return None

        if _is_called_by_torch_proxy_blocked_module():
            if fullname in TORCH_MODULES_CACHE:
                return self._find_spec_for_cached_torch_module(fullname)
            return None

        if (
            not self._globally_enabled
            and not _is_called_by_torch_proxy_local_enabled_module()
        ):
            if fullname in TORCH_MODULES_CACHE:
                return self._find_spec_for_cached_torch_module(fullname)
            return None

        return self._find_spec_for_torch_module(fullname)

    def _find_spec_for_specific_module(
        self,
        fullname: str,
        enable_proxy_when_exec_module: bool,
        patched_dunder_attr: str,
    ):
        # Return a special loader that imports the blocked module without torch proxy
        with use_compat_guard(enable=False):
            # Suppress this finder for `fullname` only, so that the lookup
            # below cannot re-enter it and restart the very same resolution.
            resolving = self._resolving_names()
            resolving.add(fullname)
            try:
                spec = importlib.util.find_spec(fullname)
            finally:
                resolving.discard(fullname)
            if spec is None:
                return None
            original_loader = spec.loader
            if original_loader is None:
                return None

            class SpecificModuleLoader(importlib.abc.Loader):
                def create_module(self, spec):
                    mod = original_loader.create_module(spec)
                    if mod is None:
                        # If original loader returns None, create default module
                        # and ensure it has necessary attributes from spec
                        mod = types.ModuleType(spec.name)
                        mod.__spec__ = spec
                        mod.__loader__ = self
                        if spec.origin is not None:
                            mod.__file__ = spec.origin
                        if spec.submodule_search_locations is not None:
                            mod.__path__ = list(spec.submodule_search_locations)
                    return mod

                def exec_module(self, module):
                    # Import the real module with torch proxy disabled
                    with use_compat_guard(
                        enable=enable_proxy_when_exec_module, silent=True
                    ):
                        original_loader.exec_module(module)
                    # Mark module as torch proxy disabled/local enabled
                    module.__dict__[patched_dunder_attr] = True

        spec.loader = SpecificModuleLoader()
        return spec

    def _find_spec_for_torch_proxy_local_enabled_module(self, fullname: str):
        return self._find_spec_for_specific_module(
            fullname,
            enable_proxy_when_exec_module=True,
            patched_dunder_attr=MAGIC_ENABLED_MODULE_ATTR,
        )

    def _find_spec_for_torch_proxy_blocked_module(self, fullname: str):
        return self._find_spec_for_specific_module(
            fullname,
            enable_proxy_when_exec_module=False,
            patched_dunder_attr=MAGIC_DISABLED_MODULE_ATTR,
        )

    def _find_spec_for_cached_torch_module(self, fullname: str):
        module = TORCH_MODULES_CACHE[fullname]

        # Return cached module before enable proxy
        class CachedTorchModuleLoader(importlib.abc.Loader):
            def create_module(self, spec):
                return module

            def exec_module(self, module):
                pass

        # Always treat cached modules as packages to allow submodules to be loaded.
        # This is necessary because some modules (e.g. torch._C) are not packages
        # but have submodules (e.g. torch._C._dynamo) attached to them.
        spec = importlib.util.spec_from_loader(
            fullname,
            CachedTorchModuleLoader(),
            origin=getattr(module, "__file__", None),
            is_package=True,
        )
        spec.submodule_search_locations = list(getattr(module, "__path__", []))
        return spec

    def _find_spec_for_torch_module(self, fullname: str):
        return _make_torch_proxy_spec(fullname)


def _make_torch_proxy_spec(fullname: str):
    """Build the spec whose loader turns ``fullname`` into a ``ProxyModule``.

    Shared by the global-mode finder, which registers the resulting module in
    ``sys.modules``, and by the scoped finder, which keeps it in a private
    proxy table instead.
    """
    # Map the requested torch fullname to the corresponding paddle fullname.
    module_name = fullname.replace("torch", "paddle", 1)
    try:
        source_module = importlib.import_module(module_name)
    except ModuleNotFoundError as e:
        # Report the name that was asked for, not the paddle name it maps to.
        # A failure deeper inside the paddle module is a real error and is
        # propagated as is.
        if e.name is not None and _is_specific_module_or_its_submodule(
            module_name, e.name
        ):
            raise ModuleNotFoundError(
                f"No module named {fullname!r}", name=fullname
            ) from None
        raise
    overrides = {
        k.removeprefix(f"{fullname}."): v
        for k, v in GLOBAL_OVERRIDES.items()
        if k.startswith(f"{fullname}.")
    }

    is_pkg = hasattr(source_module, "__path__")

    class TorchProxyLoader(importlib.abc.Loader):
        def __init__(self, source, target_name):
            self._source = source
            self._target_name = target_name

        def create_module(self, spec):
            # Create a new module object that will act as the "torch..." module.
            mod = _create_proxy_module(
                self._source, self._target_name, overrides
            )
            # Preserve file/path information for tooling/debugging.
            mod.__file__ = getattr(self._source, "__file__", None)
            if is_pkg:
                # package must expose __path__ so import machinery can find submodules
                mod.__path__ = list(getattr(self._source, "__path__", []))
                mod.__package__ = self._target_name
            else:
                mod.__package__ = self._target_name.rpartition('.')[0]
            return mod

        def exec_module(self, module):
            # Populate the new module with attributes from the source paddle module.
            # Skip a few special attributes that should reflect the new module name.
            for k, v in self._source.__dict__.items():
                if k in ("__name__", "__package__", "__path__", "__spec__"):
                    continue
                if k in overrides:
                    continue
                if isinstance(v, types.ModuleType):
                    v = _create_proxy_module(
                        v,
                        f"{self._target_name}.{k}",
                        {
                            kk.removeprefix(f"{k}."): vv
                            for kk, vv in overrides.items()
                            if kk.startswith(f"{k}.")
                        },
                    )
                module.__dict__[k] = v

    # Use fullname for the spec name and mark as package when appropriate so that
    # statements like `import torch.nn.functional` work correctly.
    return importlib.util.spec_from_loader(
        fullname,
        TorchProxyLoader(source_module, fullname),
        is_package=is_pkg,
        origin=getattr(source_module, "__file__", None),
    )


TORCH_PROXY_FINDER = TorchProxyMetaFinder()
TORCH_MODULES_CACHE: dict[str, types.ModuleType] = {}

_GLOBAL_COMPAT_LOCK = threading.RLock()
_GLOBAL_COMPAT_GUARD_DEPTH: int = 0
_GLOBAL_COMPAT_GUARD_THREADS: dict[int, int] = {}
_GLOBAL_COMPAT_GUARD_BASE_STATE: tuple[bool, set[str], bool] | None = None

_SCOPED_MODULES_MISSING = object()
_SCOPED_MODULES_DELETED = object()


class _ScopedModulesView(dict):
    """Scoped ``sys.modules`` mapping view for lexically scoped modules.

    Unblocked ``torch*`` lookups are resolved lazily against the finder's
    private proxy table (ignoring any global ``sys.modules["torch"]`` entry,
    including real torch or ``None`` sentinels). Writes and deletions to
    unblocked ``torch*`` keys are isolated in ``_local_overrides`` so global
    ``sys.modules`` is never mutated. All other keys delegate live to global
    ``sys.modules``.
    """

    def __init__(self, finder: ScopedTorchProxyFinder) -> None:
        super().__init__()
        self._finder = finder
        self._local_overrides: dict[str, Any] = {}

    @staticmethod
    def _is_proxied_key(key: Any) -> bool:
        return (
            isinstance(key, str)
            and _is_torch_module(key)
            and not _is_torch_proxy_blocked_module(key)
        )

    def _resolve_torch_proxy(self, key: str) -> Any:
        with self._finder._lock:
            override = self._local_overrides.get(key, _SCOPED_MODULES_MISSING)
            if override is _SCOPED_MODULES_DELETED:
                return _SCOPED_MODULES_MISSING
            if override is not _SCOPED_MODULES_MISSING:
                return override
            cached = self._finder._proxy_table.get(key)
            if cached is not None:
                return cached
            try:
                return self._finder._build_scoped_proxy(
                    key, self._finder._proxy_table
                )
            except ModuleNotFoundError as e:
                if e.name is not None and (
                    e.name == key or key.startswith(f"{e.name}.")
                ):
                    return _SCOPED_MODULES_MISSING
                raise

    def clear_overrides(self) -> None:
        with self._finder._lock:
            self._local_overrides.clear()

    def __getitem__(self, key: Any) -> Any:
        if self._is_proxied_key(key):
            mod = self._resolve_torch_proxy(key)
            if mod is _SCOPED_MODULES_MISSING:
                raise KeyError(key)
            return mod
        return sys.modules[key]

    def get(self, key: Any, default: Any = None) -> Any:
        if self._is_proxied_key(key):
            mod = self._resolve_torch_proxy(key)
            return default if mod is _SCOPED_MODULES_MISSING else mod
        return sys.modules.get(key, default)

    def __contains__(self, key: object) -> bool:
        if self._is_proxied_key(key):
            return self._resolve_torch_proxy(key) is not _SCOPED_MODULES_MISSING
        return key in sys.modules

    def __setitem__(self, key: Any, value: Any) -> None:
        if self._is_proxied_key(key):
            with self._finder._lock:
                if value is self._finder._proxy_table.get(key):
                    self._local_overrides.pop(key, None)
                else:
                    self._local_overrides[key] = value
            return
        sys.modules[key] = value

    def __delitem__(self, key: Any) -> None:
        if self._is_proxied_key(key):
            with self._finder._lock:
                if self._resolve_torch_proxy(key) is _SCOPED_MODULES_MISSING:
                    raise KeyError(key)
                self._local_overrides[key] = _SCOPED_MODULES_DELETED
            return
        del sys.modules[key]

    def pop(self, key: Any, *args: Any) -> Any:
        if len(args) > 1:
            raise TypeError(
                f"pop expected at most 2 arguments, got {1 + len(args)}"
            )
        if self._is_proxied_key(key):
            with self._finder._lock:
                mod = self._resolve_torch_proxy(key)
                if mod is _SCOPED_MODULES_MISSING:
                    if args:
                        return args[0]
                    raise KeyError(key)
                self._local_overrides[key] = _SCOPED_MODULES_DELETED
                return mod
        return sys.modules.pop(key, *args)

    def setdefault(self, key: Any, default: Any = None) -> Any:
        if self._is_proxied_key(key):
            with self._finder._lock:
                mod = self._resolve_torch_proxy(key)
                if mod is not _SCOPED_MODULES_MISSING:
                    return mod
                self._local_overrides[key] = default
                return default
        return sys.modules.setdefault(key, default)

    def update(self, *args: Any, **kwargs: Any) -> None:
        for k, v in dict(*args, **kwargs).items():
            self[k] = v

    def _merged_snapshot(self) -> dict[str, Any]:
        snap = dict(sys.modules)
        with self._finder._lock:
            for k in list(snap):
                if self._is_proxied_key(k):
                    del snap[k]
            if (
                "torch" not in self._local_overrides
                and "torch" not in self._finder._proxy_table
                and not _is_torch_proxy_blocked_module("torch")
            ):
                self._resolve_torch_proxy("torch")
            snap.update(self._finder._proxy_table)
            for k, v in self._local_overrides.items():
                if v is _SCOPED_MODULES_DELETED:
                    snap.pop(k, None)
                else:
                    snap[k] = v
        return snap

    def __bool__(self) -> bool:
        return bool(
            sys.modules or self._finder._proxy_table or self._local_overrides
        )

    def __iter__(self):
        return iter(self._merged_snapshot())

    def __len__(self) -> int:
        return len(self._merged_snapshot())

    def keys(self):
        return self._merged_snapshot().keys()

    def values(self):
        return self._merged_snapshot().values()

    def items(self):
        return self._merged_snapshot().items()

    def copy(self) -> dict[str, Any]:
        return self._merged_snapshot()

    def __or__(self, other: Any):
        if isinstance(other, dict):
            return self._merged_snapshot() | other
        return NotImplemented

    def __ror__(self, other: Any):
        if isinstance(other, dict):
            return other | self._merged_snapshot()
        return NotImplemented

    def __repr__(self) -> str:
        return repr(self._merged_snapshot())


class _ScopedSysProxy(types.ModuleType):
    """Scoped ``sys`` module proxy whose ``modules`` attribute is isolated."""

    def __init__(self, finder: ScopedTorchProxyFinder) -> None:
        super().__init__("sys", getattr(sys, "__doc__", None))
        object.__setattr__(self, "_scoped_modules", _ScopedModulesView(finder))

    def __getattribute__(self, name: str) -> Any:
        if name == "modules":
            return object.__getattribute__(self, "_scoped_modules")
        if name in ("_scoped_modules", "__class__"):
            return object.__getattribute__(self, name)
        return getattr(sys, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "modules":
            raise AttributeError("cannot rebind scoped sys.modules")
        setattr(sys, name, value)

    def __delattr__(self, name: str) -> None:
        delattr(sys, name)

    def __dir__(self) -> list[str]:
        return dir(sys)


class _ScopedImportlibUtilProxy(types.ModuleType):
    """Scoped ``importlib.util`` proxy for ``find_spec("torch*")``."""

    def __init__(self, finder: ScopedTorchProxyFinder) -> None:
        super().__init__(
            "importlib.util", getattr(importlib.util, "__doc__", None)
        )
        object.__setattr__(self, "_finder", finder)

    def find_spec(self, name: str, package: str | None = None):
        fullname = importlib.util.resolve_name(name, package)
        if _is_torch_module(fullname) and not _is_torch_proxy_blocked_module(
            fullname
        ):
            finder = object.__getattribute__(self, "_finder")
            with finder._lock:
                overrides = finder._scoped_sys._scoped_modules._local_overrides
                override = overrides.get(fullname, _SCOPED_MODULES_MISSING)
                if (
                    override is not _SCOPED_MODULES_MISSING
                    and override is not _SCOPED_MODULES_DELETED
                ):
                    if override is None:
                        raise ModuleNotFoundError(
                            f"import of {fullname} halted; None in sys.modules",
                            name=fullname,
                        )
                    spec = getattr(override, "__spec__", None)
                    if spec is None:
                        raise ValueError(f"{fullname}.__spec__ is None")
                    return spec
                cached = finder._proxy_table.get(fullname)
                if cached is not None:
                    return cached.__spec__
                try:
                    return _make_torch_proxy_spec(fullname)
                except ModuleNotFoundError as e:
                    if e.name is not None and (
                        e.name == fullname or fullname.startswith(f"{e.name}.")
                    ):
                        return None
                    raise
        return importlib.util.find_spec(name, package)

    def __getattribute__(self, name: str) -> Any:
        if name in ("find_spec", "_finder", "__class__"):
            return object.__getattribute__(self, name)
        return getattr(importlib.util, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(importlib.util, name, value)

    def __delattr__(self, name: str) -> None:
        delattr(importlib.util, name)

    def __dir__(self) -> list[str]:
        return dir(importlib.util)


class _ScopedImportlibProxy(types.ModuleType):
    """Scoped ``importlib`` proxy routing ``import_module`` and ``.util``."""

    def __init__(self, finder: ScopedTorchProxyFinder) -> None:
        super().__init__("importlib", getattr(importlib, "__doc__", None))
        object.__setattr__(self, "_finder", finder)

    def import_module(self, name: str, package: str | None = None):
        fullname = importlib.util.resolve_name(name, package)
        finder = object.__getattribute__(self, "_finder")
        if fullname == "sys":
            return finder._scoped_sys
        if fullname == "importlib":
            return finder._scoped_importlib
        if fullname == "importlib.util":
            return finder._scoped_importlib_util
        if _is_torch_module(fullname) and not _is_torch_proxy_blocked_module(
            fullname
        ):
            with finder._lock:
                overrides = finder._scoped_sys._scoped_modules._local_overrides
                override = overrides.get(fullname, _SCOPED_MODULES_MISSING)
                if (
                    override is not _SCOPED_MODULES_MISSING
                    and override is not _SCOPED_MODULES_DELETED
                ):
                    if override is None:
                        raise ModuleNotFoundError(
                            f"import of {fullname} halted; None in sys.modules",
                            name=fullname,
                        )
                    return override
                return finder._build_scoped_proxy(fullname, finder._proxy_table)
        return importlib.import_module(name, package)

    def __getattribute__(self, name: str) -> Any:
        if name == "util":
            return object.__getattribute__(
                self, "_finder"
            )._scoped_importlib_util
        if name in ("import_module", "_finder", "__class__"):
            return object.__getattribute__(self, name)
        return getattr(importlib, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(importlib, name, value)

    def __delattr__(self, name: str) -> None:
        delattr(importlib, name)

    def __dir__(self) -> list[str]:
        return dir(importlib)


class ScopedTorchProxyFinder:
    """Meta path finder for scoped ``torch -> paddle`` proxy loading.

    For modules matching the enabled scope, this finder wraps their loader with
    :class:`ScopedTorchProxyFinder._ScopedLoader` so each module executes with a
    private ``__builtins__`` whose ``__import__`` redirects ``import torch*`` to
    a private ``ProxyModule`` table instead of ``sys.modules``.
    Real ``torch`` modules remain untouched in ``sys.modules``, and whether a
    module sees the proxy or real ``torch`` depends solely on whether that
    module was loaded in scope, independent of import order or runtime call
    stack.
    """

    class _ScopedLoader(importlib.abc.Loader):
        """Load an in-scope module with a private ``__builtins__``.

        Everything else is delegated to the loader the real finder handed out,
        so source/code/resource access keeps working.
        """

        def __init__(self, inner, finder: ScopedTorchProxyFinder):
            self._inner = inner
            self._finder = finder

        def create_module(self, spec):
            self._finder._record_scoped_origin(getattr(spec, "origin", None))
            stack = self._finder._active_loading_stack()
            stack.append(spec.name)
            try:
                if hasattr(self._inner, "create_module"):
                    return self._inner.create_module(spec)
                return None
            finally:
                stack.pop()

        def exec_module(self, module):
            self._finder._refresh_scoped_builtins()
            # Must be written before the module body runs: the frame reads
            # `f_builtins` from `globals["__builtins__"]` when it is created,
            # so replacing it later has no effect on the code being executed.
            module.__dict__["__builtins__"] = self._finder._scoped_builtins
            module.__dict__[MAGIC_ENABLED_MODULE_ATTR] = True
            origin = getattr(
                getattr(module, "__spec__", None), "origin", None
            ) or getattr(module, "__file__", None)
            self._finder._record_scoped_origin(origin)
            stack = self._finder._active_loading_stack()
            stack.append(module.__name__)
            try:
                self._inner.exec_module(module)
            finally:
                stack.pop()

        def __getattr__(self, name):
            # get_source / get_code / get_resource_reader / is_package ...
            return getattr(self._inner, name)

    def __init__(self) -> None:
        self._scope: frozenset[str] = frozenset()
        # Private proxy table shared by all in-scope modules (maps `torch*`
        # fullnames to ProxyModule instances, never touching `sys.modules`).
        self._proxy_table: dict[str, ProxyModule] = {}
        # Guards scope replacement (copy-on-write) and proxy table writes:
        # imports from different threads build the same table.
        self._lock = threading.RLock()
        self._scoped_builtins: dict[str, Any] = {}
        self._scoped_sys = _ScopedSysProxy(self)
        self._scoped_importlib_util = _ScopedImportlibUtilProxy(self)
        self._scoped_importlib = _ScopedImportlibProxy(self)
        # Resolved realpaths of in-scope extension modules (.so) so C-API
        # PyImport_* calls from those extensions remain lexically scoped even
        # when invoked later from an out-of-scope caller.
        self._scoped_extension_paths: set[str] = set()
        self._realpath_cache: dict[str, str] = {}
        # Thread-local stack of in-scope module names currently executing
        # create_module/exec_module (covers single-phase C PyInit_* calls).
        self._active_loading = threading.local()

    # ------------------------------------------------------------------
    # scope bookkeeping
    # ------------------------------------------------------------------
    def extend_scope(self, scope: set[str]) -> None:
        with self._lock:
            self._scope = self._scope | frozenset(scope)

    @property
    def scope(self) -> frozenset[str]:
        return self._scope

    def _is_in_scope(self, name: str) -> bool:
        """Whether ``name`` is declared in scope or its parent package is."""
        if _is_torch_proxy_local_enabled_module(name, self._scope):
            return True
        # A package may move its submodules to another name (as
        # `paddlefleet_ops` does); their parent still carries the mark.
        parent = sys.modules.get(name.rpartition(".")[0])
        return parent is not None and bool(
            parent.__dict__.get(MAGIC_ENABLED_MODULE_ATTR)
        )

    # ------------------------------------------------------------------
    # finder protocol
    # ------------------------------------------------------------------
    def find_spec(self, fullname, path, target=None):
        if _is_torch_proxy_blocked_module(fullname):
            return None
        if not self._is_in_scope(fullname):
            return None
        spec = self._find_real_spec(fullname, path, target)
        if spec is None:
            return None
        if spec.loader is not None and hasattr(spec.loader, "exec_module"):
            spec.loader = self._ScopedLoader(spec.loader, self)
        return spec

    def _find_real_spec(self, fullname, path, target):
        """Ask only the finders registered after this one.

        No need to disable the proxy or guard against reentrancy: this finder
        is never asked again for the same name.
        """
        finders = sys.meta_path
        try:
            start = finders.index(self) + 1
        except ValueError:
            start = 0
        for finder in finders[start:]:
            find_spec = getattr(finder, "find_spec", None)
            if find_spec is None:
                continue
            spec = find_spec(fullname, path, target)
            if spec is not None:
                return spec
        return None

    def _build_scoped_proxy(
        self, fullname: str, table: dict[str, ProxyModule]
    ) -> ProxyModule:
        overrides = self._scoped_sys._scoped_modules._local_overrides
        cur = fullname
        while cur:
            if overrides.get(cur) is _SCOPED_MODULES_DELETED:
                overrides.pop(cur, None)
            cur = cur.rpartition(".")[0]
        module = table.get(fullname)
        if module is not None:
            return module
        parent_name, _, child_name = fullname.rpartition(".")
        parent = (
            self._build_scoped_proxy(parent_name, table)
            if parent_name
            else None
        )
        spec = _make_torch_proxy_spec(fullname)
        module = spec.loader.create_module(spec)
        module.__spec__ = spec
        module.__loader__ = spec.loader
        spec.loader.exec_module(module)
        table[fullname] = module
        if parent is not None:
            setattr(parent, child_name, module)
        return module

    def drop_proxy_table(self) -> None:
        """Clear the cached proxy table and scoped ``sys.modules`` overrides.

        Already-bound modules keep their existing proxy objects; subsequent
        imports rebuild proxies lazily against the current ``GLOBAL_OVERRIDES``.
        """
        with self._lock:
            self._proxy_table.clear()
            self._scoped_sys._scoped_modules.clear_overrides()

    # ------------------------------------------------------------------
    # private `__builtins__` and `__import__`
    # ------------------------------------------------------------------
    def _refresh_scoped_builtins(self) -> None:
        # Refresh in place so both newly loaded and already loaded in-scope
        # modules (which share this dict reference) can see names injected into
        # `builtins` after enable_compat() (e.g. IPython/gettext/test hooks).
        # Skip `__import__` and only write missing/changed entries so we never
        # transiently overwrite `__import__` with the real builtins.__import__
        # while another thread is importing inside an in-scope module.
        with self._lock:
            for k, v in list(builtins.__dict__.items()):
                if k != "__import__" and self._scoped_builtins.get(k) is not v:
                    self._scoped_builtins[k] = v
            self._scoped_builtins.setdefault("__import__", self._scoped_import)

    def _scoped_import(
        self, name, globals=None, locals=None, fromlist=(), level=0
    ):
        """``__import__`` for in-scope modules.

        Redirects ``torch*`` imports to private ``ProxyModule`` instances and
        returns scoped views for ``sys``, ``importlib``, and ``importlib.util``
        so that ``sys.modules.get("torch")``, ``importlib.import_module``,
        and ``importlib.util.find_spec("torch")`` also resolve to proxies
        without touching global ``sys.modules``.
        """
        if level == 0:
            if name == "sys":
                return self._scoped_sys
            if name == "importlib":
                if fromlist:
                    builtins.__import__(name, globals, locals, fromlist, 0)
                return self._scoped_importlib
            if name == "importlib.util":
                return (
                    self._scoped_importlib_util
                    if fromlist
                    else self._scoped_importlib
                )
            if name.startswith("importlib."):
                res = builtins.__import__(name, globals, locals, fromlist, 0)
                return res if fromlist else self._scoped_importlib

        if (
            level != 0
            or not _is_torch_module(name)
            or _is_torch_proxy_blocked_module(name)
        ):
            # Call through the current `builtins.__import__` so that other
            # import hooks keep working.
            return builtins.__import__(name, globals, locals, fromlist, level)

        with self._lock:
            table = self._proxy_table
            leaf = self._build_scoped_proxy(name, table)
            if not fromlist:
                # `import torch.nn.functional [as F]` binds the root and then
                # walks the attribute chain.
                return table["torch"]
            for item in fromlist:
                if item == "*":
                    continue
                if _is_torch_proxy_blocked_module(f"{name}.{item}"):
                    # `name` is proxied but this child is blocked: resolve it
                    # as an out-of-scope module would and bind the real object
                    # on the proxy, which is where `IMPORT_FROM` reads it.
                    # Checked before `hasattr` so that a same-named paddle
                    # attribute does not shadow the blocked name.
                    real_parent = builtins.__import__(
                        name, globals, locals, (item,), 0
                    )
                    if not hasattr(real_parent, item):
                        raise ImportError(
                            f"cannot import name {item!r} from {name!r}",
                            name=name,
                        )
                    setattr(leaf, item, getattr(real_parent, item))
                    continue
                if hasattr(leaf, item):
                    continue
                try:
                    self._build_scoped_proxy(f"{name}.{item}", table)
                except ModuleNotFoundError as e:
                    # Without this, `IMPORT_FROM` falls back to
                    # `sys.modules[f"{name}.{item}"]` and hands out the real
                    # torch submodule. Only rewrite the error when the missing
                    # module is the requested one; a failure deeper inside the
                    # paddle module is a real error and is propagated as is.
                    if e.name != f"{name}.{item}":
                        raise
                    raise ImportError(
                        f"cannot import name {item!r} from {name!r}",
                        name=name,
                    ) from None
            return leaf

    def _active_loading_stack(self) -> list[str]:
        stack = getattr(self._active_loading, "stack", None)
        if stack is None:
            stack = []
            self._active_loading.stack = stack
        return stack

    def _resolve_realpath(self, path: str) -> str:
        real = self._realpath_cache.get(path)
        if real is None:
            real = os.path.realpath(path)
            self._realpath_cache[path] = real
        return real

    def _record_scoped_origin(self, origin: str | None) -> None:
        if not origin or origin in ("built-in", "frozen"):
            return
        real = self._resolve_realpath(origin)
        with self._lock:
            self._scoped_extension_paths.add(real)

    def _is_scoped_extension_path(self, path: str | None) -> bool:
        if not path:
            return False
        real = self._resolve_realpath(path)
        return real in self._scoped_extension_paths

    def _is_c_import_in_scope(
        self, globals_dict: Any, caller_path: str | None
    ) -> bool:
        if self not in sys.meta_path:
            return False
        if self._is_scoped_extension_path(caller_path):
            return True
        if isinstance(globals_dict, dict):
            mod_name = globals_dict.get("__name__")
            if isinstance(mod_name, str) and _is_torch_proxy_blocked_module(
                mod_name
            ):
                return False
            if globals_dict.get(MAGIC_ENABLED_MODULE_ATTR):
                return True
            if isinstance(mod_name, str) and self._is_in_scope(mod_name):
                return True
        stack = self._active_loading_stack()
        if stack and not _is_torch_proxy_blocked_module(stack[-1]):
            return True
        frame = inspect.currentframe()
        try:
            while frame is not None:
                f_globals = frame.f_globals
                mod_name = f_globals.get("__name__")
                if isinstance(mod_name, str) and not (
                    mod_name == __name__
                    or mod_name.startswith("importlib._bootstrap")
                ):
                    if _is_torch_proxy_blocked_module(mod_name):
                        return False
                    if f_globals.get(MAGIC_ENABLED_MODULE_ATTR):
                        return True
                    if self._is_in_scope(mod_name):
                        return True
                frame = frame.f_back
        finally:
            del frame
        return False


SCOPED_TORCH_PROXY_FINDER = ScopedTorchProxyFinder()


def _scoped_c_import(
    name: str,
    globals_dict: Any = None,
    locals_dict: Any = None,
    fromlist: Any = None,
    level: int = 0,
    caller_path: str | None = None,
    return_leaf: bool = False,
) -> Any:
    """Entry point invoked by link-time ``--wrap=PyImport_*`` C++ shims.

    Returns the scoped ``ProxyModule`` (or local override) when a C/C++
    extension imports an unblocked ``torch*`` module within an active lexical
    scope, or ``None`` to tell the C shim to fall back to ``__real_PyImport_*``.
    """
    if (
        level != 0
        or not isinstance(name, str)
        or not _is_torch_module(name)
        or _is_torch_proxy_blocked_module(name)
    ):
        return None

    finder = SCOPED_TORCH_PROXY_FINDER
    if not finder._is_c_import_in_scope(globals_dict, caller_path):
        return None

    if return_leaf:
        with finder._lock:
            overrides = finder._scoped_sys._scoped_modules._local_overrides
            override = overrides.get(name, _SCOPED_MODULES_MISSING)
            if (
                override is not _SCOPED_MODULES_MISSING
                and override is not _SCOPED_MODULES_DELETED
            ):
                if override is None:
                    raise ModuleNotFoundError(
                        f"import of {name} halted; None in sys.modules",
                        name=name,
                    )
                return override
            return finder._build_scoped_proxy(name, finder._proxy_table)

    return finder._scoped_import(
        name,
        globals_dict,
        locals_dict,
        fromlist or (),
        level,
    )


def _clear_torch_proxy_modules():
    for name, module in list(sys.modules.items()):
        if _is_torch_module(name) and isinstance(module, ProxyModule):
            del sys.modules[name]


def _swap_torch_modules_to_cache():
    for name, module in list(sys.modules.items()):
        if _is_torch_module(name):
            if not isinstance(module, ProxyModule):
                TORCH_MODULES_CACHE[name] = sys.modules[name]
            del sys.modules[name]


def _copy_torch_modules_from_cache():
    for name in list(TORCH_MODULES_CACHE):
        assert _is_torch_module(name), f"`{name}` is not a PyTorch module"
        sys.modules[name] = TORCH_MODULES_CACHE[name]


def _modify_scope_of_torch_proxy(
    scope: set[str] | None,
    *,
    silent: bool = False,
) -> None:
    def _warn_or_not(msg: str):
        if silent:
            return
        warnings.warn(msg)

    if TORCH_PROXY_FINDER not in sys.meta_path:
        TORCH_PROXY_FINDER._set_scope(scope)
        return

    if TORCH_PROXY_FINDER._globally_enabled:
        if scope is not None:
            _warn_or_not(
                "PyTorch already enabled globally, scope modification ignored."
            )
        TORCH_PROXY_FINDER._set_scope(scope)
        return
    if scope is None:
        _warn_or_not(
            "Enabling PyTorch compat globally, previous scope will be ignored."
        )
        TORCH_PROXY_FINDER._globally_enabled = True
        return
    if scope != TORCH_PROXY_FINDER._local_enabled_scope:
        _warn_or_not(
            f"Extending PyTorch compat scope, previous scope: {TORCH_PROXY_FINDER._local_enabled_scope}, new scope: {scope}."
        )
    TORCH_PROXY_FINDER._local_enabled_scope |= scope


def _parse_scope(scope: str | Iterable[str] | None) -> set[str] | None:
    if scope is None:
        return None
    if isinstance(scope, str):
        return {scope}
    return set(scope)


def _use_legacy_scoped_proxy() -> bool:
    """Fallback switch for the pre-lexical scoped implementation."""
    return os.environ.get("PADDLE_COMPAT_LEGACY_SCOPED_PROXY") == "1"


def _enable_scoped_compat(scope: set[str]) -> None:
    """Declare a lexical scope: in-scope modules import ``torch`` as a proxy.

    The real torch is left where it is -- no ``sys.modules`` sweep -- and the
    global-mode finder is not registered.
    """
    _register_compat_override()
    SCOPED_TORCH_PROXY_FINDER.extend_scope(scope)
    if SCOPED_TORCH_PROXY_FINDER not in sys.meta_path:
        sys.meta_path.insert(0, SCOPED_TORCH_PROXY_FINDER)


class _CompatLevel(enum.Flag):
    """The mechanisms behind the numeric ``level`` of ``enable_compat``:
    ``1`` = module proxy, ``2`` = API alias, ``3`` = both."""

    MODULE_PROXY = 1
    API_ALIAS = 2


def _current_compat_level() -> _CompatLevel:
    """The mechanisms that are currently installed."""
    level = _CompatLevel(0)
    if TORCH_PROXY_FINDER in sys.meta_path:
        level |= _CompatLevel.MODULE_PROXY
    if _PADDLE_NAMESPACE_SAVED:
        level |= _CompatLevel.API_ALIAS
    return level


def enable_compat(
    *,
    scope: _ScopeType = None,
    blocked_modules: _ScopeType = None,
    backend: Literal["torch"] = "torch",
    silent: bool = False,
    level: int = 1,
) -> None:
    """
    Enable the requested PyTorch compatibility mechanisms.

    Args:
        scope (str or Iterable[str], optional): Specific module or modules to enable
            the torch proxy for at level 1 or 3. Must be declared *before* importing
            the target package; in-scope modules resolve ``import torch*``,
            ``sys.modules["torch*"]``, ``importlib.import_module("torch*")``,
            and ``importlib.util.find_spec("torch*")`` via a private lexical
            proxy table without modifying global ``sys.modules["torch*"]``.
            Scope declarations persist
            across ``disable_compat()`` calls. If None, enables the torch proxy
            globally. Defaults to None.
        blocked_modules (str or Iterable[str], optional): Specific module or modules to
            exclude from the torch proxy at level 1 or 3. Defaults to None.
        backend (str, optional): The backend to enable compat for. Currently only
            "torch" is supported. Defaults to "torch".
        silent (bool, optional): If True, suppresses warnings about scope changes.
            Defaults to False.
        level (int, optional): The compatibility level. ``1`` (default) enables
            the ``torch -> paddle`` proxy, ``2`` aliases the torch-aligned
            ``paddle.compat.*`` APIs onto ``paddle.*`` and ``paddle.Tensor``,
            and ``3`` enables both. Defaults to 1.

    Example:
        .. code-block:: pycon
            :name: enable-compat-in-global-scope

            >>> import paddle
            >>> paddle.enable_compat()  # Enable torch compat globally
            >>> import torch  # type: ignore[import-not-found] # This will import paddle as torch
            >>> assert torch.sin is paddle.sin
            >>> paddle.disable_compat()  # Disable torch compat

        .. code-block:: pycon
            :name: enable-compat-in-specific-scope

            >>> import paddle
            >>> paddle.enable_compat(scope={"triton"})  # Enable torch compat for 'triton' module only
            >>> import triton  # type: ignore[import-untyped] # All `import torch` inside `triton` will proxy to paddle
            >>> try:
            ...     import torch  # type: ignore[import-not-found] # This will raise ModuleNotFoundError
            ... except ModuleNotFoundError:
            ...     print("PyTorch compat is not enabled globally.")
            >>> paddle.disable_compat()  # Disable torch compat
    """
    assert backend == "torch", f"Unsupported backend: {backend}"

    if level not in {1, 2, 3}:
        raise ValueError(
            f"Unsupported level: {level}. It should be 1, 2, or 3."
        )

    compat_level = _CompatLevel(level)
    if _CompatLevel.MODULE_PROXY in compat_level:
        blocked_modules = _parse_scope(blocked_modules)
        if blocked_modules is not None:
            extend_torch_proxy_blocked_modules(blocked_modules)
        scope = _parse_scope(scope)
        if scope is not None and not _use_legacy_scoped_proxy():
            _enable_scoped_compat(scope)
        else:
            with _GLOBAL_COMPAT_LOCK:
                _register_compat_override()
                _swap_torch_modules_to_cache()
                _modify_scope_of_torch_proxy(scope, silent=silent)
                sys.meta_path.insert(0, TORCH_PROXY_FINDER)
        if _CompatLevel.API_ALIAS in compat_level:
            _apply_paddle_namespace_aliases()
    else:
        _apply_paddle_namespace_aliases()


def disable_compat() -> None:
    """
    Disable the active compatibility mechanisms.

    Example:
        .. code-block:: pycon

            >>> import paddle
            >>> paddle.enable_compat()  # Enable torch compat globally
            >>> import torch  # type: ignore[import-not-found] # This will import paddle as torch
            >>> assert torch.sin is paddle.sin
            >>> paddle.disable_compat()  # Disable torch compat
            >>> try:
            ...     import torch  # This will raise ModuleNotFoundError
            ... except ModuleNotFoundError:
            ...     print("PyTorch compat is disabled.")
    """
    with _GLOBAL_COMPAT_LOCK:
        if (
            TORCH_PROXY_FINDER not in sys.meta_path
            and not _PADDLE_NAMESPACE_SAVED
        ):
            if SCOPED_TORCH_PROXY_FINDER not in sys.meta_path:
                warnings.warn("torch compat is not installed.")
            return

        if TORCH_PROXY_FINDER in sys.meta_path:
            sys.meta_path.remove(TORCH_PROXY_FINDER)
            _clear_torch_proxy_modules()
            _copy_torch_modules_from_cache()

        _restore_paddle_namespace_aliases()


@contextmanager
def use_compat_guard(
    *,
    enable: bool = True,
    scope: _ScopeType = None,
    silent: bool = False,
) -> Generator[None, None, None]:
    """
    Context manager to temporarily enable or disable the PyTorch compat.

    When `enable` is True (default), the PyTorch compat is enabled for the duration
    of the context and restored to its previous state afterwards. When `enable`
    is False, compat is disabled for the duration of the context and restored
    afterwards.

    Args:
        enable (bool, optional): Whether to enable or disable the PyTorch compat
            within the context. Defaults to True.
        scope (str or Iterable[str], optional): Specific module or modules to enable
            PyTorch compat for. If None, uses the global scope. Defaults to None.
        silent (bool, optional): If True, suppresses warnings about scope changes.
            Defaults to False.

    Example:
        .. code-block:: pycon

            >>> import paddle

            >>> with paddle.use_compat_guard():
            ...     # code that requires the Torch compat to be enabled
            ...     import torch  # type: ignore[import-not-found]
            ...
            ...     assert torch.sin is paddle.sin
            ...     # Temporarily disable the Torch compat
            ...     with paddle.use_compat_guard(enable=False):
            ...         try:
            ...             import torch
            ...         except ModuleNotFoundError:
            ...             print("Torch compat is disabled within this block.")
            ...     # Torch compat is re-enabled here
            ...     import torch
            ...
            ...     assert torch.sin is paddle.sin
    """
    global _GLOBAL_COMPAT_GUARD_DEPTH, _GLOBAL_COMPAT_GUARD_BASE_STATE
    scope = _parse_scope(scope)
    if enable and scope is not None and not _use_legacy_scoped_proxy():
        # Lexical scope declaration stays installed; leaving the guard touches
        # neither sys.modules nor sys.meta_path.
        _enable_scoped_compat(scope)
        yield
        return
    if enable:
        cur_tid = threading.get_ident()
        with _GLOBAL_COMPAT_LOCK:
            other_active = any(
                tid != cur_tid for tid in _GLOBAL_COMPAT_GUARD_THREADS
            )
            if other_active and not silent:
                warnings.warn(
                    "use_compat_guard() in global/legacy mode is not isolated "
                    "across concurrent threads; prefer "
                    "enable_compat(scope=...) for thread-safe lexical scoping.",
                    category=UserWarning,
                    stacklevel=3,
                )
            already_has_torch_proxy = TORCH_PROXY_FINDER in sys.meta_path
            original_local_enabled_scope = set(
                TORCH_PROXY_FINDER._local_enabled_scope
            )
            original_globally_enabled = TORCH_PROXY_FINDER._globally_enabled
            if _GLOBAL_COMPAT_GUARD_DEPTH == 0:
                _GLOBAL_COMPAT_GUARD_BASE_STATE = (
                    already_has_torch_proxy,
                    original_local_enabled_scope,
                    original_globally_enabled,
                )
            _GLOBAL_COMPAT_GUARD_DEPTH += 1
            _GLOBAL_COMPAT_GUARD_THREADS[cur_tid] = (
                _GLOBAL_COMPAT_GUARD_THREADS.get(cur_tid, 0) + 1
            )
            already_matching = already_has_torch_proxy and (
                (original_globally_enabled and scope is None)
                or (original_local_enabled_scope == (scope or set()))
            )
            if not already_matching:
                try:
                    if already_has_torch_proxy:
                        _modify_scope_of_torch_proxy(scope, silent=silent)
                    else:
                        enable_compat(scope=scope, silent=silent)
                except BaseException:
                    _GLOBAL_COMPAT_GUARD_DEPTH -= 1
                    rem = _GLOBAL_COMPAT_GUARD_THREADS[cur_tid] - 1
                    if rem <= 0:
                        _GLOBAL_COMPAT_GUARD_THREADS.pop(cur_tid, None)
                    else:
                        _GLOBAL_COMPAT_GUARD_THREADS[cur_tid] = rem
                    if _GLOBAL_COMPAT_GUARD_DEPTH == 0:
                        _GLOBAL_COMPAT_GUARD_BASE_STATE = None
                    raise
        try:
            yield
        finally:
            with _GLOBAL_COMPAT_LOCK:
                _GLOBAL_COMPAT_GUARD_DEPTH -= 1
                rem = _GLOBAL_COMPAT_GUARD_THREADS.get(cur_tid, 1) - 1
                if rem <= 0:
                    _GLOBAL_COMPAT_GUARD_THREADS.pop(cur_tid, None)
                else:
                    _GLOBAL_COMPAT_GUARD_THREADS[cur_tid] = rem
                if _GLOBAL_COMPAT_GUARD_DEPTH == 0:
                    base_state = _GLOBAL_COMPAT_GUARD_BASE_STATE
                    _GLOBAL_COMPAT_GUARD_BASE_STATE = None
                    if base_state is not None:
                        (
                            base_enabled,
                            base_local_scope,
                            base_globally_enabled,
                        ) = base_state
                        TORCH_PROXY_FINDER._local_enabled_scope = (
                            base_local_scope
                        )
                        TORCH_PROXY_FINDER._globally_enabled = (
                            base_globally_enabled
                        )
                        if not base_enabled:
                            disable_compat()
                elif not any(
                    tid != cur_tid for tid in _GLOBAL_COMPAT_GUARD_THREADS
                ):
                    TORCH_PROXY_FINDER._local_enabled_scope = (
                        original_local_enabled_scope
                    )
                    TORCH_PROXY_FINDER._globally_enabled = (
                        original_globally_enabled
                    )
                    if not already_has_torch_proxy:
                        disable_compat()
    else:
        with _GLOBAL_COMPAT_LOCK:
            already_has_torch_proxy = TORCH_PROXY_FINDER in sys.meta_path
            original_local_enabled_scope = set(
                TORCH_PROXY_FINDER._local_enabled_scope
            )
            original_globally_enabled = TORCH_PROXY_FINDER._globally_enabled
            if not already_has_torch_proxy:
                should_restore = False
            else:
                should_restore = True
                disable_compat()
        if not should_restore:
            yield
            return
        try:
            yield
        finally:
            with _GLOBAL_COMPAT_LOCK:
                enable_compat(scope=None, silent=True)
                TORCH_PROXY_FINDER._local_enabled_scope = (
                    original_local_enabled_scope
                )
                TORCH_PROXY_FINDER._globally_enabled = original_globally_enabled


def extend_torch_proxy_blocked_modules(modules: Iterable[str]) -> None:
    """Add modules to the PyTorch proxy blocked list.

    Two kinds of names are accepted:

    - A consumer package name. The package will not use PyTorch compat when
      imported, and its functions will not trigger PyTorch compat when called.
      By default, some modules are already in the blocked list, such as
      'tvm_ffi'.
    - A ``torch.*`` name. Modules that *are* under PyTorch compat still get the
      real submodule for that name instead of a proxy. Use this for ``torch.*``
      names that have no ``paddle.*`` counterpart, which would otherwise fail
      the proxy lookup with ``ModuleNotFoundError``.

    A name also covers its submodules, so blocking ``torch.utils.hipify`` also
    blocks ``torch.utils.hipify.hipify_python``.

    Args:
        modules(Iterable[str]): An iterable of module names to block from PyTorch compat.

    Example:
        .. code-block:: pycon

            >>> import paddle
            >>> paddle.enable_compat()  # Enable torch compat globally
            >>> # Add 'my_custom_module' to the blocked list
            >>> paddle.compat.extend_torch_proxy_blocked_modules(['my_custom_module'])
            >>> # doctest: +SKIP('my_custom_module is not available')
            >>> import my_custom_module  # type: ignore[import-not-found] # This import will not use torch compat

        Blocking a ``torch.*`` name instead: ``torch.utils.cpp_extension``
        internally runs ``from .hipify import hipify_python``, which resolves to
        ``torch.utils.hipify``. There is no ``paddle.utils.hipify``, so the
        proxy lookup fails; blocking the name sends it to the real torch.

        .. code-block:: pycon

            >>> import paddle
            >>> paddle.compat.extend_torch_proxy_blocked_modules({'torch.utils.hipify'})
    """
    TORCH_PROXY_BLOCKED_MODULES.update(modules)


def paddle_triton_fun():
    """
    Enable the triton support and return triton module.
    Args: None.
    Returns: triton module

    Example:
        .. code-block:: pycon

            >>> # doctest: +REQUIRES(env:GPU)
            >>> from paddle.compat import paddle_triton_fun
            >>> triton = paddle_triton_fun()
            >>> import triton.language as tl

            >>> @triton.jit
            >>> def add_kernel(X, Y, Z, N, BLOCK: tl.constexpr):
            ...     pid = tl.program_id(0)
            ...     offs = pid * BLOCK + tl.arange(0, BLOCK)
            ...     mask = offs < N
            ...     x = tl.load(X + offs, mask=mask)
            ...     y = tl.load(Y + offs, mask=mask)
            ...     tl.store(Z + offs, x + y, mask=mask)
    """
    enable_compat(scope={"triton"})
    import triton

    return triton
