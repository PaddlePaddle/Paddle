# Copyright (c) 2021 PaddlePaddle Authors. All Rights Reserved.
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

import contextlib
import contextvars
import copy
import dataclasses
import functools
import random
import threading
import weakref
from typing import TYPE_CHECKING, Any, TypedDict

import numpy as np

import paddle
from paddle import framework
from paddle.autograd import PyLayer
from paddle.base.framework import EagerParamBase
from paddle.base.wrapped_decorator import copy_signature
from paddle.distributed.fleet.meta_parallel.parallel_layers.random import (
    get_rng_state_tracker,
)
from paddle.framework import core, in_dynamic_mode

from ..utils.log_util import logger
from .async_offload import _manager as _async_offload_manager

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from typing_extensions import NotRequired

    from paddle.nn import Sequential

    class _Ctx(TypedDict):
        segments: int = 1
        preserve_rng_state: NotRequired[bool]


__all__ = []


class RecomputeContext:
    """
    A thread-safe context manager and decorator for tracking whether the current
    execution is inside a recompute phase.

    RecomputeContext uses a thread-local flag to mark when code is running within a
    recompute region. It can be used as a context manager (``with`` statement) or as
    a decorator to automatically set and clear the recompute-active state. This allows
    downstream code to query ``is_in_recompute()`` and adapt its behavior accordingly
    (e.g., skipping certain logging or side effects during recomputation).

    Parameters:
        None.

    Returns:
        RecomputeContext: A recompute context instance that can be used as a context
            manager or decorator.

    Examples:
        .. code-block:: pycon

            >>> from paddle.distributed.fleet.utils import is_in_recompute

            >>> # Usage as a context manager
            >>> ctx = RecomputeContext()
            >>> print(ctx.active)
            False
            >>> with ctx:
            ...     print(ctx.active)
            True
            >>> print(ctx.active)
            False

            >>> # Usage as a decorator
            >>> ctx = RecomputeContext()
            >>> @ctx
            ... def my_forward(x):
            ...     return is_in_recompute()
            >>> print(my_forward(None))
            True
    """

    def __init__(self):
        self._local = threading.local()

    @property
    def active(self) -> bool:
        return getattr(self._local, 'active', False)

    def __enter__(self):
        self._local.active = True
        return self

    def __exit__(self, *_exc):
        self._local.active = False
        return False

    def __call__(self, fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            with self:
                return fn(*args, **kwargs)

        copy_signature(fn, wrapper)

        return wrapper


_recompute_context = RecomputeContext()

# Thread-local that holds the active RecomputeFunction ctx object while
# run_function executes (both the no-grad first pass and the has-grad recompute
# pass in backward). External callers that need a stable, per-segment unique
# key should call current_recompute_segment_id(); it returns id(ctx), which is
# identical in both passes of one segment because backward hands the original
# ctx back to run_function.
_recompute_segment_holder = threading.local()


@contextlib.contextmanager
def _recompute_segment(ctx):
    """Publish *ctx* as the active recompute segment for the current thread.

    Saves and restores the previous value so nested segments work correctly:
    the inner segment's ctx is visible while it executes; the outer ctx is
    restored when the inner segment exits.
    """
    previous = getattr(_recompute_segment_holder, 'ctx', None)
    _recompute_segment_holder.ctx = ctx
    try:
        yield
    finally:
        _recompute_segment_holder.ctx = previous


def current_recompute_segment_id() -> int | None:
    """Return the id of the active recompute segment ctx, or ``None``.

    Returns ``id(ctx)`` while inside a :class:`RecomputeFunction` segment.
    The same value is returned in both the no-grad first pass and the
    has-grad recompute pass, because backward hands the original ctx back
    to ``run_function``.

    Returns ``None`` outside any recompute segment.

    Example::

        >>> from paddle.distributed.fleet.recompute import current_recompute_segment_id
        >>> seg_id = current_recompute_segment_id()
        >>> if seg_id is not None:
        ...     frames[seg_id] = compute_frame(...)
    """
    ctx = getattr(_recompute_segment_holder, 'ctx', None)
    return None if ctx is None else id(ctx)


def is_in_recompute() -> bool:
    """
    Check whether the current thread is executing inside a recompute context.

    This function inspects the global ``_recompute_context`` to determine if the
    current thread is within an active recompute phase. It is typically used inside
    forward computations to detect whether the execution is a normal forward pass
    or a recompute (re-forward) pass triggered during backpropagation, so that
    certain operations (e.g., logging, random state management) can be skipped or
    adjusted accordingly.

    Parameters:
        None.

    Returns:
        bool: ``True`` if the current thread is inside a recompute context,
            ``False`` otherwise.

    Examples:
        .. code-block:: pycon

            >>> from paddle.distributed.fleet.utils import is_in_recompute
            >>> # Outside any recompute context
            >>> print(is_in_recompute())
            False

            >>> from paddle.distributed.fleet.utils.__init__ import RecomputeContext
            >>> ctx = RecomputeContext()
            >>> with ctx:
            ...     print(is_in_recompute())
            True
    """
    return _recompute_context.active


def _varbase_help(param):
    state = copy.deepcopy(param.__dict__)
    new_param = EagerParamBase(
        shape=param.shape,
        dtype=param.dtype,
        trainable=param.trainable,
        name=param.name,
        **state,
    )
    param._share_buffer_to(new_param)
    return new_param


def detach_variable(inputs):
    out = []
    for inp in inputs:
        if not isinstance(inp, core.eager.Tensor) and (
            type(inp) is not tuple or not isinstance(inp[0], core.eager.Tensor)
        ):
            # the inp is not a tensor or not a tuple of tensors
            out.append(inp)
            continue

        if isinstance(inp, EagerParamBase):
            out.append(_varbase_help(inp))
            continue

        if type(inp) is tuple:
            detach_inp = []
            for i in inp:
                # detach all tensors in the tuple
                if not isinstance(i, core.eager.Tensor):
                    raise TypeError(
                        f"recompute: tuple input contains a non-Tensor element "
                        f"{type(i).__name__}; every element of a tuple passed "
                        f"into a recompute() segment must be a Tensor"
                    )

                if isinstance(i, EagerParamBase):
                    detach_inp.append(_varbase_help(i))
                else:
                    tmp_i = i.detach()
                    tmp_i.stop_gradient = i.stop_gradient
                    detach_inp.append(tmp_i)

            out.append(tuple(detach_inp))
            continue

        x = inp.detach()
        x.stop_gradient = inp.stop_gradient
        out.append(x)
    return tuple(out)


def check_recompute_necessary(inputs):
    necessary_for_each_input = []
    for input_ in inputs:
        if isinstance(input_, paddle.Tensor):
            necessary_for_each_input.append(input_.stop_gradient)
        elif type(input_) is tuple:
            for i in input_:
                # traverse all tensors in the tuple
                if isinstance(i, paddle.Tensor):
                    necessary_for_each_input.append(i.stop_gradient)
    if all(necessary_for_each_input):
        logger.warning(
            "[Recompute]: None of the inputs to current recompute block need grad, "
            "therefore there is NO need to recompute this block in backward !"
        )


def _closure_cell_values(run_function):
    """Return cell contents of ``run_function``'s ``__closure__`` as a tuple.

    Supports plain functions/lambdas and ``paddle.nn.Layer`` (uses ``forward``).
    Deep Tensor extraction is done by the C++ side of ``_hold_tensors``.
    """
    fn = (
        run_function.forward
        if isinstance(run_function, paddle.nn.Layer)
        else run_function
    )
    closure = getattr(fn, '__closure__', None) or ()
    values = []
    for cell in closure:
        try:
            values.append(cell.cell_contents)
        except ValueError:  # empty cell
            pass
    return tuple(values)


class CustomStatesManager:
    """CustomStatesManager"""

    def __init__(self):
        """__init__"""
        self.custom_get_state_func = None
        self.custom_set_state_func = None

    def set_custom_get_state_func(self, custom_get_state_func):
        if self.custom_get_state_func is not None:
            raise TypeError(
                "The custom_state_manager does not support duplicate settings."
            )
        self.custom_get_state_func = custom_get_state_func

    def set_custom_set_state_func(self, custom_set_state_func):
        if self.custom_set_state_func is not None:
            raise TypeError(
                "The custom_state_manager does not support duplicate settings."
            )
        self.custom_set_state_func = custom_set_state_func


custom_state_manager = CustomStatesManager()


@contextlib.contextmanager
def _switch_rng_index(target_index: list[int]):
    prev_index = paddle.incubate.get_rng_state(use_index=True)
    if prev_index != target_index:
        paddle.incubate.set_rng_state(target_index, use_index=True)
    try:
        yield
    finally:
        if paddle.incubate.get_rng_state(use_index=True) != prev_index:
            paddle.incubate.set_rng_state(prev_index, use_index=True)


@contextlib.contextmanager
def switch_rng_state_tracker(
    rng_state,
    tracker,
    numpy_state,
    random_state,
    custom_state=None,
    custom_get_state_func=None,
    custom_set_state_func=None,
):
    if custom_state is not None:
        if custom_get_state_func is None:
            raise TypeError(
                "custom_get_state_func must be provided when custom_state "
                "is not None"
            )
        if custom_set_state_func is None:
            raise TypeError(
                "custom_set_state_func must be provided when custom_state "
                "is not None"
            )
    if (custom_get_state_func is None) != (custom_set_state_func is None):
        raise TypeError(
            "custom_get_state_func and custom_set_state_func must be provided "
            "together"
        )

    orig_rng_state = paddle.get_rng_state()
    orig_rng_tracker = get_rng_state_tracker().get_states_tracker()
    orig_numpy_state = (
        np.random.get_state() if numpy_state is not None else None
    )
    orig_random_state = random.getstate() if random_state is not None else None
    try:
        paddle.set_rng_state(rng_state)
        get_rng_state_tracker().set_states_tracker(tracker)
        if numpy_state is not None:
            np.random.set_state(numpy_state)
        if random_state is not None:
            random.setstate(random_state)
        if custom_get_state_func is None:
            yield
        else:
            orig_custom_state = custom_get_state_func()
            try:
                custom_set_state_func(custom_state)
                yield
            finally:
                custom_set_state_func(orig_custom_state)
    finally:
        paddle.set_rng_state(orig_rng_state)
        get_rng_state_tracker().set_states_tracker(orig_rng_tracker)
        if orig_numpy_state is not None:
            np.random.set_state(orig_numpy_state)
        if orig_random_state is not None:
            random.setstate(orig_random_state)


class _RCSpec:
    """Structure of a recompute segment's call, with every Tensor pulled out.

    ``args`` / ``kwargs`` keep the original objects (used by the forward pass);
    ``unflatten`` rebuilds an equivalent call from replacement tensors.

    Instances are deliberately tiny (no ``__dict__``): one spec is
    created per ``recompute`` call and kept alive on the PyLayer ctx.
    """

    __slots__ = ("args", "kwargs", "unflatten", "handle")

    def __init__(self, args, kwargs, unflatten):
        self.args = args
        self.kwargs = kwargs
        self.unflatten = unflatten
        self.handle = None


def _rebuild_dataclass(node, names, rs):
    """Rebuild a dataclass with replacement field values.

    ``copy.copy`` + ``object.__setattr__`` instead of ``dataclasses.replace``:
    ``replace()`` raises on ``init=False`` fields ("cannot be specified with
    replace()"), re-runs ``__init__`` / ``__post_init__``, and only accepts
    constructor arguments. A shallow copy plus direct slot writes is compatible
    with ``frozen=True`` and ``slots=True`` dataclasses and never re-runs
    construction. ``InitVar`` fields are not in ``dataclasses.fields()`` so the
    copy carries them over untouched.
    """

    def rebuild(it):
        clone = copy.copy(node)
        for n, r in zip(names, rs):
            object.__setattr__(clone, n, r(it))
        return clone

    return rebuild


def _rebuild_dict(node, keys, rs):
    """Rebuild a dict (or subclass) with replacement values.

    ``type(node) is dict`` -- plain dicts are rebuilt with the dict-pairs
    constructor. Dict subclasses (``defaultdict`` / ``Counter`` / ...) cannot:
    ``defaultdict(generator)`` raises (first argument must be callable or None),
    ``Counter(generator)`` treats the pairs as plain elements. A shallow copy +
    ``clear()`` + per-key writes preserves ``default_factory``, counts and order.
    """

    if type(node) is dict:

        def rebuild(it):
            return {k: r(it) for k, r in zip(keys, rs)}

        return rebuild

    def rebuild(it):
        clone = copy.copy(node)
        clone.clear()
        for k, r in zip(keys, rs):
            clone[k] = r(it)
        return clone

    return rebuild


def _rebuild_list(node, rs):
    """Rebuild a list (or subclass) with replacement values.

    ``type(node) is list`` -- plain lists are rebuilt with a comprehension.
    List subclasses cannot be rebuilt with ``type(node)(generator)``: a
    non-default ``__init__`` may not accept an iterable, so that would throw or
    build a wrong object. A shallow copy + ``clear()`` + per-element ``append``
    preserves the subclass (and its extra state) without re-running
    construction, mirroring the dict-subclass path.
    """

    if type(node) is list:

        def rebuild(it):
            return [r(it) for r in rs]

        return rebuild

    def rebuild(it):
        clone = copy.copy(node)
        clone.clear()
        for r in rs:
            clone.append(r(it))
        return clone

    return rebuild


def _rc_flatten(args, kwargs, flatten_containers=False):
    """Return ``(leaves, spec)``: the call's Tensor inputs, in order.

    Flattening rules:

    * Default: nested containers (``dict`` / dataclass / ``list`` /
      ``namedtuple`` / plain ``tuple``) stay by reference. They are a constant
      slot: no gradient slot, no ``save_for_backward`` hold, no rebuild. This is
      the historical reentrant contract.
    * A ``paddle.Tensor`` argument becomes a leaf, and so does a direct Tensor
      element of a top-level plain tuple (the legacy top-level tuple expansion).
      A plain tuple nested inside another container is NOT expanded by default;
      it flattens only when ``flatten_containers`` / a marker opts it in. A
      ``stop_gradient=True`` top-level Tensor still takes a slot and returns
      ``None`` in backward.
    * An object with ``__recompute_tree__`` (returns ``(tensors, rebuild)``) is
      always flattened. Its grad-requiring tensors become leaves. Takes
      precedence over the flags below.
    * A container with ``__recompute_flatten__ = True`` (class or instance
      attribute) opts its whole subtree in.
    * ``recompute(..., flatten_containers=True)`` opts every container in.

    Which Tensors become leaves:

    * Only ``stop_gradient=False`` Tensors. A ``stop_gradient=True`` Tensor has
      no gradient to carry, so a slot would only add a hold that blocks
      pipeline-parallel ``_clear_dataptr`` release; it stays by reference.
    * Non-tensor values (``int`` / ``str`` / ``None`` / functions / handles)
      stay by reference too. Same as the old ``ctx.inputs.append(arg)``.

    ``unflatten`` hands out leaves 1:1 in collection order. Pack and restore
    sides cannot disagree.

    Two guards:

    * Cycle detection. A path-scoped set of container ``id()``s catches a
      container that directly or transitively contains itself. It raises a
      clear ``ValueError`` instead of a ``RecursionError``. Path-scoped means a
      container shared by two siblings (a DAG) is still flattened in both.
    * Dedup. An ``id()``-keyed cache gives a Tensor reachable by two paths one
      slot and one hold. Aliases reuse the cell, filled once on first use.
    """
    leaves = []
    # id(tensor) -> single-slot cell, filled once in unflatten then reused.
    leaf_cells = {}
    # Container ids on the current recursion path (cycle detection only).
    path = set()

    def _leaf(node):
        # One slot per distinct Tensor; aliases share a filled-once cell.
        key = id(node)
        cell = leaf_cells.get(key)
        if cell is None:
            cell = [None]
            leaf_cells[key] = cell
            leaves.append(node)

            def thunk(it, cell=cell):
                cell[0] = next(it)
                return cell[0]

            return thunk
        return lambda it, cell=cell: cell[0]

    def visit(node, flatten):
        if isinstance(node, paddle.Tensor):
            if not node.stop_gradient:
                return _leaf(node)
            # stop_gradient=True: no gradient to carry; keep by reference.
            return lambda it: node
        hook = getattr(node, "__recompute_tree__", None)
        if hook is not None:
            ret = hook()
            if not isinstance(ret, (tuple, list)) or len(ret) != 2:
                raise TypeError(
                    f"__recompute_tree__() of {type(node).__name__} must return "
                    f"a (tensors, rebuild) pair, got {type(ret).__name__}"
                )
            sub, rebuild = ret
            if not callable(rebuild):
                raise TypeError(
                    f"__recompute_tree__() of {type(node).__name__} must return "
                    f"a callable rebuild, got {type(rebuild).__name__}"
                )
            tensors = []
            for s in sub:
                if not isinstance(s, paddle.Tensor):
                    raise TypeError(
                        f"__recompute_tree__() of {type(node).__name__} returned "
                        f"a non-Tensor member {type(s).__name__}; every element "
                        f"of the first return value must be a paddle.Tensor"
                    )
                tensors.append(s)
            rs = [visit(s, True) for s in tensors]
            return lambda it: rebuild([r(it) for r in rs])

        is_dataclass = dataclasses.is_dataclass(node) and not isinstance(
            node, type
        )
        is_container = is_dataclass or isinstance(node, (dict, list, tuple))
        if is_container and (
            flatten or getattr(node, "__recompute_flatten__", False)
        ):
            # Cycle guard. A self-containing container would recurse forever.
            # Path-scoped: a DAG shared by siblings is still fine; only a
            # container on its own ancestor chain trips it.
            cid = id(node)
            if cid in path:
                raise ValueError(
                    f"recompute flatten: cyclic container of type "
                    f"{type(node).__name__} detected (a container directly or "
                    f"transitively contains itself); cannot flatten it into "
                    f"gradient slots"
                )
            path.add(cid)
            try:
                if is_dataclass:
                    names = [f.name for f in dataclasses.fields(node)]
                    rs = [visit(getattr(node, n), True) for n in names]
                    return _rebuild_dataclass(node, names, rs)
                if isinstance(node, dict):
                    keys = list(node)
                    rs = [visit(node[k], True) for k in keys]
                    return _rebuild_dict(node, keys, rs)
                if isinstance(node, tuple) and hasattr(node, "_fields"):
                    # namedtuple: positional __new__ matches fields, lossless.
                    rs = [visit(v, True) for v in node]
                    return lambda it: type(node)(*[r(it) for r in rs])
                if isinstance(node, list):
                    # Plain list: comprehension. List subclass: shallow copy +
                    # refill. Both via _rebuild_list, never type(node)(gen).
                    rs = [visit(v, True) for v in node]
                    return _rebuild_list(node, rs)
                if type(node) is tuple:
                    rs = [visit(v, True) for v in node]
                    return lambda it: tuple(r(it) for r in rs)
                # Tuple subclass without _fields: __new__ signature unknown and
                # tuples are immutable, so type(node)(gen) may throw or build a
                # wrong object. Keep by reference (subtree not flattened).
                return lambda it: node
            finally:
                path.discard(cid)

        # Default (no flatten / no opt-in marker): every non-top-level container
        # stays by reference as a constant slot. This includes a plain tuple
        # nested inside a top-level tuple -- only the top-level tuple's direct
        # Tensor elements are expanded (handled in visit_top); a nested tuple is
        # flattened only when flatten_containers / a marker opts it in.
        return lambda it: node  # constant slot: kept by reference

    def visit_top(node):
        # A grad-requiring top-level Tensor shares the id()-keyed dedup cache,
        # so a Tensor that is both a top-level arg and a flattened container
        # member takes one slot / one hold. A stop_gradient=True top-level
        # Tensor keeps the legacy dedicated slot (backward returns None for it).
        if isinstance(node, paddle.Tensor):
            if not node.stop_gradient:
                return _leaf(node)
            leaves.append(node)
            return lambda it: next(it)
        if type(node) is tuple:
            rs = [
                visit_top(v)
                if isinstance(v, paddle.Tensor)
                else visit(v, flatten_containers)
                for v in node
            ]
            return lambda it: tuple(r(it) for r in rs)
        return visit(node, flatten_containers)

    try:
        r_args = [visit_top(a) for a in args]
        r_kw = {k: visit_top(v) for k, v in kwargs.items()}
    finally:
        # Drop the recursive closures so they don't retain tensor leaves until
        # cyclic GC runs (some training loops disable it).
        visit_top = visit = None

    def unflatten(tensors):
        it = iter(tensors)
        return (
            tuple(r(it) for r in r_args),
            {k: r(it) for k, r in r_kw.items()},
        )

    return leaves, _RCSpec(tuple(args), dict(kwargs), unflatten)


@dataclasses.dataclass(frozen=True)
class _EnvSnapshot:
    """Immutable snapshot of RNG, AMP, dtype, and grad state at forward entry or a pause point."""

    default_dtype: str
    grad_enabled: bool
    is_fw_autocast: bool
    amp_level: str
    amp_dtype: str
    amp_use_promote: bool
    amp_white_list: Any
    amp_black_list: Any
    entry_rng_index: list[int] | None = None
    active_rng_index: list[int] | None = None
    fw_rng_state: Any = None
    fwd_rng_state_tracker: Any = None
    fwd_numpy_state: Any = None
    fwd_random_state: Any = None
    fwd_custom_state: Any = None


class RecomputeState:
    """Saves and restores forward RNG, AMP, dtype, grad, and recompute context,
    supporting mid-replay pause and resume via ``pause()``.
    """

    def __init__(
        self,
        preserve_rng_state: bool = True,
        preserve_external_rng_state: bool = True,
        custom_get_state_func: Callable[[], Any] | None = None,
        custom_set_state_func: Callable[[Any], None] | None = None,
        *,
        capture_context: bool = False,
    ):
        if preserve_rng_state and (
            (custom_get_state_func is None) != (custom_set_state_func is None)
        ):
            raise TypeError(
                "custom_get_state_func and custom_set_state_func must be set "
                "together"
            )
        self.preserve_rng_state = preserve_rng_state
        self.preserve_external_rng_state = preserve_external_rng_state
        self.custom_get_state_func = custom_get_state_func
        self.custom_set_state_func = custom_set_state_func
        self._forward_env = self._capture(grad_enabled=True)
        self._forward_context = (
            contextvars.copy_context() if capture_context else None
        )
        self._lock = threading.Lock()
        self._in_replay = False
        self._is_paused = False
        self._early_replay_closed = False
        self._active_stack: contextlib.ExitStack | None = None
        self._active_segment: Any = None

    @property
    def is_active(self) -> bool:
        return (
            self._in_replay or self._is_paused or self._active_stack is not None
        )

    def _capture(
        self, *, grad_enabled: bool, entry_rng_index: list[int] | None = None
    ) -> _EnvSnapshot:
        # NOTE recompute with restore RNG supports one CUDA GPU per process.
        active_idx = fw_rng_state = fwd_rng_state_tracker = None
        fwd_numpy_state = fwd_random_state = fwd_custom_state = None
        if self.preserve_rng_state:
            active_idx = paddle.incubate.get_rng_state(use_index=True)
            if entry_rng_index is None:
                entry_rng_index = active_idx
            with _switch_rng_index(entry_rng_index):
                fw_rng_state = paddle.get_rng_state()
            fwd_rng_state_tracker = get_rng_state_tracker().get_states_tracker()
            if self.preserve_external_rng_state:
                fwd_numpy_state = np.random.get_state()
                fwd_random_state = random.getstate()
            if self.custom_get_state_func is not None:
                fwd_custom_state = self.custom_get_state_func()

        tracer = framework._dygraph_tracer()
        is_fw_autocast = tracer._amp_level != core.AmpLevel.O0
        if tracer._amp_level == core.AmpLevel.O2:
            amp_level = 'O2'
        elif tracer._amp_level in (core.AmpLevel.O1, core.AmpLevel.O0):
            amp_level = 'O1'
        elif tracer._amp_level == core.AmpLevel.OD:
            amp_level = 'OD'
        else:
            raise ValueError(f"unsupported amp level: {tracer._amp_level}")

        if tracer._amp_dtype == 'float16':
            amp_dtype = 'float16'
        elif tracer._amp_dtype in ('bfloat16', 'float32'):
            amp_dtype = 'bfloat16'
        else:
            raise ValueError(f"unsupported amp dtype: {tracer._amp_dtype}")

        amp_use_promote = getattr(tracer, '_use_promote', True)
        amp_white_list, amp_black_list = tracer._get_amp_op_list()

        return _EnvSnapshot(
            default_dtype=paddle.get_default_dtype(),
            grad_enabled=grad_enabled,
            is_fw_autocast=is_fw_autocast,
            amp_level=amp_level,
            amp_dtype=amp_dtype,
            amp_use_promote=amp_use_promote,
            amp_white_list=amp_white_list,
            amp_black_list=amp_black_list,
            entry_rng_index=entry_rng_index,
            active_rng_index=active_idx,
            fw_rng_state=fw_rng_state,
            fwd_rng_state_tracker=fwd_rng_state_tracker,
            fwd_numpy_state=fwd_numpy_state,
            fwd_random_state=fwd_random_state,
            fwd_custom_state=fwd_custom_state,
        )

    def _enter_stack(
        self, stack: contextlib.ExitStack, env: _EnvSnapshot, segment: Any
    ) -> None:
        caller_dtype = paddle.get_default_dtype()
        stack.callback(paddle.set_default_dtype, caller_dtype)
        if env.default_dtype != caller_dtype:
            paddle.set_default_dtype(env.default_dtype)

        stack.enter_context(paddle.set_grad_enabled(env.grad_enabled))

        if self.preserve_rng_state:
            assert env.entry_rng_index is not None
            assert env.active_rng_index is not None
            stack.enter_context(_switch_rng_index(env.entry_rng_index))
            stack.enter_context(
                switch_rng_state_tracker(
                    env.fw_rng_state,
                    env.fwd_rng_state_tracker,
                    env.fwd_numpy_state,
                    env.fwd_random_state,
                    env.fwd_custom_state,
                    self.custom_get_state_func,
                    self.custom_set_state_func,
                )
            )
            stack.enter_context(_switch_rng_index(env.active_rng_index))

        stack.enter_context(
            paddle.amp.auto_cast(
                enable=env.is_fw_autocast,
                custom_white_list=env.amp_white_list,
                custom_black_list=env.amp_black_list,
                level=env.amp_level,
                dtype=env.amp_dtype,
                use_promote=env.amp_use_promote,
            )
        )
        if segment is not None:
            stack.enter_context(_recompute_segment(segment))
        stack.enter_context(_recompute_context)

    @contextlib.contextmanager
    def _replay_slot(self, *, is_early: bool):
        with self._lock:
            if is_early and self._early_replay_closed:
                yield False
                return
            if self.is_active:
                raise RuntimeError("recompute replay is already running")
            self._in_replay = True
        try:
            yield True
        finally:
            with self._lock:
                self._in_replay = False

    def close_early_replay(self) -> None:
        with self._lock:
            if self.is_active:
                raise RuntimeError("finish early replay before backward")
            self._early_replay_closed = True

    @contextlib.contextmanager
    def restore(self, segment: Any = None):
        """Enter the saved forward environment for replay."""
        with self._lock:
            if self._active_stack is not None or self._is_paused:
                raise RuntimeError("recompute replay is already running")
            stack = contextlib.ExitStack()
            self._active_stack = stack
            self._active_segment = segment
        try:
            self._enter_stack(stack, self._forward_env, segment)
            yield
        finally:
            self._active_segment = None
            try:
                if self._active_stack is not None:
                    self._active_stack.close()
            finally:
                with self._lock:
                    self._active_stack = None
                    self._is_paused = False

    @contextlib.contextmanager
    def pause(self):
        """Save mid-replay state and restore caller state across a pause."""
        if self._active_stack is None:
            raise RuntimeError(
                "recompute pause() called outside an active replay"
            )
        paused_env = self._capture(
            grad_enabled=paddle.is_grad_enabled(),
            entry_rng_index=self._forward_env.entry_rng_index,
        )
        segment = self._active_segment
        self._active_stack.close()
        with self._lock:
            self._active_stack = None
            self._is_paused = True
        try:
            yield
        finally:
            new_stack = contextlib.ExitStack()
            with self._lock:
                self._active_stack = new_stack
                self._is_paused = False
            self._enter_stack(new_stack, paused_env, segment)

    def run(
        self, fn: Callable[..., Any], *args: Any, segment: Any = None, **kw: Any
    ) -> Any:
        def _call():
            with self.restore(segment=segment):
                return fn(*args, **kw)

        if self._forward_context is not None:
            return self._forward_context.copy().run(_call)
        return _call()


class RecomputeHandle:
    """Lightweight handle for triggering early replay and pausing/resuming context."""

    def __init__(self):
        self._ctx_ref: weakref.ReferenceType[Any] | None = None

    def _bind(self, ctx: Any) -> None:
        if self._ctx_ref is not None:
            raise RuntimeError("RecomputeHandle is already bound to a segment")
        self._ctx_ref = weakref.ref(ctx)

    @property
    def is_bound(self) -> bool:
        ctx = None if self._ctx_ref is None else self._ctx_ref()
        return ctx is not None and getattr(ctx, 'state', None) is not None

    @property
    def is_active(self) -> bool:
        ctx = None if self._ctx_ref is None else self._ctx_ref()
        state = None if ctx is None else getattr(ctx, 'state', None)
        return state is not None and state.is_active

    @property
    def is_replayed(self) -> bool:
        ctx = None if self._ctx_ref is None else self._ctx_ref()
        return ctx is not None and (
            getattr(ctx, 'outputs', None) is not None
            or getattr(ctx, 'state', None) is None
        )

    def recompute(self, function, *args, **kwargs):
        """Run reentrant ``recompute()`` and bind this handle when grad is tracked."""
        return _recompute_with_handle(self, function, *args, **kwargs)

    def replay(self) -> None:
        """Run forward replay ahead of backward (no-op if unbound or already replayed)."""
        ctx = None if self._ctx_ref is None else self._ctx_ref()
        if ctx is None or getattr(ctx, 'state', None) is None:
            return
        if getattr(ctx, 'outputs', None) is not None:
            return
        RecomputeFunction._recompute_forward(ctx, is_early=True)

    @contextlib.contextmanager
    def pause(self):
        """Temporarily save mid-replay context and restore caller context."""
        ctx = None if self._ctx_ref is None else self._ctx_ref()
        state = None if ctx is None else getattr(ctx, 'state', None)
        if state is None:
            raise RuntimeError(
                "recompute pause() called outside an active replay"
            )
        with state.pause():
            yield


class RecomputeFunction(PyLayer):
    @staticmethod
    def forward(
        ctx,
        run_function,
        preserve_rng_state,
        preserve_external_rng_state,
        offload_indices,
        offload_async,
        custom_get_state_func,
        custom_set_state_func,
        *args,
    ):
        # store for recomputing
        ctx.run_function = run_function
        ctx.preserve_rng_state = preserve_rng_state
        ctx.preserve_external_rng_state = preserve_external_rng_state
        ctx.offload_indices = offload_indices

        # args == (spec, *leaves): the caller flattened the real call, so every
        # positional argument here is a Tensor and gets its own gradient slot.
        spec, leaves = args[0], list(args[1:])
        ctx.spec = spec
        handle = getattr(spec, 'handle', None)
        if handle is not None:
            spec.handle = None

        # NOTE the number of outputs of backward() should be equal to the number of tensors in forward()'s input
        # the order of tensors in backward()'s output should be the same as tensors in forward()'s input
        # None tensor inputs will be filtered in backward inputs.
        ctx.state = RecomputeState(
            preserve_rng_state,
            preserve_external_rng_state,
            custom_get_state_func,
            custom_set_state_func,
            capture_context=(handle is not None),
        )

        # offload_indices indexes the flattened leaf list (Tensors only).
        n_leaves = len(leaves)
        for i in ctx.offload_indices:
            if not 0 <= i < n_leaves:
                raise ValueError(
                    f"offload_indices entry {i} is out of range: the call "
                    f"flattened to {n_leaves} Tensor leaf slot(s), valid "
                    f"indices are 0..{n_leaves - 1}. offload_indices indexes "
                    f"the flattened leaf list, not the original argument "
                    f"list."
                )

        with _recompute_segment(ctx), paddle.no_grad(), _recompute_context:
            outputs = run_function(*spec.args, **spec.kwargs)

        # save input for backward
        async_indices = set()
        if offload_async and ctx.offload_indices:
            async_indices = {
                i
                for i in ctx.offload_indices
                if _async_offload_manager.eligible(leaves[i])
            }
        # Run sync fallbacks before launching async D2H: a blocking GPU->pinned
        # copy issued after begin_offload waits for the in-flight side-stream
        # D2H (copy-engine serialization), negating the async benefit.
        for i, leaf in enumerate(leaves):
            if i in ctx.offload_indices and i not in async_indices:
                cpu_arg = (
                    leaf.pin_memory()
                    if core.is_compiled_with_cuda()
                    else leaf.cpu()
                )
                cpu_arg._share_buffer_to(leaf)
        if async_indices:
            ctx._async_offload_state = _async_offload_manager.begin_offload(
                {i: leaves[i] for i in sorted(async_indices)}
            )

        ctx.save_for_backward(*leaves)

        # Protect tensors captured in run_function's Python __closure__ against
        # pipeline-parallel _clear_dataptr(); explicit tensor args are already
        # covered by save_for_backward's tensor_hold_helper.
        closure_values = _closure_cell_values(run_function)
        ctx._has_held_tensors = bool(closure_values)
        if closure_values:
            ctx._hold_tensors(closure_values)

        if handle is not None:
            ctx.output_count = (
                len(outputs) if isinstance(outputs, (tuple, list)) else 1
            )
            handle._bind(ctx)
        return outputs

    @staticmethod
    def _recompute_forward(ctx, *, is_early: bool = False):
        state = ctx.state
        if state is None:
            return
        with state._replay_slot(is_early=is_early) as should_run:
            if not should_run or getattr(ctx, 'outputs', None) is not None:
                return
            # Restore closure-captured tensors potentially emptied by
            # pipeline-parallel _clear_dataptr() before re-running forward.
            if getattr(ctx, '_has_held_tensors', False):
                ctx._restore_held_tensors()

            # Restore inputs
            leaves = list(ctx.saved_tensor())
            # Capture leaf-ness before the offload restore below: .to()/.cpu()
            # create fresh tensors that always report is_leaf=True, losing
            # whether the original input had an upstream producer.
            is_autograd_leaf = [lf.is_leaf for lf in leaves]
            target_place = paddle.base.framework._current_expected_place()
            async_state = getattr(ctx, '_async_offload_state', None)
            async_restored = (
                _async_offload_manager.reload(async_state, target_place)
                if async_state is not None
                else {}
            )
            for i in ctx.offload_indices:
                if i in async_restored:
                    restored = async_restored[i]
                else:
                    restored = leaves[i].to(target_place)
                # NOTE(zhiqiu): tensor.to(device) sets stop_gradient=True
                restored.stop_gradient = leaves[i].stop_gradient
                leaves[i] = restored
            detached = detach_variable(tuple(leaves))

            def _call():
                replay_args, replay_kwargs = ctx.spec.unflatten(detached)
                return ctx.run_function(*replay_args, **replay_kwargs)

            outputs = state.run(_call, segment=ctx)
            if isinstance(outputs, core.eager.Tensor):
                outputs = (outputs,)
            elif isinstance(outputs, list):
                outputs = tuple(outputs)
            if is_early and (
                not isinstance(outputs, tuple)
                or len(outputs) != ctx.output_count
            ):
                raise TypeError("recompute: output count changed during replay")
            ctx.outer_is_leaf = is_autograd_leaf
            ctx.leaves = detached
            ctx.outputs = outputs
            state._forward_context = None

    @staticmethod
    def backward(ctx, *args):
        with paddle.base.dygraph.guard():
            # TODO need to check the recompute calling is valid or not
            ctx.state.close_early_replay()
            async_state = getattr(ctx, '_async_offload_state', None)
            try:
                if getattr(ctx, 'outputs', None) is None:
                    RecomputeFunction._recompute_forward(ctx)
                outputs = ctx.outputs
                detached = ctx.leaves
                is_autograd_leaf = ctx.outer_is_leaf
            finally:
                ctx.outputs = None
                ctx.leaves = None
                ctx.state = None

            if isinstance(outputs, core.eager.Tensor):
                outputs = (outputs,)
            if len(outputs) != len(args):
                raise TypeError(
                    f"recompute: segment returned {len(outputs)} outputs for "
                    f"{len(args)} inputs"
                )

            # run backward() with only tensor that requires grad
            forward_outputs_with_grad = []
            # NOTE In Transformer-like network, if user put the attention mask into the recompute segment output,
            # pylayer will force the stop_gradient of attention mask to be False, which will make the number of
            # tensor that need grad does not match.
            # the following backward_inputs_with_grad is used to avoid this case.
            backward_inputs_with_grad = []
            for i in range(len(outputs)):
                if (
                    isinstance(outputs[i], core.eager.Tensor)
                    and not outputs[i].stop_gradient
                ):
                    forward_outputs_with_grad.append(outputs[i])
                    backward_inputs_with_grad.append(args[i])

            if len(forward_outputs_with_grad) == 0:
                raise RuntimeError(
                    "none of output has requires_grad=True, this recompute() is not necessary"
                )

            # actually backward
            with paddle.amp.auto_cast(enable=False):
                paddle.autograd.backward(
                    forward_outputs_with_grad, backward_inputs_with_grad
                )
            if async_state is not None:
                _async_offload_manager.finish_backward(async_state)

            # One gradient slot per flattened leaf, in the same order. A "no
            # replay grad" is reported either as None or, on some Paddle
            # builds, as an empty shape=[0] tensor; both mean the same here (an
            # empty tensor handed back would be held by the outer graph as this
            # input's incoming gradient and dereferenced later with no storage).
            grads = []
            for i, leaf in enumerate(detached):
                # Case 1: constant input, no gradient slot.
                if leaf.stop_gradient:
                    grads.append(None)
                    continue
                leaf_grad = leaf._grad_ivar()
                # Case 2: a real gradient was produced; note numel() != 0 also
                # filters out the empty shape=[0] "missing grad" tensor.
                if leaf_grad is not None and 0 not in leaf_grad.shape:
                    grads.append(leaf_grad)
                    continue
                # Case 3: true outer-graph leaf with no grad -> None is safe and
                # matches eager semantics.
                if is_autograd_leaf[i]:
                    grads.append(None)
                    continue
                # Case 4: non-leaf unconsumed input. Handing None/empty back to
                # an outer GradNode crashes it dereferencing the slot, so give a
                # zero gradient instead. Value-wise equal to eager's "no
                # contribution"; the zeros-vs-None difference has no effect on
                # training numerics.
                grads.append(paddle.zeros_like(leaf))

            if in_dynamic_mode():
                grads = tuple(grads)
            else:
                grads = list(grads)
            return grads


def _recompute_without_reentrant(
    function,
    custom_get_state_func,
    custom_set_state_func,
    preserve_rng_state=True,
    preserve_external_rng_state=True,
    *args,
    **kwargs,
):
    """
    recompute without reentrant, that means use hook to implement the recompute function rather than re-entrant autograd.
    """

    if preserve_rng_state:
        cur_device = paddle.get_device()
        if cur_device.startswith('gpu:'):
            fw_cuda_rng_state = paddle.get_cuda_rng_state()
        elif 'cpu' in cur_device:
            fw_cuda_rng_state = paddle.get_rng_state()
        elif 'xpu:' in cur_device:
            fw_cuda_rng_state = paddle.get_rng_state()
        elif (
            cur_device.split(':')[0]
            in paddle.device.get_all_custom_device_type()
        ):
            fw_cuda_rng_state = paddle.get_rng_state(cur_device)
        else:
            raise RuntimeError(
                f"Recompute with RNG preserve is not support current device: {cur_device}."
            )
        fwd_cuda_rng_state_tracker = (
            get_rng_state_tracker().get_states_tracker()
        )
        if preserve_external_rng_state:
            fwd_numpy_state = np.random.get_state()
            fwd_random_state = random.getstate()
        else:
            fwd_numpy_state = None
            fwd_random_state = None
        fwd_custom_state = custom_get_state_func()

    tracer = framework._dygraph_tracer()
    is_fw_autocast = False if tracer._amp_level == core.AmpLevel.O0 else True
    if tracer._amp_level == core.AmpLevel.O2:
        amp_level = 'O2'
    elif tracer._amp_level in (core.AmpLevel.O1, core.AmpLevel.O0):
        amp_level = 'O1'

    if tracer._amp_dtype == 'float16':
        amp_dtype = 'float16'
    elif tracer._amp_dtype in ('bfloat16', 'float32'):
        amp_dtype = 'bfloat16'

    amp_white_list, amp_black_list = tracer._get_amp_op_list()

    class Intermediate_Holder:
        pass

    storage = weakref.WeakKeyDictionary()
    holder_list = []

    def pack(x):
        res = Intermediate_Holder()
        holder_list.append(weakref.ref(res))
        return res

    def unpack(x):
        unpack_counter = 0
        if len(storage) == 0:

            def inner_pack(inner_x):
                nonlocal unpack_counter
                unpack_counter += 1

                if holder_list[unpack_counter - 1]() is None:
                    return
                if inner_x is None:
                    storage[holder_list[unpack_counter - 1]()] = None
                    return
                if hasattr(inner_x, "main_grad") or inner_x.grad is not None:
                    storage[holder_list[unpack_counter - 1]()] = inner_x
                else:
                    if inner_x.is_dist():
                        tmp_tensor = core.eager.Tensor(inner_x)
                    else:
                        tmp_tensor = core.eager.Tensor(
                            inner_x.dtype,
                            inner_x.shape,
                            inner_x.name + "cpy",
                            core.VarDesc.VarType.DENSE_TENSOR,
                            inner_x.persistable,
                        )
                    inner_x._unsafe_share_buffer_to(tmp_tensor)
                    storage[holder_list[unpack_counter - 1]()] = tmp_tensor
                return

            def inner_unpack(inner_x):
                raise Exception("An unexpected backward called on a tensor!")

            if preserve_rng_state:
                with (
                    switch_rng_state_tracker(
                        fw_cuda_rng_state,
                        fwd_cuda_rng_state_tracker,
                        fwd_numpy_state,
                        fwd_random_state,
                        fwd_custom_state,
                        custom_get_state_func,
                        custom_set_state_func,
                    ),
                    paddle.set_grad_enabled(True),
                    paddle.amp.auto_cast(
                        enable=is_fw_autocast,
                        custom_white_list=amp_white_list,
                        custom_black_list=amp_black_list,
                        level=amp_level,
                        dtype=amp_dtype,
                    ),
                    paddle.autograd.saved_tensors_hooks(
                        inner_pack, inner_unpack
                    ),
                ):
                    function(*args, **kwargs)
            else:
                with (
                    paddle.set_grad_enabled(True),
                    paddle.amp.auto_cast(
                        enable=is_fw_autocast,
                        custom_white_list=amp_white_list,
                        custom_black_list=amp_black_list,
                        level=amp_level,
                        dtype=amp_dtype,
                    ),
                    paddle.autograd.saved_tensors_hooks(
                        inner_pack, inner_unpack
                    ),
                ):
                    function(*args, **kwargs)

        if x not in storage:
            raise Exception(
                "Not supported to retrieve a tensor saved by autograd multiple times that is no need to recompute."
            )

        return storage.pop(x)

    with paddle.autograd.saved_tensors_hooks(pack, unpack):
        outputs = function(*args, **kwargs)

    return outputs


def recompute(function, *args, **kwargs):
    """
    recompute intermediate activations to save then memory.

    Parameters:
        function(paddle.nn.Layer): layer of sequence of layers that describes part of forward pass of the model
            whose intermediate activations will be released to save memory in forward stage and will be recomputed
            in backward stage for gradient calculation.
        *args(Tensor): inputs to the function. Reentrant recompute flattens the
            top-level call and gives each Tensor argument its own gradient slot.
            Nested containers (``dict`` / ``list`` / ``namedtuple`` /
            dataclasses) are NOT flattened by default: they are passed through
            by reference as a constant slot, preserving object identity across
            replay and allocating no extra gradient-slot buffers. Flattening is
            opt-in:
            objects implementing ``__recompute_tree__`` (returning
            ``(tensors, rebuild)``) are flattened by default; a container marked
            with ``__recompute_flatten__ = True`` (class/instance attribute) or
            a call using ``flatten_containers=True`` is flattened recursively so
            every reachable grad-requiring Tensor gets its own gradient slot.
            Once flattened, only ``stop_gradient=False`` Tensors become leaves;
            ``stop_gradient=True`` Tensors have no gradient to carry and stay by
            reference (same object, no slot / ``save_for_backward`` hold). Use
            ``__recompute_tree__`` for finer explicit selection of leaves.
            Non-tensor values (``int`` / ``str`` / ``None`` / handles / layers)
            are kept by reference.
            Top-level ``stop_gradient=True`` Tensor inputs occupy a slot but
            return ``None`` in backward, so they neither produce gradients nor
            crash. An input the segment produces no gradient for (never used, or
            only reaching ``stop_gradient=True`` outputs / non-differentiable
            ops) yields ``None`` when it is a plain leaf, and falls back to a
            zero gradient when it has an upstream producer (value-wise
            equivalent to eager's "no contribution").
        **kwargs(Dict): Kwargs should only contain two kinds of key-value params, the one is part of function's key-value params,
            and the other contains 'preserve_rng_state', 'preserve_external_rng_state', 'use_reentrant', 'offload_indices', 'offload_async' and 'flatten_containers'.
            The key-value pair of preserve_rng_state is used to indicate whether to save the forward rng. If it is True,
            then the last forward rng value will be restored when the forward recalculation of backpropagation is performed,
            its default value is True.
            The key-value pair of preserve_external_rng_state is used to indicate whether to save and restore the external
            random number generator states (numpy.random and python random). If your forward function does not use numpy.random
            or python random, you can set this to False to improve performance. Its default value is True.
            The key-value pair of use_reentrant is used to indicate which implementation of recompute you will be used.
            'use_reentrant=True' means to use the PyLayer implementation of recompute, 'use_reentrant=False' means to
            use the Hook implementation of recompute, its default value is True.
            The key-value pair of offload_indices is only meaningful when use_reentrant=True: indices into the
            leaf list (top-level tensor arguments, the grad-requiring tensors exposed by opt-in flattened
            containers, plus top-level tuple Tensor elements) whose tensors are offloaded to CPU during
            forward and restored in backward, saving device memory.
            The key-value pair of offload_async is only meaningful together with offload_indices and
            use_reentrant=True: when True, offload copies for eligible GPU tensors (eager, non-dist,
            initialized, contiguous, non-empty, on the current device) are issued asynchronously without
            blocking the host, while ineligible tensors fall back to synchronous offload. The host may still
            block when the in-flight D2H limit is reached, when restoring on a different device, or when
            backward finishes (not supported under CUDA graph capture). Its default value is False.
            The key-value pair of flatten_containers is only meaningful when use_reentrant=True: when True,
            recursively flattens every generic container (dict / list / tuple / namedtuple / dataclass) passed
            to the call so each reachable grad-requiring Tensor gets its own gradient slot; stop_gradient=True
            tensors stay by reference with no slot. Its default value is False;
            objects implementing ``__recompute_tree__`` are always flattened, and individual containers can
            opt in with ``__recompute_flatten__ = True``.
    Returns:
        Output of function on args.

    Examples:
        .. code-block:: pycon

            >>> # doctest: +REQUIRES(env:DISTRIBUTED, env:GPU)
            >>> import paddle
            >>> from paddle.distributed.fleet.utils import recompute
            >>> import random
            >>> paddle.seed(2023)
            >>> def get_fc_block(block_idx, input_size, is_last=False):
            ...     block_name = "block_" + str(block_idx)
            ...     block = paddle.nn.Sequential(
            ...         (block_name + "_fc_0", paddle.nn.Linear(input_size, input_size, bias_attr=False)),
            ...         (block_name + "_dropout", paddle.nn.Dropout(p=0.5)),
            ...         (block_name + "_relu_1", paddle.nn.ReLU()),
            ...         (block_name + "_fc_1", paddle.nn.Linear(input_size, input_size, bias_attr=False)),
            ...         (block_name + "_relu_2", paddle.nn.ReLU()),
            ...     )
            ...     if is_last:
            ...         block.add_sublayer(
            ...             block_name + "_fc_2",
            ...             paddle.nn.Linear(input_size, 1, bias_attr=False),
            ...         )
            ...     else:
            ...         block.add_sublayer(
            ...             block_name + "_fc_2",
            ...             paddle.nn.Linear(input_size, input_size, bias_attr=False),
            ...         )
            ...     return block

            >>> class Naive_fc_net(paddle.nn.Layer):
            ...     def __init__(
            ...         self,
            ...         input_size=10,
            ...         recompute_blocks=[1, 3],
            ...         recompute_kwargs={},
            ...     ):
            ...         super().__init__()
            ...         self.recompute_blocks = recompute_blocks
            ...         self.recompute_kwargs = recompute_kwargs
            ...         self.runfunc0 = get_fc_block(0, input_size, is_last=False)
            ...         self.runfunc1 = get_fc_block(1, input_size, is_last=False)
            ...         self.runfunc2 = get_fc_block(2, input_size, is_last=False)
            ...         self.runfunc3 = get_fc_block(3, input_size, is_last=False)
            ...         self.runfunc4 = get_fc_block(4, input_size, is_last=True)
            ...         self.total_func = [self.runfunc0, self.runfunc1, self.runfunc2, self.runfunc3, self.runfunc4]
            ...
            ...     def forward(self, inputs):
            ...         nums = len(self.total_func)
            ...         for i in range(nums):
            ...             if i in self.recompute_blocks:
            ...                 inputs = recompute(self.total_func[i], inputs, **{"preserve_rng_state": True})
            ...             else:
            ...                 inputs = self.total_func[i](inputs)
            ...         return inputs

            >>> def run_model(cuda_state, recompute_block=[], recompute_kwargs={}):
            ...     gen = paddle.seed(10)
            ...     gen.manual_seed(10)
            ...     random.seed(10)
            ...     if cuda_state:
            ...         paddle.set_cuda_rng_state(cuda_state)
            ...     batch_size, input_size = 1, 10
            ...     model = Naive_fc_net(
            ...         input_size,
            ...         recompute_blocks=recompute_block,
            ...         recompute_kwargs=recompute_kwargs,
            ...     )
            ...     optimizer = paddle.optimizer.SGD(learning_rate=0.01, parameters=model.parameters())
            ...     loss_ = []
            ...     param_ = []
            ...     grad_ = []
            ...     for _ in range(5):
            ...         x = paddle.rand(shape=[batch_size, input_size], dtype="float32")
            ...         y_pred = model(x)
            ...         loss = y_pred.mean()
            ...         loss_.append(loss.item())
            ...         loss.backward()
            ...         optimizer.step()
            ...         param_.append(model.parameters()[9])
            ...         grad_.append(model.parameters()[3]._grad_ivar())
            ...         optimizer.clear_grad()
            ...     return loss_, param_, grad_

            >>> cuda_state = paddle.get_cuda_rng_state()
            >>> # without recompute
            >>> loss_ref, param_ref, grad_ref = run_model(cuda_state, recompute_block=[])

            >>> loss, param, grad = run_model(cuda_state, recompute_block=[1, 2])
            >>> print("normal_loss: {}, recompute_loss: {}".format(loss_ref, loss))
            >>> # The result of the recompute_loss should be the same as the normal_loss.
            normal_loss: [0.0018744759727269411, 0.0, 0.035971127450466156, 0.0, 0.0], recompute_loss: [0.0018744759727269411, 0.0, 0.035971127450466156, 0.0, 0.0]

    """
    return _recompute_with_handle(None, function, *args, **kwargs)


def _recompute_with_handle(
    handle: RecomputeHandle | None, function, /, *args, **kwargs
):
    """Internal reentrant entry with an optional ``RecomputeHandle``."""
    # Hack to mix *args with **kwargs in a python 2.7-compliant way
    preserve = kwargs.pop('preserve_rng_state', True)
    preserve_external_rng_state = kwargs.pop(
        'preserve_external_rng_state', True
    )

    # whether to use reentrant method to implement recompute
    use_reentrant = kwargs.pop('use_reentrant', True)
    offload_indices = kwargs.pop('offload_indices', [])
    offload_async = kwargs.pop('offload_async', False)
    flatten_containers = kwargs.pop('flatten_containers', False)

    if handle is not None and (not in_dynamic_mode() or not use_reentrant):
        raise ValueError(
            "RecomputeHandle requires dynamic mode with use_reentrant=True"
        )

    if (custom_state_manager.custom_get_state_func is None) != (
        custom_state_manager.custom_set_state_func is None
    ):
        raise TypeError(
            "custom_get_state_func and custom_set_state_func must be set "
            "together on custom_state_manager"
        )
    custom_get_state_func = custom_state_manager.custom_get_state_func
    custom_set_state_func = custom_state_manager.custom_set_state_func

    if not in_dynamic_mode():
        from paddle.distributed.auto_parallel.interface import (
            recompute as static_auto_recompute,
        )

        return static_auto_recompute(function)(*args, **kwargs)

    if use_reentrant:
        # By default only top-level Tensors (and __recompute_tree__ objects)
        # become PyLayer inputs; nested containers stay by reference. Passing
        # flatten_containers=True (or marking a container with
        # __recompute_flatten__) recursively flattens the call so every
        # grad-requiring Tensor reaches the PyLayer as a top-level positional
        # argument with its own gradient slot; stop_gradient=True Tensors have
        # no gradient to carry and stay by reference (no slot / hold). `spec`
        # carries the structure and the non-tensor constants; it is not a
        # Tensor, so PyLayer keeps it by reference and expects no gradient for
        # it.
        leaves, spec = _rc_flatten(
            args, kwargs, flatten_containers=flatten_containers
        )
        trace_backward = bool(framework._dygraph_tracer()._has_grad)
        if trace_backward:
            check_recompute_necessary(leaves)
        if (
            handle is not None
            and trace_backward
            and any(not lf.stop_gradient for lf in leaves)
        ):
            spec.handle = handle
        return RecomputeFunction.apply(
            function,
            preserve,
            preserve_external_rng_state,
            offload_indices,
            offload_async,
            custom_get_state_func,
            custom_set_state_func,
            spec,
            *leaves,
        )
    else:
        if framework._dygraph_tracer()._has_grad:
            check_args = list(args)
            check_args.extend(list(kwargs.values()))
            check_recompute_necessary(check_args)
        if custom_get_state_func is None:
            custom_get_state_func = lambda x=None: None
            custom_set_state_func = lambda x=None: None
        return _recompute_without_reentrant(
            function,
            custom_get_state_func,
            custom_set_state_func,
            preserve,
            preserve_external_rng_state,
            *args,
            **kwargs,
        )


def recompute_sequential(
    ctx: _Ctx,
    functions: Sequential | Sequence[Callable[..., Any]],
    *args: Any,
    **kwargs: Any,
) -> Any:
    """
    recompute intermediate activations to save the memory for 'Sequential' models. use 'ctx' to transmit some context params, it is similar to 'recompute_hybrid' API.

    Parameters:
        ctx(dict): include 'segments' and  'preserve_rng_state' keys, the key 'segments' (int, default 1), represents the number of chunks to create in the model,
                   the key 'preserve_rng_state' (bool, optional, default=True) indicate whether to save the forward rng. If it is True, then the last forward rng value will be
                   restored when the forward recalculation of backpropagation is performed.
        functions(paddle.nn.Sequential): layer of sequence of layers that describes part of forward pass of the model
              whose intermediate activations will be released to save memory in forward stage and will be recomputed
              in backward stage for gradient calculation.
        *args(Tensor): inputs(tuple) to the function.
        **kwargs(Dict): inputs(dict) to the function.

    Returns:
        Output of function on args and kwargs.

    Examples:
        .. code-block:: pycon

            >>> # doctest: +REQUIRES(env:DISTRIBUTED)
            >>> import paddle
            >>> from paddle.incubate.distributed.fleet import recompute_sequential
            >>> input = paddle.ones(shape=[8, 10])
            >>> model = paddle.nn.Sequential(paddle.nn.Linear(10, 10), paddle.nn.Linear(10, 2))
            >>> output = recompute_sequential({'segments': 1}, model, input)

    """
    segments = ctx.get('segments', 1)
    preserve_rng_state = ctx.get('preserve_rng_state', True)

    def _run_func(begin, end, funcs):
        def do_run(input):
            for i in range(begin, end + 1):
                input = funcs[i](input)
            return input

        return do_run

    if isinstance(functions, paddle.nn.Sequential):
        functions = list(functions.children())

    segment_size = len(functions) // segments

    end = -1
    for begin in range(0, segment_size * (segments - 1), segment_size):
        end = begin + segment_size - 1
        args = recompute(
            _run_func(begin, end, functions),
            *args,
            preserve_rng_state=preserve_rng_state,
            **kwargs,
        )
    return _run_func(end + 1, len(functions) - 1, functions)(*args)
