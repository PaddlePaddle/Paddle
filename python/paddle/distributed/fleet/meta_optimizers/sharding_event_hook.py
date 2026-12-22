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

"""Internal Fleet instrumentation for publishing sharding optimizer events.

Sharding optimizers and fused communication helpers publish lifecycle events
(gradient reduction, GIN finish-step, gradient scaling, optimizer update,
parameter synchronization, and gradient clearing) through this module::

    from paddle.distributed.fleet.meta_optimizers.sharding_event_hook import (
        get_sharding_event_hook,
    )

    hook = get_sharding_event_hook()
    handle = hook.register(lambda event, payload: ...)
    ...
    hook.unregister(handle)

This module is observation-only: no timing, no CUDA events, no file I/O, and
no synchronization happen here. When no listener is registered, ``span()``
returns a shared no-op context without allocating a span object.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

# Internal instrumentation, not part of Paddle's public API.
__all__ = []


# ── event vocabulary ────────────────────────────────────────────────────
REDUCE_GRADIENTS_BEGIN = "reduce_gradients_begin"
REDUCE_GRADIENTS_END = "reduce_gradients_end"

FINISH_STEP_BEGIN = "finish_step_begin"
FINISH_STEP_END = "finish_step_end"

SCALE_GRADS_BEGIN = "scale_grads_begin"
SCALE_GRADS_END = "scale_grads_end"

EXTRA_GRAD_SCALE_BEGIN = "extra_grad_scale_begin"
EXTRA_GRAD_SCALE_END = "extra_grad_scale_end"

OPTIMIZER_STEP_BEGIN = "optimizer_step_begin"
OPTIMIZER_STEP_END = "optimizer_step_end"

ASSIGN_GRAD_BEGIN = "assign_grad_begin"
ASSIGN_GRAD_END = "assign_grad_end"

APPLY_OPT_BEGIN = "apply_opt_begin"
APPLY_OPT_END = "apply_opt_end"

GRAD_CLIP_BEGIN = "grad_clip_begin"
GRAD_CLIP_END = "grad_clip_end"

OPT_UPDATE_BEGIN = "opt_update_begin"
OPT_UPDATE_END = "opt_update_end"

SYNC_PARAMS_BEGIN = "sync_params_begin"
SYNC_PARAMS_END = "sync_params_end"

SYNC_2D_BCAST_BEGIN = "sync_2d_bcast_begin"
SYNC_2D_BCAST_END = "sync_2d_bcast_end"

SYNC_1D_ALLGATHER_BEGIN = "sync_1d_allgather_begin"
SYNC_1D_ALLGATHER_END = "sync_1d_allgather_end"

CLEAR_GRAD_BEGIN = "clear_grad_begin"
CLEAR_GRAD_END = "clear_grad_end"

LOSS_VALID_BEGIN = "loss_valid_begin"
LOSS_VALID_END = "loss_valid_end"

# Point event for backward communication/compute phases (e.g. MoE dispatch/combine).
# payload: kind, phase
BWD_PHASE = "bwd_phase"


# ── span kinds ──────────────────────────────────────────────────────────
SPAN_REDUCE_GRADIENTS = "reduce_gradients"
SPAN_FINISH_STEP = "finish_step"
SPAN_SCALE_GRADS = "scale_grads"
SPAN_EXTRA_GRAD_SCALE = "extra_grad_scale"
SPAN_OPTIMIZER_STEP = "optimizer_step"
SPAN_ASSIGN_GRAD = "assign_grad"
SPAN_APPLY_OPT = "apply_opt"
SPAN_GRAD_CLIP = "grad_clip"
SPAN_OPT_UPDATE = "opt_update"
SPAN_SYNC_PARAMS = "sync_params"
SPAN_SYNC_2D_BCAST = "sync_2d_bcast"
SPAN_SYNC_1D_ALLGATHER = "sync_1d_allgather"
SPAN_CLEAR_GRAD = "clear_grad"
SPAN_LOSS_VALID = "loss_valid"


class _NullSpan:
    """Do-nothing context used when no listener is registered."""

    __slots__ = ()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


_NULL_SPAN = _NullSpan()
NULL_SPAN = _NULL_SPAN


class _Span:
    """Publishes ``<kind>_begin`` on entry and ``<kind>_end`` on exit."""

    __slots__ = ("_hook", "_begin", "_end", "_payload")

    def __init__(self, hook, kind, payload):
        self._hook = hook
        self._begin = kind + "_begin"
        self._end = kind + "_end"
        self._payload = payload

    def __enter__(self):
        self._hook.emit(self._begin, **self._payload)
        return self

    def __exit__(self, exc_type, exc, tb):
        self._hook.emit(self._end, **self._payload)
        return False


class ShardingEventHook:
    """Listener registry for sharding optimizer lifecycle events."""

    def __init__(self):
        self._listeners: dict[int, Callable] = {}
        self._next_handle = 0

    def register(self, listener: Callable) -> int:
        """Register ``listener(event, payload)``; returns a handle to remove it."""
        self._next_handle += 1
        self._listeners[self._next_handle] = listener
        return self._next_handle

    def unregister(self, handle: int) -> None:
        self._listeners.pop(handle, None)

    def clear(self) -> None:
        self._listeners.clear()

    @property
    def enabled(self) -> bool:
        return bool(self._listeners)

    def emit(self, event: str, **payload) -> None:
        """Publish a single event. Use a span helper for paired events."""
        if not self._listeners:
            return
        for listener in list(self._listeners.values()):
            listener(event, payload)

    def span(self, kind: str, **payload):
        """``with hook.span(kind, ...)``: publishes begin on entry, end on exit."""
        if not self._listeners:
            return _NULL_SPAN
        return _Span(self, kind, payload)

    def reduce_gradients(self, gin_mode: bool = False):
        return self.span(SPAN_REDUCE_GRADIENTS, gin_mode=gin_mode)

    def finish_step(self):
        return self.span(SPAN_FINISH_STEP)

    def scale_grads(self):
        return self.span(SPAN_SCALE_GRADS)

    def extra_grad_scale(self):
        return self.span(SPAN_EXTRA_GRAD_SCALE)

    def optimizer_step(self):
        return self.span(SPAN_OPTIMIZER_STEP)

    def assign_grad(self):
        return self.span(SPAN_ASSIGN_GRAD)

    def apply_opt(self):
        return self.span(SPAN_APPLY_OPT)

    def grad_clip(self):
        return self.span(SPAN_GRAD_CLIP)

    def opt_update(self, name: str, num_params: int = 0):
        return self.span(SPAN_OPT_UPDATE, name=name, num_params=num_params)

    def sync_params(self, sync_2d_bytes: int | None = None):
        return self.span(SPAN_SYNC_PARAMS, sync_2d_bytes=sync_2d_bytes)

    def sync_2d_bcast(self, nbytes: int = 0):
        return self.span(SPAN_SYNC_2D_BCAST, nbytes=nbytes)

    def sync_1d_allgather(self, nbytes: int = 0):
        return self.span(SPAN_SYNC_1D_ALLGATHER, nbytes=nbytes)

    def clear_grad(self):
        return self.span(SPAN_CLEAR_GRAD)

    def loss_valid(self):
        return self.span(SPAN_LOSS_VALID)

    def bwd_phase(self, kind: str, phase: str) -> None:
        """Emit a single-point backward communication/compute phase event."""
        self.emit(BWD_PHASE, kind=kind, phase=phase)


_HOOK = ShardingEventHook()


def get_sharding_event_hook() -> ShardingEventHook:
    """Return the process-wide sharding event hook singleton."""
    return _HOOK


def sharding_span(
    kind: str,
    payload_fn: Callable[..., dict] | None = None,
):
    """Decorator wrapping a callable in ``get_sharding_event_hook().span(...)``.

    When no listener is registered, ``payload_fn`` is not called and no span
    object is allocated.
    """

    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            hook = get_sharding_event_hook()
            if not hook.enabled:
                return fn(*args, **kwargs)
            payload = (
                payload_fn(*args, **kwargs) if payload_fn is not None else {}
            )
            with hook.span(kind, **payload):
                return fn(*args, **kwargs)

        return wrapper

    return decorator
