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

"""Publishes pipeline scheduler events for performance profiling.

The pipeline schedulers know things that nothing outside them can recover:
scheduler-wide micro step identity, the virtual pipeline ``chunk_id``, which of
the two ``(micro, chunk)`` pairs an overlapped window's forward half belongs to,
whether a particular p2p call was posted asynchronously, and where ``dW`` and
early recompute actually ran. A profiler that guesses any of these silently
misattributes time.

So the schedulers publish those facts, and whoever wants them registers a
listener::

    from paddle.distributed.fleet.meta_parallel.pipeline_event_hook import (
        get_pipeline_event_hook,
    )

    hook = get_pipeline_event_hook()
    handle = hook.register(lambda event, payload: ...)
    ...
    hook.unregister(handle)

Paddle does not know what a listener does with the events. No timing, no CUDA
events, no files, no synchronization happens here -- that all belongs to the
listener.

Instrumenting a region takes one line, not two::

    with self._pp_hook.forward(micro=micro_step, chunk=chunk_id):
        output_tensor = self._forward_step(...)

A region cannot be left open: ``__exit__`` publishes the end event even when the
body raises. That removes a whole class of trace defect -- a begin with no end,
which is what a truncated span looks like offline.

With no listener registered, ``span()`` returns a shared no-op context
without allocating a span object.

``PipelineParallelMicroStepCallback`` and
``register_global_pipeline_parallel_hook`` provide control callbacks that can
act on tensors during a microbatch. This module is observation-only: listeners
receive scheduling metadata, including step, phase, and communication events.
The control callback API remains supported.

The event vocabulary below is the contract. Adding a field to a payload is
backwards compatible; renaming an event is not.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = [
    "PipelineEventHook",
    "get_pipeline_event_hook",
    "NULL_SPAN",
]


# ── event vocabulary ────────────────────────────────────────────────────
# Boundaries of one optimizer step. A listener that measures time takes its
# origin here; everything else is relative to it.
STEP_BEGIN = "step_begin"
STEP_END = "step_end"

# warmup / steady / cooldown. payload: phase, micro
PHASE_BEGIN = "phase_begin"
PHASE_END = "phase_end"

# payload: micro, [chunk]
FORWARD_BEGIN = "forward_begin"
FORWARD_END = "forward_end"
BACKWARD_BEGIN = "backward_begin"
BACKWARD_END = "backward_end"

# WeightGradStore.pop(): the weight-grad half deferred out of backward.
# payload: micro, [chunk]
WEIGHT_GRAD_BEGIN = "weight_grad_begin"
WEIGHT_GRAD_END = "weight_grad_end"

# RecomputeStore.run(): recompute run ahead of the backward that needs it.
# payload: micro, [chunk]
RECOMPUTE_BEGIN = "recompute_begin"
RECOMPUTE_END = "recompute_end"

# Posting a p2p transfer. payload: op, micro, [chunk], [is_async]
#
# ``is_async`` has to come from the call site: whether a given call is
# asynchronous depends on the ``overlap_p2p_comm`` argument *it* passes, not on
# any global flag. A scheduler that mixes both (Interleave posts async in
# warmup/steady but calls the cooldown send_backward_recv_backward
# synchronously) cannot be told apart any other way, and getting it wrong turns
# real communication into unexplained idle time.
P2P_ISSUE_BEGIN = "p2p_issue_begin"
P2P_ISSUE_END = "p2p_issue_end"

# The calc stream parked on req.wait(). payload: direction, micro, [chunk], [role]
#
# A mixed send/recv operation can return handles from different microbatches.
# Wait in posting order and report each handle's role and micro ID separately.
# Do not emit a wait event when its micro ID is unknown.
P2P_WAIT_BEGIN = "p2p_wait_begin"
P2P_WAIT_END = "p2p_wait_end"

ROLE_SEND = "send"
ROLE_RECV = "recv"

DIRECTION_FORWARD = "forward"
DIRECTION_BACKWARD = "backward"

# ── span kinds ──────────────────────────────────────────────────────────
# A kind is the pair of events: ``forward`` -> forward_begin / forward_end.
# The wire vocabulary is unchanged; this is only the call-site surface.
SPAN_STEP = "step"
SPAN_PHASE = "phase"
SPAN_FORWARD = "forward"
SPAN_BACKWARD = "backward"
SPAN_WEIGHT_GRAD = "weight_grad"
SPAN_RECOMPUTE = "recompute"
SPAN_P2P_ISSUE = "p2p_issue"
SPAN_P2P_WAIT = "p2p_wait"


class _NullSpan:
    """Do-nothing context used when nobody is listening.

    A module-level singleton on purpose: entering an instrumented region must not
    allocate when profiling is off, and there is nothing to keep per region.
    """

    __slots__ = ()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


_NULL_SPAN = _NullSpan()

# Exported so that instrumentation living outside a scheduler (p2p_communication's
# helper methods) can opt out of a span without reaching for a private name: a p2p
# call coming from a path that has no microbatch identity to give -- dualpipev runs
# its own schedule -- must not emit an event no listener can attribute.
NULL_SPAN = _NULL_SPAN


class _Span:
    """Publishes ``<kind>_begin`` on entry and ``<kind>_end`` on exit.

    The end event carries the same payload as the begin one. Listeners pair them
    by identity plus occurrence, so the payload must not drift between the two --
    that is the whole reason this is a context manager and not two calls.
    """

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
        # Also on the exception path: a region left open looks exactly like a
        # truncated trace offline, and then nothing can be trusted.
        self._hook.emit(self._end, **self._payload)
        return False


class PipelineEventHook:
    """Listener registry for pipeline scheduler events."""

    def __init__(self):
        self._listeners: dict[int, Callable] = {}
        self._next_handle = 0
        self._context: dict = {}

    # ── static context ─────────────────────────────────────────────────
    def set_context(self, **kwargs) -> None:
        """Publish the facts that do not change during a run.

        Topology (stage id, number of stages, ranks) and the p2p batching mode
        belong here rather than on every event: repeating them a hundred
        thousand times per step buys nothing.
        """
        self._context.update(kwargs)

    @property
    def context(self) -> dict:
        return dict(self._context)

    # ── listeners ──────────────────────────────────────────────────────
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

    # ── publishing ─────────────────────────────────────────────────────
    def emit(self, event: str, **payload) -> None:
        """Publish a single event. Use a span helper for paired events."""
        if not self._listeners:
            return
        for listener in list(self._listeners.values()):
            listener(event, payload)

    # ── regions ────────────────────────────────────────────────────────
    def span(self, kind: str, **payload):
        """``with hook.span(kind, ...)``: publishes begin on entry, end on exit.

        Returns the shared do-nothing context when nobody is listening, so an
        instrumented region costs one truth test and allocates nothing.
        """
        if not self._listeners:
            return _NULL_SPAN
        return _Span(self, kind, payload)

    # The helpers below exist so a call site reads as what it is, and so a typo
    # in a payload key is a TypeError here rather than a silently dropped field
    # a hundred thousand events later.
    def step(self):
        """Publish step_begin on scheduler entry and step_end on exit."""
        return self.span(SPAN_STEP)

    def phase(self, name: str, micro: int | None = None):
        """warmup / steady / cooldown.

        ``micro`` is only context for the listener; the phase itself is bounded
        by the region, so begin and end carry the same value.
        """
        return self.span(SPAN_PHASE, phase=name, micro=micro)

    def forward(self, micro: int, chunk: int | None = None):
        return self.span(SPAN_FORWARD, micro=micro, chunk=chunk)

    def backward(self, micro: int, chunk: int | None = None):
        return self.span(SPAN_BACKWARD, micro=micro, chunk=chunk)

    def weight_grad(self, micro: int, chunk: int | None = None):
        """WeightGradStore.pop(): the weight-grad half deferred out of backward."""
        return self.span(SPAN_WEIGHT_GRAD, micro=micro, chunk=chunk)

    def recompute(self, micro: int, chunk: int | None = None):
        """RecomputeStore.run(): recompute run ahead of the backward that needs it."""
        return self.span(SPAN_RECOMPUTE, micro=micro, chunk=chunk)

    def p2p_issue(
        self,
        op: str,
        micro: int,
        chunk: int | None = None,
        is_async: bool = False,
    ):
        """Posting a p2p transfer.

        ``is_async`` has to come from the call site: whether a given call is
        asynchronous depends on the ``overlap_p2p_comm`` argument *it* passes, not
        on any global flag. A scheduler that mixes both (Interleave posts async in
        warmup/steady but calls the cooldown send_backward_recv_backward
        synchronously) cannot be told apart any other way, and getting it wrong
        turns real communication into unexplained idle time.
        """
        return self.span(
            SPAN_P2P_ISSUE, op=op, micro=micro, chunk=chunk, is_async=is_async
        )

    def p2p_wait(
        self,
        direction: str,
        micro: int,
        chunk: int | None = None,
        role: str | None = None,
    ):
        """Wait for a posted P2P request with a known micro ID."""
        return self.span(
            SPAN_P2P_WAIT,
            direction=direction,
            micro=micro,
            chunk=chunk,
            role=role,
        )


_HOOK = PipelineEventHook()


def get_pipeline_event_hook() -> PipelineEventHook:
    """The process-wide hook. One pipeline per process, so one hook."""
    return _HOOK
