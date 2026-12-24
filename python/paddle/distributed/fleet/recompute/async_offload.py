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
"""Async CPU offload for recompute(offload_async=True)."""

from __future__ import annotations

import dataclasses
import math
import threading
import weakref
from typing import TYPE_CHECKING, Any

import paddle
from paddle.base.framework import _current_expected_place, convert_to_vartype
from paddle.framework import core

from ..utils.log_util import logger

if TYPE_CHECKING:
    from paddle import Tensor

__all__ = []

# Bounds the GPU sources kept alive by unfinished D2H copies.
_MAX_INFLIGHT_D2H = 2
_MAX_PREFETCH = 1
_PREFETCH_ENABLED = True


@dataclasses.dataclass
class _Pending:
    kind: str
    event: Any
    resources: tuple
    # (alias, pin, src_ptr); alias shares the leaf impl held by PyLayer.
    swaps: list = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class _AsyncOffloadState:
    device_id: int
    d2h_done: Any
    pins: dict[int, Tensor]
    shapes: dict[int, list[int]]
    dtypes: dict[int, Any]


@dataclasses.dataclass
class _Prefetched:
    state_ref: Any
    pending: _Pending
    targets: dict[int, Tensor]


class _DeviceOffloader:
    def __init__(self, device_id: int):
        self.device_id = device_id
        self.side_stream = paddle.device.Stream(core.CUDAPlace(device_id))
        self.prefetch_stream = paddle.device.Stream(core.CUDAPlace(device_id))
        self.pending: list[_Pending] = []
        self.forward_states: list[weakref.ReferenceType] = []
        self.prefetched: dict[int, _Prefetched] = {}
        self.prefetch_failed = False
        self.prefetch_warned = False


_stream_safe_allocator_state: bool | None = None


def _stream_safe_allocator_enabled() -> bool:
    global _stream_safe_allocator_state
    if _stream_safe_allocator_state is None:
        try:
            flags = paddle.get_flags(
                [
                    "FLAGS_allocator_strategy",
                    "FLAGS_use_system_allocator",
                    "FLAGS_use_stream_safe_cuda_allocator",
                    "FLAGS_use_cuda_malloc_async_allocator",
                ]
            )
        except Exception:
            return False
        # Otherwise there are no per-stream pools and RecordStream is a no-op.
        _stream_safe_allocator_state = (
            flags.get("FLAGS_allocator_strategy") == "auto_growth"
            and not flags.get("FLAGS_use_system_allocator", False)
            and bool(flags.get("FLAGS_use_stream_safe_cuda_allocator", False))
            and not flags.get("FLAGS_use_cuda_malloc_async_allocator", False)
        )
    return _stream_safe_allocator_state


def _place_gpu_id(place) -> int | None:
    if isinstance(place, core.CUDAPlace):
        return place.get_device_id()
    if isinstance(place, core.Place) and place.is_gpu_place():
        return place.gpu_device_id()
    return None


def _current_gpu_id() -> int | None:
    return _place_gpu_id(_current_expected_place())


def _alloc_pinned_like(t: Tensor) -> Tensor:
    # paddle.empty(pin_memory=True) would stage through GPU memory.
    dt = core.DenseTensor()
    dt._set_dims(t.shape)
    dt._mutable_data(core.CUDAPinnedPlace(), convert_to_vartype(t.dtype))
    return core.eager.Tensor(dt, place=core.CUDAPinnedPlace())


def _make_holder(t: Tensor) -> Tensor:
    # Clearing t does not free this holder, so the D2H source stays alive.
    held = core.eager.Tensor()
    t._share_buffer_to(held)
    held.get_tensor()._set_dims(t.shape)
    return held


class _AsyncOffloadManager:
    def __init__(self):
        self._lock = threading.Lock()
        self._devices: dict[int, _DeviceOffloader] = {}

    def _device(self, device_id: int) -> _DeviceOffloader:
        dev = self._devices.get(device_id)
        if dev is None:
            dev = _DeviceOffloader(device_id)
            self._devices[device_id] = dev
        return dev

    def eligible(self, t) -> bool:
        if not core.is_compiled_with_cuda():
            return False
        if not isinstance(t, core.eager.Tensor) or t.is_dist():
            return False
        if not t._is_initialized():
            return False
        place = t.place
        if not place.is_gpu_place():
            return False
        device_id = _current_gpu_id()
        if device_id is None or place.gpu_device_id() != device_id:
            return False
        if math.prod(t.shape) == 0:
            return False
        return t.is_contiguous()

    def _poll_locked(self) -> None:
        for dev in self._devices.values():
            keep = []
            for p in dev.pending:
                if not p.event.query():
                    keep.append(p)
                    continue
                for alias, pin, src_ptr in p.swaps:
                    # Skip leaves cleared or re-pointed since begin_offload.
                    if alias._is_initialized() and alias.data_ptr() == src_ptr:
                        pin._share_buffer_to(alias)
            dev.pending = keep
            dev.forward_states = [
                ref for ref in dev.forward_states if ref() is not None
            ]
            dead = [
                key
                for key, entry in dev.prefetched.items()
                if entry.state_ref() is None
            ]
            for key in dead:
                self._pop_prefetched_locked(dev, key)

    def _pop_prefetched_locked(
        self, dev: _DeviceOffloader, key: int
    ) -> _Prefetched | None:
        entry = dev.prefetched.pop(key, None)
        if entry is not None:
            # Stream-safe allocator orders target reuse after the prefetch H2D.
            entry.pending.resources = entry.pending.resources[0]
        return entry

    def poll(self) -> None:
        with self._lock:
            self._poll_locked()

    def _throttle_locked(self, dev: _DeviceOffloader) -> None:
        while True:
            inflight = [p for p in dev.pending if p.kind == "d2h"]
            if len(inflight) < _MAX_INFLIGHT_D2H:
                return
            inflight[0].event.synchronize()
            self._poll_locked()

    def begin_offload(self, leaves: dict[int, Tensor]) -> _AsyncOffloadState:
        if paddle.device.is_current_stream_capturing():
            raise RuntimeError(
                "recompute(offload_async=True) does not support CUDA graph "
                "capture; use offload_async=False."
            )
        device_id = _current_gpu_id()
        with self._lock:
            dev = self._device(device_id)
            self._poll_locked()
            self._throttle_locked(dev)

            main = paddle.device.current_stream()
            ev_ready = paddle.device.Event()
            ev_ready.record(main)

            holders, pins, swaps = [], {}, []
            shapes, dtypes = {}, {}
            with paddle.no_grad():
                for i, t in leaves.items():
                    holders.append(_make_holder(t))
                    pins[i] = _alloc_pinned_like(t)
                    swaps.append((t.detach(), pins[i], t.data_ptr()))
                    shapes[i] = list(t.shape)
                    dtypes[i] = t.dtype

            side = dev.side_stream
            try:
                with paddle.device.stream_guard(side), paddle.no_grad():
                    side.wait_event(ev_ready)
                    for held, pin in zip(holders, pins.values()):
                        pin.copy_(held, non_blocking=True)
                    ev_done = paddle.device.Event()
                    ev_done.record(side)
            except BaseException:
                # Queued copies must finish before the local buffers are freed.
                side.synchronize()
                raise

            dev.pending.append(
                _Pending(
                    kind="d2h",
                    event=ev_done,
                    resources=(tuple(holders), tuple(pins.values())),
                    swaps=swaps,
                )
            )
            state = _AsyncOffloadState(device_id, ev_done, pins, shapes, dtypes)
            if not dev.forward_states:
                dev.prefetch_failed = False
            dev.forward_states.append(weakref.ref(state))
        return state

    def _remove_forward_state_locked(
        self, dev: _DeviceOffloader, state: _AsyncOffloadState
    ) -> _AsyncOffloadState | None:
        """Drop `state` and return its live predecessor in forward order."""
        pred = None
        kept = []
        removed = False
        for ref in dev.forward_states:
            s = ref()
            if s is None:
                continue
            if s is state and not removed:
                removed = True
                continue
            kept.append(ref)
            if not removed:
                pred = s
        dev.forward_states = kept
        return pred if removed else None

    def _try_prefetch_locked(
        self, dev: _DeviceOffloader, nxt: _AsyncOffloadState | None
    ) -> None:
        if not _PREFETCH_ENABLED or dev.prefetch_failed:
            return
        if paddle.device.is_current_stream_capturing():
            return
        if not _stream_safe_allocator_enabled():
            return
        if nxt is None or nxt.device_id != dev.device_id:
            return
        key = id(nxt)
        existing = dev.prefetched.get(key)
        if existing is not None:
            if existing.state_ref() is nxt:
                return
            self._pop_prefetched_locked(dev, key)
        while len(dev.prefetched) >= _MAX_PREFETCH:
            self._pop_prefetched_locked(dev, next(iter(dev.prefetched)))

        stream = dev.prefetch_stream
        try:
            with paddle.device.stream_guard(stream), paddle.no_grad():
                stream.wait_event(nxt.d2h_done)
                targets = {}
                for i, pin in nxt.pins.items():
                    r = paddle.empty(nxt.shapes[i], dtype=nxt.dtypes[i])
                    r.copy_(pin, non_blocking=True)
                    targets[i] = r
                ev = paddle.device.Event()
                ev.record(stream)
        except Exception as e:
            stream.synchronize()
            dev.prefetch_failed = True
            if not dev.prefetch_warned:
                dev.prefetch_warned = True
                logger.warning(
                    f"[Recompute]: async offload H2D prefetch failed on GPU "
                    f"{dev.device_id}, disabled for the rest of this step: {e!r}"
                )
            return
        except BaseException:
            stream.synchronize()
            raise

        pending = _Pending(
            kind="prefetch_h2d",
            event=ev,
            resources=(tuple(nxt.pins.values()), tuple(targets.values())),
        )
        dev.prefetched[key] = _Prefetched(weakref.ref(nxt), pending, targets)
        dev.pending.append(pending)

    def reload(self, state: _AsyncOffloadState, place) -> dict[int, Tensor]:
        with self._lock:
            self._poll_locked()
            dev = self._device(state.device_id)
            pred = self._remove_forward_state_locked(dev, state)
            entry = self._pop_prefetched_locked(dev, id(state))
            if _place_gpu_id(place) != state.device_id:
                state.d2h_done.synchronize()
                return {i: pin.to(place) for i, pin in state.pins.items()}

            main = paddle.device.current_stream()
            if entry is not None and entry.state_ref() is state:
                main.wait_event(entry.pending.event)
                restored = entry.targets
            else:
                main.wait_event(state.d2h_done)
                restored = {}
                with paddle.no_grad():
                    for i, pin in state.pins.items():
                        r = paddle.empty(state.shapes[i], dtype=state.dtypes[i])
                        r.copy_(pin, non_blocking=True)
                        restored[i] = r
                ev_h2d = paddle.device.Event()
                ev_h2d.record(main)
                dev.pending.append(
                    _Pending(
                        kind="h2d",
                        event=ev_h2d,
                        resources=tuple(state.pins.values()),
                    )
                )
            self._try_prefetch_locked(dev, pred)
        return restored

    def record_used(self, state: _AsyncOffloadState, tensors) -> None:
        """RecordStream records at call time; call after the consumers."""
        for t in tensors:
            if isinstance(t, core.eager.Tensor) and t._is_initialized():
                t._record_stream()
        with self._lock:
            self._poll_locked()
            dev = self._devices[state.device_id]
            if dev.forward_states:
                return
            # Nothing is left to reload, so free the remaining pins and holders.
            for p in dev.pending:
                p.event.synchronize()
            self._poll_locked()
            dev.prefetched.clear()

    def drain(self) -> None:
        """Tests only."""
        with self._lock:
            for dev in self._devices.values():
                for p in dev.pending:
                    p.event.synchronize()
            self._poll_locked()
            for dev in self._devices.values():
                dev.prefetched.clear()
                dev.forward_states.clear()
                dev.prefetch_failed = False
                dev.prefetch_warned = False


_manager = _AsyncOffloadManager()
