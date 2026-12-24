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
"""Asynchronous CPU offload of RecomputeFunction inputs (offload_async=True).

Forward: D2H runs on a per-device non-blocking side stream after an event
recorded on the producer (current) stream; the host does not wait. The
offloaded leaf keeps pointing at its GPU buffer until the D2H completes, then
``poll()`` swaps its storage to the pinned copy (same as the sync path).

Backward: H2D is enqueued on the current stream after
``wait_event(d2h_done)``. Keeping H2D on the stream that allocated the target
means the target block cannot be overwritten while earlier kernels on that
stream still read it.

Every buffer used across streams is held by a pending record until its event
completes, so correctness does not depend on the stream-safe allocator.
"""

from __future__ import annotations

import dataclasses
import math
import threading
from typing import TYPE_CHECKING, Any

import paddle
from paddle.base.framework import _current_expected_place, convert_to_vartype
from paddle.framework import core

if TYPE_CHECKING:
    from paddle import Tensor

__all__ = []

# Max number of unfinished D2H batches per device. A new batch waits for the
# oldest one beyond this, bounding the GPU sources kept alive by in-flight
# copies when D2H falls behind compute.
_MAX_INFLIGHT_D2H = 2


@dataclasses.dataclass
class _Pending:
    kind: str  # "d2h" | "h2d"
    event: Any  # paddle.device.Event
    # Tensors that must stay alive until `event` completes.
    resources: tuple
    # d2h only: (alias, pin, src_ptr). `alias` shares the leaf's impl, so the
    # swap also reaches an impl that pipeline _clear_dataptr() detached from
    # the Python leaf but PyLayer's tensor_hold_helper still owns.
    swaps: list = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class _AsyncOffloadState:
    device_id: int
    d2h_done: Any  # paddle.device.Event
    # Authoritative pinned copies for backward; independent of saved leaves.
    pins: dict[int, Tensor]
    shapes: dict[int, list[int]]
    dtypes: dict[int, Any]


class _DeviceOffloader:
    def __init__(self, device_id: int):
        self.side_stream = paddle.device.Stream(core.CUDAPlace(device_id))
        self.pending: list[_Pending] = []


def _place_gpu_id(place) -> int | None:
    if isinstance(place, core.CUDAPlace):
        return place.get_device_id()
    if isinstance(place, core.Place) and place.is_gpu_place():
        return place.gpu_device_id()
    return None


def _current_gpu_id() -> int | None:
    return _place_gpu_id(_current_expected_place())


def _alloc_pinned_like(t: Tensor) -> Tensor:
    # paddle.empty(pin_memory=True) allocates on GPU and then copies to pinned
    # memory; allocate pinned memory directly instead. Left uninitialized
    # (pinned fill_ is unsafe); the D2H overwrites the whole buffer.
    dt = core.DenseTensor()
    dt._set_dims(t.shape)
    dt._mutable_data(core.CUDAPinnedPlace(), convert_to_vartype(t.dtype))
    return core.eager.Tensor(dt, place=core.CUDAPinnedPlace())


def _make_holder(t: Tensor) -> Tensor:
    # A new DenseTensor sharing the same Allocation. _clear_data() /
    # _clear_dataptr() on `t` reset t's impl, not this one, so the source
    # stays alive for the in-flight D2H. detach() would share t's impl and be
    # cleared together with it.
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
                    # Skip leaves that were cleared or re-pointed meanwhile;
                    # _share_buffer_to does not copy dims, so swapping into a
                    # cleared tensor would leave it shapeless.
                    if alias._is_initialized() and alias.data_ptr() == src_ptr:
                        pin._share_buffer_to(alias)
            dev.pending = keep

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
            # Recorded after every op run_function enqueued, so the D2H reads
            # final values.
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
                # Copies already enqueued must not outlive the local refs.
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
        return _AsyncOffloadState(device_id, ev_done, pins, shapes, dtypes)

    def reload(self, state: _AsyncOffloadState, place) -> dict[int, Tensor]:
        self.poll()
        if _place_gpu_id(place) != state.device_id:
            # Cross-device restore keeps the synchronous behavior.
            state.d2h_done.synchronize()
            return {i: pin.to(place) for i, pin in state.pins.items()}

        main = paddle.device.current_stream()
        main.wait_event(state.d2h_done)
        restored = {}
        with paddle.no_grad():
            for i, pin in state.pins.items():
                r = paddle.empty(state.shapes[i], dtype=state.dtypes[i])
                r.copy_(pin, non_blocking=True)
                restored[i] = r
        ev_h2d = paddle.device.Event()
        ev_h2d.record(main)
        with self._lock:
            self._device(state.device_id).pending.append(
                _Pending(
                    kind="h2d",
                    event=ev_h2d,
                    resources=tuple(state.pins.values()),
                )
            )
        return restored

    def drain(self) -> None:
        """Wait for all pending copies and run deferred swaps (tests only)."""
        with self._lock:
            for dev in self._devices.values():
                for p in dev.pending:
                    p.event.synchronize()
            self._poll_locked()


_manager = _AsyncOffloadManager()
