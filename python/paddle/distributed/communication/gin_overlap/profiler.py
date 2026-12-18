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

"""Event-driven profiler for sharding-stage1 and gin_overlap training runs.

Listens to Paddle's ``PipelineEventHook`` and ``ShardingEventHook`` plus the
C++ ``GinGradCommScheduler`` GPU-event profiling API, collecting per-step
timing records for both baseline and ``gin_overlap`` runs.

Synchronization behavior:
    - Python-side events (``PipelineEventHook`` and ``ShardingEventHook``) use
      non-blocking CUDA event recording with deferred ``Event.query()``
      draining (zero hot-path synchronization on all non-sampled steps, on all
      baseline runs, and on ``gin_overlap`` runs with ``GIN_PROFILE_CPP=0``).
    - When ``GIN_PROFILE_CPP=1`` (default) and a C++ ``GinGradCommScheduler``
      is active, ``get_step_profile()`` is called once at ``clear_grad_end``
      of each sampled step (before the next step reuses the C++ event slots),
      performing one ``cudaEventSynchronize`` on the step's ``FinishStep`` end
      event. Set ``GIN_PROFILE_CPP=0`` for strictly zero host-device
      synchronization during sampled steps. This setting is recorded in
      ``meta_rank_<r>.json`` under ``cpp_profile_enabled`` and
      ``cpp_profile_syncs_per_sampled_step``.

Environment variables:
    GIN_PROFILE: Set to ``"1"`` to enable profiling (default ``"0"``).
    GIN_PROFILE_STEPS: 1-based process-local step ranges to capture, comma-
        and hyphen-separated (e.g. ``"11-25"`` or ``"5,10-20"``; empty string
        captures all steps). Default ``"11-25"``.
    GIN_PROFILE_OUT: Output directory for ``meta_rank_<r>.json`` and
        ``step_rank_<r>.jsonl`` (default ``"./gin_profile"``).
    GIN_PROFILE_CPP: Set to ``"0"`` to disable C++ ``GinGradCommScheduler``
        side-stream GPU-event profiling and its per-sampled-step
        ``cudaEventSynchronize`` (default ``"1"``).
"""

from __future__ import annotations

import atexit
import json
import os
import socket
import time

__all__ = []


def parse_step_windows(spec: str | None) -> list[tuple[int, int]]:
    """Parse a comma/hyphen-separated 1-based step range specification."""
    windows: list[tuple[int, int]] = []
    for seg in (spec or "").split(","):
        seg = seg.strip()
        if not seg:
            continue
        start_s, sep, end_s = seg.partition("-")
        lo = int(start_s)
        hi = int(end_s) if sep and end_s else lo
        windows.append((lo, hi))
    return windows


class _HostEvent:
    """Perf-counter fallback event used when CUDA events are unavailable."""

    __slots__ = ("_t",)

    def __init__(self, enable_timing: bool = True):
        self._t: float | None = None

    def record(self) -> None:
        self._t = time.perf_counter()

    def query(self) -> bool:
        return self._t is not None

    def synchronize(self) -> None:
        return None

    def elapsed_time(self, end_event: _HostEvent) -> float:
        if self._t is None or end_event._t is None:
            raise RuntimeError("Event not recorded")
        return (end_event._t - self._t) * 1000.0


def _resolve_event_cls():
    """Return ``paddle.device.cuda.Event`` when a CUDA device is active."""
    try:
        import paddle

        if (
            paddle.is_compiled_with_cuda()
            and paddle.device.cuda.device_count() > 0
        ):
            return paddle.device.cuda.Event
    except Exception:
        pass
    return _HostEvent


def _tensor_nbytes(tensor) -> int:
    if tensor is None:
        return 0
    try:
        return int(tensor._numel()) * int(tensor.element_size())
    except Exception:
        pass
    try:
        from paddle.base import core

        numel = 1
        for dim in tensor.shape:
            numel *= int(dim)
        return int(numel) * int(core.size_of_dtype(tensor.dtype))
    except Exception:
        return 0


def _compute_2d_sync_bytes(opt) -> int:
    r2p_by_color = getattr(opt, "_rank2params_2d_by_color", None)
    c2info = getattr(opt, "_color_to_group_info", None)
    if not r2p_by_color:
        return 0
    total = 0
    for color_key, rank2params in r2p_by_color.items():
        ws = (
            c2info.get(color_key, {}).get("world_size", 1)
            if c2info is not None
            else 2
        )
        if ws <= 1:
            continue
        for plist in rank2params.values():
            for param in plist:
                total += _tensor_nbytes(param)
    return total


def _elapsed(ev_a, ev_b) -> float | None:
    if ev_a is None or ev_b is None:
        return None
    try:
        return float(ev_a.elapsed_time(ev_b))
    except Exception:
        return None


def _get_rank_world() -> tuple[int, int]:
    try:
        import paddle.distributed as dist

        if dist.is_initialized():
            return int(dist.get_rank()), int(dist.get_world_size())
        return int(dist.get_rank()), int(dist.get_world_size())
    except Exception:
        return 0, 1


def _action_name(act) -> str:
    try:
        from paddle.distributed.fleet.utils.tensor_fusion_helper import (
            HOOK_ACTION,
        )

        mapping = {
            HOOK_ACTION.ALL_REDUCE: "ALL_REDUCE",
            HOOK_ACTION.REDUCE: "REDUCE",
            HOOK_ACTION.REDUCE_SCATTER: "REDUCE_SCATTER",
        }
        return mapping.get(act, str(act))
    except Exception:
        return str(act)


# ---- Module-level profiler state ----
_active: bool = False
_atexit_registered: bool = False
_event_cls = _HostEvent
_out_dir: str = "./gin_profile"
_windows: list[tuple[int, int]] = []
_cpp_prof_enabled: bool = True

_rank: int = 0
_world_size: int = 1
_owner_pid: int | None = None
_fh = None
_pp_handle: int | None = None
_sharding_handle: int | None = None

_opt = None
_scheduler = None
_gin_mode: bool = False
_comm_mask: int = 0
_sm_mask: int = 0

_step_counter: int = 0
_prev_sync_end_ev = None
_prev_sync_end_wall: float | None = None
_cur: dict | None = None
_pending: list[dict] = []

_gin_bucket_meta: dict[int, dict] = {}
_meta_path: str | None = None
_meta_data: dict | None = None


def _cur_step_num() -> int:
    return _step_counter + 1


def _in_window(step_1based: int) -> bool:
    if not _windows:
        return True
    return any(lo <= step_1based <= hi for lo, hi in _windows)


def _rec_ev():
    ev = _event_cls(enable_timing=True)
    ev.record()
    return ev


def _mark(cur: dict | None, name: str) -> None:
    if cur is None:
        return
    cur["ev"][name] = _rec_ev()
    cur["wall"][name] = time.time()


def _ensure_step() -> dict | None:
    """Return the active step state dict when the current step is in window."""
    global _cur
    step_num = _cur_step_num()
    if not _in_window(step_num):
        return None
    if _cur is None or _cur["step"] != step_num:
        _cur = {
            "step": step_num,
            "gin_mode": _gin_mode,
            "anchor_ev": _prev_sync_end_ev,
            "anchor_wall": _prev_sync_end_wall,
            "anchor_is_prev_sync": _prev_sync_end_ev is not None,
            "ev": {},
            "wall": {},
            "fwd_spans": [],
            "bwd_spans": [],
            "_open_fwd_ev": None,
            "_open_bwd_ev": None,
            "deepep_bwd": [],
            "_open_opt_updates": [],
            "opt_update_spans": [],
            "_open_sync_2d": [],
            "sync_2d_spans": [],
            "_open_sync_1d": [],
            "sync_1d_spans": [],
            "sync_2d_bytes_override": None,
            "_in_sync_params": False,
            "_first_1d_sync_ev": None,
            "fallback_2d_cnt": 0,
            "fallback_2d_bytes": 0,
            "fallback_1d_cnt": 0,
            "fallback_1d_bytes": 0,
            "gin_cpp_profile": None,
        }
        if (
            _cpp_prof_enabled
            and _scheduler is not None
            and hasattr(_scheduler, "set_profiling")
            and not (
                hasattr(_scheduler, "is_profiling")
                and _scheduler.is_profiling()
            )
        ):
            _scheduler.set_profiling(True)
    return _cur


def _emit_step(rec: dict) -> None:
    global _fh
    if _fh is None:
        os.makedirs(_out_dir, exist_ok=True)
        _fh = open(os.path.join(_out_dir, f"step_rank_{_rank}.jsonl"), "a")
    _fh.write(json.dumps(rec) + "\n")
    _fh.flush()


def _resolve_op_masks() -> tuple[int, int]:
    try:
        from . import grad_comm_scheduler as gcs

        comm_mask = (gcs.INTRA_COPY or 0) | (gcs.PUT or 0) | (gcs.GATHER or 0)
        sm_mask = (gcs.INTRA_SUM or 0) | (gcs.FINAL_SUM or 0)
        if comm_mask or sm_mask:
            return int(comm_mask), int(sm_mask)
    except Exception:
        pass
    # Fallback bitmask matching kGinOp* constants (1, 2, 4, 8, 16)
    return (1 | 4 | 16), (2 | 8)


def _finalize_record(c: dict) -> dict:
    ev = c["ev"]
    anchor = c["anchor_ev"]
    if anchor is None:
        anchor = (
            (c["fwd_spans"][0][0] if c["fwd_spans"] else None)
            or (c["bwd_spans"][0][0] if c["bwd_spans"] else None)
            or ev.get("rg_enter")
            or ev.get("opt_step_start")
        )

    fwd_start_ev = c["fwd_spans"][0][0] if c["fwd_spans"] else None
    fwd_end_ev = c["fwd_spans"][-1][1] if c["fwd_spans"] else None
    bwd_start_ev = c["bwd_spans"][0][0] if c["bwd_spans"] else None
    bwd_end_ev = c["bwd_spans"][-1][1] if c["bwd_spans"] else ev.get("rg_enter")
    fwd_ms = (
        sum(_elapsed(a, b) or 0.0 for a, b in c["fwd_spans"])
        if c["fwd_spans"]
        else None
    )
    bwd_sum_ms = (
        sum(_elapsed(a, b) or 0.0 for a, b in c["bwd_spans"])
        if c["bwd_spans"]
        else None
    )

    # Backward communication/compute phase breakdown (e.g. MoE dispatch/combine)
    bwd_deepep_barrier_ms = 0.0
    bwd_deepep_dispatch_ms = 0.0
    bwd_combine_dw1_ms = 0.0
    bwd_deepep_combine_ms = 0.0
    bwd_expert_mlp_ms = 0.0
    bwd_attn_other_ms = 0.0
    has_combine_post_fence = False
    n_disp_pre = n_disp_post = n_disp_done = 0
    n_comb_pre = n_comb_post = 0

    last_ev_by_key = {}
    last_dispatch_end = None
    last_combine_end = None
    combine_saw_post_fence = False

    for kind, phase, dev, _dw in c["deepep_bwd"]:
        if kind == "dispatch" and phase == "pre":
            n_disp_pre += 1
        elif kind == "dispatch" and phase == "post":
            n_disp_post += 1
        elif kind == "dispatch" and phase == "done":
            n_disp_done += 1
        elif kind == "combine" and phase == "pre":
            n_comb_pre += 1
        elif kind == "combine" and phase == "post":
            n_comb_post += 1

        if kind == "combine" and phase == "pre_fence":
            combine_saw_post_fence = False
        elif kind == "combine" and phase == "post_fence":
            has_combine_post_fence = True
            combine_saw_post_fence = True
            if ("combine", "pre_fence") in last_ev_by_key:
                dt = _elapsed(last_ev_by_key[("combine", "pre_fence")], dev)
                if dt is not None and dt >= 0:
                    bwd_deepep_barrier_ms += dt
        elif kind == "combine" and phase == "pre":
            if (
                combine_saw_post_fence
                and ("combine", "post_fence") in last_ev_by_key
            ):
                dt = _elapsed(last_ev_by_key[("combine", "post_fence")], dev)
                if dt is not None and dt >= 0:
                    bwd_combine_dw1_ms += dt
            elif ("combine", "pre_fence") in last_ev_by_key:
                dt = _elapsed(last_ev_by_key[("combine", "pre_fence")], dev)
                if dt is not None and dt >= 0:
                    bwd_deepep_barrier_ms += dt
        elif (
            kind == "dispatch"
            and phase == "pre"
            and ("dispatch", "pre_fence") in last_ev_by_key
        ):
            dt = _elapsed(last_ev_by_key[("dispatch", "pre_fence")], dev)
            if dt is not None and dt >= 0:
                bwd_deepep_barrier_ms += dt

        if (
            kind == "combine"
            and phase == "post"
            and ("combine", "pre") in last_ev_by_key
        ):
            dt = _elapsed(last_ev_by_key[("combine", "pre")], dev)
            if dt is not None and dt >= 0:
                bwd_deepep_combine_ms += dt
            last_combine_end = dev

        if (
            kind == "dispatch"
            and phase == "done"
            and ("dispatch", "pre") in last_ev_by_key
        ):
            dt = _elapsed(last_ev_by_key[("dispatch", "pre")], dev)
            if dt is not None and dt >= 0:
                bwd_deepep_dispatch_ms += dt
            last_dispatch_end = dev

        if (
            kind == "combine"
            and phase in ("pre_fence", "pre")
            and last_dispatch_end is not None
        ):
            dt = _elapsed(last_dispatch_end, dev)
            if dt is not None and dt >= 0:
                bwd_expert_mlp_ms += dt
            last_dispatch_end = None

        if (
            kind == "dispatch"
            and phase in ("pre_fence", "pre")
            and last_combine_end is not None
        ):
            dt = _elapsed(last_combine_end, dev)
            if dt is not None and dt >= 0:
                bwd_attn_other_ms += dt
            last_combine_end = None

        last_ev_by_key[(kind, phase)] = dev

    if n_disp_pre > 0 and n_disp_done == 0 and n_disp_post > 0:
        last_pre = None
        bwd_deepep_dispatch_ms = 0.0
        for kind, phase, dev, _ in c["deepep_bwd"]:
            if kind == "dispatch" and phase == "pre":
                last_pre = dev
            elif (
                kind == "dispatch" and phase == "post" and last_pre is not None
            ):
                dt = _elapsed(last_pre, dev)
                if dt is not None and dt >= 0:
                    bwd_deepep_dispatch_ms += dt
                last_pre = None

    bwd_head_before_moe_ms = None
    bwd_tail_after_moe_ms = None
    if c["deepep_bwd"]:
        first_deepep_ev = c["deepep_bwd"][0][2]
        last_deepep_ev = c["deepep_bwd"][-1][2]
        if bwd_start_ev is not None:
            dt = _elapsed(bwd_start_ev, first_deepep_ev)
            if dt is not None and dt >= 0:
                bwd_head_before_moe_ms = dt
        if bwd_end_ev is not None:
            dt = _elapsed(last_deepep_ev, bwd_end_ev)
            if dt is not None and dt >= 0:
                bwd_tail_after_moe_ms = dt

    # Derive bucket readiness and release-window summaries from C++ step profile
    cp = c.get("gin_cpp_profile")
    buckets_out = []
    n_late = 0
    late_bytes = 0
    total_gin_bytes = 0
    n_comm_rel = 0
    n_empty_comm = 0
    n_sm_rel = 0
    n_empty_sm = 0
    if isinstance(cp, dict):
        cpp_bwd_end = cp.get("bwd_end_ms")
        for bp in cp.get("buckets", []):
            gidx = int(bp["b"])
            bm = _gin_bucket_meta.get(gidx, {})
            nbytes = int(bp.get("total_bytes", bm.get("bytes", 0)))
            total_gin_bytes += nbytes
            ready_ms = bp.get("ready_ms")
            is_late = ready_ms is None or (
                cpp_bwd_end is not None and float(ready_ms) > float(cpp_bwd_end)
            )
            if is_late:
                n_late += 1
                late_bytes += nbytes
            buckets_out.append(
                {
                    "gin_idx": gidx,
                    "is_2d": bool(bp.get("is_2d", bm.get("is_2d", False))),
                    "is_expert": bool(
                        int(bp.get("kind", 0)) == 1
                        or bm.get("is_expert", False)
                    ),
                    "bytes": nbytes,
                    "order_pos": bm.get("order_pos"),
                    "off_bwd_ms": (
                        round(float(ready_ms), 3)
                        if ready_ms is not None
                        else None
                    ),
                    "late": bool(is_late),
                }
            )
        comm_mask, sm_mask = (
            (_comm_mask, _sm_mask)
            if (_comm_mask or _sm_mask)
            else _resolve_op_masks()
        )
        for win in cp.get("windows", []):
            ops_mask = int(win.get("ops_mask", 0))
            rel_sum = sum(int(x) for x in win.get("released", []))
            has_comm = bool(ops_mask & comm_mask)
            has_sm = bool(ops_mask & sm_mask)
            if has_comm and not has_sm:
                n_comm_rel += 1
                if rel_sum == 0:
                    n_empty_comm += 1
            elif has_sm and not has_comm:
                n_sm_rel += 1
                if rel_sum == 0:
                    n_empty_sm += 1

    # Optimizer breakdown (generic per sub-optimizer + Muon/AdamW summary)
    opt_updates: dict[str, float] = {}
    muon_ns_ms: float | None = None
    adamw_direct_ms: float | None = None
    for name, ev_s, ev_e, _num_params in c["opt_update_spans"]:
        dt = _elapsed(ev_s, ev_e)
        if dt is None:
            continue
        opt_updates[name] = opt_updates.get(name, 0.0) + dt
        lname = name.lower()
        if "muon" in lname:
            muon_ns_ms = (muon_ns_ms or 0.0) + dt
        elif "adam" in lname:
            adamw_direct_ms = (adamw_direct_ms or 0.0) + dt

    apply_opt_ms = _elapsed(ev.get("apply_opt_start"), ev.get("apply_opt_end"))
    grad_clip_ms = _elapsed(ev.get("grad_clip_start"), ev.get("grad_clip_end"))
    assign_grad_ms = _elapsed(
        ev.get("assign_grad_start"), ev.get("assign_grad_end")
    )

    if opt_updates:
        adamw_ms = adamw_direct_ms
        tracked_updates_ms = sum(opt_updates.values())
        opt_misc_ms = (
            max(
                0.0,
                apply_opt_ms - (grad_clip_ms or 0.0) - tracked_updates_ms,
            )
            if apply_opt_ms is not None
            else None
        )
    else:
        adamw_ms = None
        opt_misc_ms = None

    sync_2d_launch_ms = sum(
        _elapsed(a, b) or 0.0 for a, b, _ in c["sync_2d_spans"]
    )
    sync_2d_bytes = (
        c["sync_2d_bytes_override"]
        if c["sync_2d_bytes_override"] is not None
        else sum(nb for _, _, nb in c["sync_2d_spans"])
    )
    if sync_2d_bytes > 0 and ev.get("sync_params_start") is not None:
        sync_2d_end_ev = c.get("_first_1d_sync_ev") or ev.get("sync_params_end")
        sync_2d_ms = _elapsed(ev.get("sync_params_start"), sync_2d_end_ev)
        if sync_2d_ms is None:
            sync_2d_ms = sync_2d_launch_ms
    else:
        sync_2d_ms = sync_2d_launch_ms if c["sync_2d_spans"] else None

    sync_1d_ms = (
        sum(_elapsed(a, b) or 0.0 for a, b, _ in c["sync_1d_spans"])
        if c["sync_1d_spans"]
        else None
    )
    sync_1d_bytes = sum(nb for _, _, nb in c["sync_1d_spans"])

    # Anchor-relative GPU timestamps for cross-rank straggler decomposition
    t_from_anchor: dict[str, float] = {}
    for key in (
        "rg_enter",
        "finish_start",
        "finish_end",
        "scale_start",
        "scale_end",
        "extra_scale_start",
        "extra_scale_end",
        "rg_exit",
        "opt_step_start",
        "opt_step_end",
        "assign_grad_start",
        "assign_grad_end",
        "apply_opt_start",
        "grad_clip_start",
        "grad_clip_end",
        "apply_opt_end",
        "sync_params_start",
        "sync_params_end",
        "clear_grad_start",
        "clear_grad_end",
    ):
        val = _elapsed(anchor, ev.get(key))
        if val is not None:
            t_from_anchor[key] = round(val, 3)

    for key, ref_ev in (
        ("fwd_start", fwd_start_ev),
        ("fwd_end", fwd_end_ev),
        ("bwd_start", bwd_start_ev),
        ("bwd_end", bwd_end_ev),
    ):
        if ref_ev is not None:
            val = _elapsed(anchor, ref_ev)
            if val is not None:
                t_from_anchor[key] = round(val, 3)

    wall = c["wall"]

    def _wdelta(a: str, b: str) -> float | None:
        if a in wall and b in wall:
            return round((wall[b] - wall[a]) * 1000.0, 3)
        return None

    wall_ms = {
        "rg_total": _wdelta("rg_enter", "rg_exit"),
        "opt_total": _wdelta("opt_step_start", "opt_step_end"),
        "step_to_assign": _wdelta("opt_step_start", "assign_grad_start"),
        "assign_grad": _wdelta("assign_grad_start", "assign_grad_end"),
        "assign_to_apply": _wdelta("assign_grad_end", "apply_opt_start"),
        "apply_opt": _wdelta("apply_opt_start", "apply_opt_end"),
        "grad_clip": _wdelta("grad_clip_start", "grad_clip_end"),
        "apply_to_sync": _wdelta("apply_opt_end", "sync_params_start"),
        "sync_params": _wdelta("sync_params_start", "sync_params_end"),
    }

    return {
        "rank": _rank,
        "step": c["step"],
        "gin_mode": c["gin_mode"],
        "anchor_is_prev_sync": c["anchor_is_prev_sync"],
        "anchor_wall": c["anchor_wall"],
        "t_anchor_ms": t_from_anchor,
        "wall_ms": wall_ms,
        "phases_ms": {
            "fwd": fwd_ms,
            "bwd": bwd_sum_ms,
            "bwd_head_before_moe": bwd_head_before_moe_ms,
            "loss_valid_d2h": _elapsed(
                ev.get("loss_valid_start"), ev.get("loss_valid_end")
            ),
            "bwd_deepep_barrier": (
                bwd_deepep_barrier_ms if c["deepep_bwd"] else None
            ),
            "bwd_deepep_dispatch": (
                bwd_deepep_dispatch_ms if c["deepep_bwd"] else None
            ),
            "bwd_expert_mlp": (bwd_expert_mlp_ms if c["deepep_bwd"] else None),
            "bwd_combine_dw1": (
                bwd_combine_dw1_ms if has_combine_post_fence else None
            ),
            "bwd_deepep_combine": (
                bwd_deepep_combine_ms if c["deepep_bwd"] else None
            ),
            "bwd_attn_other": (bwd_attn_other_ms if c["deepep_bwd"] else None),
            "bwd_tail_after_moe": bwd_tail_after_moe_ms,
            "rg_total": _elapsed(ev.get("rg_enter"), ev.get("rg_exit")),
            "rg_fallback_launch": _elapsed(
                ev.get("rg_enter"), ev.get("finish_start")
            ),
            "gin_finish_step": _elapsed(
                ev.get("finish_start"), ev.get("finish_end")
            ),
            "rg_scale_grads": _elapsed(
                ev.get("scale_start"), ev.get("scale_end")
            ),
            "rg_extra_grad_scale": _elapsed(
                ev.get("extra_scale_start"), ev.get("extra_scale_end")
            ),
            "opt_step_total": _elapsed(
                ev.get("opt_step_start"), ev.get("opt_step_end")
            ),
            "assign_grad": assign_grad_ms,
            "grad_clip": grad_clip_ms,
            "muon_ns": muon_ns_ms,
            "adamw": adamw_ms,
            "opt_misc": opt_misc_ms,
            "apply_opt_total": apply_opt_ms,
            "sync_params_total": _elapsed(
                ev.get("sync_params_start"), ev.get("sync_params_end")
            ),
            "sync_2d_bcast": sync_2d_ms,
            "sync_2d_launch": (
                sync_2d_launch_ms if c["sync_2d_spans"] else None
            ),
            "sync_1d_allgather": sync_1d_ms,
            "clear_grad": _elapsed(
                ev.get("clear_grad_start"), ev.get("clear_grad_end")
            ),
            "step_anchor_to_sync_end": _elapsed(
                anchor, ev.get("sync_params_end")
            ),
        },
        "opt_updates": {k: round(v, 4) for k, v in opt_updates.items()},
        "bytes": {
            "fallback_2d_cnt": c["fallback_2d_cnt"],
            "fallback_2d_bytes": c["fallback_2d_bytes"],
            "fallback_1d_cnt": c["fallback_1d_cnt"],
            "fallback_1d_bytes": c["fallback_1d_bytes"],
            "sync_2d_bytes": sync_2d_bytes,
            "sync_1d_bytes": sync_1d_bytes,
            "gin_total_bytes": total_gin_bytes,
            "gin_late_bytes": late_bytes,
        },
        "deepep_counts": {
            "disp_pre": n_disp_pre,
            "disp_post": n_disp_post,
            "disp_done": n_disp_done,
            "comb_pre": n_comb_pre,
            "comb_post": n_comb_post,
        },
        "gin_summary": {
            "n_buckets": len(buckets_out),
            "n_late": n_late,
            "n_comm_releases": n_comm_rel,
            "n_empty_comm_releases": n_empty_comm,
            "n_sm_releases": n_sm_rel,
            "n_empty_sm_releases": n_empty_sm,
        },
        "gin_buckets": buckets_out,
        "gin_cpp_profile": cp,
    }


def _drain(force_sync: bool = False) -> None:
    global _pending
    keep = []
    for c in _pending:
        done_ev = (
            c["ev"].get("clear_grad_end")
            or c["ev"].get("opt_step_end")
            or c["ev"].get("sync_params_end")
            or c["ev"].get("rg_exit")
        )
        if done_ev is None:
            continue
        if force_sync:
            done_ev.synchronize()
            _emit_step(_finalize_record(c))
        elif done_ev.query():
            _emit_step(_finalize_record(c))
        else:
            keep.append(c)
    _pending = keep


def _seal_step() -> None:
    global _cur
    if _cur is not None:
        _pending.append(_cur)
        _cur = None
    _drain(force_sync=False)


def _dump_meta(opt) -> None:
    global _rank, _world_size, _gin_mode, _owner_pid, _meta_path, _meta_data
    _rank, _world_size = _get_rank_world()
    _owner_pid = os.getpid()
    _gin_mode = (
        _scheduler is not None
        or getattr(opt, "_gin_scheduler", None) is not None
    )
    hcg = getattr(opt, "_hcg", None)

    def _grp_info(fn_name: str):
        if hcg is None:
            return None
        fn = getattr(hcg, fn_name, None)
        if fn is None:
            return None
        try:
            grp = fn()
            return list(grp.ranks) if grp is not None else None
        except Exception:
            return None

    sync_ids = set(getattr(opt, "_sync_only_buffer_ids", set()))
    bufs_2d = list(getattr(opt, "comm_buffer_2d", []))
    bufs_1d = list(getattr(opt, "_comm_buffer_list", []))
    moe_grp = None
    if hcg is not None and hasattr(hcg, "get_moe_sharding_parallel_group"):
        try:
            moe_grp = hcg.get_moe_sharding_parallel_group()
        except Exception:
            moe_grp = None

    gin_layout_info = None
    order_pos_map: dict[int, int] = {}
    state = getattr(opt, "_gin_scheduler_state", None)
    if state is not None:
        layout = state[0]
        dense_order = [int(x) for x in getattr(layout, "dense_order", [])]
        expert_order = [int(x) for x in getattr(layout, "expert_order", [])]
        num_dense = len(dense_order)
        for pos, i in enumerate(dense_order):
            order_pos_map[i] = pos
        for pos, i in enumerate(expert_order):
            order_pos_map[num_dense + i] = pos
        gin_layout_info = {
            "n_dense": num_dense,
            "n_expert": len(expert_order),
            "dense_order": dense_order,
            "expert_order": expert_order,
        }

    _gin_bucket_meta.clear()
    buffers_meta = []
    for is_2d, blist in ((True, bufs_2d), (False, bufs_1d)):
        for idx, buf in enumerate(blist):
            gs = getattr(buf, "grad_storage", None)
            if gs is not None:
                cbytes = _tensor_nbytes(gs)
            else:
                cbytes = sum(
                    _tensor_nbytes(p) for p in getattr(buf, "_params", [])
                )
            gidx = getattr(buf, "_gin_bucket_index", None)
            comm_grp = getattr(buf, "_comm_group", None)
            is_expert = (
                moe_grp is not None
                and comm_grp is not None
                and getattr(comm_grp, "id", None)
                == getattr(moe_grp, "id", object())
            )
            if gidx is not None:
                _gin_bucket_meta[int(gidx)] = {
                    "is_2d": is_2d,
                    "is_expert": bool(is_expert),
                    "bytes": cbytes,
                    "order_pos": order_pos_map.get(int(gidx)),
                }
            pnames = [
                getattr(p, "name", "") for p in getattr(buf, "_params", [])
            ]
            buffers_meta.append(
                {
                    "is_2d": is_2d,
                    "list_idx": idx,
                    "gin_idx": int(gidx) if gidx is not None else None,
                    "is_gin": getattr(buf, "_gin_scheduler", None) is not None,
                    "is_expert": bool(is_expert),
                    "sync_only": id(buf) in sync_ids,
                    "act": _action_name(getattr(buf, "_act", None)),
                    "dst": int(getattr(buf, "_dst", -1)),
                    "nranks": int(getattr(comm_grp, "nranks", 1)),
                    "comm_bytes": cbytes,
                    "n_params": len(pnames),
                    "first_param": pnames[0] if pnames else "",
                    "last_param": pnames[-1] if pnames else "",
                    "order_pos": (
                        order_pos_map.get(int(gidx))
                        if gidx is not None
                        else None
                    ),
                }
            )

    os.makedirs(_out_dir, exist_ok=True)
    meta_path = os.path.join(_out_dir, f"meta_rank_{_rank}.json")
    meta_obj = {
        "rank": _rank,
        "world_size": _world_size,
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "init_wall": time.time(),
        "optimizer_cls": type(opt).__name__,
        "gin_overlap": _gin_mode,
        "cpp_profile_enabled": bool(_cpp_prof_enabled and _gin_mode),
        "cpp_profile_syncs_per_sampled_step": bool(
            _cpp_prof_enabled and _gin_mode
        ),
        "comm_overlap": bool(getattr(opt, "comm_overlap", False)),
        "use_group_call_opt": bool(getattr(opt, "use_group_call_opt", False)),
        "comm_buffer_size_MB": int(getattr(opt, "comm_buffer_size_MB", 0)),
        "param_allgather_fuse_mb": float(
            getattr(opt, "_param_allgather_fuse_mb", 0.0)
        ),
        "owner_partition_mb": getattr(opt, "_owner_partition_mb", None),
        "sharding_group_ranks": _grp_info("get_sharding_parallel_group"),
        "moe_sharding_group_ranks": _grp_info(
            "get_moe_sharding_parallel_group"
        ),
        "ep_group_ranks": _grp_info("get_expert_parallel_group"),
        "cp_group_ranks": _grp_info("get_context_parallel_group"),
        "gin_layout": gin_layout_info,
        "buffers": buffers_meta,
    }
    _meta_path = meta_path
    _meta_data = meta_obj
    tmp_path = f"{meta_path}.tmp.{os.getpid()}"
    with open(tmp_path, "w") as f:
        json.dump(meta_obj, f, indent=2)
    os.replace(tmp_path, meta_path)


def _pipeline_listener(event: str, payload: dict) -> None:
    if not _active:
        return
    c = _ensure_step()
    if c is None:
        return
    if event == "forward_begin":
        c["_open_fwd_ev"] = _rec_ev()
    elif event == "forward_end":
        ev_s = c.get("_open_fwd_ev")
        c["_open_fwd_ev"] = None
        if ev_s is not None:
            c["fwd_spans"].append((ev_s, _rec_ev()))
    elif event == "backward_begin":
        c["_open_bwd_ev"] = _rec_ev()
        if (
            not c["bwd_spans"]
            and _cpp_prof_enabled
            and _scheduler is not None
            and hasattr(_scheduler, "record_profile_anchor")
        ):
            _scheduler.record_profile_anchor()
    elif event == "backward_end":
        ev_s = c.get("_open_bwd_ev")
        c["_open_bwd_ev"] = None
        if ev_s is not None:
            c["bwd_spans"].append((ev_s, _rec_ev()))
        if (
            _cpp_prof_enabled
            and _scheduler is not None
            and hasattr(_scheduler, "record_profile_bwd_end")
        ):
            _scheduler.record_profile_bwd_end()


def _record_fallback_counts(c: dict) -> None:
    if _opt is None or not _gin_mode:
        return
    for buf in getattr(_opt, "comm_buffer_2d", []):
        if getattr(buf, "_gin_scheduler", None) is None:
            c["fallback_2d_cnt"] += 1
            c["fallback_2d_bytes"] += _tensor_nbytes(
                getattr(buf, "grad_storage", None)
            )
    for buf in getattr(_opt, "_comm_buffer_list", []):
        if getattr(buf, "_gin_scheduler", None) is None:
            c["fallback_1d_cnt"] += 1
            c["fallback_1d_bytes"] += _tensor_nbytes(
                getattr(buf, "grad_storage", None)
            )


def _sharding_listener(event: str, payload: dict) -> None:
    global _step_counter, _prev_sync_end_ev, _prev_sync_end_wall
    if not _active:
        return

    if event == "bwd_phase":
        record_bwd_phase(payload["kind"], payload["phase"])
        return

    if event == "sync_params_end":
        c = _ensure_step()
        if c is not None:
            c["_in_sync_params"] = False
            _mark(c, "sync_params_end")
            _prev_sync_end_ev = c["ev"]["sync_params_end"]
            _prev_sync_end_wall = c["wall"]["sync_params_end"]
        elif _in_window(_step_counter + 2):
            # Capture cross-rank anchor on the step right before a window.
            _prev_sync_end_ev = _rec_ev()
            _prev_sync_end_wall = time.time()
        else:
            _prev_sync_end_ev = None
            _prev_sync_end_wall = None
        return

    if event == "clear_grad_end":
        c = _ensure_step()
        if c is not None:
            _mark(c, "clear_grad_end")
            if (
                _cpp_prof_enabled
                and _scheduler is not None
                and hasattr(_scheduler, "get_step_profile")
            ):
                # Read C++ side-stream timings before the next step reuses the
                # scheduler's single set of profile events. Note: C++
                # GetStepProfile() synchronizes on prof_finish_end_event_
                # (set GIN_PROFILE_CPP=0 to avoid host-device syncs).
                try:
                    c["gin_cpp_profile"] = _scheduler.get_step_profile()
                except Exception:
                    c["gin_cpp_profile"] = None
            _seal_step()
        else:
            _drain(force_sync=False)
        _step_counter += 1
        if (
            _cpp_prof_enabled
            and _scheduler is not None
            and hasattr(_scheduler, "set_profiling")
        ):
            _scheduler.set_profiling(_in_window(_cur_step_num()))
        return

    c = _ensure_step()
    if c is None:
        return

    if event == "reduce_gradients_begin":
        _mark(c, "rg_enter")
        if (
            not c["bwd_spans"]
            and _cpp_prof_enabled
            and _scheduler is not None
            and hasattr(_scheduler, "record_profile_bwd_end")
        ):
            _scheduler.record_profile_bwd_end()
        _record_fallback_counts(c)
    elif event == "reduce_gradients_end":
        _mark(c, "rg_exit")
    elif event == "finish_step_begin":
        _mark(c, "finish_start")
    elif event == "finish_step_end":
        _mark(c, "finish_end")
    elif event == "scale_grads_begin":
        _mark(c, "scale_start")
    elif event == "scale_grads_end":
        _mark(c, "scale_end")
    elif event == "extra_grad_scale_begin":
        _mark(c, "extra_scale_start")
    elif event == "extra_grad_scale_end":
        _mark(c, "extra_scale_end")
    elif event == "optimizer_step_begin":
        _mark(c, "opt_step_start")
    elif event == "optimizer_step_end":
        _mark(c, "opt_step_end")
    elif event == "assign_grad_begin":
        _mark(c, "assign_grad_start")
    elif event == "assign_grad_end":
        _mark(c, "assign_grad_end")
    elif event == "apply_opt_begin":
        _mark(c, "apply_opt_start")
    elif event == "apply_opt_end":
        _mark(c, "apply_opt_end")
    elif event == "grad_clip_begin":
        _mark(c, "grad_clip_start")
    elif event == "grad_clip_end":
        _mark(c, "grad_clip_end")
    elif event == "opt_update_begin":
        c["_open_opt_updates"].append(
            (
                str(payload.get("name", "optimizer")),
                int(payload.get("num_params", 0)),
                _rec_ev(),
            )
        )
    elif event == "opt_update_end":
        if c["_open_opt_updates"]:
            name, num_params, ev_s = c["_open_opt_updates"].pop()
            c["opt_update_spans"].append((name, ev_s, _rec_ev(), num_params))
    elif event == "sync_params_begin":
        s2_bytes = payload.get("sync_2d_bytes")
        if s2_bytes is None and _opt is not None:
            s2_bytes = _compute_2d_sync_bytes(_opt)
        c["sync_2d_bytes_override"] = s2_bytes
        c["_first_1d_sync_ev"] = None
        c["_in_sync_params"] = True
        _mark(c, "sync_params_start")
    elif event == "sync_2d_bcast_begin":
        c["_open_sync_2d"].append((int(payload.get("nbytes", 0)), _rec_ev()))
    elif event == "sync_2d_bcast_end":
        if c["_open_sync_2d"]:
            nbytes, ev_s = c["_open_sync_2d"].pop()
            c["sync_2d_spans"].append((ev_s, _rec_ev(), nbytes))
    elif event == "sync_1d_allgather_begin":
        ev_s = _rec_ev()
        if c.get("_in_sync_params") and c.get("_first_1d_sync_ev") is None:
            c["_first_1d_sync_ev"] = ev_s
        c["_open_sync_1d"].append((int(payload.get("nbytes", 0)), ev_s))
    elif event == "sync_1d_allgather_end":
        if c["_open_sync_1d"]:
            nbytes, ev_s = c["_open_sync_1d"].pop()
            c["sync_1d_spans"].append((ev_s, _rec_ev(), nbytes))
    elif event == "clear_grad_begin":
        _mark(c, "clear_grad_start")
    elif event == "loss_valid_begin":
        _mark(c, "loss_valid_start")
    elif event == "loss_valid_end":
        _mark(c, "loss_valid_end")


def _flush_on_exit() -> None:
    if _owner_pid is not None and os.getpid() != _owner_pid:
        return
    try:
        flush(force_sync=True)
    except Exception:
        pass


def is_active() -> bool:
    """Return True when the gin_overlap profiler is enabled in this process."""
    return _active


def record_bwd_phase(kind: str, phase: str) -> None:
    """Record a backward communication/compute phase event on the compute stream."""
    if not _active:
        return
    c = _ensure_step()
    if c is not None:
        c["deepep_bwd"].append((kind, phase, _rec_ev(), time.time()))


def maybe_enable(opt) -> bool:
    """Enable the profiler when ``GIN_PROFILE=1`` (idempotent, works for baseline & GIN)."""
    global _active, _atexit_registered, _event_cls, _out_dir, _windows
    global _cpp_prof_enabled, _pp_handle, _sharding_handle, _opt
    global _comm_mask, _sm_mask

    if os.environ.get("GIN_PROFILE", "0") != "1":
        return False

    _opt = opt
    if not _active:
        _event_cls = _resolve_event_cls()
        _out_dir = os.environ.get("GIN_PROFILE_OUT", "./gin_profile")
        _windows = parse_step_windows(
            os.environ.get("GIN_PROFILE_STEPS", "11-25")
        )
        _cpp_prof_enabled = os.environ.get("GIN_PROFILE_CPP", "1") != "0"
        _comm_mask, _sm_mask = _resolve_op_masks()

        from paddle.distributed.fleet.meta_optimizers.sharding_event_hook import (
            get_sharding_event_hook,
        )
        from paddle.distributed.fleet.meta_parallel.pipeline_event_hook import (
            get_pipeline_event_hook,
        )

        _pp_handle = get_pipeline_event_hook().register(_pipeline_listener)
        _sharding_handle = get_sharding_event_hook().register(
            _sharding_listener
        )
        if not _atexit_registered:
            atexit.register(_flush_on_exit)
            _atexit_registered = True
        _active = True
        _dump_meta(opt)
    elif _meta_data is None:
        _dump_meta(opt)
    return True


def on_scheduler_built(opt, scheduler) -> None:
    """Bind a newly built ``GinGradCommScheduler`` and refresh static metadata."""
    global _scheduler, _gin_mode, _opt
    if not _active and os.environ.get("GIN_PROFILE", "0") != "1":
        return
    if not _active:
        maybe_enable(opt)
    _opt = opt
    _scheduler = scheduler
    _gin_mode = scheduler is not None
    _dump_meta(opt)
    if (
        _cpp_prof_enabled
        and _scheduler is not None
        and hasattr(_scheduler, "set_profiling")
    ):
        _scheduler.set_profiling(_in_window(_cur_step_num()))


def on_order_reconfigured(
    dense_order: list[int] | None = None,
    expert_order: list[int] | None = None,
) -> None:
    """Update bucket ``order_pos`` and atomically rewrite ``meta_rank_<r>.json``."""
    if not _active:
        return
    if dense_order is not None:
        for pos, gidx in enumerate(dense_order):
            if int(gidx) in _gin_bucket_meta:
                _gin_bucket_meta[int(gidx)]["order_pos"] = pos
    if expert_order is not None:
        for pos, gidx in enumerate(expert_order):
            if int(gidx) in _gin_bucket_meta:
                _gin_bucket_meta[int(gidx)]["order_pos"] = pos
    if _meta_data is not None and _meta_path is not None:
        gl = _meta_data.get("gin_layout")
        if gl is not None:
            if "initial_dense_order" not in gl:
                gl["initial_dense_order"] = list(gl.get("dense_order", []))
            if "initial_expert_order" not in gl:
                gl["initial_expert_order"] = list(gl.get("expert_order", []))
            if dense_order is not None:
                gl["dense_order"] = [int(x) for x in dense_order]
            if expert_order is not None:
                n_dense = int(gl.get("n_dense", len(gl.get("dense_order", []))))
                exp_list = [int(x) for x in expert_order]
                if exp_list and n_dense and all(x >= n_dense for x in exp_list):
                    gl["expert_order"] = [x - n_dense for x in exp_list]
                else:
                    gl["expert_order"] = exp_list
            gl["dynamic_reconfigured"] = True
        for bmeta in _meta_data.get("buffers", []):
            gidx = bmeta.get("gin_idx")
            if gidx is not None and int(gidx) in _gin_bucket_meta:
                bmeta["order_pos"] = _gin_bucket_meta[int(gidx)]["order_pos"]
        tmp_path = f"{_meta_path}.tmp.{os.getpid()}"
        with open(tmp_path, "w") as f:
            json.dump(_meta_data, f, indent=2)
        os.replace(tmp_path, _meta_path)


def flush(force_sync: bool = True) -> None:
    """Drain pending step records and close the JSONL output file when syncing."""
    global _fh
    if not _active and not _pending and _cur is None:
        return
    _seal_step()
    _drain(force_sync=force_sync)
    if force_sync and _fh is not None:
        _fh.close()
        _fh = None


def _reset_for_test() -> None:
    """Reset module state and unregister listeners (for unit tests only)."""
    global _active, _event_cls, _out_dir, _windows, _cpp_prof_enabled
    global _rank, _world_size, _owner_pid, _fh, _pp_handle, _sharding_handle
    global _opt, _scheduler, _gin_mode, _comm_mask, _sm_mask
    global _step_counter, _prev_sync_end_ev, _prev_sync_end_wall
    global _cur, _pending, _meta_path, _meta_data

    if _fh is not None:
        try:
            _fh.close()
        except Exception:
            pass
        _fh = None
    if _pp_handle is not None:
        try:
            from paddle.distributed.fleet.meta_parallel.pipeline_event_hook import (
                get_pipeline_event_hook,
            )

            get_pipeline_event_hook().unregister(_pp_handle)
        except Exception:
            pass
        _pp_handle = None
    if _sharding_handle is not None:
        try:
            from paddle.distributed.fleet.meta_optimizers.sharding_event_hook import (
                get_sharding_event_hook,
            )

            get_sharding_event_hook().unregister(_sharding_handle)
        except Exception:
            pass
        _sharding_handle = None

    _active = False
    _event_cls = _HostEvent
    _out_dir = "./gin_profile"
    _windows = []
    _cpp_prof_enabled = True
    _rank = 0
    _world_size = 1
    _owner_pid = None
    _opt = None
    _scheduler = None
    _gin_mode = False
    _comm_mask = 0
    _sm_mask = 0
    _step_counter = 0
    _prev_sync_end_ev = None
    _prev_sync_end_wall = None
    _cur = None
    _pending = []
    _gin_bucket_meta.clear()
    _meta_path = None
    _meta_data = None
