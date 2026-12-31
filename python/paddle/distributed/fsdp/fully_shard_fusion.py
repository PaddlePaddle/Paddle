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

import contextlib
import math
import re
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

import paddle
from paddle.autograd import PyLayer
from paddle.base.framework import EagerParamBase, flag_guard
from paddle.distributed import fleet
from paddle.distributed.fleet.utils.log_util import logger
from paddle.distributed.fleet.utils.sequence_parallel_utils import (
    is_sequence_parallel_parameter,
)
from paddle.distributed.fleet.utils.tensor_fusion_helper import (
    align,
    alignment,
    copy_param_attrs,
    get_current_device_type,
)
from paddle.distributed.flex_checkpoint.dcp.sharded_weight import ShardedWeight
from paddle.distributed.fsdp._fp8_utils import (
    bind_fp8_param,
    build_ckpt_weight,
    clear_fp8_tmp_buffer,
    fp8_shard_numel,
    get_fp8_tmp_buffer,
    init_fp8_buffer,
    quantize_fp8_shard,
    share_scratch,
    sync_ckpt_weight_to_main,
)
from paddle.distributed.fsdp._fsdp_context import (
    register_fsdp_context,
)


class StreamTask:
    def __init__(self, stream):
        self._event = stream.record_event()

    def wait(self):
        paddle.device.current_stream().wait_event(self._event)


def run_on_stream(stream, tensors, collective):
    stream.wait_stream(paddle.device.current_stream())
    with paddle.device.stream_guard(stream):
        collective()
        for t in tensors:
            t._record_stream()
    return StreamTask(stream)


class BufferState(Enum):
    # Buffer status for lazy double buffer mechanism
    #
    # State transitions:
    #     FREED ──all_gather──> USING ──computation done──> READY ──release──> FREED
    #                             ^                            │
    #                             │         (reuse)            │
    #                             └────────────────────────────┘

    FREED = 1  # Released, buffer data is sharded, tmp_buffer not allocated
    USING = 2  # Unsharded and actively in use
    READY = 3  # Unsharded, marked for lazy release, can be reused
    SYNCING = 4  # Communication in progress


@dataclass
class BufferGroup:
    params: list = field(default_factory=list)
    dtype: object = None
    trainable: bool = None
    fsdp_unit_id: int = None
    is_expert_param: bool = False
    is_tie: bool = False
    no_decay: bool = False
    keep_whole: bool = False
    hyperball_sharded: bool = False
    clip_attrs: tuple = ()
    whole_owner_rank: int = None
    whole_shard_numel: int = None
    fsdp_group: object = None
    outer_group: object = None  # HSDP replica group; None without HSDP
    # HFSDP: outer rank that steps this group; None: every outer rank.
    outer_owner: int = None
    params_buffer: 'TensorFusionBuffer' = None
    grads_buffer: 'TensorFusionBuffer' = None
    grads_use_sum: int = 0
    grads_use_cnt: int = 0
    grads_ready_cnt: int = 0
    cp_replicated: bool = False
    reduce_on_grad_ready: bool = False

    @property
    def outer_owned(self):
        return (
            self.outer_owner is None
            or self.outer_owner == self.outer_group.rank
        )

    @property
    def outer_replica(self):
        # Not the stepping outer rank (outer rank 0 without HFSDP).
        return self.outer_group is not None and self.outer_group.rank != (
            self.outer_owner or 0
        )


def _whole_3d_shard_numel(params, fsdp_group):
    if fsdp_group is None or fsdp_group.nranks <= 1:
        return None
    shapes = [
        tuple(getattr(p, "original_shape", None) or p.shape) for p in params
    ]
    if any(len(s) != 3 for s in shapes):
        return None
    granularity = 1
    for s in shapes:
        granularity = math.lcm(granularity, s[-2] * s[-1])
    return granularity


def _view_slice(x, start, end):
    """``view_slice`` that always aliases ``x``.

    Under auto_cast, AMP casts a low-precision input whose dtype differs from
    the AMP dtype (e.g. a bf16 buffer under fp16 O1), so ``view_slice`` returns
    a casted copy instead of a view of ``x``.
    """
    if not paddle.amp.is_autocast_enabled():
        return paddle._C_ops.view_slice(x, start, end)
    with paddle.amp.auto_cast(enable=False):
        return paddle._C_ops.view_slice(x, start, end)


class TensorFusionBuffer:
    class _CompletedTask:
        # Placeholder for the broadcast (sync) path where callers still .wait().
        def wait(self):
            pass

    def __init__(
        self,
        unique_key,
        params,
        fsdp_group,
        dtype,
        is_params=False,
        main_grad_dtype=None,
        grad_div=None,
        shard_buffer=True,
        shard_align_numel=None,
        grad_comm_dtype=None,
        comm_stream=None,
    ):
        # Calculate total buffer size needed (with padding)
        self.unique_key = unique_key
        self.fsdp_group = fsdp_group
        self.outer_task = None  # HFSDP: params broadcast from the outer owner
        self.comm_stream = comm_stream
        self.fsdp_degree = fsdp_group.nranks
        self.is_sharded = shard_buffer and fsdp_group.nranks > 1
        self.is_params = is_params
        self.dtype = dtype
        self.main_grad_dtype = (
            main_grad_dtype if main_grad_dtype is not None else dtype
        )
        self.grad_comm_dtype = (
            grad_comm_dtype if grad_comm_dtype != self.main_grad_dtype else None
        )
        self._rs_comm_buffer = None
        self._first_rs_after_zero = False
        self._rs_direct = False
        self.grad_div = grad_div if grad_div is not None else fsdp_group.nranks
        self.grad_accum_steps = 1
        self.grad_scale = 1.0 / self.grad_div
        self.grad_scaled = False  # unsharded: already scaled this step
        self.grad_layout_converted = False
        self.grad_scale_pending = False  # sharded: shard still needs scaling
        self.total_buffer_size = 0
        self.param_offsets = {}
        self.tmp_data_buffer = None
        self.comm_task = None
        self.fp8 = None  # set by init_fp8_buffer
        self.trainable = params[0].trainable

        for param in params:
            self.param_offsets[param.name] = self.total_buffer_size
            self.total_buffer_size += self.get_padded_size(param)

        self.shard_align_numel = shard_align_numel
        if shard_align_numel and self.is_sharded:
            aligned = self.total_buffer_size % (
                self.fsdp_degree * shard_align_numel
            ) == 0 and all(
                self.get_padded_size(p) % shard_align_numel == 0 for p in params
            )
            if not aligned:
                self.is_sharded = False
                self.shard_align_numel = None

        self.shard_start = 0
        self.shard_end = self.total_buffer_size

        if is_params:
            # Create fused params_buffer
            # TODO(lizhenxing): Build full params_buffer on CPU and only move shards to GPU to minimize mem peaks
            self.data_buffer = paddle.zeros(
                shape=[self.total_buffer_size],
                dtype=dtype,
            )
            # Use BufferState enum instead of is_shard boolean, initial state is FREED (sharded)
            self.status = BufferState.FREED

            for param in params:
                offset = self.param_offsets[param.name]
                stop_gradient = param.stop_gradient
                _shape = param.shape
                param.stop_gradient = True
                param.flatten_()
                paddle.assign(
                    param if param.dtype == dtype else param.astype(dtype),
                    self.data_buffer._slice(
                        offset,
                        offset + param._numel(),
                    ),
                )
                param._clear_data()
                param.stop_gradient = stop_gradient
                param.get_tensor()._set_dims(_shape)
            paddle.device.cuda.empty_cache()

            if self.is_sharded:
                curr_rank = paddle.distributed.get_rank(fsdp_group)
                total_nums = self.data_buffer.shape[0]
                piece_len = (
                    total_nums + self.fsdp_degree - 1
                ) // self.fsdp_degree
                start = curr_rank * piece_len
                end = min(start + piece_len, total_nums)
                self.shard_start = start
                self.shard_end = end
                self.data_buffer = paddle.slice(
                    self.data_buffer, [0], [start], [end]
                ).clone()

            # Init params_buffer attr
            self.data_buffer.name = "fuse_params_" + str(unique_key)
            self.data_buffer.stop_gradient = params[0].stop_gradient
            self.data_buffer.optimize_attr = params[0].optimize_attr
        else:
            # Create fused grads_buffer with shard
            self._clip_specs = None
            self._clip_views = None
            self.data_buffer = paddle.zeros(
                shape=[
                    self.total_buffer_size // self.fsdp_degree
                    if self.is_sharded
                    else self.total_buffer_size
                ],
                dtype=self.main_grad_dtype,
            )

            if self.is_sharded:
                shard_size = self.total_buffer_size // self.fsdp_degree
                self.shard_start = (
                    paddle.distributed.get_rank(fsdp_group) * shard_size
                )
                self.shard_end = self.shard_start + shard_size

            # Register get_main_grad method for each param, returns view_slice of grad_buffer
            for param in params:
                if param.trainable:
                    param._fusion_buffer = self
                    param._param_offsets = self.param_offsets
                    param._main_grad_addr = None

                    def get_grad_from_tmp_buf(param, shape=None):
                        tmp_buffer = param._fusion_buffer.get_tmp_buffer()
                        offset = param._param_offsets[param.name]
                        main_grad = _view_slice(
                            tmp_buffer,
                            offset,
                            offset + param._numel(),
                        )
                        main_grad.get_tensor()._set_dims(
                            param.shape if shape is None else shape
                        )
                        param.main_grad = main_grad
                        param._main_grad_addr = main_grad.data_ptr()
                        return main_grad

                    param.get_main_grad = get_grad_from_tmp_buf.__get__(param)

    def rebind_main_grad(self, param):
        stale_grad = getattr(param, "main_grad", None)
        if not (self.is_sharded and self.tmp_data_buffer is None):
            if stale_grad is not None and stale_grad._is_initialized():
                if stale_grad.data_ptr() == getattr(
                    param, "_main_grad_addr", None
                ):
                    return
        main_grad = param.get_main_grad()
        if stale_grad is not None and stale_grad._is_initialized():
            if stale_grad.data_ptr() != main_grad.data_ptr():
                main_grad.add_(stale_grad)
                stale_grad._clear_data()

    def get_padded_size(self, param):
        size = np.prod(param.shape)
        align_size = (
            alignment[get_current_device_type()]
            // align[param.dtype]
            * self.fsdp_degree
        )
        return ((size + align_size - 1) // align_size) * align_size

    def param_shard(self, param):
        """Intersect a param's slot in the fused buffer with this rank's shard, or None."""
        offset = self.param_offsets[param.name]
        numel = int(np.prod(param.shape))
        begin = max(offset, self.shard_start)
        end = min(offset + numel, self.shard_end)
        if end <= begin:
            return None
        return (
            begin - self.shard_start,
            end - self.shard_start,
            slice(begin - offset, end - offset),
        )

    def get_tmp_buffer(self):
        if not self.is_sharded:
            return self.data_buffer
        # Reuse tmp_buffer if exists, else create
        if self.tmp_data_buffer is None:
            if self.is_params:
                # Fully overwritten by all_gather.
                self.tmp_data_buffer = paddle.empty(
                    shape=[self.total_buffer_size], dtype=self.dtype
                )
            else:
                # Grads accumulate into it.
                self.tmp_data_buffer = paddle.zeros(
                    shape=[self.total_buffer_size], dtype=self.main_grad_dtype
                )
        return self.tmp_data_buffer

    def wait_outer(self):
        # HFSDP: wait for the owner's broadcast.
        if self.outer_task is not None:
            self.outer_task.wait()
            self.outer_task = None

    def do_all_gather(self):
        self.wait_outer()
        if self.fp8 is not None:
            pairs = get_fp8_tmp_buffer(self)
        else:
            pairs = [(self.get_tmp_buffer(), self.data_buffer)]

        def gather():
            for full, shard in pairs:
                paddle.distributed.stream.all_gather(
                    full,
                    shard,
                    group=self.fsdp_group,
                    sync_op=True,
                    use_calc_stream=True,
                )

        tensors = [t for pair in pairs for t in pair]
        return run_on_stream(self.comm_stream, tensors, gather)

    def do_reduce_scatter(self):
        tmp_buffer = self.get_tmp_buffer()
        # AVG folds the scale into NCCL when it is exactly 1/nranks of this
        # group. Otherwise SUM; fp32 defers the scale to the reduced shard in
        # finish_grads_sync, other dtypes pre-scale the full buffer.
        if self.grad_div * self.grad_accum_steps == self.fsdp_degree:
            op = paddle.distributed.ReduceOp.AVG
        elif (
            self.grad_comm_dtype is None
            and self.main_grad_dtype == paddle.float32
        ):
            self.grad_scale_pending = self.grad_scale != 1.0
            op = paddle.distributed.ReduceOp.SUM
        else:
            tmp_buffer.scale_(self.grad_scale)
            op = paddle.distributed.ReduceOp.SUM
        if self.grad_comm_dtype is None:
            self._rs_comm_buffer = tmp_buffer
        else:
            self._rs_comm_buffer = paddle.cast(tmp_buffer, self.grad_comm_dtype)
            self.tmp_data_buffer = None
        full = self._rs_comm_buffer
        # Even ACC1 can reduce a bucket more than once (shared parameters).
        # Only the first write to a freshly zeroed shard may replace add_.
        self._rs_direct = (
            self._first_rs_after_zero
            and self.grad_accum_steps == 1
            and self.grad_comm_dtype is None
        )
        self._first_rs_after_zero = False
        shard = (
            self.data_buffer
            if self._rs_direct
            else full._slice(0, self.data_buffer.shape[0])
        )

        def reduce():
            paddle.distributed.stream.reduce_scatter(
                shard,
                full,
                op=op,
                group=self.fsdp_group,
                sync_op=True,
                use_calc_stream=True,
            )

        tensors = (full, shard) if self._rs_direct else (full,)
        return run_on_stream(self.comm_stream, tensors, reduce)

    def accumulate_reduced_grad(self):
        if not self._rs_direct:
            shard = self._rs_comm_buffer._slice(0, self.data_buffer.shape[0])
            if shard.dtype != self.data_buffer.dtype:
                shard = shard.astype(self.data_buffer.dtype)
            self.data_buffer.add_(shard)
        self._rs_comm_buffer = None
        self.clear_tmp_buffer()

    def clear_tmp_buffer(self):
        if self.fp8 is not None:
            clear_fp8_tmp_buffer(self)
        if self.tmp_data_buffer is not None:
            self.tmp_data_buffer._clear_data()
            self.tmp_data_buffer = None

    def release_data_buffer(self):
        if self.is_params or self.data_buffer is None:
            return
        # Cached views alias this allocation and would otherwise keep it live.
        self._clip_views = None
        self.data_buffer._clear_data()
        self._data_released = True

    def ensure_data_buffer(self):
        if not getattr(self, "_data_released", False):
            return
        self.data_buffer = paddle.zeros(
            shape=[
                self.total_buffer_size // self.fsdp_degree
                if self.is_sharded
                else self.total_buffer_size
            ],
            dtype=self.main_grad_dtype,
        )
        self._data_released = False


def _sp_grad_slices(buffer_groups):
    """Local shard ranges of sequence-parallel grads; adjacent ones merge."""
    slices = []
    for group in buffer_groups:
        grads_buffer = group.grads_buffer
        if grads_buffer is None:
            continue
        prev_sp = False
        for param in group.params:
            shard = None
            if param.trainable and is_sequence_parallel_parameter(param):
                shard = grads_buffer.param_shard(param)
            if shard is None:
                prev_sp = False
                continue
            lo, hi, _ = shard
            if prev_sp:
                slices[-1] = (grads_buffer, slices[-1][1], hi)
            else:
                slices.append((grads_buffer, lo, hi))
            prev_sp = True
    return slices


def _sum_slices_over_group(slices, group):
    """All-reduce the slices over ``group``, one call per dtype."""
    by_dtype = {}
    for grads_buffer, lo, hi in slices:
        if getattr(grads_buffer, "_data_released", False):
            continue
        view = grads_buffer.data_buffer._slice(lo, hi)
        by_dtype.setdefault(view.dtype, []).append(view)
    for views in by_dtype.values():
        flat = views[0] if len(views) == 1 else paddle.concat(views)
        paddle.distributed.all_reduce(
            flat,
            op=paddle.distributed.ReduceOp.SUM,
            group=group,
            sync_op=True,
        )
        if len(views) == 1:
            continue
        offset = 0
        for view in views:
            numel = view.shape[0]
            paddle.assign(flat._slice(offset, offset + numel), view)
            offset += numel


class FSDPBufferManager:
    def __init__(
        self,
        model,
        fsdp_unit_layers=None,
        main_grad_dtype=None,
        grad_comm_dtype=None,
        fp8_main_dtype=paddle.float32,
        hsdp_outer="no_shard",
        fsdp_module_groups=None,
        merge_small_groups_mb=None,
        keep_non_unit_gathered=False,
        balance_keep_whole=False,
    ):
        self.model = model
        self.grad_comm_dtype = grad_comm_dtype
        self.merge_small_groups_mb = merge_small_groups_mb
        self._comm_streams = {}
        self.hcg = fleet.get_hybrid_communicate_group()
        dp_degree = self.hcg.get_data_parallel_world_size()
        if dp_degree > 1:
            raise ValueError(
                f"FSDP with DP is not supported yet, got dp_degree={dp_degree}."
            )
        self._fsdp_group = self.hcg.get_fsdp_group()
        self._ep_fsdp_group = self.hcg.get_fsdp_group(is_expert=True)
        if hsdp_outer not in ("no_shard", "optim"):
            raise ValueError(
                f"hsdp_outer must be 'no_shard' or 'optim', got {hsdp_outer!r}."
            )
        if hsdp_outer == "optim" and self.hcg.get_fsdp_outer_group() is None:
            raise ValueError(
                "hsdp_outer='optim' needs FSDP outer groups; set "
                "fsdp_outer_degree > 1."
            )
        self.hsdp_outer = hsdp_outer
        # HFSDP groups with an outer owner; see _assign_outer_owners.
        self.outer_groups = []
        cp_degree = getattr(
            self.hcg, "get_context_parallel_world_size", lambda: 1
        )()
        self.cp_degree = cp_degree
        self.main_grad_dtype = (
            main_grad_dtype if main_grad_dtype is not None else paddle.float32
        )

        # Layer types to wrap as FSDP layers
        # Note: 'Qwen3VLTextDecoderLayer' is temporary; fleet models all use 'TransformerLayer'
        self.fsdp_unit_layers = fsdp_unit_layers or [
            'TransformerLayer',
            'Qwen3VLTextDecoderLayer',
            'Qwen3MoeDecoderLayer',
        ]
        # Match selected instances, not types, so nested Linears stay put.
        self._selected_unit_ids = None
        if fsdp_module_groups is not None:
            self._selected_unit_ids = {id(layer) for layer in model}
        # Get tie_param_name if using tie_weights
        self.tie_param_name = None
        if hasattr(self.model, "get_input_embeddings"):
            input_embeddings = self.model.get_input_embeddings()
            if input_embeddings is not None and hasattr(
                input_embeddings, "weight"
            ):
                self.tie_param_name = input_embeddings.weight.name

        param_to_unit_id = {}
        for unit_id, m in enumerate(self.model.modules()):
            if self.is_fsdp_unit(m):
                for p in m.parameters():
                    if (
                        fsdp_module_groups is not None
                        and p.name in param_to_unit_id
                    ):
                        raise ValueError(
                            f"Selected stage1 modules share parameter {p.name}."
                        )
                    param_to_unit_id[p.name] = unit_id

        keyed_params = OrderedDict()
        for param in self.model.parameters():
            is_expert = getattr(param, "is_moe_param", False) or getattr(
                param, "expert", False
            )
            color = getattr(param, "color", None)
            if fsdp_module_groups is not None:
                # MTP experts are marked only by color.
                if is_expert or (
                    isinstance(color, dict)
                    and color.get("color")
                    in ("moe_expert", "moe_weight_no_hook")
                ):
                    raise ValueError(
                        "Selected stage1 modules must contain only dense parameters."
                    )
                fsdp_group = fsdp_module_groups[0]
            elif isinstance(color, dict) and color.get("group") is not None:
                fsdp_group = color["group"]
            elif is_expert:
                fsdp_group = self._ep_fsdp_group
            else:
                fsdp_group = self.hcg.get_fsdp_inner_group()
            if is_expert and self.hcg.get_fsdp_outer_group(is_expert=True):
                fsdp_group = self.hcg.get_fsdp_inner_group(is_expert=True)
            key = (
                param.dtype,
                param.trainable,
                param_to_unit_id.get(param.name),
                is_expert,
                fsdp_group,
                param.name == self.tie_param_name,
                # A buffer must not mix params with and without weight decay.
                bool(getattr(param, "no_weight_decay", False)),
                bool(getattr(param, "keep_whole", False)),
                # A buffer is stepped by one sub-optimizer of a mixed optimizer.
                getattr(param, "fsdp_optimizer_group", None),
                # Sharded-Hyperball params get their own buffer.
                (
                    param.name
                    if getattr(param, "use_hyperball_sharded", False)
                    else None
                ),
                # A buffer must not mix params that grad clip treats differently.
                tuple(
                    (attr, getattr(param, attr, default))
                    for attr, default in (
                        ("need_clip", True),
                        ("no_sync", False),
                        ("is_distributed", False),
                        ("is_firstly_shared", True),
                    )
                ),
                getattr(param, "_fsdp_fp8_quantizer", None),
                # Grad is replicated (not partial) across cp ranks.
                cp_degree > 1
                and bool(
                    getattr(param, "expert_cp_replicated", False)
                    if is_expert
                    else getattr(
                        param, "context_parallel_disable_scale_grad", False
                    )
                ),
            )
            keyed_params.setdefault(key, []).append(param)

        if merge_small_groups_mb:
            keyed_params = self._merge_small_unit_groups(
                keyed_params, merge_small_groups_mb
            )

        group_items = keyed_params.items()
        self.balanced_whole = False
        # Cross-unit buckets must stay bound until the step ends.
        if (
            balance_keep_whole
            and keep_non_unit_gathered
            and self.is_full_model
            and self.hcg.get_fsdp_outer_group() is None
            and self._fsdp_group.nranks > 1
        ):
            group_items = self._balance_whole_groups(keyed_params)

        def sort_key(item):
            (
                _,
                trainable,
                unit_id,
                is_expert_param,
                _,
                is_tie,
                _,
                keep_whole,
                _,
                _,
                _,
                _,
                _,
            ) = item[0]
            return (
                0 if is_tie else (1 if not trainable else 2),
                unit_id if unit_id is not None else float('inf'),
                is_expert_param,
                keep_whole,
            )

        self.buffer_groups = [
            BufferGroup(
                params=params,
                dtype=dtype,
                trainable=trainable,
                fsdp_unit_id=unit_id,
                is_expert_param=is_expert_param,
                fsdp_group=fsdp_group,
                is_tie=is_tie,
                no_decay=no_decay,
                keep_whole=keep_whole,
                hyperball_sharded=hyperball_name is not None,
                clip_attrs=clip_attrs,
                cp_replicated=cp_replicated,
            )
            for (
                dtype,
                trainable,
                unit_id,
                is_expert_param,
                fsdp_group,
                is_tie,
                no_decay,
                keep_whole,
                _,
                hyperball_name,
                clip_attrs,
                _,
                cp_replicated,
            ), params in sorted(group_items, key=sort_key)
        ]

        self.param_to_buffer_id = {}
        for gid, group in enumerate(self.buffer_groups):
            params = group.params
            whole_align = (
                _whole_3d_shard_numel(params, group.fsdp_group)
                if group.keep_whole
                else None
            )
            dense_whole_shard = (
                group.keep_whole
                and whole_align is None
                and group.fsdp_group.nranks > 1
            )
            shard_buffer = (
                (not group.keep_whole)
                or whole_align is not None
                or dense_whole_shard
            )
            fp8_numel = fp8_shard_numel(params)
            shard_align = whole_align
            if fp8_numel:
                shard_align = math.lcm(whole_align or 1, fp8_numel)
            # fp8 groups: fp8_main_dtype main weight (None: param dtype).
            main_dtype = (
                (fp8_main_dtype or group.dtype) if fp8_numel else group.dtype
            )
            group.params_buffer = TensorFusionBuffer(
                gid,
                params,
                group.fsdp_group,
                main_dtype,
                is_params=True,
                shard_buffer=shard_buffer,
                shard_align_numel=shard_align,
                comm_stream=self._comm_stream(group.fsdp_group),
            )
            # HSDP: buffers on the HCG inner group replicate over the outer.
            is_expert = group.is_expert_param
            if fsdp_module_groups is not None:
                group.outer_group = fsdp_module_groups[1]
            elif group.fsdp_group is self.hcg.get_fsdp_inner_group(is_expert):
                group.outer_group = self.hcg.get_fsdp_outer_group(is_expert)
            if group.outer_group is not None:
                paddle.distributed.broadcast(
                    group.params_buffer.data_buffer,
                    src=group.outer_group.ranks[0],
                    group=group.outer_group,
                )
            if fp8_numel:
                init_fp8_buffer(group.params_buffer, params)
            if not params[0].stop_gradient:
                grads_shard_buffer = (
                    (not group.keep_whole)
                    or whole_align is not None
                    or dense_whole_shard
                )
                group.grads_buffer = TensorFusionBuffer(
                    gid,
                    params,
                    group.fsdp_group,
                    group.dtype,
                    main_grad_dtype=paddle.float32
                    if group.is_expert_param or group.dtype == paddle.float32
                    else self.main_grad_dtype,
                    grad_div=self._fsdp_group.nranks
                    // (1 if group.cp_replicated else cp_degree),
                    shard_buffer=grads_shard_buffer,
                    shard_align_numel=shard_align,
                    grad_comm_dtype=self.grad_comm_dtype,
                    comm_stream=self._comm_stream(group.fsdp_group),
                )
            group.whole_shard_numel = (
                group.params_buffer.shard_align_numel
                if group.keep_whole
                else None
            )
            if group.hyperball_sharded:
                data_buffer = group.params_buffer.data_buffer
                data_buffer._hyperball_group = (
                    group.fsdp_group if group.params_buffer.is_sharded else None
                )
            elif (
                group.params_buffer.is_sharded
                and not group.keep_whole
                and not any(group.params_buffer.param_shard(p) for p in params)
            ):
                # Padding-only shard: no optimizer state (ckpt saves nothing).
                group.params_buffer.data_buffer.stop_gradient = True
            if group.whole_shard_numel is not None:
                for param in params:
                    full = tuple(
                        getattr(param, "original_shape", None) or param.shape
                    )
                    param._whole_full_shape = list(full)
                    param._whole_full_numel = int(np.prod(full))
                    param._whole_matrix_shape = (full[-2], full[-1])
            group.grads_use_sum = len(params)
            for param in params:
                self.param_to_buffer_id[param.name] = gid

        # Some row-sharded tables use the expert process group, but every
        # gradient is finalized by a leaf hook (even for empty lookups).
        # Only opt in an entire bucket. Multiple non-unit expert buckets
        # could otherwise issue collectives in rank-dependent hook order.
        expert_tail = [
            g
            for g in self.buffer_groups
            if g.is_expert_param
            and g.fsdp_unit_id is None
            and g.grads_buffer is not None
        ]
        self.step_prefetch_gid = None
        if len(expert_tail) == 1:
            group = expert_tail[0]
            eligible = (
                group.outer_group is None
                and not group.keep_whole
                and not group.is_tie
            )
            group.reduce_on_grad_ready = eligible and all(
                getattr(p, "_fsdp_reduce_on_grad_ready", False)
                for p in group.params
            )
            # Preserve collective order on the bucket's process group, even
            # if a frozen non-unit bucket also uses this communicator.
            if (
                eligible
                and all(
                    getattr(p, "_fsdp_prefetch_on_step_begin", False)
                    for p in group.params
                )
                and group.params_buffer.is_sharded
                and group.params_buffer.fp8 is None
                and not any(
                    g is not group
                    and g.fsdp_unit_id is None
                    and g.fsdp_group is group.fsdp_group
                    and g.params_buffer.is_sharded
                    for g in self.buffer_groups
                )
            ):
                self.step_prefetch_gid = self.param_to_buffer_id[
                    group.params[0].name
                ]

        self._assign_whole_owners()
        self._assign_outer_owners()
        self._set_clip_attrs()

        # Sequence-parallel grads are partial over tp.
        self.tp_group = None
        self.sp_grad_slices = []
        if getattr(self.hcg, "get_model_parallel_world_size", lambda: 1)() > 1:
            self.tp_group = self.hcg.get_model_parallel_group()
            self.sp_grad_slices = _sp_grad_slices(self.buffer_groups)

        # Init NCCL now; at the first grad reduction memory is full (OOM).
        outer = fsdp_module_groups[1] if fsdp_module_groups else None
        if outer is not None:
            paddle.distributed.all_reduce(paddle.zeros([1]), group=outer)

    def _comm_stream(self, group):
        if group.nranks <= 1:
            return None
        if group.id not in self._comm_streams:
            self._comm_streams[group.id] = paddle.device.Stream()
        return self._comm_streams[group.id]

    def _set_clip_attrs(self):
        for group in self.buffer_groups:
            data_buffer = group.params_buffer.data_buffer
            for attr, value in group.clip_attrs:
                setattr(data_buffer, attr, value)
            # Count once, on the outer owner; keep-whole groups clip params.
            if group.outer_replica:
                replicas = group.params if group.keep_whole else []
                for t in [data_buffer, *replicas]:
                    t.is_firstly_shared = False
            # A replicated grad buffer is counted in the global norm by rank 0.
            if (
                group.grads_buffer is not None
                and not group.grads_buffer.is_sharded
                and group.whole_owner_rank is None
                and group.fsdp_group.nranks > 1
                and paddle.distributed.get_rank(group.fsdp_group) != 0
            ):
                data_buffer.is_firstly_shared = False

    def _assign_whole_owners(self):
        loads = {}
        # Largest first to balance owner loads.
        for group in sorted(
            self.buffer_groups,
            key=lambda g: -g.params_buffer.total_buffer_size,
        ):
            if not group.keep_whole or group.grads_buffer is None:
                continue
            if group.whole_shard_numel is not None:
                continue
            nranks = group.fsdp_group.nranks
            if nranks == 1:
                continue
            key = id(group.fsdp_group)
            if key not in loads:
                loads[key] = [0] * nranks
            sizes = loads[key]
            owner = sizes.index(min(sizes))
            group.whole_owner_rank = owner
            sizes[owner] += group.params_buffer.total_buffer_size

    @staticmethod
    def _outer_load(group):
        # Optimizer-state elements on this rank; 0 for padding-only shards.
        params_buffer = group.params_buffer
        if params_buffer.data_buffer.stop_gradient:
            return 0
        if group.whole_owner_rank is not None:
            mine = group.whole_owner_rank == group.fsdp_group.rank
            return params_buffer.total_buffer_size if mine else 0
        return params_buffer.data_buffer._numel()

    def _assign_outer_owners(self):
        groups = [
            g
            for g in self.buffer_groups
            if self.hsdp_outer == "optim"
            and g.outer_group is not None
            and g.grads_buffer is not None
        ]
        self.outer_groups = groups
        if not groups:
            return
        # HFSDP: every rank picks the owners from the same gathered loads, so
        # inner peers agree (keep-whole gathers on the inner group).
        local = [self._outer_load(g) for g in groups]
        local += [g.outer_group.rank for g in groups]
        gathered = []
        paddle.distributed.all_gather(
            gathered,
            paddle.to_tensor(local, dtype="int64"),
            group=self._fsdp_group,
        )
        loads, outer_rank = np.split(
            np.stack([t.numpy() for t in gathered]), 2, axis=1
        )
        totals = np.zeros(loads.shape[0], dtype=np.int64)
        for i in np.argsort(-loads.max(axis=0), kind="stable"):
            group = groups[i]
            cands = [
                totals + loads[:, i] * (outer_rank[:, i] == o)
                for o in range(group.outer_group.nranks)
            ]
            group.outer_owner = min(
                range(len(cands)),
                key=lambda o: (cands[o].max(), (cands[o] ** 2.0).sum()),
            )
            totals = cands[group.outer_owner]
            if not group.outer_owned and not group.keep_whole:
                # Replica: no optimizer state.
                group.params_buffer.data_buffer.stop_gradient = True
            if not group.outer_owned and group.params_buffer.fp8 is not None:
                # fp8 replica: drop main, use the caches the owner sends.
                quantize_fp8_shard(group.params_buffer)
                group.params_buffer.data_buffer._clear_data()

    def _balance_whole_groups(self, keyed_params):
        """Partition dense whole matrices in model order before assigning owners."""
        dense = self.hcg.get_fsdp_inner_group()
        matrix_keys = {}
        other = []
        for key, params in keyed_params.items():
            _, trainable, _, expert, pg, tie, _, whole, _, hb, _, fp8, _ = key
            if (
                whole
                and trainable
                and not expert
                and not tie
                and pg is dense
                and hb is None
                and fp8 is None
                and all(
                    len(getattr(p, 'original_shape', None) or p.shape) == 2
                    for p in params
                )
            ):
                # Only drop the unit id. Optimizer, dtype, clip and CP boundaries
                # can still require separate buffers within the same bucket.
                shared_key = (*key[:2], None, *key[3:])
                for p in params:
                    matrix_keys[p.name] = shared_key
            else:
                other.append((key, params))

        count = min(dense.nranks, len(matrix_keys))
        if count < 2:
            return keyed_params.items()
        # Revisit registration order because grouping by key may interleave layers.
        matrices = [
            (p, p._numel())
            for p in self.model.parameters()
            if p.name in matrix_keys
        ]
        total = sum(size for _, size in matrices)
        buckets = defaultdict(list)
        bucket = used = 0
        for i, (param, size) in enumerate(matrices):
            # Cut at the nearest matrix boundary to each cumulative target.
            # Leave at least one matrix for every remaining bucket.
            if (
                i
                and bucket + 1 < count
                and (
                    (2 * used + size) * count > 2 * total * (bucket + 1)
                    or len(matrices) - i == count - bucket - 1
                )
            ):
                bucket += 1
            buckets[bucket, matrix_keys[param.name]].append(param)
            used += size
        self.balanced_whole = True
        if paddle.distributed.get_rank() == 0:
            logger.info(
                f"FSDP balance_keep_whole: {len(matrices)} matrices, "
                f"{count} buckets, {len(buckets)} buffers."
            )
        other.extend((key, params) for (_, key), params in buckets.items())
        return other

    @staticmethod
    def _merge_small_unit_groups(keyed_params, max_mb):
        """Move small per-unit groups out of their unit.

        Each unit (layer) may hold several small groups besides its main
        buffer, e.g. fp32 1-D params or gate weights, and each group costs
        one collective over the whole FSDP group per gather / reduce. A
        trainable dense group whose params total at most ``max_mb`` MB gets
        ``unit_id=None``, so the same-key groups of all units fuse into one
        non-unit buffer: gathered once per step (keep_non_unit_gathered) and
        reduce-scattered once at the end of backward.
        """
        max_bytes = max_mb * (1 << 20)
        merged = OrderedDict()
        moved_groups, moved_bytes = 0, 0
        for key, params in keyed_params.items():
            (
                _,
                trainable,
                unit_id,
                is_expert,
                _,
                _,
                _,
                _,
                _,
                hyperball_name,
                _,
                fp8_quantizer,
                _,
            ) = key
            nbytes = sum(p._numel() * p.element_size() for p in params)
            if (
                unit_id is not None
                and trainable
                and not is_expert
                and hyperball_name is None
                and fp8_quantizer is None
                and nbytes <= max_bytes
            ):
                key = (*key[:2], None, *key[3:])
                moved_groups += 1
                moved_bytes += nbytes
            merged.setdefault(key, []).extend(params)
        if paddle.distributed.get_rank() == 0:
            logger.info(
                f"FSDP merge_small_groups_mb={max_mb}: moved {moved_groups} "
                f"per-unit groups ({moved_bytes / (1 << 20):.1f} MB) out of "
                f"their units, {len(merged)} buffer groups after merging."
            )
        return merged

    @property
    def is_full_model(self):
        return self._selected_unit_ids is None

    def is_fsdp_unit(self, layer):
        if not self.is_full_model:
            return id(layer) in self._selected_unit_ids
        unit_names = self.fsdp_unit_layers
        return any(cls.__name__ in unit_names for cls in type(layer).__mro__)


def _sharded_grad_params(params):
    for param in params:
        buf = getattr(param, "_fusion_buffer", None)
        if buf is not None and buf.is_sharded:
            yield param


def _expert_grad_params(params, *, sharded):
    # Cache membership only. Trainability and gradient storage may change.
    return tuple(
        p
        for p in params
        if getattr(p, "is_moe_param", False)
        and hasattr(p, "get_main_grad")
        and getattr(p, "_fusion_buffer", None) is not None
        and p._fusion_buffer.is_sharded == sharded
    )


class _LayerGatherPlan:
    """Static fusion layout only. Gathered storage changes on every reshard."""

    def __init__(self, params, manager):
        self.params = tuple(params)
        self.gids = []
        self.bindings = []
        self.backward_names = defaultdict(set)
        self.forward_experts = _expert_grad_params(self.params, sharded=False)
        self.backward_experts = _expert_grad_params(self.params, sharded=True)
        for param in self.params:
            gid = manager.param_to_buffer_id[param.name]
            buf = manager.buffer_groups[gid].params_buffer
            if not getattr(param, "is_moe_param", False):
                self.backward_names[gid].add(param.name)
            if gid not in self.gids:
                self.gids.append(gid)
            offset = buf.param_offsets[param.name]
            self.bindings.append((buf, offset, offset + param._numel()))


class FSDPCommManager:
    RESHARD_POLICIES = ("after_forward", "after_backward", "after_step")
    RESHARD_FILTERS = ("all", "expert", "dense")

    def __init__(
        self,
        buffer_manager,
        enable_overlap=True,
        prefetch_units=1,
        comm_unit_size=None,
        reshard_policy="after_forward",
        reshard_filter="all",
        keep_non_unit_gathered=False,
        release_earlier_units=False,
    ):
        if reshard_policy not in self.RESHARD_POLICIES:
            raise ValueError(
                f"reshard_policy must be one of {self.RESHARD_POLICIES}, "
                f"got {reshard_policy!r}"
            )
        if callable(reshard_filter):
            raise NotImplementedError(
                "a callable reshard_filter (per-layer selection) is not "
                f"supported yet; use one of {self.RESHARD_FILTERS}"
            )
        if reshard_filter not in self.RESHARD_FILTERS:
            raise ValueError(
                f"reshard_filter must be one of {self.RESHARD_FILTERS}, "
                f"got {reshard_filter!r}"
            )
        self.buffer_manager = buffer_manager
        self._is_full_model = getattr(buffer_manager, "is_full_model", False)
        self._cached_sharded_params = None
        # A unit may span merged or balanced non-unit groups. Bookkeeping
        # and prefetch must still follow the remaining unit groups.
        self._unit_gids_only = bool(
            getattr(buffer_manager, "merge_small_groups_mb", None)
            or getattr(buffer_manager, "balanced_whole", False)
        )
        self.enable_overlap = enable_overlap
        self.reshard_policy = reshard_policy
        self.reshard_filter = reshard_filter
        self.keep_non_unit_gathered = keep_non_unit_gathered
        # Whether the non-unit params are gathered for the current step.
        self._non_unit_ready = False
        for group in buffer_manager.buffer_groups:
            group.params_buffer.keep_gathered = self._keep_after_forward(group)
        self.grad_reduce_queue = []
        self.prefetch_by_size = comm_unit_size is not None

        # Size limits in whole units: a unit may own several sharded groups.
        unit_sizes = Counter(
            g.fsdp_unit_id
            for g in buffer_manager.buffer_groups
            if g.params_buffer.is_sharded and g.fsdp_unit_id is not None
        )
        groups_per_unit = max(2, max(unit_sizes.values(), default=0))
        self._last_unit_id = (
            max(unit_sizes, default=None) if release_earlier_units else None
        )
        self._first_unit_id = min(
            (
                g.fsdp_unit_id
                for g in buffer_manager.buffer_groups
                if g.fsdp_unit_id is not None
            ),
            default=None,
        )
        self.prefetch_units = max(int(prefetch_units), 0)
        self.gather_buffer_limit = groups_per_unit * (self.prefetch_units + 1)
        # Up to 2 * max(prefetch_units, 1) units of grads in flight; -1 since
        # _wait_for_grad_comm runs before the new buffer is queued.
        self.grad_queue_limit = (
            2 * groups_per_unit * max(self.prefetch_units, 1) - 1
        )
        self.buffer_cnt_in_using = 0
        self.need_zero_grads = True
        self._last_backward_unit_id = None
        # Progress of the current backward pass, per buffer group: the names of
        # the params whose grad hook has not fired yet. A param's hook fires
        # once per backward, after all its uses, so an empty set means nothing
        # reads that group again -- provided the param owns a hook, which is why
        # expert params are left out (see all_gather_params).
        # Names rather than a count: a group can be gathered several times in
        # one backward, and a micro-batch can leave it partly fired, so counting
        # would let a later pass reach the total while params are still pending.
        # _release_params_after_unit requires the empty set: eager backward runs
        # a unit's FusionBackwardHook as soon as that unit's output gradient
        # exists, before the unit's own nodes, so unit order alone does not
        # prove a higher unit is done.
        self._bwd_pending = {}
        # HFSDP: owners' stepped params not yet broadcast.
        self.outer_params_stale = False
        # Experimental: False syncs grads only on the last micro-batch.
        self.sync_grads_each_microbatch = True
        self.grad_accum_steps = 1
        self._backward_cnt = 0
        # Set by FullyShardFusion.set_grad_sum_scale, consumed by finish_grads_sync.
        self.grad_sum_scale = None

        # By size: gathered param elements and queued grad elements.
        self.gathered_numel = 0
        self._grad_queue_numel = 0
        if self.prefetch_by_size:
            self._init_prefetch_by_size(comm_unit_size)

    def _init_prefetch_by_size(self, unit_size):
        groups = self.buffer_manager.buffer_groups

        # Sharded buffers of one (unit, is_expert) are prefetched together.
        self._gid_to_bucket_group = []
        bucket_groups = {}
        for gid, g in enumerate(groups):
            if g.fsdp_unit_id is None or not g.params_buffer.is_sharded:
                self._gid_to_bucket_group.append([gid])
                continue
            members = bucket_groups.setdefault(
                (g.fsdp_unit_id, g.is_expert_param), []
            )
            members.append(gid)
            self._gid_to_bucket_group.append(members)

        unit_size = max(int(unit_size), 0)
        self.comm_unit_size = unit_size
        self.grad_queue_capacity = unit_size
        self.gather_prefetch_size = unit_size // 2

        # Cache the fixed layout; the hooks are on the host critical path.
        self._params_buffers = [g.params_buffer for g in groups]
        self._sharded_gids = [
            gid for gid, pb in enumerate(self._params_buffers) if pb.is_sharded
        ]
        # (req_gids, is_backward) -> (targets, keep, limit)
        self._prefetch_plans = {}

    # ------------------------------------------------------------------
    # Params all_gather pipeline. Owns the BufferState machine,
    # buffer_cnt_in_using (by layer) and gathered_numel (by size).
    # ------------------------------------------------------------------

    def _in_reshard_filter(self, group):
        if self.reshard_filter == "expert":
            return group.is_expert_param
        if self.reshard_filter == "dense":
            return not group.is_expert_param
        return True

    def _reshard_policy_of(self, group):
        if self._in_reshard_filter(group):
            return self.reshard_policy
        return "after_forward"

    def _keeps_non_unit_gathered(self, group):
        # Non-unit params stay bound for the whole step, readable without
        # their owner's forward. Unsharded buffers too: also cleared at build.
        return self.keep_non_unit_gathered and group.fsdp_unit_id is None

    def _keep_after_forward(self, group):
        if self._keeps_non_unit_gathered(group):
            return True
        return self._reshard_policy_of(group) != "after_forward"

    def _keep_after_backward(self, group):
        return self._reshard_policy_of(group) == "after_step"

    def _ensure_non_unit_gathered(self):
        # On the first forward gather of a step, before any layer runs, so a
        # reader may use a param before its owner's forward (a draft head
        # reading the LM head) or without it. Synchronous, outside the
        # prefetch pipeline; the buffers stay until reset_params_buffer_status.
        if not self.keep_non_unit_gathered or self._non_unit_ready:
            return
        self._non_unit_ready = True
        params = [
            param
            for group in self.buffer_manager.buffer_groups
            if self._keeps_non_unit_gathered(group)
            for param in group.params
        ]
        if not params:
            return
        enable_overlap = self.enable_overlap
        self.enable_overlap = False
        try:
            with paddle.no_grad():
                self.all_gather_params(params)
        finally:
            self.enable_overlap = enable_overlap

    def _count_gathered(self, params_buffer):
        # A sharded buffer just got its full storage allocated. fp8 and kept
        # buffers stay outside the gather budget (by layer or by size).
        if params_buffer.fp8 is not None or getattr(
            params_buffer, "keep_gathered", False
        ):
            return
        if self.prefetch_by_size:
            self.gathered_numel += params_buffer.total_buffer_size
        else:
            self.buffer_cnt_in_using += 1

    def _free_params_buffer(self, params_buffer):
        # USING / READY / SYNCING-waited -> FREED, keeping the accounting.
        params_buffer.clear_tmp_buffer()
        params_buffer.status = BufferState.FREED
        if (
            not params_buffer.is_sharded
            or params_buffer.fp8 is not None
            or getattr(params_buffer, "keep_gathered", False)
        ):
            return
        if self.prefetch_by_size:
            self.gathered_numel -= params_buffer.total_buffer_size
        elif self.buffer_cnt_in_using > 0:
            self.buffer_cnt_in_using -= 1

    def _group_in_flight(self, gid):
        """A backward opened this group's window and has not drained it yet.

        Direction-agnostic on purpose: a recompute replay re-enters the forward
        hooks *during* backward, so gating eviction on "is this the backward
        call" would leave the replayed unit unprotected. Windows are cleared at
        the end of a step, so a plain forward sees none open.
        """
        return bool(self._bwd_pending.get(gid))

    def _group_drained(self, gid):
        """Whether the current backward saw every grad hook this group fires.

        Requires a window to be open (``pending > 0``) *and* every hook it
        expects to be accounted for, so a buffer is never freed on a missing or
        stale completion record. A group with no hook at all -- expert params,
        whose gradient comes from the fused MoE kernels -- never opens one and
        is therefore always refused here, staying gathered until
        reset_params_buffer_status().
        """
        pending = self._bwd_pending.get(gid)
        return pending is not None and not pending

    def _release_one_buffer_if_needed(self, keep=()):
        # Release a buffer with the READY status if needed
        while self.buffer_cnt_in_using >= self.gather_buffer_limit:
            found = False
            for gid_idx, group in enumerate(self.buffer_manager.buffer_groups):
                if gid_idx in keep or self._keep_after_forward(group):
                    continue
                if (
                    not group.params_buffer.is_sharded
                    or group.params_buffer.fp8 is not None
                ):
                    continue
                # READY only means "sharded after some use". Evicting a group
                # whose backward is still in flight leaves its params holding
                # stale data and under-reports the budget (freeing the tmp
                # buffer does not drop the memory the params still hold).
                if self._group_in_flight(gid_idx):
                    continue
                if group.params_buffer.status == BufferState.READY:
                    group.params_buffer.status = BufferState.FREED
                    group.params_buffer.clear_tmp_buffer()
                    self.buffer_cnt_in_using -= 1
                    found = True
                    break
            if not found:
                break

    def _next_buffer_id(self, req_gids, is_backward):
        # Get next buffer id for prefetch
        groups = self.buffer_manager.buffer_groups
        if self.prefetch_units <= 0:
            return []
        step = -1 if is_backward else 1
        requested = set(req_gids)
        next_gid = (min(req_gids) if is_backward else max(req_gids)) + step
        while next_gid in requested:
            next_gid += step

        gids = []
        seen_units = set()
        while 0 <= next_gid < len(groups):
            group = groups[next_gid]
            if is_backward and not group.params_buffer.trainable:
                next_gid += step
                continue
            if group.fsdp_unit_id not in seen_units:
                if len(seen_units) >= self.prefetch_units:
                    break
                seen_units.add(group.fsdp_unit_id)
            gids.append(next_gid)
            next_gid += step
        return gids

    def _release_ready_buffers(self, need_numel, limit, keep=()):
        # Free READY buffers outside `keep`, oldest first, until it fits.
        if self.gathered_numel + need_numel <= limit:
            return
        for gid in self._sharded_gids:
            if gid in keep:
                continue
            params_buffer = self._params_buffers[gid]
            if params_buffer.fp8 is not None or getattr(
                params_buffer, "keep_gathered", False
            ):
                continue
            # Same rule as _release_one_buffer_if_needed.
            if self._group_in_flight(gid):
                continue
            if params_buffer.status == BufferState.READY:
                self._free_params_buffer(params_buffer)
                if self.gathered_numel + need_numel <= limit:
                    return

    def _extend_by_prefetch_size(self, req_gids, is_backward):
        # Walk buffers after the requested ones in execution order, adding a
        # whole bucket group while under gather_prefetch_size.
        groups = self.buffer_manager.buffer_groups
        prefetch_size = self.gather_prefetch_size
        if prefetch_size <= 0:
            return []
        step = -1 if is_backward else 1
        selected = set(req_gids)
        targets = []
        prefetched = 0
        candidate = (min(req_gids) if is_backward else max(req_gids)) + step
        while 0 <= candidate < len(groups):
            if candidate in selected:
                candidate += step
                continue
            # Backward never touches frozen params.
            if is_backward and not groups[candidate].params_buffer.trainable:
                selected.add(candidate)
                candidate += step
                continue
            if prefetched >= prefetch_size:
                break
            for gid in self._gid_to_bucket_group[candidate]:
                if gid in selected:
                    continue
                params_buffer = groups[gid].params_buffer
                # Unsharded buckets are never gathered.
                if not params_buffer.is_sharded or (
                    is_backward and not params_buffer.trainable
                ):
                    continue
                selected.add(gid)
                targets.append(gid)
                prefetched += params_buffer.total_buffer_size
            candidate += step
        return targets

    def _prefetch_plan(self, req_gids, is_backward):
        # Cached per request: prefetch targets, buffers to keep, and the
        # bound on gathered elements (comm_unit_size or the window if larger).
        key = (tuple(req_gids), is_backward)
        plan = self._prefetch_plans.get(key)
        if plan is None:
            targets = self._extend_by_prefetch_size(req_gids, is_backward)
            keep = frozenset(req_gids) | frozenset(targets)
            limit = max(
                self.comm_unit_size,
                sum(
                    self._params_buffers[gid].total_buffer_size
                    for gid in keep
                    if self._params_buffers[gid].is_sharded
                ),
            )
            plan = self._prefetch_plans[key] = (tuple(targets), keep, limit)
        return plan

    def _issue_async_gather(self, gid):
        params_buffer = self.buffer_manager.buffer_groups[gid].params_buffer
        params_buffer.status = BufferState.SYNCING
        params_buffer.comm_task = params_buffer.do_all_gather()
        self._count_gathered(params_buffer)

    def all_gather_params(self, params, is_backward=False):
        plan = params if isinstance(params, _LayerGatherPlan) else None
        if plan is not None:
            params = plan.params
        if len(params) == 0:
            return
        self.sync_outer_params()
        if not is_backward:
            self._ensure_non_unit_gathered()

        if plan is not None:
            req_gids = plan.gids
        else:
            req_gids = []
            for param in params:
                gid = self.buffer_manager.param_to_buffer_id[param.name]
                if gid not in req_gids:
                    req_gids.append(gid)
        unit_gids = req_gids
        if self._unit_gids_only:
            # Merged non-unit groups sort last; starting from them would
            # misread the unit and skip prefetching the next units.
            unit_gids = [
                gid
                for gid in req_gids
                if self.buffer_manager.buffer_groups[gid].fsdp_unit_id
                is not None
            ] or req_gids

        if is_backward:
            # Record the params this gather made live. A group with nothing
            # outstanding starts a new window; one that is still draining only
            # gains the names this gather brings, so a later pass cannot reach
            # "drained" while the earlier params are still pending.
            # Expert params are excluded: their gradient comes out of the fused
            # MoE kernels instead of autograd, so no grad hook fires for them
            # and a window would never close. Their groups never get an entry
            # and are left to reset_params_buffer_status at step end.
            if plan is not None:
                # Only the membership is static. Pending sets are per backward.
                per_gid = plan.backward_names
            else:
                per_gid = defaultdict(set)
                for param in params:
                    if getattr(param, "is_moe_param", False):
                        continue
                    gid = self.buffer_manager.param_to_buffer_id[param.name]
                    per_gid[gid].add(param.name)
            for gid, names in per_gid.items():
                pending = self._bwd_pending.get(gid)
                if pending:
                    pending |= names
                else:
                    self._bwd_pending[gid] = set(names)
            unit_id = self.buffer_manager.buffer_groups[
                unit_gids[0]
            ].fsdp_unit_id
            if unit_id != self._last_backward_unit_id:
                prev_unit_id = self._last_backward_unit_id
                if unit_id is not None and (
                    prev_unit_id is None or unit_id > prev_unit_id
                ):
                    self._backward_cnt += 1
                self._last_backward_unit_id = unit_id
                self._flush_expert_grads_after_unit(unit_id)
                if (
                    unit_id is None
                    and prev_unit_id is not None
                    and self._backward_cnt >= self.grad_accum_steps
                ):
                    # Expert grads bypass the grad hook, so the count trigger in
                    # reduce_scatter_grads never fires for them. Backward left
                    # the first unit on the last micro-batch: they are final.
                    for group in self.buffer_manager.buffer_groups:
                        if (
                            group.is_expert_param
                            and group.fsdp_unit_id == prev_unit_id
                        ):
                            self._reduce_group_grads(group)
                self._release_params_after_unit(unit_id)
            if plan is not None:
                self._bind_cached_expert_grads(plan.backward_experts)
            else:
                self._bind_sharded_expert_main_grads(params)
        elif self.grad_reduce_queue:
            # Retire leftover grad reduce-scatters, one per forward layer.
            self._wait_for_grad_comm(
                queue_limit=len(self.grad_reduce_queue) - 1
            )

        if self.enable_overlap:
            if self.prefetch_by_size:
                targets, keep, limit = self._prefetch_plan(
                    unit_gids, is_backward
                )
                for gid in req_gids:
                    params_buffer = self._params_buffers[gid]
                    if not params_buffer.is_sharded:
                        continue
                    if params_buffer.status == BufferState.FREED:
                        self._release_ready_buffers(
                            params_buffer.total_buffer_size, limit, keep
                        )
                        self._issue_async_gather(gid)
            else:
                keep = set(req_gids)
                for gid in req_gids:
                    group = self.buffer_manager.buffer_groups[gid]
                    if not group.params_buffer.is_sharded:
                        continue
                    if group.params_buffer.status == BufferState.FREED:
                        self._release_one_buffer_if_needed(keep)
                        self._issue_async_gather(gid)

        for index, param in enumerate(params):
            if plan is None:
                gid = self.buffer_manager.param_to_buffer_id[param.name]
                params_buffer = self.buffer_manager.buffer_groups[
                    gid
                ].params_buffer
            else:
                params_buffer, offset, end = plan.bindings[index]
            # HFSDP: reused or unsharded buffers skip the gather; wait here.
            params_buffer.wait_outer()

            # Double buffer: reuse buffer if status is READY
            if params_buffer.status == BufferState.READY:
                # Reuse: READY -> USING, no need to all_gather again
                params_buffer.status = BufferState.USING

            # Wait for async comm to complete: SYNCING -> USING
            if params_buffer.status == BufferState.SYNCING:
                params_buffer.status = BufferState.USING
                params_buffer.comm_task.wait()
                params_buffer.comm_task = None

            # Do all_gather in sync: FREED -> USING
            if params_buffer.status == BufferState.FREED:
                if params_buffer.is_sharded:
                    params_buffer.do_all_gather().wait()
                    self._count_gathered(params_buffer)
                params_buffer.status = BufferState.USING

            if params_buffer.fp8 is not None:
                bind_fp8_param(params_buffer, param)
                continue
            # Bind the unsharded param to the real param
            if plan is None:
                offset = params_buffer.param_offsets[param.name]
                end = offset + param._numel()
            full = params_buffer.get_tmp_buffer()
            if self._is_full_model and end > offset:
                # Only binding needs the DenseTensor. Keep autograd-facing
                # views (main_grad, optimizer, checkpoint) on the Tensor path.
                view = full.get_tensor()._slice(offset, end)
            else:
                tmp_param = _view_slice(full, offset, end)
                view = tmp_param.get_tensor()
            view._set_dims(param.shape)
            param.get_tensor()._share_data_with(view)

        # Prefetch after waiting on this unit's gathers, or compute stalls on it.
        if self.enable_overlap and self.prefetch_by_size:
            for next_gid in targets:
                next_params_buffer = self._params_buffers[next_gid]
                if not next_params_buffer.is_sharded:
                    continue
                if next_params_buffer.status != BufferState.FREED:
                    continue
                self._release_ready_buffers(
                    next_params_buffer.total_buffer_size, limit, keep
                )
                # The release above is best effort: with a group in flight
                # nothing may be evictable. Prefetching anyway would gather on
                # top of an already full budget, so skip the optional gather.
                if (
                    self.gathered_numel + next_params_buffer.total_buffer_size
                    > limit
                ):
                    continue
                self._issue_async_gather(next_gid)
        elif self.enable_overlap:
            keep = set(req_gids)
            for next_gid in self._next_buffer_id(unit_gids, is_backward):
                next_params_buffer = self.buffer_manager.buffer_groups[
                    next_gid
                ].params_buffer
                if not next_params_buffer.is_sharded:
                    continue
                if next_params_buffer.status != BufferState.FREED:
                    continue
                self._release_one_buffer_if_needed(keep)
                if self.buffer_cnt_in_using >= self.gather_buffer_limit:
                    break
                self._issue_async_gather(next_gid)

    def shard_params(self, params, is_backward=False):
        affected_gids = set()
        for param in params:
            gid = self.buffer_manager.param_to_buffer_id.get(param.name)
            group = self.buffer_manager.buffer_groups[gid]
            if self._keeps_non_unit_gathered(group):
                # Freed by reset_params_buffer_status at the end of the step.
                continue
            stop_gradient = param.stop_gradient
            _shape = param.shape
            param._clear_data()
            param.stop_gradient = stop_gradient
            param.get_tensor()._set_dims(_shape)

            affected_gids.add(gid)

        for gid in affected_gids:
            group = self.buffer_manager.buffer_groups[gid]
            if group.params_buffer.status == BufferState.USING:
                group.params_buffer.status = BufferState.READY

    def release_oldest_ready_unit(self):
        # Recompute re-enters the forward hook during backward.
        if self._bwd_pending:
            return
        ready = defaultdict(list)
        for group in self.buffer_manager.buffer_groups:
            buf = group.params_buffer
            if (
                group.fsdp_unit_id not in (None, self._last_unit_id)
                and buf.is_sharded
                and not buf.keep_gathered
                and buf.fp8 is None
                and buf.status == BufferState.READY
            ):
                ready[group.fsdp_unit_id].append(buf)
        if ready:
            for buf in ready[min(ready)]:
                self._free_params_buffer(buf)

    def reset_params_buffer_status(self):
        self._last_backward_unit_id = None
        self._non_unit_ready = False
        # A backward cut short (an exception, an AMP over/underflow skip)
        # leaves names outstanding. Starting over keeps them from holding a
        # group back for a whole step.
        self._bwd_pending.clear()
        for group in self.buffer_manager.buffer_groups:
            params_buffer = group.params_buffer
            if params_buffer.fp8 is not None:
                # fp8 replicas keep the owner's caches.
                params_buffer.fp8.quantized = not group.outer_owned
                params_buffer.fp8.weight_copy = None
                clear_fp8_tmp_buffer(params_buffer)
            # A prefetch issued at the end of backward gathers the pre-step
            # shard; drop it so the next forward gathers the updated one.
            if params_buffer.status == BufferState.SYNCING:
                params_buffer.comm_task.wait()
                params_buffer.comm_task = None
                params_buffer.status = BufferState.READY
            if params_buffer.status in (BufferState.READY, BufferState.USING):
                for param in group.params:
                    stop_gradient = param.stop_gradient
                    _shape = param.shape
                    param._clear_data()
                    param.stop_gradient = stop_gradient
                    param.get_tensor()._set_dims(_shape)
                self._free_params_buffer(params_buffer)

    # ------------------------------------------------------------------
    # Grads reduce_scatter queue. Owns grad_reduce_queue / need_zero_grads;
    # must not touch the double buffer state above.
    # ------------------------------------------------------------------

    def _maybe_zero_grads(self):
        if not self.need_zero_grads:
            return
        self.need_zero_grads = False
        for group in self.buffer_manager.buffer_groups:
            if group.grads_buffer is not None:
                group.grads_buffer.ensure_data_buffer()
                group.grads_buffer.data_buffer.zero_()
                if self._is_full_model and group.grads_buffer.is_sharded:
                    group.grads_buffer._first_rs_after_zero = True
                group.grads_buffer.grad_scaled = False
                group.grads_buffer.grad_layout_converted = False
                group.grads_buffer.grad_scale_pending = False

    def _release_dense_grad_buffer(self, grads_buffer):
        for param in self.buffer_manager.model.parameters():
            if getattr(param, "_fusion_buffer", None) is not grads_buffer:
                continue
            mg = getattr(param, "main_grad", None)
            if mg is not None:
                mg._clear_data()
                param.main_grad = None
                param._main_grad_addr = None
        grads_buffer.release_data_buffer()

    def _ensure_grads_writable(self, param):
        gid = self.buffer_manager.param_to_buffer_id.get(param.name)
        if gid is None:
            return
        grads_buffer = self.buffer_manager.buffer_groups[gid].grads_buffer
        if grads_buffer is None:
            return
        while grads_buffer in self.grad_reduce_queue:
            self._wait_for_grad_comm(
                queue_limit=len(self.grad_reduce_queue) - 1
            )

    def _bind_cached_expert_grads(self, experts):
        self._maybe_zero_grads()
        for param in experts:
            if param.trainable:
                param._fusion_buffer.rebind_main_grad(param)

    def _bind_sharded_expert_main_grads(self, params):
        self._maybe_zero_grads()
        for param in params:
            if not param.trainable:
                continue
            if not getattr(param, "is_moe_param", False):
                continue
            if not hasattr(param, "get_main_grad"):
                continue
            buf = getattr(param, "_fusion_buffer", None)
            if buf is None or not buf.is_sharded:
                continue
            buf.rebind_main_grad(param)

    def reduce_scatter_grads(self, param):
        self._maybe_zero_grads()
        gid = self.buffer_manager.param_to_buffer_id.get(param.name)
        group = self.buffer_manager.buffer_groups[gid]
        group.grads_use_cnt += 1
        param.main_grad = None

        # Dense groups outside the FSDP units (lm_head, final norm, embedding)
        # and of the first unit have no later unit change to flush them.
        # Reduce one as soon as every param's grad hook of the last
        # micro-batch has fired, so it overlaps the rest of backward. A
        # param's hook fires once per backward, after all its uses; a
        # unit-change signal is not enough, as a weight's grad can land after
        # backward has moved on.
        grads_buffer = group.grads_buffer
        if grads_buffer is None or not grads_buffer.is_sharded:
            return
        if group.is_expert_param and not (
            group.reduce_on_grad_ready
            and self.enable_overlap
            and self.grad_accum_steps == 1
        ):
            return
        if group.fsdp_unit_id not in (None, self._first_unit_id):
            return
        if group.grads_use_cnt < group.grads_use_sum:
            return
        group.grads_use_cnt = 0
        group.grads_ready_cnt += 1
        if (
            group.grads_ready_cnt >= self.grad_accum_steps
            and grads_buffer.tmp_data_buffer is not None
            and grads_buffer not in self.grad_reduce_queue
        ):
            self._issue_reduce_scatter(grads_buffer)

    def _reduce_group_grads(self, group):
        # Reduce-scatter one group's fused grad buffer over its own fsdp_group.
        group.grads_use_cnt = 0
        grads_buffer = group.grads_buffer
        if (
            grads_buffer is None
            or not grads_buffer.is_sharded
            or grads_buffer.tmp_data_buffer is None
            or grads_buffer in self.grad_reduce_queue
        ):
            return
        if (
            not self.sync_grads_each_microbatch
            and self._backward_cnt < self.grad_accum_steps
        ):
            self._release_reduced_grad_views(grads_buffer)
            return
        self._issue_reduce_scatter(grads_buffer)

    def _issue_reduce_scatter(self, grads_buffer):
        # Grad queue mechanism: wait and release completed reduce_scatter async tasks
        self._wait_for_grad_comm(next_numel=grads_buffer.total_buffer_size)
        grads_buffer.comm_task = grads_buffer.do_reduce_scatter()
        self.grad_reduce_queue.append(grads_buffer)
        self._grad_queue_numel += grads_buffer.total_buffer_size
        self._release_reduced_grad_views(grads_buffer)
        if not self.enable_overlap:
            self._wait_for_grad_comm(queue_limit=0)

    def _flush_expert_grads_after_unit(self, unit_id):
        # Backward walks the FSDP units from last to first, so every unit after
        # `unit_id` is done and its expert grads are final. Reducing here gives
        # expert params their overlap back on a structural trigger.
        if unit_id is None:
            return
        for group in reversed(self.buffer_manager.buffer_groups):
            if group.fsdp_unit_id is None:
                continue
            if group.fsdp_unit_id > unit_id:
                self._reduce_group_grads(group)

    def _release_params_after_unit(self, unit_id):
        if unit_id is None:
            return
        for gid, group in enumerate(self.buffer_manager.buffer_groups):
            if group.fsdp_unit_id is None:
                continue
            if group.fsdp_unit_id <= unit_id:
                continue
            if self._keep_after_backward(group):
                # Freed by reset_params_buffer_status at the end of the step.
                continue
            params_buffer = group.params_buffer
            if not params_buffer.is_sharded:
                continue
            # Unit order alone does not prove this unit's backward finished:
            # eager backward runs a unit's FusionBackwardHook as soon as that
            # unit's output gradient exists, before the unit's own nodes, so a
            # lower unit's hook can arrive while a higher unit is still mid
            # backward. Releasing then clears params a pending node still
            # reads -- a recompute segment's grad, for one -- and backward dies
            # with "Tensor holds no memory" inside e.g. RmsNormGradNode.
            # Nor is a unit's dense groups being drained enough evidence: in
            # the crash this guard fixes, every dense group of the higher unit
            # was already drained while its backward was still pending. Require
            # this group's own evidence: every grad hook this backward must
            # fire has fired, and the buffer was sharded after its last use.
            # A group with no hook at all has no such evidence and is refused
            # here by _group_drained, then freed by reset_params_buffer_status.
            if not self._group_drained(gid):
                continue
            # USING means a reader still holds the buffer; leave it.
            if params_buffer.status != BufferState.READY:
                continue
            for param in group.params:
                stop_gradient = param.stop_gradient
                _shape = param.shape
                param._clear_data()
                param.stop_gradient = stop_gradient
                param.get_tensor()._set_dims(_shape)
            self._free_params_buffer(params_buffer)

    def _release_reduced_grad_views(self, grads_buffer):
        if not grads_buffer.is_sharded:
            return
        group = self.buffer_manager.buffer_groups[grads_buffer.unique_key]
        for param in group.params:
            if getattr(param, "_fusion_buffer", None) is not grads_buffer:
                continue
            mg = getattr(param, "main_grad", None)
            if mg is not None:
                mg._clear_data()
                param.main_grad = None
                param._main_grad_addr = None

    def _retire_grad_comm(self):
        grads_buffer = self.grad_reduce_queue.pop(0)
        self._grad_queue_numel -= grads_buffer.total_buffer_size
        if grads_buffer.comm_task is None:
            grads_buffer.clear_tmp_buffer()
            self._release_reduced_grad_views(grads_buffer)
            return
        grads_buffer.comm_task.wait()
        grads_buffer.comm_task = None
        grads_buffer.accumulate_reduced_grad()
        self._release_reduced_grad_views(grads_buffer)

    def mark_outer_stale(self):
        # HFSDP: rebroadcast the owners' params before the next read.
        self.outer_params_stale = bool(self.buffer_manager.outer_groups)

    def sync_outer_params(self):
        # HFSDP: owners broadcast their stepped params, once per step.
        if not self.outer_params_stale:
            return
        self.outer_params_stale = False
        for group in self.buffer_manager.outer_groups:
            params_buffer = group.params_buffer
            outer = group.outer_group
            bufs = (params_buffer.data_buffer,)
            if params_buffer.fp8 is not None:
                # fp8: send the quantized caches; replicas hold no main.
                if group.outer_owned:
                    sync_ckpt_weight_to_main(params_buffer)
                    quantize_fp8_shard(params_buffer)
                bufs = tuple(params_buffer.fp8.shards)
            src = outer.ranks[group.outer_owner]
            # Overlaps the next forward; readers call wait_outer().
            params_buffer.outer_task = run_on_stream(
                self.buffer_manager._comm_stream(outer),
                bufs,
                lambda: [
                    paddle.distributed.stream.broadcast(
                        b, src=src, group=outer, use_calc_stream=True
                    )
                    for b in bufs
                ],
            )

    def wait_outer_params(self):
        self.sync_outer_params()
        for group in self.buffer_manager.outer_groups:
            group.params_buffer.wait_outer()

    def _wait_for_grad_comm(self, queue_limit=None, next_numel=0):
        # Default bound: grad_queue_limit buffers by layer or
        # grad_queue_capacity elements (including the next one) by size.
        if queue_limit is None and self.prefetch_by_size:
            while (
                self.grad_reduce_queue
                and self._grad_queue_numel + next_numel
                > self.grad_queue_capacity
            ):
                self._retire_grad_comm()
            return
        if queue_limit is None:
            queue_limit = self.grad_queue_limit
        while len(self.grad_reduce_queue) > queue_limit:
            self._retire_grad_comm()

    def reduce_grads(self):
        # Wait for all async reduce_scatter tasks, call before optimizer.step()
        self._wait_for_grad_comm(queue_limit=0)
        pending = []
        outer_pending = []
        for group in self.buffer_manager.buffer_groups:
            grads_buffer = group.grads_buffer
            if grads_buffer is None:
                continue
            group.grads_use_cnt = 0
            group.grads_ready_cnt = 0
            if not grads_buffer.is_sharded:
                if group.whole_shard_numel is not None:
                    paddle.distributed.all_reduce(
                        grads_buffer.data_buffer,
                        op=paddle.distributed.ReduceOp.SUM,
                        group=grads_buffer.fsdp_group,
                        sync_op=True,
                    )
                elif group.whole_owner_rank is not None:
                    paddle.distributed.reduce(
                        grads_buffer.data_buffer,
                        dst=grads_buffer.fsdp_group.ranks[
                            group.whole_owner_rank
                        ],
                        op=paddle.distributed.ReduceOp.SUM,
                        group=grads_buffer.fsdp_group,
                        sync_op=True,
                    )
                    if (
                        grads_buffer.fsdp_group.ranks[group.whole_owner_rank]
                        != paddle.distributed.get_rank()
                    ):
                        self._release_dense_grad_buffer(grads_buffer)
                        continue
                if (
                    grads_buffer.grad_scale != 1.0
                    and not grads_buffer.grad_scaled
                ):
                    grads_buffer.data_buffer.scale_(grads_buffer.grad_scale)
                    grads_buffer.grad_scaled = True
            elif grads_buffer.tmp_data_buffer is not None:
                grads_buffer.comm_task = grads_buffer.do_reduce_scatter()
                pending.append(grads_buffer)
            # HSDP: sum the inner-reduced grads over the outer group.
            if group.outer_group is not None and (
                grads_buffer.is_sharded
                or grads_buffer.fsdp_degree == 1
                or group.keep_whole
            ):
                outer_pending.append(group)

        for grads_buffer in pending:
            grads_buffer.comm_task.wait()
            grads_buffer.comm_task = None
            grads_buffer.accumulate_reduced_grad()
            self._release_reduced_grad_views(grads_buffer)

        for group in outer_pending:
            paddle.distributed.all_reduce(
                group.grads_buffer.data_buffer, group=group.outer_group
            )

        # Apply the deferred SUM-path scaling once on the reduced shard.
        for group in self.buffer_manager.buffer_groups:
            grads_buffer = group.grads_buffer
            if grads_buffer is None or not grads_buffer.grad_scale_pending:
                continue
            grads_buffer.data_buffer.scale_(grads_buffer.grad_scale)
            grads_buffer.grad_scale_pending = False

        # Optional param._fsdp_grad_to_param_layout(grad, param_slice): the
        # main_grad accumulated in another layout. Convert the reduced grad in
        # place once a step; grad is a flat view of the part of the flat
        # param that param_slice covers.
        for group in self.buffer_manager.buffer_groups:
            grads_buffer = group.grads_buffer
            if (
                grads_buffer is None
                or grads_buffer.grad_layout_converted
                or getattr(grads_buffer, "_data_released", False)
            ):
                continue
            for param in group.params:
                convert = getattr(param, "_fsdp_grad_to_param_layout", None)
                shard = grads_buffer.param_shard(param) if convert else None
                if shard is not None:
                    lo, hi, param_slice = shard
                    convert(
                        _view_slice(grads_buffer.data_buffer, lo, hi),
                        param_slice,
                    )
            grads_buffer.grad_layout_converted = True
        # Sum over tp on the reduced shards only.
        if self.buffer_manager.sp_grad_slices:
            _sum_slices_over_group(
                self.buffer_manager.sp_grad_slices,
                self.buffer_manager.tp_group,
            )

    def finish_grads_sync(self, task=None):
        if task is None:
            self.reduce_grads()
        else:
            task.wait()

        # set_grad_sum_scale: every path above applied grad_scale exactly once
        # (AVG only when it equals 1/nranks), so dividing it out gives the sum.
        sum_scale, self.grad_sum_scale = self.grad_sum_scale, None
        if sum_scale is not None:
            for group in self.buffer_manager.buffer_groups:
                grads_buffer = group.grads_buffer
                if (
                    grads_buffer is None
                    or grads_buffer.data_buffer is None
                    or getattr(grads_buffer, "_data_released", False)
                ):
                    continue
                factor = sum_scale / grads_buffer.grad_scale
                # The cp ranks hold the same copy of a cp-replicated grad.
                if group.cp_replicated:
                    factor /= self.buffer_manager.cp_degree
                grads_buffer.data_buffer.scale_(factor)

        params = self._cached_sharded_params
        if params is None:
            params = _sharded_grad_params(
                self.buffer_manager.model.parameters()
            )
        for param in params:
            mg = getattr(param, "main_grad", None)
            if mg is not None:
                mg._clear_data()
                param.main_grad = None
                param._main_grad_addr = None
        self._backward_cnt = 0


def _find_exposed_param_names(outputs, own_param_names, _depth=0):
    """Names of a layer's own parameters that appear verbatim in its outputs.

    A layer normally consumes its parameters internally, but some designs hand
    a parameter to a downstream consumer instead. The fused linear +
    cross-entropy LM head is the motivating case: with a positive chunk count
    it returns ``(hidden_states, weight, bias)`` so the loss module can do the
    vocab projection chunk by chunk and never materialize the full logits.

    Such a parameter needs different treatment from FSDP: it must not be fed to
    the identity ``PyLayer`` used for the backward all_gather trigger (eager
    rejects a leaf var that requires grad there), and it must not be re-sharded
    when this layer's forward ends, because the consumer has not read it yet.
    """
    if not own_param_names:
        return set()

    if isinstance(outputs, paddle.Tensor):
        return {outputs.name} if outputs.name in own_param_names else set()

    # Outputs are flat in practice; the bound keeps a pathological nesting from
    # turning a per-forward hook into a deep walk.
    if _depth >= 2:
        return set()

    if isinstance(outputs, (tuple, list)):
        values = outputs
    elif isinstance(outputs, dict):
        values = outputs.values()
    else:
        return set()

    found = set()
    for value in values:
        found |= _find_exposed_param_names(value, own_param_names, _depth + 1)
    return found


class FusionBackwardHook(PyLayer):
    @staticmethod
    def forward(ctx, *inputs, layer, comm_manager, recursive=False, plan=None):
        ctx.plan = plan
        ctx.layer = layer
        ctx.comm_manager = comm_manager
        ctx.recursive = recursive
        return inputs if len(inputs) > 1 else inputs[0]

    @staticmethod
    def backward(ctx, *args):
        params = (
            ctx.plan.params
            if ctx.plan is not None
            else ctx.layer.parameters(include_sublayers=ctx.recursive)
        )
        trainable_params = [p for p in params if p.trainable]
        if ctx.plan is not None and len(trainable_params) == len(params):
            trainable_params = ctx.plan

        ctx.comm_manager.all_gather_params(trainable_params, is_backward=True)

        return args


class FusionForwardHook(PyLayer):
    @staticmethod
    def forward(ctx, *inputs, layer, comm_manager, recursive=False, plan=None):
        ctx.plan = plan
        ctx.layer = layer
        ctx.comm_manager = comm_manager
        ctx.recursive = recursive
        return inputs

    @staticmethod
    def backward(ctx, *args):
        ctx.comm_manager.shard_params(
            ctx.plan.params
            if ctx.plan is not None
            else ctx.layer.parameters(include_sublayers=ctx.recursive),
            is_backward=True,
        )
        return args


class FullyShardFusion:
    def __init__(
        self,
        model,
        fsdp_unit_layers=None,
        enable_tensor_fusion_and_overlap=True,
        mp_policy=None,
        fp8_main_dtype=paddle.float32,
        prefetch_units=1,
        comm_unit_size=None,
        reshard_policy="after_forward",
        reshard_filter="all",
        keep_non_unit_gathered=False,
        hsdp_outer="no_shard",
        fsdp_module_groups=None,
        merge_small_groups_mb=None,
        balance_keep_whole=False,
    ):
        if merge_small_groups_mb and not keep_non_unit_gathered:
            raise ValueError(
                "merge_small_groups_mb requires keep_non_unit_gathered=True; "
                "otherwise every unit would gather the merged groups again."
            )
        self.model = model
        self.mp_policy = mp_policy
        self.buffer_manager = FSDPBufferManager(
            self.model,
            fsdp_unit_layers,
            None if mp_policy is None else mp_policy.reduce_dtype,
            grad_comm_dtype=None
            if mp_policy is None
            else mp_policy.grad_comm_dtype,
            fp8_main_dtype=fp8_main_dtype,
            hsdp_outer=hsdp_outer,
            fsdp_module_groups=fsdp_module_groups,
            merge_small_groups_mb=merge_small_groups_mb,
            keep_non_unit_gathered=keep_non_unit_gathered,
            balance_keep_whole=balance_keep_whole,
        )
        self.comm_manager = FSDPCommManager(
            self.buffer_manager,
            enable_overlap=enable_tensor_fusion_and_overlap,
            prefetch_units=prefetch_units,
            comm_unit_size=comm_unit_size,
            reshard_policy=reshard_policy,
            reshard_filter=reshard_filter,
            keep_non_unit_gathered=keep_non_unit_gathered,
            release_earlier_units=fsdp_module_groups is not None,
        )
        self._grad_sync_stream = None
        self._grad_sync_task = None
        self._next_step_prefetch_gid = None
        self.register_tensor_fusion_hooks(self.model)
        if fsdp_module_groups is None:
            register_fsdp_context(self)
        # fused buffer name -> {structured param name: slice info in the local shard}
        self._shard_descs = {}
        # Keep-whole param name -> how its per-param optimizer state maps onto the checkpoint
        self._whole_state_descs = {}
        # Param name -> stand-in clip_params_grads hands out for replicated grads on rank > 0
        self._clip_slice_params = {}
        # Redirect the model's own API; the original stays as our description base.
        self._model_sharded_state_dict = self.model.sharded_state_dict
        self.model.sharded_state_dict = self.sharded_state_dict
        self._model_full = self.model.full
        self.model.full = self.full

    def bind_checkpoint_model(self, model):
        """Use the enclosing model's checkpoint keys for a selected layer set."""
        if model.sharded_state_dict == self.sharded_state_dict:
            return
        self._checkpoint_model_description = model.sharded_state_dict
        model.sharded_state_dict = self.sharded_state_dict

    def _base_sharded_state_dict(self, structured_name_prefix):
        """Model descriptions of every param; fused params get a scratch view since their storage is cleared."""
        cleared = []
        scratch = {}
        for group in self.buffer_manager.buffer_groups:
            for param in group.params:
                if param._is_initialized():
                    continue
                numel = int(np.prod(param.shape))
                cleared.append((param, param.shape, numel))
                scratch[param.dtype] = max(scratch.get(param.dtype, 0), numel)

        scratch = {
            dtype: paddle.empty([numel], dtype=dtype)
            for dtype, numel in scratch.items()
        }
        for param, shape, numel in cleared:
            view = _view_slice(scratch[param.dtype], 0, numel)
            view.get_tensor()._set_dims(shape)
            param.get_tensor()._share_data_with(view.get_tensor())
        previous = None
        try:
            describe = getattr(self, "_checkpoint_model_description", None)
            if describe is None:
                return self._model_sharded_state_dict(structured_name_prefix)
            # The enclosing model may visit this sublayer. Don't re-enter FSDP.
            previous = self.model.sharded_state_dict
            self.model.sharded_state_dict = self._model_sharded_state_dict
            return describe(structured_name_prefix)
        finally:
            if previous is not None:
                self.model.sharded_state_dict = previous
            for param, shape, _ in cleared:
                stop_gradient = param.stop_gradient
                param._clear_data()
                param.stop_gradient = stop_gradient
                param.get_tensor()._set_dims(shape)

    def _create_sharded_weight(self, key, tensor, slice_info):
        """Wrap the ``slice_info`` piece of ``tensor`` as a flattened ShardedWeight."""
        (
            begin,
            end,
            flattened_range,
            local_shape,
            global_shape,
            global_offset,
        ) = slice_info
        # Keep slice on the same place as source tensor.
        return ShardedWeight(
            key=key,
            local_tensor=paddle.Tensor(
                tensor.get_tensor()._slice(begin, end), tensor.place
            ),
            local_shape=local_shape,
            global_shape=global_shape,
            global_offset=global_offset,
            is_flattened=True,
            flattened_range=flattened_range,
        )

    def sharded_state_dict(self, structured_name_prefix=""):
        """Describe every fused param as a flattened piece of this rank's shard, no all_gather."""
        # HFSDP: replicas save the stepped params too.
        self.comm_manager.wait_outer_params()
        # Resend after a load (fp8 replicas hold no main).
        self.comm_manager.mark_outer_stale()
        base = self._base_sharded_state_dict(structured_name_prefix)

        static_to_struct = {}
        for key, sharded_weight in sorted(base.items()):
            static_to_struct.setdefault(
                sharded_weight.local_tensor.name, []
            ).append(key)

        result = dict(base)
        self.model_checkpoint_keys = set()
        self._shard_descs = {}
        self._whole_state_descs = {}
        hcg = self.buffer_manager.hcg
        for group in self.buffer_manager.buffer_groups:
            params_buffer = group.params_buffer
            weight = params_buffer.data_buffer
            # fp8 groups: only the outer owner has a main to save.
            replica = params_buffer.fp8 is not None and not group.outer_owned
            if params_buffer.fp8 is not None and group.outer_owned:
                weight = build_ckpt_weight(params_buffer, group.dtype)
            param_slice_info = {}
            # (nranks, rank) of the expert parallel group, (1, 0) without EP.
            ep_nranks, ep_rank = 1, 0
            if group.is_expert_param and hasattr(
                hcg, "get_expert_parallel_world_size"
            ):
                nranks = hcg.get_expert_parallel_world_size()
                if nranks > 1:
                    ep_nranks, ep_rank = nranks, hcg.get_expert_parallel_rank()
            for param in group.params:
                struct_names = static_to_struct.get(param.name)
                if not struct_names:
                    continue
                # Tied weights share one shard; only the first key carries optimizer state.
                ref = base[struct_names[0]]
                local_shape = tuple(ref.local_shape)
                global_shape = tuple(ref.global_shape)
                global_offset = tuple(ref.global_offset)
                if ep_nranks > 1 and global_shape == local_shape:
                    # Expert described as replicated: fold EP into axis 0 to keep keys distinct.
                    global_shape = (
                        local_shape[0] * ep_nranks,
                        *local_shape[1:],
                    )
                    global_offset = (
                        ep_rank * local_shape[0],
                        *(0 for _ in local_shape[1:]),
                    )
                shard = params_buffer.param_shard(param)
                if group.keep_whole:
                    self._whole_state_descs[param.name] = (
                        struct_names[0],
                        local_shape,
                        global_shape,
                        global_offset,
                        None if shard is None else shard[2],
                    )
                if shard is None or replica:
                    # Nothing of this param lives on this rank.
                    for struct_name in struct_names:
                        result.pop(struct_name, None)
                    continue
                begin, end, flattened_range = shard
                slice_info = (
                    begin,
                    end,
                    flattened_range,
                    local_shape,
                    global_shape,
                    global_offset,
                )
                param_slice_info[struct_names[0]] = slice_info
                self.model_checkpoint_keys.update(struct_names)
                for struct_name in struct_names:
                    result[struct_name] = self._create_sharded_weight(
                        struct_name, weight, slice_info
                    )
            self._shard_descs[params_buffer.data_buffer.name] = param_slice_info
        return result

    def _model_description(self, *args, **kwargs):
        """The model's own description, with experts folded as in sharded_state_dict."""
        result = self._model_sharded_state_dict(*args, **kwargs)
        hcg = self.buffer_manager.hcg
        if not hasattr(hcg, "get_expert_parallel_world_size"):
            return result
        ep_nranks = hcg.get_expert_parallel_world_size()
        if ep_nranks <= 1:
            return result
        ep_rank = hcg.get_expert_parallel_rank()
        experts = {
            param.name
            for group in self.buffer_manager.buffer_groups
            if group.is_expert_param
            for param in group.params
        }
        for sharded_weight in result.values():
            local_shape = tuple(sharded_weight.local_shape)
            if (
                sharded_weight.local_tensor.name not in experts
                or tuple(sharded_weight.global_shape) != local_shape
            ):
                continue
            # Expert described as replicated: fold EP into axis 0 to keep keys distinct.
            sharded_weight.global_shape = (
                local_shape[0] * ep_nranks,
                *local_shape[1:],
            )
            sharded_weight.global_offset = (
                ep_rank * local_shape[0],
                *(0 for _ in local_shape[1:]),
            )
        return result

    def full(self, aoa_config=None, **kwargs):
        """Gather released params to CPU and run the model's own full; iterate once to the end or close()."""
        released = []
        try:
            for group in self.buffer_manager.buffer_groups:
                params = [p for p in group.params if not p._is_initialized()]
                if not params:
                    continue
                params_buffer = group.params_buffer
                weight = params_buffer.data_buffer
                if params_buffer.fp8 is not None:
                    weight = build_ckpt_weight(params_buffer, group.dtype)
                gathered = weight
                if params_buffer.is_sharded:
                    gathered = paddle.empty(
                        [params_buffer.total_buffer_size], dtype=weight.dtype
                    )
                    paddle.distributed.stream.all_gather(
                        gathered,
                        weight,
                        group=params_buffer.fsdp_group,
                        sync_op=True,
                        use_calc_stream=True,
                    )
                for param in params:
                    offset = params_buffer.param_offsets[param.name]
                    value = gathered._slice(offset, offset + param._numel())
                    value = value.reshape(param.shape).cpu()
                    released.append((param, param.shape))
                    value._share_buffer_to(param)
                del gathered, weight
            self.model.sharded_state_dict = self._model_description
            yield from self._model_full(aoa_config, **kwargs)
        finally:
            self.model.sharded_state_dict = self.sharded_state_dict
            for param, shape in released:
                stop_gradient = param.stop_gradient
                param._clear_data()
                param.stop_gradient = stop_gradient
                param.get_tensor()._set_dims(shape)

    def bind_decay_param_fun(self, optimizer, buffer_groups=None):
        """Answer ``apply_decay_param_fun`` for the fused buffers.

        The callback matches model param names, so every ``fuse_params_*`` name
        would answer False and weight decay would be dropped silently.
        ``buffer_groups`` limits the check to the buffers ``optimizer`` steps
        (default: all of them).
        """
        fun = getattr(optimizer, "_apply_decay_param_fun", None)
        if fun is None or getattr(optimizer, "_fsdp_decay_fun_bound", False):
            return
        if buffer_groups is None:
            buffer_groups = self.buffer_manager.buffer_groups
        buffer_decay = {}
        for group in buffer_groups:
            buffer_name = group.params_buffer.data_buffer.name
            decayed, exempt = [], []
            for param in group.params:
                (decayed if fun(param.name) else exempt).append(param.name)
            if decayed and exempt:
                # A fused update can only honor one decay answer per buffer.
                raise ValueError(
                    f"FSDP: fused buffer {buffer_name} mixes params with and "
                    "without weight decay; pass the optimizer to "
                    "fully_shard(optimizer=...), or mark the exempt ones with "
                    "`param.no_weight_decay = True` before fully_shard(). "
                    f"Decayed: {decayed}; exempt: {exempt}."
                )
            buffer_decay[buffer_name] = bool(decayed) and not group.no_decay

        def fsdp_apply_decay_param_fun(name):
            if name in buffer_decay:
                return buffer_decay[name]
            return fun(name)

        optimizer._apply_decay_param_fun = fsdp_apply_decay_param_fun
        optimizer._fsdp_decay_fun_bound = True

    def owns_optimizer_params(self, optimizer):
        """Whether ``optimizer`` steps on the fused buffers of this context."""
        # It still holds the model params; the fused buffers are substituted inside ``step``.
        managed = self.buffer_manager.param_to_buffer_id
        for param in optimizer._parameter_list:
            if getattr(param, "name", None) in managed:
                return True
        return False

    def _bind_mixed_routes(self, optimizer):
        # Route each fused buffer to the sub owning its params.
        inner = optimizer
        while hasattr(inner, "_inner_opt"):
            inner = inner._inner_opt
        route = getattr(inner, "_route", None)
        if getattr(inner, "_sub_opts", None) is None or route is None:
            return False
        for group in self.buffer_manager.buffer_groups:
            name = group.params_buffer.data_buffer.name
            if name not in route and group.params[0].name in route:
                route[name] = route[group.params[0].name]
        return True

    def bind_optimizer(self, optimizer):
        if getattr(optimizer, "_fsdp_state_dict_ctx", None) is self:
            return
        self._bind_mixed_routes(optimizer)
        info_map = getattr(optimizer, "_muon_param_info_map", None)
        if info_map is not None:
            from paddle.optimizer.muon import MuonParamInfo

            for group in self.buffer_manager.buffer_groups:
                if group.hyperball_sharded:
                    info_map[group.params_buffer.data_buffer.name] = (
                        MuonParamInfo(use_muon=False, use_hyperball=True)
                    )
        optimizer.sharded_state_dict = lambda model_sharded_state_dict=None: (
            self.optimizer_sharded_state_dict(optimizer)
        )
        optimizer.init_state_for_load = lambda *args, **kwargs: (
            self.init_optimizer_state(optimizer)
        )
        optimizer._fsdp_state_dict_ctx = self

    def init_optimizer_state(self, optimizer):
        from paddle.optimizer.muon import Muon

        self._next_step_prefetch_gid = None
        inner = optimizer
        while hasattr(inner, "_inner_opt"):
            inner = inner._inner_opt
        # Muon and mixed subs that keep whole matrices step whole params.
        keeps_whole = isinstance(inner, Muon) or self._bind_mixed_routes(inner)
        parameter_list = [
            group.params_buffer.data_buffer
            for group in self.buffer_manager.buffer_groups
            if not group.params_buffer.data_buffer.stop_gradient
            and not (keeps_whole and group.keep_whole)
        ]
        optimizer._create_accumulators(
            paddle.base.framework.default_main_program().global_block(),
            parameter_list,
        )
        if keeps_whole:
            self._init_whole_optimizer_state(optimizer)

    @paddle.autograd.no_grad()
    def _init_whole_optimizer_state(self, optimizer):
        block = paddle.base.framework.default_main_program().global_block()
        my_rank = paddle.distributed.get_rank()
        for group in self.buffer_manager.buffer_groups:
            if not group.keep_whole or group.grads_buffer is None:
                continue
            if not group.outer_owned:
                continue
            params_buffer = group.params_buffer
            if group.whole_shard_numel is not None:
                for param in group.params:
                    if not param.trainable:
                        continue
                    if (
                        self._bind_whole_shard_view(param, params_buffer)
                        is None
                    ):
                        continue
                    optimizer._create_accumulators(block, [param])
                    self._unbind_whole_shard_view(param, group)
                continue
            owner = group.whole_owner_rank
            if owner is not None and group.fsdp_group.ranks[owner] != my_rank:
                continue
            for param in group.params:
                if not param.trainable:
                    continue
                if param._is_initialized():
                    optimizer._create_accumulators(block, [param])
                    continue
                shape = param.shape
                scratch = paddle.zeros(shape, dtype=param.dtype)
                param.get_tensor()._share_data_with(scratch.get_tensor())
                optimizer._create_accumulators(block, [param])
                stop_gradient = param.stop_gradient
                param._clear_data()
                param.stop_gradient = stop_gradient
                param.get_tensor()._set_dims(shape)

    # Run view_shape on CPU backend when tensor is pinned.
    def _whole_state_sharded_weight(self, key, tensor, desc):
        with flag_guard("FLAGS_pinned_memory_as_cpu_backend", True):
            _, local_shape, global_shape, global_offset, flattened_range = desc
            numel = int(tensor.numel())
            if numel == int(np.prod(local_shape)):
                return ShardedWeight(
                    key=key,
                    local_tensor=paddle._C_ops.view_shape(
                        tensor, list(local_shape)
                    ),
                    local_shape=local_shape,
                    global_shape=global_shape,
                    global_offset=global_offset,
                )
            if numel == 1:
                return ShardedWeight(
                    key=key,
                    local_tensor=tensor,
                    local_shape=(1,),
                    global_shape=(1,),
                    global_offset=(0,),
                )
            if (
                flattened_range is not None
                and numel == flattened_range.stop - flattened_range.start
            ):
                return ShardedWeight(
                    key=key,
                    local_tensor=paddle._C_ops.view_shape(tensor, [numel]),
                    local_shape=local_shape,
                    global_shape=global_shape,
                    global_offset=global_offset,
                    is_flattened=True,
                    flattened_range=flattened_range,
                )
            raise ValueError(
                f"FSDP cannot map keep-whole optimizer state '{key}'."
            )

    def all_gather_params(self):
        for group in self.buffer_manager.buffer_groups:
            self.comm_manager.all_gather_params(group.params)

    @contextlib.contextmanager
    def unshard_params(self, params):
        """Bind the full (unsharded) storage of ``params`` outside forward/backward.
        For per-step work that needs real weight values between optimizer
        steps, e.g. offline fp8 quantization of MoE expert weights, where
        params are otherwise storage-less shells. Gathers synchronously
        without prefetching other units, and on exit reshards the params and
        frees the gathered buffers it allocated, so the double-buffer state
        seen by the next forward is unchanged. Attributes stashed on the param
        objects inside the block (e.g. fp8 caches) survive the reshard.
        Params not managed by FSDP are ignored.
        """
        cm = self.comm_manager
        bm = self.buffer_manager
        params = [p for p in params if p.name in bm.param_to_buffer_id]
        gids = {bm.param_to_buffer_id[p.name] for p in params}
        if any(bm.buffer_groups[g].params_buffer.fp8 is not None for g in gids):
            raise RuntimeError("unshard_params: fp8 groups have no bf16 weight")
        was_freed = {
            gid
            for gid in gids
            if bm.buffer_groups[gid].params_buffer.status == BufferState.FREED
        }
        enable_overlap = cm.enable_overlap
        cm.enable_overlap = False
        try:
            with paddle.no_grad():
                cm.all_gather_params(params)
        finally:
            cm.enable_overlap = enable_overlap
        try:
            yield
        finally:
            cm.shard_params(params)
            for gid in was_freed:
                group = bm.buffer_groups[gid]
                params_buffer = group.params_buffer
                if params_buffer.status != BufferState.FREED:
                    if cm._keeps_non_unit_gathered(group):
                        # shard_params left these bound; unbind before freeing,
                        # and let the next forward gather them again.
                        cm._non_unit_ready = False
                        for param in group.params:
                            stop_gradient = param.stop_gradient
                            _shape = param.shape
                            param._clear_data()
                            param.stop_gradient = stop_gradient
                            param.get_tensor()._set_dims(_shape)
                    cm._free_params_buffer(params_buffer)

    def owns_checkpoint_master(self, name):
        return name in self._shard_descs or name in self._whole_state_descs

    def optimizer_sharded_state_dict(self, optimizer):
        """Split the state keyed by ``fuse_params_<gid>`` into per-param flattened shards."""
        sharded, _ = self.split_optimizer_state_dict(optimizer)
        return sharded

    def split_optimizer_state_dict(self, optimizer):
        """Return FSDP checkpoint shards and the remaining raw optimizer state."""
        if not self._shard_descs:
            self.sharded_state_dict()

        inner = optimizer
        while hasattr(inner, "_inner_opt"):
            inner = inner._inner_opt
        # Keep the raw value: Adadelta's acc names start with '_' themselves.
        # A mixed optimizer declares no accumulators; its subs do.
        opts = getattr(inner, "_sub_opts", None) or [inner]
        tags = sorted(
            {
                getattr(cls, attr)
                for opt in opts
                for cls in type(opt).__mro__
                for attr in vars(cls)
                if attr.endswith("_str")
                and "_acc" in attr
                and isinstance(getattr(cls, attr), str)
            },
            key=len,
            reverse=True,
        )
        _master_weight_suffix = re.compile(r"^(.*)_fp32_master_\d+$")
        # ``_add_accumulator`` prefixes the accumulator with the name of the
        # optimizer that creates it: each sub of a mixed optimizer uses its own.
        opt_names = sorted(
            {getattr(opt, "_name", None) for opt in [inner, *opts]}
            - {None, ""},
            key=len,
            reverse=True,
        )

        def _split_optimizer_state_name(vname):
            """``fuse_params_0_fp32_master_0_moment1_3`` -> ``("fuse_params_0", "moment1_0")``."""
            for tag in tags:
                marker = "_" + tag + "_"
                idx = vname.rfind(marker)
                if idx < 0:
                    continue
                if not vname[idx + len(marker) :].isdigit():
                    continue
                base = vname[:idx]
                for opt_name in opt_names:
                    if base.endswith("_" + opt_name):
                        base = base[: -len(opt_name) - 1]
                        break
                matched = _master_weight_suffix.match(base)
                if matched:
                    base = matched.group(1)
                return base, f"{tag.lstrip('_')}_0"
            return None, None

        def _replicated_scalar(key, tensor):
            return ShardedWeight(
                key=key,
                local_tensor=tensor,
                local_shape=tuple(tensor.shape),
                global_shape=tuple(tensor.shape),
                global_offset=tuple(0 for _ in tensor.shape),
            )

        state_dict = dict(optimizer.state_dict())
        master_weights = state_dict.pop("master_weights", None)

        # A Stage1 parameter can share a prefix with a fused buffer.
        stage1_names = set()
        if getattr(inner, "_fsdp_module_context", None) is self:
            stage1_names = {p.name for p in inner._parameter_list}
        fused_prefixes = tuple(name + "_" for name in self._shard_descs)
        remaining = {}
        sharded_state = {}
        for vname, tensor in state_dict.items():
            base_name, tag = _split_optimizer_state_name(vname)
            if base_name not in self._shard_descs:
                desc = self._whole_state_descs.get(base_name)
                if desc is None:
                    if base_name not in stage1_names and vname.startswith(
                        fused_prefixes
                    ):
                        raise NotImplementedError(
                            f"Cannot identify fused optimizer state {vname!r}."
                        )
                    remaining[vname] = tensor
                    continue
                key = f"{desc[0]}.{tag}"
                sharded_state[key] = self._whole_state_sharded_weight(
                    key, tensor, desc
                )
                continue
            param_slice_info = self._shard_descs[base_name]
            if int(tensor.numel()) == 1:
                for struct_name in param_slice_info:
                    key = f"{struct_name}.{tag}"
                    sharded_state[key] = _replicated_scalar(key, tensor)
            else:
                for struct_name, slice_info in param_slice_info.items():
                    key = f"{struct_name}.{tag}"
                    sharded_state[key] = self._create_sharded_weight(
                        key, tensor, slice_info
                    )

        for group in self.buffer_manager.buffer_groups:
            if group.params_buffer.fp8 is None:
                continue
            main = group.params_buffer.data_buffer
            if main.dtype == group.dtype:  # no fp32 main, no master to save
                continue
            for struct_name, slice_info in self._shard_descs[main.name].items():
                key = f"{struct_name}.w_0"
                sharded_state[key] = self._create_sharded_weight(
                    key, main, slice_info
                )

        if master_weights is not None:
            remaining_masters = {}
            for base_name, tensor in master_weights.items():
                desc = self._whole_state_descs.get(base_name)
                if desc is not None:
                    key = f"{desc[0]}.w_0"
                    sharded_state[key] = self._whole_state_sharded_weight(
                        key, tensor, desc
                    )
                    continue
                param_slice_info = self._shard_descs.get(base_name)
                if param_slice_info is None:
                    remaining_masters[base_name] = tensor
                    continue
                for struct_name, slice_info in param_slice_info.items():
                    key = f"{struct_name}.w_0"
                    sharded_state[key] = self._create_sharded_weight(
                        key, tensor, slice_info
                    )

            remaining["master_weights"] = remaining_masters

        return sharded_state, remaining

    def set_grad_accum_steps(self, steps):
        steps = max(int(steps), 1)
        self.comm_manager.grad_accum_steps = steps
        for group in self.buffer_manager.buffer_groups:
            grads_buffer = group.grads_buffer
            if grads_buffer is None:
                continue
            grads_buffer.grad_accum_steps = steps
            grads_buffer.grad_scale = 1.0 / (grads_buffer.grad_div * steps)

    def set_grad_sum_scale(self, scale):
        """Normalize the next grads sync by ``scale`` instead of the mean.

        Each reduced grad becomes its sum over the reduce group and the
        accumulation steps (a cp-replicated grad counted once) times
        ``scale``, e.g. ``1 / num_tokens`` for a per-token loss whose token
        count is known only after backward. Applies to one step only.
        """
        self.comm_manager.grad_sum_scale = float(scale)

    def start_grad_sync(self):
        """Overlap final FSDP reductions with Stage1 after the last backward."""
        if self._grad_sync_task is not None:
            raise RuntimeError("Previous FSDP gradient sync is still pending")
        if self._grad_sync_stream is None:
            if not paddle.device.get_device().startswith("gpu"):
                return
            self._grad_sync_stream = paddle.device.Stream()
        grads = (
            group.grads_buffer.data_buffer
            for group in self.buffer_manager.buffer_groups
            if group.grads_buffer is not None
            and group.grads_buffer.data_buffer is not None
        )
        self._grad_sync_task = run_on_stream(
            self._grad_sync_stream, grads, self.comm_manager.reduce_grads
        )

    def comm_sync_and_reset_status(self):
        # The step must not overwrite buffers still being broadcast.
        self.comm_manager.wait_outer_params()
        task = self._grad_sync_task
        self.comm_manager.finish_grads_sync(task)
        self._grad_sync_task = None
        self.comm_manager.reset_params_buffer_status()
        self.comm_manager.need_zero_grads = True
        self.comm_manager.mark_outer_stale()
        # Reset main_grad for all trainable parameters
        params = getattr(self, "_cached_model_params", None)
        if params is None:
            params = self.model.parameters()
        for param in params:
            if param.trainable:
                param.main_grad = None
        # The task's event already orders the optimizer after the comm stream.
        if task is None:
            paddle.device.synchronize()

    @staticmethod
    def _p2p_gather_full(ops, group, shard):
        """Queue receives directly into the owner's full buffer."""
        dist = paddle.distributed
        pg, owner = group.fsdp_group, group.whole_owner_rank
        if pg.rank != owner:
            ops.append(dist.P2POp(dist.isend, shard, pg.ranks[owner], pg))
            return None

        width = shard.shape[0]
        full = paddle.empty([width * pg.nranks], dtype=shard.dtype)
        for i, peer in enumerate(pg.ranks):
            piece = _view_slice(full, i * width, (i + 1) * width)
            if i == owner:
                paddle.assign(shard, piece)
            else:
                ops.append(dist.P2POp(dist.irecv, piece, peer, pg))
        return full

    @staticmethod
    def _p2p_scatter_full(ops, group):
        """Queue the owner's updated weights for each rank's shard."""
        dist = paddle.distributed
        pg, owner = group.fsdp_group, group.whole_owner_rank
        shard = group.params_buffer.data_buffer
        if pg.rank != owner:
            ops.append(dist.P2POp(dist.irecv, shard, pg.ranks[owner], pg))
            return

        width = shard.shape[0]
        full = group._whole_param_full
        for i, peer in enumerate(pg.ranks):
            piece = _view_slice(full, i * width, (i + 1) * width)
            if i == owner:
                paddle.assign(piece, shard)
            else:
                ops.append(dist.P2POp(dist.isend, piece, peer, pg))

    @staticmethod
    def _run_p2p_batches(batches):
        # Coalescing is per process group. Keep the same order across ranks.
        for gid in sorted(batches):
            for task in paddle.distributed.batch_isend_irecv(batches[gid]):
                task.wait()

    def _clip_slice_param(self, param, group):
        """``param`` itself, or a stand-in when this rank's copy must not count.

        A replicated grads buffer is counted in the global norm by fsdp rank
        0 only, an HSDP one by outer rank 0 only (see ``_set_clip_attrs``).
        The flag goes on a stand-in, not on the model param, which other
        code reads."""
        grads_buffer = group.grads_buffer
        if not group.outer_replica and (
            grads_buffer.is_sharded
            or group.whole_owner_rank is not None
            or group.fsdp_group.nranks <= 1
            or paddle.distributed.get_rank(group.fsdp_group) == 0
        ):
            return param
        cache = self._clip_slice_params
        stand_in = cache.get(param.name)
        if stand_in is None:
            stand_in = EagerParamBase(shape=[1], dtype=param.dtype)
            stand_in.name = param.name
            copy_param_attrs(param, stand_in)
            stand_in.is_firstly_shared = False
            cache[param.name] = stand_in
        return stand_in

    def _append_cached_clip_grads(self, group, out):
        # The local shard layout is fixed at fusion time. Only the backing
        # storage can change across steps. Keep the original parameter for
        # the trainability check even when clipping uses a stand-in.
        grads = group.grads_buffer
        if grads.data_buffer is None or getattr(grads, "_data_released", False):
            return
        if grads._clip_specs is None:
            specs = []
            for param in group.params:
                shard = grads.param_shard(param)
                if shard is not None:
                    lo, hi, _ = shard
                    specs.append(
                        (param, self._clip_slice_param(param, group), lo, hi)
                    )
            grads._clip_specs = specs
        if not grads._clip_specs:
            return

        data = grads.data_buffer
        key = (id(data), data.data_ptr())
        if grads._clip_views is None or grads._clip_views[0] != key:
            views = [
                (param, (clip_param, _view_slice(data, lo, hi)))
                for param, clip_param, lo, hi in grads._clip_specs
            ]
            grads._clip_views = (key, views)
        for param, pair in grads._clip_views[1]:
            if param.trainable:
                out.append(pair)

    @paddle.autograd.no_grad()
    def clip_params_grads(self):
        """Per-param ``(param, grad)`` of every fused (non keep_whole) grads buffer.

        The grad is this rank's slice of the param inside the fused grads buffer
        (a view, so an in-place scale reaches the buffer the optimizer steps on).
        It gives a clipper that groups params by name the same input as the
        stage1 sharding optimizer, whose slice params keep the param names.
        Call after ``comm_sync_and_reset_status``; keep_whole params come from
        ``whole_params_grads``."""
        cache = getattr(self.buffer_manager, "is_full_model", False)
        out = []
        for group in self.buffer_manager.buffer_groups:
            if group.keep_whole or group.grads_buffer is None:
                continue
            if group.params_buffer.data_buffer.stop_gradient:
                continue
            if cache:
                self._append_cached_clip_grads(group, out)
                continue
            grads_buffer = group.grads_buffer
            for param in group.params:
                if not param.trainable:
                    continue
                shard = grads_buffer.param_shard(param)
                if shard is None:
                    continue
                lo, hi, _ = shard
                grad = _view_slice(grads_buffer.data_buffer, lo, hi)
                out.append((self._clip_slice_param(param, group), grad))
        return out

    @paddle.autograd.no_grad()
    def whole_params_grads(self):
        batches = defaultdict(list)
        out = []
        for group in self.buffer_manager.buffer_groups:
            if not group.keep_whole or group.grads_buffer is None:
                continue
            if not group.outer_owned:
                continue
            if group.whole_shard_numel is not None:
                out.extend(self._whole_sharded_params_grads(group))
                continue
            owner = group.whole_owner_rank
            params_buffer = group.params_buffer
            param_full = params_buffer.data_buffer
            grad_full = group.grads_buffer.data_buffer
            if params_buffer.is_sharded and owner is not None:
                ops = batches[group.fsdp_group.id]
                param_full = self._p2p_gather_full(ops, group, param_full)
                grad_full = self._p2p_gather_full(ops, group, grad_full)
                group._whole_param_full = param_full
            if owner is not None and group.fsdp_group.rank != owner:
                continue
            # Bind views now; the optimizer reads them after the batches finish.
            for param in group.params:
                if not param.trainable:
                    continue
                offset = params_buffer.param_offsets[param.name]
                numel = param._numel()
                view = _view_slice(param_full, offset, offset + numel)
                view.get_tensor()._set_dims(param.shape)
                param.get_tensor()._share_data_with(view.get_tensor())
                grad = _view_slice(grad_full, offset, offset + numel)
                grad.get_tensor()._set_dims(param.shape)
                out.append((param, grad))
        self._run_p2p_batches(batches)
        return out

    @staticmethod
    def _unbind_whole_shard_view(param, group):
        # Back to a storage-less param-dtype shell of the full shape.
        full = param._whole_full_shape
        if group.params_buffer.fp8 is not None:
            share_scratch(param, group.dtype)
        param._clear_data()
        param.get_tensor()._set_dims(full)
        param.original_shape = list(full)

    def _bind_whole_shard_view(self, param, params_buffer):
        offset = params_buffer.param_offsets[param.name]
        begin = max(offset, params_buffer.shard_start)
        end = min(offset + param._whole_full_numel, params_buffer.shard_end)
        if end <= begin:
            return None
        m, n = param._whole_matrix_shape
        mnumel = m * n
        n_local = (end - begin) // mnumel
        span = n_local * mnumel
        dims = [n_local, m, n]
        lo = begin - params_buffer.shard_start
        view = _view_slice(params_buffer.data_buffer, lo, lo + span)
        view.get_tensor()._set_dims(dims)
        param.get_tensor()._share_data_with(view.get_tensor())
        param.original_shape = dims
        return begin, span, dims

    def _whole_sharded_params_grads(self, group):
        out = []
        params_buffer = group.params_buffer
        grads_buffer = group.grads_buffer
        for param in group.params:
            if not param.trainable:
                continue
            bound = self._bind_whole_shard_view(param, params_buffer)
            if bound is None:
                continue
            begin, span, dims = bound
            gbegin = (
                begin - grads_buffer.shard_start
                if grads_buffer.is_sharded
                else begin
            )
            grad = _view_slice(grads_buffer.data_buffer, gbegin, gbegin + span)
            grad.get_tensor()._set_dims(dims)
            out.append((param, grad))
        return out

    @paddle.autograd.no_grad()
    def broadcast_whole_params(self):
        batches = defaultdict(list)
        sharded = []
        for group in self.buffer_manager.buffer_groups:
            if not group.outer_owned:
                continue
            if group.whole_shard_numel is not None:
                for param in group.params:
                    if getattr(param, "_whole_full_shape", None) is not None:
                        self._unbind_whole_shard_view(param, group)
                continue
            if not group.keep_whole or group.whole_owner_rank is None:
                continue
            if group.params_buffer.is_sharded:
                self._p2p_scatter_full(batches[group.fsdp_group.id], group)
                sharded.append(group)
                continue
            paddle.distributed.broadcast(
                group.params_buffer.data_buffer,
                src=group.fsdp_group.ranks[group.whole_owner_rank],
                group=group.fsdp_group,
                sync_op=True,
            )
        self._run_p2p_batches(batches)
        for group in sharded:
            group._whole_param_full = None
            for param in group.params:
                stop_gradient = param.stop_gradient
                shape = param.shape
                param._clear_data()
                param.stop_gradient = stop_gradient
                param.get_tensor()._set_dims(shape)

        # Only prefetch after the optimizer has queued its updates and returns.
        # Never keep a gathered copy across callbacks or checkpointing.
        self._next_step_prefetch_gid = self.buffer_manager.step_prefetch_gid

    def prefetch_step_params(self):
        """Start the opted-in non-unit gather before training input preparation."""
        gid = self._next_step_prefetch_gid
        if gid is None:
            return
        self._next_step_prefetch_gid = None
        cm = self.comm_manager
        buf = self.buffer_manager.buffer_groups[gid].params_buffer
        if (
            cm.enable_overlap
            and cm.keep_non_unit_gathered
            and cm.grad_accum_steps == 1
            and not cm._non_unit_ready
            and self._grad_sync_task is None
            and not cm.outer_params_stale
            and buf.status == BufferState.FREED
        ):
            # The ordinary non-unit gather waits on this task and binds the
            # parameter views. Other non-unit buckets are still outstanding.
            with paddle.no_grad():
                cm._issue_async_gather(gid)

    @paddle.autograd.no_grad()
    def _bind_expert_main_grads(self, params):
        self.comm_manager._maybe_zero_grads()
        for param in params:
            if not param.trainable:
                continue
            if not getattr(param, "is_moe_param", False):
                continue
            if not hasattr(param, "get_main_grad"):
                continue
            buf = getattr(param, "_fusion_buffer", None)
            if buf is not None and buf.is_sharded:
                continue
            param._fusion_buffer.rebind_main_grad(param)

    def _register_grad_hook_once(self, param):
        param.main_grad = None
        if not hasattr(param, "get_main_grad"):
            return
        if getattr(param, "_fsdp_grad_hooked", False):
            return
        param._fsdp_grad_hooked = True
        comm_manager = self.comm_manager
        # Resolve the group once: the hook runs for every parameter on every
        # backward, and a param without a buffer (a fused kernel's stand-in,
        # or one never gathered) has nothing to account for.
        param_name = getattr(param, "name", None)
        gid = comm_manager.buffer_manager.param_to_buffer_id.get(param_name)

        @paddle.autograd.no_grad()
        def comm_hook(grad):
            comm_manager._maybe_zero_grads()
            if gid is not None:
                pending = comm_manager._bwd_pending.get(gid)
                if pending is not None:
                    pending.discard(param_name)
            comm_manager._ensure_grads_writable(param)
            # A fused kernel may compute this parameter's gradient in fp32 and
            # stash it here. Autograd casts whatever it returns down to the
            # parameter dtype (bf16) before delivering it, and that rounding is
            # visible as a training-trajectory divergence against non-FSDP runs
            # which accumulate the fp32 tensor directly. The grads buffer is
            # fp32, so preferring the stashed tensor keeps the accumulation
            # lossless. The gradient still has to travel through autograd for
            # this hook to fire at all, hence the out-of-band hand-off.
            fp32_grad = getattr(param, "_fused_kernel_fp32_grad", None)
            if fp32_grad is not None:
                param._fused_kernel_fp32_grad = None
                # A list when several fused calls (main + MTP heads) fed the
                # param: add one by one, in backward order, so the fp32
                # rounding matches the non-FSDP per-call main_grad.add_.
                if not isinstance(fp32_grad, (list, tuple)):
                    fp32_grad = [fp32_grad]
                param.get_main_grad(fp32_grad[0].shape)
                for g in fp32_grad:
                    param.main_grad.add_(g)
                if grad is not None and grad._is_initialized():
                    grad._clear_data()
            elif grad is not None and grad._is_initialized():
                # Share mem with grads_tmp_buffer
                param.get_main_grad(grad.shape)
                param.main_grad.add_(grad)
                grad._clear_data()
            comm_manager.shard_params([param], is_backward=True)
            comm_manager.reduce_scatter_grads(param)

        param._register_grad_hook(comm_hook)

    def register_tensor_fusion_hooks(self, model):
        cache = getattr(self.buffer_manager, "is_full_model", False)
        # Cache membership only. Every hook must still process all FP8 groups
        # in the original order, including layers skipped after a load.
        if cache:
            fp8_groups = tuple(
                g
                for g in self.buffer_manager.buffer_groups
                if g.params_buffer.fp8 is not None
            )

        def _pre_forward_hook(sublayers, recursive, plan):
            comm_manager = self.comm_manager

            @paddle.autograd.no_grad()
            def all_gather_comm(*_):
                # Before FP8 quantizes the shards.
                comm_manager.sync_outer_params()
                groups = (
                    fp8_groups if cache else self.buffer_manager.buffer_groups
                )
                for group in groups:
                    if group.params_buffer.fp8 is not None:
                        group.params_buffer.wait_outer()
                        sync_ckpt_weight_to_main(group.params_buffer)
                        quantize_fp8_shard(group.params_buffer)
                params = (
                    plan.params
                    if plan is not None
                    else sublayers.parameters(include_sublayers=recursive)
                )
                # Leave the user's auto_cast once per unit, so _view_slice
                # skips its per-param guard on this hot path.
                with paddle.amp.auto_cast(enable=False):
                    comm_manager.all_gather_params(
                        plan if plan is not None else params
                    )
                    if plan is not None:
                        comm_manager._bind_cached_expert_grads(
                            plan.forward_experts
                        )
                    else:
                        self._bind_expert_main_grads(params)

            return all_gather_comm

        def _post_forward_hook(sublayers, recursive, plan):
            comm_manager = self.comm_manager
            own_param_names = {
                param.name
                for param in sublayers.parameters(include_sublayers=recursive)
            }
            last_unit = comm_manager._last_unit_id
            bm = self.buffer_manager
            at_boundary = last_unit is not None and any(
                bm.buffer_groups[bm.param_to_buffer_id[name]].fsdp_unit_id
                == last_unit
                for name in own_param_names
            )

            @paddle.autograd.no_grad()
            def shard_comm(layer, inputs, outputs):
                params = (
                    plan.params
                    if plan is not None
                    else sublayers.parameters(include_sublayers=recursive)
                )
                exposed = _find_exposed_param_names(outputs, own_param_names)
                if exposed:
                    # The layer handed these parameters to a downstream
                    # consumer (fused linear + cross-entropy LM head), which
                    # has not read them yet. Clearing the gathered data here
                    # would corrupt that read, so leave them gathered; the
                    # per-parameter grad hook shards each one again as soon as
                    # its gradient has been reduced.
                    params = [p for p in params if p.name not in exposed]
                comm_manager.shard_params(params)
                if at_boundary:
                    comm_manager.release_oldest_ready_unit()

            return shard_comm

        model_params = model.parameters()
        if cache:
            # Trainability can change between steps. Check it at reset time.
            self._cached_model_params = tuple(model_params)
            self.comm_manager._cached_sharded_params = tuple(
                _sharded_grad_params(model_params)
            )
        for param in model_params:
            if param.trainable:
                self._register_grad_hook_once(param)
        experts = (
            _expert_grad_params(model_params, sharded=False) if cache else None
        )

        @paddle.autograd.no_grad()
        def _bind_experts_pre_forward(layer, inputs):
            if cache:
                self.comm_manager._bind_cached_expert_grads(experts)
            else:
                self._bind_expert_main_grads(model.parameters())

        model.register_forward_pre_hook(_bind_experts_pre_forward)

        def _register_recursive(layer):
            is_unit = self.buffer_manager.is_fsdp_unit(layer)

            if is_unit or layer.parameters(include_sublayers=False):
                plan = None
                if cache:
                    plan = _LayerGatherPlan(
                        layer.parameters(include_sublayers=is_unit),
                        self.buffer_manager,
                    )
                layer.register_forward_pre_hook(
                    _pre_forward_hook(layer, is_unit, plan)
                )
                layer.register_forward_post_hook(
                    _post_forward_hook(layer, is_unit, plan)
                )
                self._register_fusion_layer_hooks(
                    layer, recursive=is_unit, plan=plan
                )
            if is_unit:
                return

            for child in layer.children():
                _register_recursive(child)

        _register_recursive(model)

    def _register_fusion_layer_hooks(self, layer, recursive=False, plan=None):
        own_param_names = {
            param.name
            for param in layer.parameters(include_sublayers=recursive)
        }

        def _forward_post_hook(layer, inputs, outputs):
            exposed = _find_exposed_param_names(outputs, own_param_names)

            if isinstance(outputs, dict):
                # Route every hookable value through ONE identity PyLayer, as
                # the tuple branch does. With a PyLayer per value, the first
                # value whose gradient arrives (e.g. an entry a later layer
                # passes through untouched) all-gathers this unit early, and
                # _release_params_after_unit then frees later units whose
                # recompute backward has not run yet.
                keys = [
                    key
                    for key, value in outputs.items()
                    if isinstance(value, paddle.Tensor)
                    and not value.stop_gradient
                    and value.name not in exposed
                ]
                if not keys:
                    return outputs
                hooked = FusionBackwardHook.apply(
                    *[outputs[key] for key in keys],
                    layer=layer,
                    comm_manager=self.comm_manager,
                    recursive=recursive,
                    plan=plan,
                )
                if not isinstance(hooked, (tuple, list)):
                    hooked = (hooked,)
                for key, value in zip(keys, hooked):
                    outputs[key] = value
                return outputs
            elif isinstance(outputs, tuple):
                # Exposed parameters are leaf vars that require grad, which the
                # identity PyLayer below cannot return. Route the remaining
                # outputs through the hook -- they still anchor the backward
                # all_gather -- and splice the parameters back untouched.
                keep = [
                    i
                    for i, value in enumerate(outputs)
                    if not (
                        isinstance(value, paddle.Tensor)
                        and value.name in exposed
                    )
                ]
                if not keep:
                    return outputs
                hooked = FusionBackwardHook.apply(
                    *[outputs[i] for i in keep],
                    layer=layer,
                    comm_manager=self.comm_manager,
                    recursive=recursive,
                    plan=plan,
                )
                if not isinstance(hooked, tuple):
                    hooked = (hooked,)
                result = list(outputs)
                for pos, value in zip(keep, hooked):
                    result[pos] = value
                return tuple(result)
            elif isinstance(outputs, paddle.Tensor) and outputs.name in exposed:
                return outputs
            else:
                return FusionBackwardHook.apply(
                    outputs,
                    layer=layer,
                    comm_manager=self.comm_manager,
                    recursive=recursive,
                    plan=plan,
                )

        def _forward_pre_hook(layer, inputs):
            return FusionForwardHook.apply(
                *inputs,
                layer=layer,
                comm_manager=self.comm_manager,
                recursive=recursive,
                plan=plan,
            )

        layer.register_forward_post_hook(_forward_post_hook)

        # Register an additional hook for tie_weights shard_params
        for param in layer.parameters(include_sublayers=False):
            if param.name == self.comm_manager.buffer_manager.tie_param_name:
                layer.register_forward_pre_hook(_forward_pre_hook)
