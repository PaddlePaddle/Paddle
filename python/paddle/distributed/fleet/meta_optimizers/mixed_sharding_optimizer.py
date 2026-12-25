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

"""
MixedShardingOptimizer: sharding shell for a ``MixedInnerOptimizer``
====================================================================

A sibling of ``MuonShardingOptimizer`` (Sharding Stage1 V3, hybrid tensor-wise
+ element-wise) for a heterogeneous inner optimizer. The communication /
partition / overlap machinery is the same; the differences are confined to the
optimizer contract:

  - The inner optimizer must be a ``MixedInnerOptimizer`` (N per-group
    ``InnerOptimizer`` subs, each with its own fixed hyperparameters).
  - Sharding per parameter is decided ONLY by ``inner.keep_whole_of(name)``,
    i.e. by the ``keep_whole`` class attribute of the optimizer that owns the
    parameter -- it follows from the update math and is NOT configurable in
    yaml:
      keep_whole=True  -> whole tensor on one owner rank (V1, REDUCE+broadcast);
      keep_whole=False -> element-wise split via FusedCommBuffer (V2,
                          reduce_scatter + all_gather).
  - ``set_state_dict`` / ``sharded_state_dict`` read the state suffixes from
    ``inner.optimizer_state_layout()`` instead of hard-coded AdamW names, so a
    custom optimizer's state layout is checkpointed without editing this file.

Parameters are grouped by their ``color`` attribute (custom comm group), as in
MuonShardingOptimizer, and ``sharding_configs.machine_balanced_2d_partition``
selects the same machine-balanced owner assignment for the V1 params.
"""

import math
import os
import socket
import warnings
from collections import defaultdict
from functools import reduce as functools_reduce

import numpy as np

import paddle
from paddle import framework
from paddle.base import core
from paddle.base.framework import EagerParamBase
from paddle.distributed import fleet
from paddle.distributed.communication.batch_isend_irecv import (
    _coalescing_manager,
)
from paddle.distributed.communication.reduce import (
    ReduceOp,
    is_avg_reduce_op_supported,
)
from paddle.distributed.fleet.utils import timer_helper as timer
from paddle.distributed.fleet.utils.log_util import logger
from paddle.distributed.fleet.utils.tensor_fusion_helper import (
    HOOK_ACTION,
    FusedCommBuffer,
    assign_group_by_size,
    copy_param_attrs,
    fused_all_gather,
)
from paddle.optimizer.mixed_inner_optimizer import MixedInnerOptimizer

from .sharding_event_hook import (
    SPAN_CLEAR_GRAD,
    SPAN_OPTIMIZER_STEP,
    SPAN_SYNC_2D_BCAST,
    get_sharding_event_hook,
    sharding_span,
)


def _sync_2d_bcast_payload(self, rank2params, comm_group):
    return {
        "nbytes": sum(
            int(np.prod(p.shape)) * core.size_of_dtype(p.dtype)
            for params in rank2params.values()
            for p in params
        )
    }


g_shard_bypass_dygraph_optimizer = int(
    os.environ.get("FLAGS_shard_bypass_dygraph_optimizer", 0)
)

# Crowding weights of the machine-balanced 2D partition, kept identical to
# MuonShardingOptimizer: CROWD_SELF_WEIGHT penalises the machine that just took
# an owner, CROWD_NEAR_WEIGHT (a quarter of it) its neighbours by 1 / d^2.
CROWD_SELF_WEIGHT = 1 << 20
CROWD_NEAR_WEIGHT = CROWD_SELF_WEIGHT // 4


def _is_trainable(param):
    return not param.stop_gradient


def unwrap_mixed_inner(optimizer):
    """Return the MixedInnerOptimizer under ``optimizer``, or None.

    With ``amp_master_grad`` the trainer wraps the inner optimizer in
    ``MixPrecisionOptimizer`` before it reaches the HPO. Walk the ``_inner_opt``
    chain through ``__dict__`` (wrappers forward attributes via ``__getattr__``).
    MixedInnerOptimizer itself never exposes ``_inner_opt``.
    """
    opt = optimizer
    while opt is not None:
        if isinstance(opt, MixedInnerOptimizer):
            return opt
        opt = vars(opt).get("_inner_opt")
    return None


def get_gpus_per_node():
    """
    Get the number of GPUs (processes) per node/machine.

    The group_call_opt communication assumes every machine hosts the same
    number of cards ("a trainer"). Instead of hard-coding 8, derive this from
    the launcher-provided ``PADDLE_LOCAL_SIZE`` env var (set to the per-node
    process count by ``paddle.distributed.launch``). Fall back to the visible
    CUDA device count when the env var is absent.

    Returns:
        int: number of GPUs per node.
    """
    local_size = os.getenv("PADDLE_LOCAL_SIZE")
    if local_size is not None and int(local_size) > 0:
        return int(local_size)
    device_count = paddle.device.cuda.device_count()
    assert device_count > 0, (
        "Cannot determine GPUs per node: PADDLE_LOCAL_SIZE is unset and "
        "paddle.device.cuda.device_count() returned 0."
    )
    return device_count


def get_same_card_rank(moe_sharding_group_ranks, rank, gpus_per_node):
    """
    Get the MoE sharding group rank within the same trainer as the specified rank.

    Args:
        moe_sharding_group_ranks (set): Set of ranks in the MoE sharding group
        rank (int): Current rank
        gpus_per_node (int): Number of GPUs (cards) per trainer/machine

    Returns:
        int: The rank within the same trainer that belongs to the MoE sharding group;
             returns -1 if not found
    """
    trainer = rank // gpus_per_node
    for i in range(trainer * gpus_per_node, (trainer + 1) * gpus_per_node):
        if i in moe_sharding_group_ranks:
            return i
    return -1


def get_trainer_ranks(rank, gpus_per_node):
    """
    Get the trainer ID and all ranks belonging to that trainer.

    In distributed training, every ``gpus_per_node`` GPUs form a "trainer".
    This function computes:
      1. The trainer number for the given rank.
      2. The range of all ranks within that same trainer.

    Args:
        rank (int): The global rank ID of the current process
        gpus_per_node (int): Number of GPUs (cards) per trainer/machine

    Returns:
        tuple:
            - train_id (int): The trainer index (0, 1, 2...)
            - Ranks iterable: All ranks in this trainer,
              e.g., if rank=10, gpus_per_node=8 returns (1, range(8, 16))

    Example:
        >>> get_trainer_ranks(5, 8)
        (0, range(0, 8))
        >>> get_trainer_ranks(12, 8)
        (1, range(8, 16))
    """
    trainer = rank // gpus_per_node
    return trainer, range(
        trainer * gpus_per_node, (trainer + 1) * gpus_per_node
    )


class MixedShardingOptimizer:
    """
    Hybrid sharding shell for a MixedInnerOptimizer:
    - keep_whole=True parameters: tensor-wise assignment to ranks (no cross-rank
      split). Gradient communication uses reduce; parameter sync uses broadcast.
    - keep_whole=False parameters: element-wise split across ranks (like V2).
      Gradient communication uses reduce-scatter; parameter sync uses all-gather.

    Parameters are grouped by `color` attribute to determine the communication
    group. Each color group has its own 2D parameter partition and communication.

    This avoids the expensive gather_varlen for optimizers that need the full
    matrix (Newton-Schulz, Hyperball's ||W||_F) while
    maintaining memory balance across ranks.
    """

    def __init__(self, optimizer, hcg=None):
        logger.info("init MixedShardingOptimizer")
        if isinstance(optimizer._parameter_list[0], dict):
            raise TypeError(
                "Do not support param_groups now, please set optimizer._parameter_list as a list of Parameter"
            )
        if not hasattr(optimizer, "_apply_optimize") or not callable(
            optimizer._apply_optimize
        ):
            raise ValueError(
                "the optimizer object should have _apply_optimize function"
            )

        self._inner_opt = optimizer
        # Get hcg from fleet if not provided
        if hcg is None:
            hcg = fleet.fleet._hcg
        self._hcg = hcg
        self._sharding_world_size = self._hcg.get_sharding_parallel_world_size()
        self._sharding_rank = self._hcg.get_sharding_parallel_rank()
        self._global_rank = paddle.distributed.get_rank()

        # Temporarily: TP is not supported in MixedShardingOptimizer.
        # User-facing configuration check -> raise, not assert (asserts are
        # stripped under `python -O`, which would silently let TP>1 through and
        # produce wrong results instead of failing).
        _tp_world_size = self._hcg.get_model_parallel_world_size()
        if _tp_world_size != 1:
            raise ValueError(
                "MixedShardingOptimizer does not support tensor parallelism "
                f"yet. Got tp_world_size={_tp_world_size}. Please set "
                "tensor_parallel_degree=1."
            )

        strategy = fleet.fleet._user_defined_strategy
        sharding_configs = strategy.hybrid_configs["sharding_configs"]

        self.tensor_fusion = sharding_configs.tensor_fusion
        self.accumulate_steps = sharding_configs.accumulate_steps
        self.comm_overlap = sharding_configs.comm_overlap
        self.comm_buffer_size_MB = sharding_configs.comm_buffer_size_MB
        self.machine_balanced_2d_partition = (
            sharding_configs.machine_balanced_2d_partition
        )
        self.use_reduce_avg = sharding_configs.use_reduce_avg
        self.enable_fuse_optimizer_states = (
            sharding_configs.enable_fuse_optimizer_states
        )
        self._gin_overlap = sharding_configs.gin_overlap
        # > 0: one fused all_gather per (group, dtype) batch of at most this
        # many MB after the step; <= 0: sync_params per bucket.
        self._param_allgather_fuse_mb = sharding_configs.param_allgather_fuse_mb
        # MB per owner of the 2D partition, independent of the gradient
        # bucket size comm_buffer_size_MB; None = comm_buffer_size_MB.
        self._owner_partition_mb = None
        if sharding_configs.muon_owner_partition_mb > 0:
            self._owner_partition_mb = sharding_configs.muon_owner_partition_mb
        if self._owner_partition_mb is not None and self._global_rank == 0:
            logger.info(
                f"[sharding] 2D owner partition uses "
                f"muon_owner_partition_mb={self._owner_partition_mb} MB "
                f"(gradient buckets stay {self.comm_buffer_size_MB} MB)"
            )

        self.use_group_call_opt = sharding_configs.comm_group_call_opt
        hcg = fleet.get_hybrid_communicate_group()
        ep_degree = (
            hcg.get_expert_parallel_world_size()
            if hasattr(hcg, "get_expert_parallel_world_size")
            else 1
        )
        moe_sharding_degree = hcg.get_moe_sharding_parallel_world_size()
        tp_degree = hcg.get_model_parallel_world_size()
        self._gpus_per_node = None
        if self.use_group_call_opt:
            self._gpus_per_node = get_gpus_per_node()
            if not (
                self._gpus_per_node > 1
                and ep_degree % self._gpus_per_node == 0
                and moe_sharding_degree > 1
                and tp_degree == 1
            ):
                raise ValueError(
                    f"comm_group_call_opt should be enabled when gpus_per_node > 1, "
                    f"ep_degree is a multiple of gpus_per_node ({self._gpus_per_node}) and "
                    f"moe_sharding_degree is larger than 1 and tp_degree is 1"
                )

            if self._hcg._moe_topo._parallel_names != [
                "moe_sharding",
                "pipe",
                "expert",
            ]:
                raise ValueError(
                    "trainer_same_card_comms rank layout assumes MoE topology order "
                    "['moe_sharding', 'pipe', 'expert'], but got "
                    f"{self._hcg._moe_topo._parallel_names}. Please set "
                    "hybrid_parallel_order so that moe_sharding precedes pipe, or "
                    "derive ranks from self._hcg._moe_topo.get_rank(...)."
                )

        if self.enable_fuse_optimizer_states:
            self._inner_opt.use_fusion_storage()

        if self.use_reduce_avg and (not is_avg_reduce_op_supported()):
            self.use_reduce_avg = False
            warnings.warn(
                "nccl reduce_avg requires paddle compiled with cuda and nccl>=2.10.0, "
                "please check compilation setups."
            )

        # The comm_group_call_opt path in reduce_gradients() reduces with
        # ReduceOp.AVG unconditionally and asserts every participating buffer
        # was built with use_reduce_avg=True. Reject the combination here
        # instead of failing deep inside the first backward pass.
        if self.use_group_call_opt and not self.use_reduce_avg:
            raise ValueError(
                "MixedShardingOptimizer: sharding comm_group_call_opt reduces "
                "with ReduceOp.AVG and therefore requires use_reduce_avg=True, "
                "but use_reduce_avg is False (either set explicitly, or "
                "auto-disabled above because nccl>=2.10.0 avg support is "
                "missing). Disable comm_group_call_opt or enable "
                "use_reduce_avg."
            )

        pp_overlap = strategy.hybrid_configs["pp_configs"].sharding_comm_overlap
        self.pp_overlap = pp_overlap
        if self.pp_overlap:
            raise ValueError(
                "MixedShardingOptimizer does not support PP overlap; please "
                "set pp_configs.sharding_comm_overlap=False."
            )

        # Pipeline parallel schedules register_sharding_comm_overlap_hook /
        # comm_grads / scale_grads itself per micro-batch. Registering our own
        # backward hooks under PP would double-drive the comm buffers and race
        # with the pipeline scheduler, so forbid the combination (mirrors
        # DygraphShardingOptimizerV2).
        self._use_pipeline_parallel = strategy.hybrid_configs["pp_degree"] > 1
        if self._use_pipeline_parallel and self.comm_overlap:
            raise ValueError(
                "MixedShardingOptimizer does not support pipeline parallel "
                "and sharding_configs.comm_overlap at the same time."
            )

        self._use_main_grad = hasattr(optimizer._parameter_list[0], "main_grad")

        # The full original parameter list
        self._parameter_list = list(optimizer._parameter_list)
        self._origin_parameter_list = list(optimizer._parameter_list)
        self._fsdp_module_context = getattr(
            optimizer, '_fsdp_module_context', None
        )

        # Build bucket key -> group_info mapping from param.color attributes
        sharding_group = hcg.get_sharding_parallel_group()
        self._color_to_group_info = self._build_color_to_group_info_from_params(
            self._parameter_list, sharding_group
        )

        # The shell's only per-parameter input is the V1/V2 sharding, which it
        # asks the inner optimizer for (``keep_whole_of``) instead of reading a
        # per-parameter flag.
        mixed = unwrap_mixed_inner(optimizer)
        if mixed is None:
            raise TypeError(
                "MixedShardingOptimizer requires a MixedInnerOptimizer, "
                f"got {type(optimizer).__name__}."
            )

        # ---- Step 1: Separate params into keep-whole ("2d") and element-wise ("1d") by color ----
        # Parameters are grouped by their `color` attribute:
        # - color=None or -1: default sharding_group
        # - color={'color': <name>, 'group': <group>}: custom comm group
        # keep_whole params are bucketed by (color name or None, group ranks),
        # see _param_bucket_key, since one color name may span several groups.
        #
        # For each color group:
        # - keep_whole params: whole tensor, assigned to ranks via tensor-wise partition
        # - other params: element-wise split via FusedCommBuffer
        self._params_2d_by_color = defaultdict(
            list
        )  # bucket key -> list of 2D params
        self._params_1d = []  # all non-2D params
        self.clear_color = set()
        self._color_to_comm_buffer_list = {}
        for p in self._parameter_list:
            if not _is_trainable(p):
                continue

            color_key = self._param_bucket_key(p, sharding_group)

            # V1 vs V2 is a property of the owning optimizer class (validated
            # at MixedInnerOptimizer construction): True = whole tensor on one
            # rank (needed by Newton-Schulz / Hyperball's ||W||_F), False =
            # element-wise sharded.
            try:
                keep_whole = mixed.keep_whole_of(p.name)
            except KeyError:
                raise ValueError(
                    f"Parameter {p.name!r} (shape={list(p.shape)}) is not owned "
                    f"by any mixed optimizer group. Every trainable parameter "
                    f"must belong to exactly one group before "
                    f"MixedShardingOptimizer is constructed."
                ) from None

            if keep_whole:
                self._params_2d_by_color[color_key].append(p)
            else:
                # Non-2D params use element-wise split via FusedCommBuffer
                self._params_1d.append(p)

        # ---- Step 2: Partition 2D params for each color group ----
        # For each color, compute rank-to-params and param-to-rank mappings
        self._rank2params_2d_by_color = {}  # bucket key -> {rank -> [params]}
        self._param2rank_2d_by_color = {}  # bucket key -> {param_name -> rank}

        if self.machine_balanced_2d_partition:
            # Owners are planned globally so that every rank agrees, then each
            # rank keeps the mapping of the groups it belongs to. Both gathers
            # below run on the global world, so every rank of the job must take
            # this branch.
            rank_to_machine = self._build_rank_to_machine()
            all_color_group_info = self._gather_all_color_group_info()
            color_group_to_ranks = (
                self._partition_2d_parameters_machine_balanced(
                    all_color_group_info, rank_to_machine
                )
            )
            for color_key, params_2d in self._params_2d_by_color.items():
                param_by_name = {p.name: p for p in params_2d}
                self._rank2params_2d_by_color[color_key] = {
                    local_rank: [param_by_name[n] for n in names]
                    for local_rank, names in color_group_to_ranks[
                        color_key
                    ].items()
                }
                self._param2rank_2d_by_color[color_key] = {
                    p.name: local_rank
                    for local_rank, ps in self._rank2params_2d_by_color[
                        color_key
                    ].items()
                    for p in ps
                }
        else:
            for color_key, params_2d in self._params_2d_by_color.items():
                group_info = self._color_to_group_info.get(color_key, {})
                world_size = group_info.get("world_size", 1)

                if world_size <= 1:
                    # No partition needed, all params stay on rank 0
                    self._rank2params_2d_by_color[color_key] = {
                        0: list(params_2d)
                    }
                    self._param2rank_2d_by_color[color_key] = {
                        p.name: 0 for p in params_2d
                    }
                else:
                    # Greedy partition across ranks
                    label = color_key[0] or "default"
                    self._rank2params_2d_by_color[color_key] = (
                        self._partition_2d_parameters(
                            list(params_2d), world_size, label=label
                        )
                    )
                    self._param2rank_2d_by_color[color_key] = {}
                    for rank, params in self._rank2params_2d_by_color[
                        color_key
                    ].items():
                        for p in params:
                            self._param2rank_2d_by_color[color_key][p.name] = (
                                rank
                            )

        # Sort params within each color by owner rank for deterministic ordering
        for color_key, params_2d in self._params_2d_by_color.items():
            params_2d.sort(
                key=lambda p: self._param2rank_2d_by_color[color_key][p.name]
            )

        # 2D params owned by this sharding rank
        self._local_2d = []
        for color_key, params_2d in self._params_2d_by_color.items():
            rank2params_2d_by_color = self._rank2params_2d_by_color[color_key]

            group_info = self._color_to_group_info[color_key]
            sharding_rank = max(group_info["rank"], 0)

            self._local_2d.extend(rank2params_2d_by_color[sharding_rank])

        self.sd_release_grads = (
            strategy.hybrid_configs["pp_configs"].release_gradients
            or sharding_configs.release_gradients
        )
        self._use_fuse_gradients = self.comm_buffer_size_MB > 0
        # ---- Build comm buffers for 2D params (V1-style) ----
        if self._use_fuse_gradients:
            self.comm_buffer_2d = self._build_2d_comm_buffers()
            self.comm_buffer_2d.sort(key=lambda x: (x._comm_group._id, x._dst))

        # ---- Step 3: Build comm buffers for 1D params (V2-style) ----
        self._slice_params = {}
        self._comm_buffer_list = []
        self._local_parameter_list_1d = [
            self._create_slice_param(p) for p in self._params_1d
        ]

        self.param2bucket = {}

        self._build_1d_comm_buffers()

        # ---- Shared-param color: re-color params without hook for overlap ----
        # Which param colors are not hooked (shared weights are re-colored to
        # distinguish their communication); filter to keep only the no-hook
        # colors actually held by the current rank.
        self._shared_colors = self._compute_shared_colors(self._parameter_list)

        # ---- Shared-param buffers: reduce synchronously, never overlap ----
        # Params with a no-hook color are not driven by a backward hook; their
        # gradients are reduced synchronously in the non-overlap call path of
        # reduce_gradients().
        self._sync_only_buffers = []
        if self._use_fuse_gradients:
            self._sync_only_buffers.extend(
                self._select_sync_only_buffers(
                    self.comm_buffer_2d, self._shared_colors
                )
            )
        self._sync_only_buffers.extend(
            self._select_sync_only_buffers(
                self._comm_buffer_list, self._shared_colors
            )
        )
        # Record the ids of the sync-only buffers, used by reduce_gradients().
        self._sync_only_buffer_ids = {id(b) for b in self._sync_only_buffers}

        self._overlap_comm_buffers = []  # overlap buffers, filtered via _sync_only_buffer_ids
        if self._use_fuse_gradients and (
            not self.use_group_call_opt or self.comm_overlap
        ):
            self._overlap_comm_buffers.extend(
                b
                for b in self.comm_buffer_2d
                if id(b) not in self._sync_only_buffer_ids
            )
        self._overlap_comm_buffers.extend(
            b
            for b in self._comm_buffer_list
            if id(b) not in self._sync_only_buffer_ids
        )

        # ---- Register backward hooks for communication overlap ----
        # When comm_overlap is enabled, each parameter's backward hook feeds its
        # gradient into the owning comm buffer via add_grad. Once all of a
        # buffer's params have checked in, the buffer launches its async reduce
        # (2D) / reduce-scatter (1D), overlapping communication with the
        # remaining backward compute. reduce_gradients then skips the manual
        # _comm_grads() launch and only waits on the async task in scale_grads().
        if self.comm_overlap and not self.pp_overlap:
            if self.accumulate_steps <= 0:
                raise ValueError(
                    "accumulate_steps should be larger than 0 when using "
                    "comm_overlap in MixedShardingOptimizer"
                )
            self._register_reduce_overlap_hook()

        # ---- Step 4: Build the optimizer's parameter list ----
        # The optimizer should see:
        #   - All 2D params assigned to this rank (all colors, as whole tensors)
        #   - 1D slice_params for all non-2D params (element-wise shards)
        local_opt_params = list(self._local_2d) + list(
            self._local_parameter_list_1d
        )

        self._set_inner_opt_attr("_parameter_list", local_opt_params)
        self._set_inner_opt_attr("_param_groups", local_opt_params)

        # For external iteration (clear_grad, etc.), expose all params
        self._local_parameter_list = local_opt_params

        self._enable_timer = strategy.hybrid_configs.get(
            "enable_optimizer_timer", False
        )
        if self._enable_timer:
            if not timer.is_timer_initialized():
                timer.set_timers()
            self.timers = timer.get_timers()

        # --- Per-rank parameter size summary (for load balancing diagnostics) ---
        _sg_group = hcg.get_sharding_parallel_group()
        _N = self._sharding_world_size

        # 2D params owned by this sharding rank
        _local_2d_numel = sum(
            int(functools_reduce(lambda x, y: x * y, p.shape, 1))
            for p in self._local_2d
        )
        # 1D (AdamW) slice: each rank holds ceil(numel / sharding_world_size) elements.
        _local_1d_numel = sum(
            math.ceil(
                int(functools_reduce(lambda x, y: x * y, p.shape, 1)) / _N
            )
            for p in self._params_1d
        )

        _local_total_numel = _local_2d_numel + _local_1d_numel
        _local_total_MB = (
            _local_total_numel * 2 / (1024 * 1024)
        )  # bf16/fp16 = 2 bytes

        # All-gather total numel from all sharding ranks in this PP stage
        _local_numel_tensor = paddle.to_tensor(
            [_local_total_numel], dtype="int64"
        )
        _all_numel_list = []
        paddle.distributed.all_gather(
            _all_numel_list, _local_numel_tensor, group=_sg_group
        )
        _all_numel = [int(t.item()) for t in _all_numel_list]
        _all_MB = [n * 2 / (1024 * 1024) for n in _all_numel]

        _max_MB = max(_all_MB)
        _min_MB = min(_all_MB)
        _imbalance = (_max_MB - _min_MB) / _max_MB if _max_MB > 0 else 0.0

        if self._sharding_rank == 0:
            logger.info(
                f"[MixedSharding global_rank={self._global_rank} sharding_rank={self._sharding_rank}] "
                f"SliceSize sharding_group ranks={_sg_group.ranks} | "
                f"per-rank MB: {[f'{mb:.1f}' for mb in _all_MB]} | "
                f"max memory diff={_imbalance * 100:.2f}%"
            )
        if self.use_group_call_opt:
            self.trainer_comms = {}
            self.trainer_same_card_comms = {}
            gpus_per_node = self._gpus_per_node
            world_size = paddle.distributed.get_world_size()
            num_trainers = world_size // gpus_per_node
            for i in range(num_trainers):
                ranks = range(i * gpus_per_node, (i + 1) * gpus_per_node)
                group = paddle.distributed.new_group(ranks)
                self.trainer_comms[i] = group

            expert_parallel_degree = self._hcg.get_expert_parallel_world_size()
            pp_degree = self._hcg.get_pipe_parallel_world_size()
            moe_sharding_degree = (
                self._hcg.get_moe_sharding_parallel_world_size()
            )

            # The hardcoded rank formula below assumes the MoE topology axes are
            # ordered as moe_sharding -> pipe -> expert (moe_sharding varies
            # slowest, expert fastest). _moe_topo is built by filtering the
            # user's hybrid_parallel_order, so a different order (e.g. the
            # default pipe -> moe_sharding -> expert) would silently produce
            # wrong communication groups. Guard against that here.

            # trainer_same_card_comms[pp_idx][card_idx] contains ranks with the
            # same card_idx across all MoE sharding groups and all trainers inside
            # each expert-parallel group. Rank layout:
            # rank = moe_sd_idx * (pp_degree * ep_degree) + pp_idx * ep_degree + ep_idx
            for pp_idx in range(pp_degree):
                self.trainer_same_card_comms[pp_idx] = {}
                for card_idx in range(gpus_per_node):
                    ranks = []
                    for moe_sd_idx in range(moe_sharding_degree):
                        for trainer_in_ep in range(
                            expert_parallel_degree // gpus_per_node
                        ):
                            ep_idx = trainer_in_ep * gpus_per_node + card_idx
                            rank = (
                                moe_sd_idx * pp_degree * expert_parallel_degree
                                + pp_idx * expert_parallel_degree
                                + ep_idx
                            )
                            ranks.append(rank)
                    logger.info(
                        f"trainer_same_card_comms init, "
                        f"pp_idx: {pp_idx}, card_idx: {card_idx}, ranks: {ranks}"
                    )
                    group = paddle.distributed.new_group(ranks)
                    self.trainer_same_card_comms[pp_idx][card_idx] = group

        # gin_overlap: the gradient reduce of the buckets (1D reduce_scatter,
        # 2D reduce to the owner) runs in stages during the backward pass
        # (GinGradCommScheduler).
        self._gin_scheduler = None
        if self._gin_overlap:
            from paddle.distributed.communication.gin_overlap.grad_comm_scheduler import (
                build_grad_comm_scheduler,
            )

            build_grad_comm_scheduler(self)

        from paddle.distributed.communication.gin_overlap import (
            profiler as _gin_profiler,
        )

        _gin_profiler.maybe_enable(self)

    # ------------------------------------------------------------------
    # 2D partition (V1-style greedy)
    # ------------------------------------------------------------------

    @classmethod
    def _param_bucket_key(cls, param, default_group):
        """Return the keep-whole bucket key ``(color name or None, group ranks)``.

        The color name alone is ambiguous: params of one color may live on
        different comm groups of the same rank (e.g. experts of two sub-models
        with different expert-parallel sizes share the color 'moe_expert').
        The ranks tuple, unlike the Group object, is picklable and identical
        on every rank, so the key can also be all-gathered.
        """
        name, group = cls._param_color_and_group(param, default_group)
        return name, cls._group_ranks(group)

    @staticmethod
    def _param_color_and_group(param, default_group):
        """Return ``(color name or None, comm group)`` of a param.

        The default color (None / -1) always uses ``default_group``. A named
        color uses the 'group' of its dict (an explicit None is kept and means
        a single-rank group), falling back to ``default_group``.
        """
        color = getattr(param, "color", -1)
        if isinstance(color, dict):
            name = color.get("color", -1)
            group = color.get("group", default_group)
        else:
            name, group = color, default_group
        if name == -1 or name is None:
            return None, default_group
        return name, group

    @staticmethod
    def _group_ranks(group):
        """Ranks of ``group``; a missing group means only this rank."""
        return tuple(group.ranks) if group else (paddle.distributed.get_rank(),)

    def _bucket_keys_of_color(self, color):
        """Return the keep-whole bucket keys of color name ``color``."""
        return [k for k in self._params_2d_by_color if k[0] == color]

    @classmethod
    def _build_color_to_group_info_from_params(
        cls, parameter_list, default_group
    ):
        """Build bucket key -> group_info mapping from param.color attributes.

        When param.color is a dict containing 'group', the comm group is read
        directly from the param — no hcg-specific method registration required.
        See ``_param_bucket_key`` for the key.

        Returns:
            dict: {
                (None, default_ranks): {'group': default_group, 'world_size': N, 'rank': r},
                ('<name>', ranks): {'group': group, 'world_size': M, 'rank': s},
                # additional entries auto-populated from param.color
            }
        """

        def _group_info(group):
            return {
                "group": group,
                "world_size": len(group.ranks) if group else 1,
                "rank": group.rank if group else 0,
            }

        color_to_info = {
            (None, cls._group_ranks(default_group)): _group_info(default_group)
        }
        for p in parameter_list:
            name, group = cls._param_color_and_group(p, default_group)
            key = (name, cls._group_ranks(group))
            if key not in color_to_info:
                color_to_info[key] = _group_info(group)
        return color_to_info

    @staticmethod
    def _buffer_color(buffer):
        """Return the color key of a FusedCommBuffer (from its params)."""
        for p in buffer.params:
            color = getattr(p, "color", -1)
            if isinstance(color, dict):
                return color.get("color", None)
            return None if color in (-1, None) else color
        return None

    # no-hook colors (used after shared weights are re-colored); no overlap
    # hook is registered for them, so they take the synchronous reduce path.
    _NO_HOOK_COLORS = frozenset({"dense_weight_no_hook", "moe_weight_no_hook"})

    @classmethod
    def _compute_shared_colors(cls, parameter_list):
        """Return the set of no-hook shared colors actually present in params.

        Scans ``parameter_list`` for dict-form ``color`` attributes and keeps
        only those that fall into ``_NO_HOOK_COLORS``. When MTP weight sharing is
        off, no param carries these colors so the result is an empty set and all
        downstream sync-only logic is a no-op.
        """
        present = set()
        for p in parameter_list:
            color = getattr(p, "color", -1)
            if isinstance(color, dict):
                present.add(color.get("color", None))
        return {c for c in cls._NO_HOOK_COLORS if c in present}

    @classmethod
    def _select_sync_only_buffers(cls, buffers, shared_colors):
        """Pick buffers whose color is a shared (no-hook) color.

        These buffers hold the MTP-shared params; they must be reduced
        synchronously in ``reduce_gradients`` instead of via the overlap hook.
        """
        return [b for b in buffers if cls._buffer_color(b) in shared_colors]

    @staticmethod
    def _build_rank_to_machine():
        """Map every global rank to the machine hosting it."""
        hostnames = []
        paddle.distributed.all_gather_object(hostnames, socket.gethostname())
        return dict(enumerate(hostnames))

    def _gather_all_color_group_info(self):
        """Collect every color group's 2D params so all ranks partition alike.

        Returns {(color_name, group_ranks): [(name, numel, dtype_str, itemsize)]}
        """
        local_color_group_info = {}
        for color_key, params_2d in self._params_2d_by_color.items():
            # itemsize travels with the entry so remote colors need no dtype
            # object reconstruction.
            local_color_group_info[color_key] = [
                (
                    p.name,
                    int(functools_reduce(lambda x, y: x * y, p.shape, 1)),
                    str(p.dtype),
                    int(core.size_of_dtype(p.dtype)),
                )
                for p in params_2d
            ]

        gathered_color_group_info = []
        paddle.distributed.all_gather_object(
            gathered_color_group_info, local_color_group_info
        )

        all_color_group_info = {}
        for rank_color_group_info in gathered_color_group_info:
            for color_group_key, params in rank_color_group_info.items():
                existing = all_color_group_info.get(color_group_key)
                assert existing is None or existing == params, (
                    "group members disagree on the 2D params of "
                    f"{color_group_key!r}"
                )
                all_color_group_info[color_group_key] = params
        return all_color_group_info

    def _partition_2d_parameters(self, params, world_size, label=""):
        """Partition 2D parameters among ranks, bin-packing each dtype apart.

        A FusedCommBuffer never mixes dtypes, since ``AssignGroupBySize`` keys
        its groups on dtype. Bin-packing all dtypes together therefore sizes
        ``active_ranks`` from the total of the whole color group, and a dtype
        that only holds a small share of the parameters gets spread over far
        more ranks than its own volume needs. Each of those ranks then builds a
        tiny buffer of that dtype instead of one fused buffer. Running the same
        greedy packing once per dtype keeps every dtype on as few ranks as it
        actually needs.

        Within a dtype, only the first n ranks are assigned parameters such that
        total size > comm_buffer_size_MB. Remaining ranks get no parameters.
        """
        mapping = {}
        for rank in range(world_size):
            mapping[rank] = []

        params_by_dtype = defaultdict(list)
        for p in params:
            params_by_dtype[p.dtype].append(p)

        # Sorted so the result is fully determined by the input list rather than
        # by the order the dtypes happen to appear in it. Owner assignment does
        # not depend on this -- every dtype packs from rank 0 independently --
        # but the order of each rank's param list does, and that order is what
        # ``_local_2d`` is built from.
        for dtype in sorted(params_by_dtype, key=str):
            parameters = params_by_dtype[dtype]
            parameters.sort(
                key=lambda p: functools_reduce(lambda x, y: x * y, p.shape),
                reverse=True,
            )

            total_numel = sum(
                functools_reduce(lambda x, y: x * y, p.shape, 1)
                for p in parameters
            )
            total_size_bytes = total_numel * 4
            total_size_mb = total_size_bytes / (1024**2)

            # muon_owner_partition_mb when it is set
            buffer_size_mb = self._owner_partition_mb or (
                self.comm_buffer_size_MB
                if self.comm_buffer_size_MB > 0
                else 256
            )
            min_active_ranks = 1
            if total_size_mb > 0:
                min_active_ranks = max(
                    1, int(total_size_mb / buffer_size_mb) + 1
                )

            active_ranks = min(min_active_ranks, world_size)
            sizes = [0] * active_ranks

            for param in parameters:
                rank = sizes.index(min(sizes))
                mapping[rank].append(param)
                numel = functools_reduce(lambda x, y: x * y, param.shape, 1)
                sizes[rank] += numel

        return mapping

    def _partition_2d_parameters_machine_balanced(
        self, all_color_group_info, rank_to_machine
    ):
        """Assign every color's 2D params to owner ranks.

        Balances parameter bytes across machines first, spreads owners away
        from machines that already have nearby owners, and balances per-rank
        bytes and local rail slots last. Every rank partitions over the same
        ``all_color_group_info`` and must reach the same answer, since owners
        become the reduce dst / broadcast src, so all orderings here are total
        and all accumulators integer.

        Returns {(color_key, group_ranks): {local_rank_in_group: [name, ...]}}.
        """
        # Step 1: order machines and derive each rank's 0-based local rail slot.
        machines = list(
            dict.fromkeys(rank_to_machine[r] for r in sorted(rank_to_machine))
        )
        machine_index = {m: i for i, m in enumerate(machines)}
        ranks_in_machine = defaultdict(list)
        for r, m in rank_to_machine.items():
            ranks_in_machine[m].append(r)
        # Index sorted per-machine ranks instead of rank % gpus_per_node so
        # non-contiguous ranks or heterogeneous node sizes remain supported.
        rank_to_rail = {}
        for mranks in ranks_in_machine.values():
            for rail_idx, r in enumerate(sorted(mranks)):
                rank_to_rail[r] = rail_idx

        machine_load = defaultdict(int)  # machine -> owned parameter bytes
        rank_load = defaultdict(int)  # global rank -> owned parameter bytes
        machine_crowding = defaultdict(int)  # machine -> weighted owner count
        rail_owner_count = defaultdict(int)  # rail -> number of owners assigned
        rail_load = defaultdict(int)  # rail -> owned parameter bytes

        # Step 2: one bucket per (color, dtype), since a FusedCommBuffer never
        # mixes dtypes.
        buckets = []
        for color_group_key, color_group_params in all_color_group_info.items():
            param_by_dtype = defaultdict(list)
            for name, numel, dtype_str, itemsize in color_group_params:
                param_by_dtype[dtype_str].append((name, numel, itemsize))
            for dtype_str, params_info in param_by_dtype.items():
                buckets.append(
                    {
                        "color_group_key": color_group_key,
                        "dtype_str": dtype_str,
                        "group_ranks": color_group_key[1],
                        "params_info": params_info,
                        "param_bytes": sum(n * it for _, n, it in params_info),
                        "numel": sum(n for _, n, _ in params_info),
                    }
                )

        # Step 3: biggest bucket first, since it constrains the final
        # distribution most. str() because color keys mix None with strings,
        # and group_ranks because one color spans several groups under PP/EP.
        buckets.sort(
            key=lambda b: (
                -b["param_bytes"],
                str(b["color_group_key"][0]),
                b["dtype_str"],
                b["group_ranks"],
            )
        )

        color_group_to_ranks = {
            color_group_key: {i: [] for i in range(len(color_group_key[1]))}
            for color_group_key in all_color_group_info
        }
        for bucket in buckets:
            group_ranks = bucket["group_ranks"]

            # Step 4: owner count, capped by group size and parameter count so
            # few-param large buckets do not pick unused owners that skew
            # crowding and rail counts. The numel * 4 is the fp32 main_grad
            # width that actually gets reduced, so comm buffer sizes stay as
            # they are.
            total_size_mb = bucket["numel"] * 4 / (1024**2)
            # muon_owner_partition_mb when it is set
            buffer_size_mb = self._owner_partition_mb or (
                self.comm_buffer_size_MB
                if self.comm_buffer_size_MB > 0
                else 256
            )
            min_active_ranks = 1
            if total_size_mb > 0:
                min_active_ranks = max(
                    1, int(total_size_mb / buffer_size_mb) + 1
                )
            active_ranks = min(
                min_active_ranks,
                len(group_ranks),
                len(bucket["params_info"]),
            )

            # Step 5: pick owners -- least loaded machine, then least crowded,
            # then the least loaded free rank on it, spreading ties across
            # local rail slots so owners do not pile onto rail 0.
            candidate_machines = {rank_to_machine[r] for r in group_ranks}
            free_ranks_in_machine = defaultdict(list)
            for r in group_ranks:
                free_ranks_in_machine[rank_to_machine[r]].append(r)

            # Byte loads almost never tie, so without a tolerance the crowding
            # term would never be reached. Machines within one owner's share of
            # each other count as equally loaded, which puts every machine in
            # one tier while loads are still zero.
            load_tolerance = bucket["param_bytes"] // active_ranks

            owners = []
            while len(owners) < active_ranks:
                min_load = min(machine_load[m] for m in candidate_machines)
                least_loaded_machines = [
                    m
                    for m in candidate_machines
                    if machine_load[m] <= min_load + load_tolerance
                ]
                machine = min(
                    least_loaded_machines,
                    key=lambda m: (
                        machine_crowding[m],
                        machine_load[m],
                        machine_index[m],
                    ),
                )
                machine_free_ranks = free_ranks_in_machine[machine]
                if not machine_free_ranks:
                    candidate_machines.discard(machine)
                    continue
                owner = min(
                    machine_free_ranks,
                    key=lambda r: (
                        rank_load[r],
                        rail_owner_count[rank_to_rail[r]],
                        rail_load[rank_to_rail[r]],
                        r,
                    ),
                )
                machine_free_ranks.remove(owner)
                owners.append(owner)
                rail_owner_count[rank_to_rail[owner]] += 1

                # Crowding spreads the owners apart: the machine that just
                # took one is penalised the most, and its neighbours by
                # 1 / d^2 of that penalty. A machine with no owner of its own
                # therefore still counts as crowded when the machines near it
                # have one. CROWD_SELF_WEIGHT is the penalty on the machine
                # that just took an owner; CROWD_NEAR_WEIGHT is a quarter of
                # it, which keeps 2 * sum(1/d^2) under one self weight and so
                # makes sure no machine gets a second owner before every
                # machine has one.
                machine_crowding[machine] += CROWD_SELF_WEIGHT
                machine_pos = machine_index[machine]
                for other in machines:
                    d = abs(machine_index[other] - machine_pos)
                    if d:
                        machine_crowding[other] += CROWD_NEAR_WEIGHT // (d * d)
            # Step 6: place params, largest first onto the lightest owner.
            local_rank_of = {r: i for i, r in enumerate(group_ranks)}
            for name, numel, itemsize in sorted(
                bucket["params_info"], key=lambda info: (-info[1], info[0])
            ):
                owner = min(
                    owners,
                    key=lambda r: (
                        machine_load[rank_to_machine[r]],
                        rank_load[r],
                        r,
                    ),
                )
                color_group_to_ranks[bucket["color_group_key"]][
                    local_rank_of[owner]
                ].append(name)
                nbytes = numel * itemsize
                rank_load[owner] += nbytes
                machine_load[rank_to_machine[owner]] += nbytes
                rail_load[rank_to_rail[owner]] += nbytes

        # Step 7: report the distribution. adjacent_pair_max tracks the backup
        # cost of the heaviest neighbouring pair.
        if self._global_rank == 0:
            machine_mb = [machine_load[m] / (1024**2) for m in machines]
            peak = max(machine_mb)
            spread = (peak - min(machine_mb)) / peak if peak else 0.0
            adjacent_max = max(
                (
                    machine_mb[i] + machine_mb[i + 1]
                    for i in range(len(machine_mb) - 1)
                ),
                default=0.0,
            )
            num_rails = max(rank_to_rail.values(), default=-1) + 1
            rail_owners = [
                sum(
                    1
                    for r, v in rank_load.items()
                    if v > 0 and rank_to_rail[r] == rail
                )
                for rail in range(num_rails)
            ]
            rail_mb = [rail_load[rail] / (1024**2) for rail in range(num_rails)]
            logger.info(
                "[MixedSharding 2D placement] "
                f"machines={len(machines)} "
                f"used={sum(1 for v in machine_mb if v > 0)} "
                f"owner_ranks={sum(1 for v in rank_load.values() if v > 0)} | "
                f"per-machine MB={[f'{v:.1f}' for v in machine_mb]} | "
                f"max={peak:.1f} min={min(machine_mb):.1f} "
                f"spread={spread:.3f} "
                f"adjacent_pair_max MB={adjacent_max:.1f} | "
                f"per-rail owners={rail_owners} "
                f"per-rail MB={[f'{v:.1f}' for v in rail_mb]}"
            )

        return color_group_to_ranks

    def _build_2d_comm_buffers(self):
        """Build communication buffers for 2D (Tensor-wise) parameters using all-reduce."""
        group_size = (
            self.comm_buffer_size_MB * 1024 * 1024
            if self.comm_buffer_size_MB > 0
            else 256 * 1024 * 1024
        )
        comm_buffers = []

        for color_key, params_2d in self._params_2d_by_color.items():
            group_info = self._color_to_group_info.get(color_key, {})
            comm_group = group_info.get("group", None)

            fused_parameter_group = defaultdict(list)

            for p in params_2d:
                dst_rank = self._param2rank_2d_by_color[color_key][p.name]
                fused_parameter_group[dst_rank].append(p)

            absolute_dst_ranks = {
                rank: comm_group.ranks[rank] for rank in fused_parameter_group
            }

            for dst, params in fused_parameter_group.items():
                var_groups = assign_group_by_size(params, group_size)
                abs_dst = absolute_dst_ranks[dst]

                buffer = [
                    FusedCommBuffer(
                        group_idx,
                        parameters,
                        comm_group,
                        self.accumulate_steps,
                        act=HOOK_ACTION.REDUCE,
                        dst=abs_dst,
                        release_grads=self.sd_release_grads,
                        use_reduce_avg=self.use_reduce_avg,
                    )
                    for group_idx, parameters in var_groups.items()
                ]
                comm_buffers.extend(buffer)

        return comm_buffers

    # ------------------------------------------------------------------
    # 1D slice creation (V2-style)
    # ------------------------------------------------------------------

    def _create_slice_param(self, param):
        """Create a placeholder slice parameter for 1D (element-wise) sharding."""
        slice_param = EagerParamBase(shape=[1], dtype=param.dtype)
        slice_param.name = param.name

        copy_param_attrs(param, slice_param)

        self._slice_params[param.name] = slice_param
        return slice_param

    def _build_1d_comm_buffers(self):
        """Build communication buffers for 1D (AdamW) parameters using reduce-scatter."""
        if self.pp_overlap:
            return

        comm_group = self._hcg.get_sharding_parallel_group()
        group_size = (
            self.comm_buffer_size_MB * 1024 * 1024
            if self.comm_buffer_size_MB > 0
            else 256 * 1024 * 1024
        )

        # Group 1D params by (color, comm_group) so each group uses its own FusedCommBuffer
        color_dict = defaultdict(list)
        for param in self._params_1d:
            color = getattr(param, "color", -1)
            color_group = comm_group
            if isinstance(color, dict):
                color_color = color.get("color", -1)
                color_group = color.get("group", comm_group)
            else:
                color_color = color
            color_dict[(color_color, color_group)].append(param)

        if not self.comm_overlap:
            for color, params in color_dict.items():
                params.sort(key=lambda x: str(x.dtype))

        group_idx = 0
        for color, params in color_dict.items():
            g_color = color[0]
            g_group = color[1]
            var_groups = assign_group_by_size(params, group_size)
            for _, parameters in var_groups.items():
                buffer = FusedCommBuffer(
                    group_idx,
                    parameters,
                    g_group,
                    self.accumulate_steps,
                    act=HOOK_ACTION.REDUCE_SCATTER,
                    release_grads=self.sd_release_grads,
                    use_reduce_avg=self.use_reduce_avg,
                    free_grads_in_comm=False,
                    init_slice_param=False,
                    slice_params=self._slice_params,
                )
                group_idx += 1
                self._comm_buffer_list.append(buffer)
                if g_color not in self._color_to_comm_buffer_list.keys():
                    self._color_to_comm_buffer_list[g_color] = []
                self._color_to_comm_buffer_list[g_color].append(buffer)
                for p in parameters:
                    if p.name in self.param2bucket:
                        self.param2bucket[p.name].append(buffer)
                    else:
                        self.param2bucket[p.name] = [buffer]

        self._comm_buffer_list.sort(key=lambda x: x._dst)

    def clear_param_storage(self, color):
        assert self._multi_precision, (
            "MixedShardingOptimizer only supports clear param with multi_precision mode"
        )

        self.clear_color.add(color)
        # 1D params
        if color in self._color_to_comm_buffer_list.keys():
            for comm_buffer in self._color_to_comm_buffer_list[color]:
                has_clear = False
                for param in comm_buffer.params:
                    grad_view = comm_buffer._sharding_param_grad_view[
                        param.name
                    ]
                    slice_param = self._slice_params[param.name]
                    if (
                        not g_shard_bypass_dygraph_optimizer
                        and grad_view._param_begin < grad_view._param_end
                    ):
                        grad_view.fill_slice_param(slice_param)
                        self._create_master_weight(slice_param)
                    if param.name in self._master_weights:
                        slice_param._clear_dataptr()
                        has_clear = True

                if has_clear:
                    comm_buffer._clear_param_storage()
        # 2D params: every bucket of this color name (one per comm group)
        for key in self._bucket_keys_of_color(color):
            group_info = self._color_to_group_info[key]
            sharding_rank = max(group_info["rank"], 0)
            rank2params_2d_by_color = self._rank2params_2d_by_color[key]
            local_2d = rank2params_2d_by_color[sharding_rank]
            for param in local_2d:
                if not g_shard_bypass_dygraph_optimizer:
                    self._create_master_weight(param)

            for param in self._params_2d_by_color[key]:
                param._clear_to_zero_allocation()

    def reset_param_storage(self):
        for color in self.clear_color:
            if color is None:
                continue
            # 1D params
            if color in self._color_to_comm_buffer_list.keys():
                for comm_buffer in self._color_to_comm_buffer_list[color]:
                    if not comm_buffer.param_storage._is_initialized():
                        comm_buffer._reset_param_storage()
            # 2D params
            for key in self._bucket_keys_of_color(color):
                for param in self._params_2d_by_color[key]:
                    if not param._is_initialized():
                        new_param = paddle.empty_like(param)
                        new_param._share_buffer_to(param)

    # ------------------------------------------------------------------
    # Gradient communication
    # ------------------------------------------------------------------

    def _register_reduce_overlap_hook(self):
        """Register backward hooks so gradient communication overlaps backward.

        Each param's backward hook routes its gradient into the owning
        FusedCommBuffer via add_grad. When the last param of a buffer checks in,
        the buffer launches its async reduce (2D) / reduce-scatter (1D). The
        launched task is later waited on in reduce_gradients via scale_grads.

        Notes:
          - 2D buffers are overlapped whenever comm_overlap is on, including
            the group_call_opt + comm_overlap combination. In that case the
            per-buffer async reduce replaces the hierarchical coalescing reduce
            in reduce_gradients, while group_call_opt still drives parameter
            sync after the optimizer step. Pure group_call_opt (comm_overlap
            off) keeps the synchronous coalescing-manager reduce and therefore
            skips these hooks.
          - The hook order across params does not affect numerics: comm only
            fires once all params of a buffer have checked in, and reduce /
            reduce-scatter over the fused buffer are order-independent.
        """
        for buffer in self._overlap_comm_buffers:
            for param in buffer.params:
                param._register_backward_hook(
                    self._create_backward_hook(buffer, param)
                )

    def _create_backward_hook(self, buffer, param):
        """Create a backward hook that feeds a param's grad into its buffer."""

        @paddle.autograd.no_grad()
        def reduce_overlap(*_):
            buffer.add_grad(param, use_comm=True)

        return reduce_overlap

    def _get_param_grad(self, param):
        if not param.trainable:
            return None
        if hasattr(param, "main_grad"):
            assert param._grad_ivar() is None, (
                "param.grad should be None when using main_grad"
            )
            return param.main_grad
        return param._grad_ivar()

    def _reduce_2d_grads(self, params, param2rank, comm_group):
        """Reduce gradients for 2D params to their owner rank within comm_group."""
        for param in params:
            g_var = self._get_param_grad(param)
            if g_var is None:
                if hasattr(param, "main_grad"):
                    g_var = paddle.zeros_like(param, dtype=paddle.float32)
                    param.main_grad = g_var
                else:
                    g_var = paddle.zeros_like(param, dtype=param.dtype)
                    param.grad = g_var

            reduce_op = ReduceOp.AVG
            if not self.use_reduce_avg:
                nranks = comm_group.nranks
                g_var.scale_(1.0 / nranks)
                reduce_op = ReduceOp.SUM

            if paddle.distributed.in_auto_parallel_align_mode():
                # In align mode, we scale the grad in advance, so we need a
                # SUM here.
                reduce_op = ReduceOp.SUM

            param_rank = param2rank[param.name]
            paddle.distributed.reduce(
                g_var,
                dst=comm_group.ranks[param_rank],
                op=reduce_op,
                group=comm_group,
                sync_op=True,
            )

    def set_extra_grad_scale(self, param_scales):
        """Configure static per-parameter post-reduce grad scaling across buckets.

        Active only when gin_overlap is enabled; returns the set of parameter
        names covered by this optimizer's 2D and 1D buckets.
        """
        if getattr(self, "_gin_scheduler", None) is None:
            return set()
        handled = set()
        for comm_buffer in self.comm_buffer_2d:
            handled.update(comm_buffer.configure_extra_grad_scale(param_scales))
        for comm_buffer in self._comm_buffer_list:
            handled.update(comm_buffer.configure_extra_grad_scale(param_scales))
        return handled

    def reduce_gradients(self, parameter_list, hcg):
        """Reduce gradients: reduce for 2D params, reduce-scatter for 1D params."""
        if self._fsdp_module_context is not None:
            self._fsdp_module_context.start_grad_sync()
        hook = get_sharding_event_hook()
        if (
            paddle.is_compiled_with_xpu()
            and os.getenv("XPU_CDNN_CLUSTER_PARALLEL") is not None
        ):
            paddle.device.synchronize()

        with (
            hook.reduce_gradients(
                gin_mode=getattr(self, "_gin_scheduler", None) is not None
            ),
            framework.no_grad(),
        ):
            if self._gin_scheduler is not None:
                # Report the buckets not reported in the backward pass (2D
                # and 1D), wait for the step, then reset the buckets. A bucket
                # the scheduler did not take over runs its own collective in
                # _comm_grads and is waited for in scale_grads.
                from paddle.distributed.communication.gin_overlap.grad_comm_scheduler import (
                    finish_step,
                )

                for comm_buffer in self.comm_buffer_2d:
                    comm_buffer._comm_grads()
                for comm_buffer in self._comm_buffer_list:
                    comm_buffer._comm_grads()
                finish_step(self)
                with hook.scale_grads():
                    for comm_buffer in self.comm_buffer_2d:
                        comm_buffer.scale_grads()
                    for comm_buffer in self._comm_buffer_list:
                        comm_buffer.scale_grads()
                with hook.extra_grad_scale():
                    for comm_buffer in self.comm_buffer_2d:
                        if comm_buffer._dst == self._global_rank:
                            comm_buffer.apply_extra_grad_scale()
                    for comm_buffer in self._comm_buffer_list:
                        comm_buffer.apply_extra_grad_scale()
                return

            # --- 2D params: reduce to owner rank via each color's group ---
            if self._use_fuse_gradients:
                for comm_buffer in self.comm_buffer_2d:
                    if (
                        self.sd_release_grads
                        and comm_buffer.grad_storage is None
                    ):
                        if comm_buffer.need_reduce_scale_sync():
                            for param in comm_buffer.params:
                                comm_buffer._copy_grad_to_buffer(param)

                if self.comm_overlap:
                    # Overlap drives the non-sync-only 2D buffers. Shared
                    # buffers have no overlap hook, so reduce them here.
                    for comm_buffer in self.comm_buffer_2d:
                        if id(comm_buffer) in self._sync_only_buffer_ids:
                            comm_buffer._comm_grads()
                elif not self.use_group_call_opt:
                    for comm_buffer in self.comm_buffer_2d:
                        comm_buffer._comm_grads()
                else:
                    same_card_buffers = []
                    all_ring_buffers = []
                    hcg = fleet.get_hybrid_communicate_group()
                    sharding_group = hcg.get_sharding_parallel_group()
                    moe_sharding_group = hcg.get_moe_sharding_parallel_group()
                    for comm_buffer in self.comm_buffer_2d:
                        if comm_buffer._comm_group == sharding_group:
                            all_ring_buffers.append(comm_buffer)
                        elif comm_buffer._comm_group == moe_sharding_group:
                            same_card_buffers.append(comm_buffer)
                        else:
                            raise ValueError("Unknown comm group")

                    rank = paddle.distributed.get_rank()
                    gpus_per_node = self._gpus_per_node
                    trainer_idx = rank // gpus_per_node
                    card_idx = rank % gpus_per_node
                    pp_idx = self._hcg.get_stage_id()
                    trainer_comm_group = self.trainer_comms[trainer_idx]
                    trainer_same_card_group = self.trainer_same_card_comms[
                        pp_idx
                    ][card_idx]
                    tasks = []
                    with _coalescing_manager(trainer_comm_group, tasks):
                        # trainer inner reduce (intra-machine, over NVLink):
                        # every machine combines its cards onto the rank that
                        # matches the owner's card index. Done first so the
                        # cross-machine step below only carries one copy per
                        # machine instead of all cards.
                        for comm_buffer in all_ring_buffers:
                            assert comm_buffer._use_reduce_avg, (
                                "Only support for reduce avg now"
                            )
                            owner_same_card_group = (
                                self.trainer_same_card_comms[pp_idx][
                                    comm_buffer._dst % gpus_per_node
                                ]
                            )
                            owner_group_ranks = list(
                                owner_same_card_group.ranks
                            )
                            assert comm_buffer._dst in owner_group_ranks, (
                                "owner rank must belong to its same-card group"
                            )
                            inner_dst = get_same_card_rank(
                                owner_group_ranks,
                                rank,
                                gpus_per_node,
                            )
                            assert inner_dst != -1, (
                                "Please check you inner_dst!"
                            )
                            paddle.distributed.stream.reduce(
                                comm_buffer.grad_storage,
                                dst=inner_dst,
                                op=paddle.distributed.ReduceOp.AVG,
                                group=trainer_comm_group,
                                sync_op=True,
                                use_calc_stream=True,
                            )

                    with _coalescing_manager(trainer_same_card_group, tasks):
                        # trainer same card reduce (cross-machine, over network):
                        # reduce the per-machine partial sums onto the owner,
                        # so only ranks on the owner's card index participate.
                        for comm_buffer in all_ring_buffers:
                            if card_idx != comm_buffer._dst % gpus_per_node:
                                continue
                            assert comm_buffer._use_reduce_avg, (
                                "Only support for reduce avg now"
                            )
                            # card_idx == _dst % gpus_per_node here, so _dst is
                            # exactly this rank's same-card group member on the
                            # owner machine.
                            assert comm_buffer._dst in list(
                                trainer_same_card_group.ranks
                            ), "owner rank must belong to this same-card group"
                            paddle.distributed.stream.reduce(
                                comm_buffer.grad_storage,
                                dst=comm_buffer._dst,
                                op=paddle.distributed.ReduceOp.AVG,
                                group=trainer_same_card_group,
                                sync_op=True,
                                use_calc_stream=True,
                            )

                    with _coalescing_manager(moe_sharding_group, tasks):
                        # MOE same card reduce
                        for comm_buffer in same_card_buffers:
                            assert (
                                comm_buffer._comm_group == moe_sharding_group
                            ), "Please check comm group"
                            assert comm_buffer._use_reduce_avg, (
                                "Only support for reduce avg now"
                            )
                            paddle.distributed.stream.reduce(
                                comm_buffer.grad_storage,
                                dst=comm_buffer._dst,
                                op=paddle.distributed.ReduceOp.AVG,
                                group=comm_buffer._comm_group,
                                sync_op=True,
                                use_calc_stream=True,
                            )

            else:
                # --- 2D params: reduce to owner rank via each color's group ---
                sharding_group = hcg.get_sharding_parallel_group()
                for color_key, params_2d in self._params_2d_by_color.items():
                    if not params_2d:
                        continue
                    group_info = self._color_to_group_info.get(color_key, {})
                    group = group_info.get("group", sharding_group)
                    world_size = group_info.get("world_size", 1)
                    if world_size > 1:
                        param2rank = self._param2rank_2d_by_color.get(
                            color_key, {}
                        )
                        self._reduce_2d_grads(params_2d, param2rank, group)

            # --- 1D params: reduce-scatter via comm buffers ---
            for comm_buffer in self._comm_buffer_list:
                if self.sd_release_grads and comm_buffer.grad_storage is None:
                    if comm_buffer.need_reduce_scale_sync():
                        for param in comm_buffer.params:
                            comm_buffer._copy_grad_to_buffer(param)

                if (
                    not self.comm_overlap
                    or id(comm_buffer) in self._sync_only_buffer_ids
                ):
                    comm_buffer._comm_grads()

            # wait for all comm_buffer tasks to finish
            with hook.scale_grads():
                if self._use_fuse_gradients:
                    if not self.use_group_call_opt or self.comm_overlap:
                        for comm_buffer in self.comm_buffer_2d:
                            comm_buffer.scale_grads()

                for comm_buffer in self._comm_buffer_list:
                    comm_buffer.scale_grads()

    def filter_parameters(self, parameter_list, hcg):
        """Filter parameters: return local 2D params + initialized 1D slices."""
        local_1d = [
            self._slice_params[p.name]
            for p in parameter_list
            if p.name in self._slice_params
        ]
        local_1d = [p for p in local_1d if p._is_initialized()]
        return self._local_2d + local_1d

    # ------------------------------------------------------------------
    # Parameter sync after optimizer step
    # ------------------------------------------------------------------
    @sharding_span(SPAN_SYNC_2D_BCAST, _sync_2d_bcast_payload)
    def _broadcast_2d_params(self, rank2params, comm_group):
        """Broadcast 2D params from owner ranks within comm_group."""
        broadcast_tasks = []
        for rank, params in rank2params.items():
            src_rank = comm_group.ranks[rank]

            if len(params) == 0:
                continue

            dtype_groups = {}
            for p in params:
                dtype_groups.setdefault(p.dtype, []).append(p)

            with framework.no_grad():
                for dtype, group_params in dtype_groups.items():
                    # Calculate total size and build param-to-offset mapping
                    param_sizes = [np.prod(p.shape) for p in group_params]
                    total_size = sum(param_sizes)

                    param_buffer = paddle.empty(shape=[total_size], dtype=dtype)
                    offset = 0

                    for param in group_params:
                        param_shape = param.shape
                        stop_gradient = param.stop_gradient
                        param.stop_gradient = True
                        param.flatten_()

                        paddle.assign(
                            param,
                            param_buffer._slice(
                                offset, offset + np.prod(param_shape)
                            ),
                        )

                        param.get_tensor()._set_dims(param_shape)
                        param.stop_gradient = stop_gradient
                        param_buffer._slice(
                            offset, offset + np.prod(param_shape)
                        )._share_buffer_to(param)

                        offset += np.prod(param_shape)
                    task = paddle.distributed.broadcast(
                        param_buffer,
                        src=src_rank,
                        group=comm_group,
                        sync_op=False,
                    )
                    broadcast_tasks.append(task)
        return broadcast_tasks

    def reorder_params(self, comm_list):
        """Reorder and flatten parameters into contiguous buffers for communication.

        For each rank in the communication groups, flatten multiple parameters into a
        single contiguous buffer to enable efficient communication operations

        Parameters of a rank are first split by dtype: a fused buffer aliases
        its parameters' storage, so packing different dtypes into one buffer
        would silently rewrite their dtype and corrupt the layout. Each dtype
        therefore gets its own buffer, which means one src_rank may yield
        several entries.

        Args:
            comm_list: List of tuples (rank2params, comm_group), where:
                - rank2params: Dict mapping local rank indices to lists of parameters
                - comm_group: Communication group containing ranks mapping

        Returns:
            List of dicts with keys:
                - param_buffer: Contiguous buffer containing flattened parameters
                - src_rank: Source rank for this buffer in the comm_group
        """
        reorder_params_list = []
        for rank2params, group in comm_list:
            for rank, params in rank2params.items():
                src_rank = group.ranks[rank]
                if len(params) == 0:
                    continue

                dtype_groups = {}
                for p in params:
                    dtype_groups.setdefault(p.dtype, []).append(p)

                with framework.no_grad():
                    for dtype, group_params in dtype_groups.items():
                        # Calculate total size and build param-to-offset mapping
                        param_sizes = [np.prod(p.shape) for p in group_params]
                        total_size = sum(param_sizes)

                        if len(group_params) != 1:
                            param_buffer = paddle.empty(
                                shape=[total_size], dtype=dtype
                            )
                            offset = 0
                            for param in group_params:
                                param_shape = param.shape
                                stop_gradient = param.stop_gradient
                                param.stop_gradient = True
                                param.flatten_()

                                paddle.assign(
                                    param,
                                    param_buffer._slice(
                                        offset, offset + np.prod(param_shape)
                                    ),
                                )

                                param.get_tensor()._set_dims(param_shape)
                                param.stop_gradient = stop_gradient
                                param_buffer._slice(
                                    offset, offset + np.prod(param_shape)
                                )._share_buffer_to(param)

                                offset += np.prod(param_shape)
                        else:
                            param_buffer = group_params[0]
                        reorder_params_item = {
                            "param_buffer": param_buffer,
                            "src_rank": src_rank,
                        }
                        reorder_params_list.append(reorder_params_item)
        return reorder_params_list

    def _sharding_sync_parameters(self):
        """Sync parameters: broadcast 2D, all-gather 1D."""
        comm_group = self._hcg.get_sharding_parallel_group()

        with get_sharding_event_hook().sync_params(), framework.no_grad():
            all_tasks = []

            # --- 2D params: broadcast from owner via each color's group ---
            all_ring_list = []
            same_card_list = []
            for color_key, rank2params in self._rank2params_2d_by_color.items():
                group_info = self._color_to_group_info.get(color_key, {})
                group = group_info.get("group", comm_group)
                world_size = group_info.get("world_size", 1)
                if world_size > 1:
                    if not self.use_group_call_opt:
                        all_tasks.extend(
                            self._broadcast_2d_params(rank2params, group)
                        )
                    else:
                        hcg = fleet.get_hybrid_communicate_group()
                        sharding_group = hcg.get_sharding_parallel_group()
                        moe_sharding_group = (
                            hcg.get_moe_sharding_parallel_group()
                        )
                        if group == sharding_group:
                            all_ring_list.append([rank2params, group])
                        elif group == moe_sharding_group:
                            same_card_list.append([rank2params, group])
                        else:
                            raise ValueError("Please check your comm group")
                # world_size=1: single rank group, no broadcast needed

            if self.use_group_call_opt:
                all_ring_reorder_params_list = self.reorder_params(
                    all_ring_list
                )
                same_card_reorder_params_list = self.reorder_params(
                    same_card_list
                )

                rank = paddle.distributed.get_rank()
                gpus_per_node = self._gpus_per_node
                trainer_idx = rank // gpus_per_node
                card_idx = rank % gpus_per_node
                pp_idx = self._hcg.get_stage_id()
                trainer_comm_group = self.trainer_comms[trainer_idx]
                trainer_same_card_group = self.trainer_same_card_comms[pp_idx][
                    card_idx
                ]
                tasks = []
                with _coalescing_manager(trainer_same_card_group, tasks):
                    # trainer same card broadcast (cross-machine, over network):
                    # the owner sends one copy per machine to the matching card
                    # index, so only ranks on that card index participate.
                    for reorder_params_item in all_ring_reorder_params_list:
                        param_buffer = reorder_params_item["param_buffer"]
                        src_rank = reorder_params_item["src_rank"]
                        if card_idx != src_rank % gpus_per_node:
                            continue
                        # card_idx == src_rank % gpus_per_node here, so src_rank
                        # is exactly this rank's same-card group member on the
                        # owner machine.
                        assert src_rank in list(
                            trainer_same_card_group.ranks
                        ), "src rank must belong to this same-card group"
                        paddle.distributed.stream.broadcast(
                            param_buffer,
                            src=src_rank,
                            group=trainer_same_card_group,
                            sync_op=True,
                            use_calc_stream=True,
                        )

                with _coalescing_manager(trainer_comm_group, tasks):
                    # trainer inner broadcast (intra-machine, over NVLink):
                    # every machine fans the param out from the rank matching the
                    # owner's card index to its other cards.
                    for reorder_params_item in all_ring_reorder_params_list:
                        param_buffer = reorder_params_item["param_buffer"]
                        src_rank = reorder_params_item["src_rank"]
                        owner_same_card_group = self.trainer_same_card_comms[
                            pp_idx
                        ][src_rank % gpus_per_node]
                        owner_group_ranks = list(owner_same_card_group.ranks)
                        assert src_rank in owner_group_ranks, (
                            "src rank must belong to its same-card group"
                        )
                        inner_src = get_same_card_rank(
                            owner_group_ranks,
                            rank,
                            gpus_per_node,
                        )
                        assert inner_src != -1, "Please check you inner_src!"
                        paddle.distributed.stream.broadcast(
                            param_buffer,
                            src=inner_src,
                            group=trainer_comm_group,
                            sync_op=True,
                            use_calc_stream=True,
                        )

                with _coalescing_manager(moe_sharding_group, tasks):
                    # MOE same card broadcast
                    for same_card_item in same_card_reorder_params_list:
                        param_buffer = same_card_item["param_buffer"]
                        src_rank = same_card_item["src_rank"]
                        paddle.distributed.stream.broadcast(
                            param_buffer,
                            src=src_rank,
                            group=moe_sharding_group,
                            sync_op=True,
                            use_calc_stream=True,
                        )

            if not self.use_group_call_opt:
                for task in all_tasks:
                    task.wait()

            # --- 1D params: all-gather via comm buffers ---
            if self._param_allgather_fuse_mb > 0:
                # one all_gather per (group, dtype) batch of at most
                # param_allgather_fuse_mb; unset = sync_params per bucket
                fused_all_gather(
                    self._comm_buffer_list, self._param_allgather_fuse_mb
                )
            else:
                for comm_buffer in self._comm_buffer_list:
                    comm_buffer.sync_params()

    # ------------------------------------------------------------------
    # Clear gradients
    # ------------------------------------------------------------------

    @sharding_span(SPAN_CLEAR_GRAD)
    def clear_grad(self, set_to_zero=True):
        """Clear gradients for all parameters."""

        def clear_grad_func(p):
            if hasattr(p, "main_grad") and p.main_grad is not None:
                assert p._grad_ivar() is None
                if set_to_zero:
                    p.main_grad.zero_()
                else:
                    p.main_grad._clear()
                    p.main_grad = None
            elif not hasattr(p, "main_grad"):
                if self.tensor_fusion:
                    if set_to_zero:
                        p.grad.zero_()
                    else:
                        p.grad._clear()
                        p.grad = None
                else:
                    p.clear_gradient(set_to_zero)

        for p in self._parameter_list:
            clear_grad_func(p)

        if self.sd_release_grads and not self.pp_overlap:
            # 1D params are managed by comm buffers
            for comm_buffer in self._comm_buffer_list:
                if comm_buffer.need_reduce_scale_sync():
                    comm_buffer._clear_grad_storage()
            # 2D params are managed by comm buffers
            if self._use_fuse_gradients:
                for comm_buffer in self.comm_buffer_2d:
                    if comm_buffer.need_reduce_scale_sync():
                        comm_buffer._clear_grad_storage()

    # ------------------------------------------------------------------
    # Optimizer step
    # ------------------------------------------------------------------

    def _collect_comm_buffers(self):
        """Collect communication buffers (for PP overlap compatibility)."""
        if self._comm_buffer_list:
            return
        for param in self._params_1d:
            if not hasattr(param, "comm_buffer_ref"):
                continue
            comm_buffer_ref = param.comm_buffer_ref
            del param.comm_buffer_ref
            comm_buffer = comm_buffer_ref()
            self._comm_buffer_list.append(comm_buffer)

        for bucket in self._comm_buffer_list:
            for p in bucket._params:
                if p.name in self.param2bucket:
                    self.param2bucket[p.name].append(bucket)
                else:
                    self.param2bucket[p.name] = [bucket]

    def _assign_slice_grad(self):
        """Assign gradients from comm buffers to slice params for 1D params."""
        for comm_buffer in self._comm_buffer_list:
            for param in comm_buffer.params:
                if param.name in self._slice_params:
                    slice_param = self._slice_params[param.name]
                    if self.sd_release_grads and hasattr(
                        slice_param, "main_grad"
                    ):
                        if not slice_param.main_grad._is_initialized():
                            del slice_param.main_grad
                    comm_buffer.assign_slice_grad(param, slice_param)

    def set_grad_clip_info(self):
        """Hand the sharding layout to ``ClipGradByAdaptiveNorm``.

        Adaptive-norm clipping needs to know which comm group each parameter
        belongs to and where it sits inside that group's bucket; only the shell
        knows this. Ported from ``MuonShardingOptimizer`` so a mixed optimizer
        supports the same clipper. Other clippers (including the usual
        ``ClipGradByGlobalNorm``) need nothing here.
        """
        from paddle.distributed.fleet.meta_optimizers.dygraph_optimizer.hybrid_parallel_optimizer import (
            ClipGradByAdaptiveNorm,
        )

        grad_clip = self._inner_opt._grad_clip
        if not isinstance(grad_clip, ClipGradByAdaptiveNorm):
            return
        if hasattr(grad_clip, "group_index_to_name_to_local_idx"):
            return

        group_index_to_name_to_local_idx = {}  # group_idx -> {name: local_idx}
        param_name_to_group_idx = {}  # param_name -> group_idx
        group_idx_to_comm_group = {}  # group_idx -> comm_group
        group_idx_to_param_num = {}  # group_idx -> param count
        group_idx = 0

        # 1D parameters: one group per reduce-scatter comm buffer.
        for comm_buffer in self._comm_buffer_list:
            name_to_local_idx = {}
            for local_idx, param in enumerate(comm_buffer._params):
                slice_p = self._slice_params[param.name]
                if slice_p._is_initialized():
                    name_to_local_idx[slice_p.name] = local_idx
                    param_name_to_group_idx[slice_p.name] = group_idx
            group_index_to_name_to_local_idx[group_idx] = name_to_local_idx
            group_idx_to_comm_group[group_idx] = comm_buffer._comm_group
            group_idx_to_param_num[group_idx] = len(comm_buffer._params)
            group_idx += 1

        # 2D parameters: one group per color, indexed inside that color's list.
        local_2d_names = {p.name for p in self._local_2d}
        for color_key, params_2d in self._params_2d_by_color.items():
            name_to_local_idx = {}
            for local_idx, param in enumerate(params_2d):
                if param.name in local_2d_names:
                    name_to_local_idx[param.name] = local_idx
                    param_name_to_group_idx[param.name] = group_idx
            group_index_to_name_to_local_idx[group_idx] = name_to_local_idx
            group_idx_to_comm_group[group_idx] = self._color_to_group_info[
                color_key
            ]["group"]
            group_idx_to_param_num[group_idx] = len(params_2d)
            group_idx += 1

        grad_clip.group_index_to_name_to_local_idx = (
            group_index_to_name_to_local_idx
        )
        grad_clip.param_name_to_group_idx = param_name_to_group_idx
        grad_clip.group_idx_to_comm_group = group_idx_to_comm_group
        grad_clip.group_idx_to_param_num = group_idx_to_param_num
        grad_clip.sharding_stage1_v2 = True

    @sharding_span(SPAN_OPTIMIZER_STEP)
    def step(self):
        """Optimizer step: update local 2D params and 1D slices, then sync."""
        self.reset_param_storage()

        self._collect_comm_buffers()
        with get_sharding_event_hook().assign_grad():
            self._assign_slice_grad()

        self.set_grad_clip_info()

        if not isinstance(self._origin_parameter_list[0], dict):
            params_grads = []

            # --- All 2D params on this rank (all colors): full tensors ---
            # Pass the original param directly to the optimizer.
            # Sub-optimizers handle both shapes, e.g. Muon:
            #   - 2D [H, I]: standard Newton-Schulz
            #   - 3D [n_experts, H, I]: per-expert Newton-Schulz loop
            # Keeping the original param name avoids registering _expert_N
            # accumulator keys absent from model_sharded_state_dict, which
            # would break sharded_state_dict (checkpoint save).
            for color_key, rank2params in self._rank2params_2d_by_color.items():
                group_info = self._color_to_group_info.get(color_key, {})
                color_rank = group_info.get("rank", 0)
                world_size = group_info.get("world_size", 1)
                rank_key = color_rank if world_size > 1 else 0
                for param in rank2params.get(rank_key, []):
                    if param.stop_gradient:
                        continue
                    grad_var = param._grad_ivar()
                    if (
                        hasattr(param, "main_grad")
                        and param.main_grad is not None
                    ):
                        grad_var = param.main_grad
                    if grad_var is not None:
                        params_grads.append((param, grad_var))

            # --- 1D params: slice params (element-wise shards) ---
            for param in self._params_1d:
                if param.stop_gradient:
                    continue
                if param.name not in self._slice_params:
                    continue
                slice_p = self._slice_params[param.name]
                # A 1D parameter whose element-wise shard is empty on this rank
                # (numel < sharding_world_size, or a padding split that leaves
                # this rank nothing) keeps its placeholder tensor and is never
                # filled by reduce-scatter. Updating it would create
                # accumulators on an uninitialized tensor and pollute the
                # following all-gather.
                if not slice_p._is_initialized():
                    continue
                grad_var = slice_p._grad_ivar()
                if (
                    hasattr(slice_p, "main_grad")
                    and slice_p.main_grad is not None
                ):
                    grad_var = slice_p.main_grad
                if grad_var is not None:
                    params_grads.append((slice_p, grad_var))

            with get_sharding_event_hook().apply_opt():
                self._apply_optimize(
                    loss=None,
                    startup_program=None,
                    params_grads=params_grads,
                )

        # Sync parameters across sharding ranks
        self._sharding_sync_parameters()

    # ------------------------------------------------------------------
    # State dict (checkpoint save/load)
    # ------------------------------------------------------------------

    @framework.dygraph_only
    def set_state_dict(self, state_dict):
        inner_state = {}
        # Collect local parameters: 2D whole-tensor params + 1D original params
        parameters = list(self._local_2d) + list(self._params_1d)

        if "LR_Scheduler" in state_dict:
            inner_state["LR_Scheduler"] = state_dict.pop("LR_Scheduler")

        if "master_weights" in state_dict:
            master = state_dict.pop("master_weights")
            inner_state["master_weights"] = {}
            for p in parameters:
                for k, v in master.items():
                    if p.name == k:
                        v.name = self._inner_opt._gen_master_weight_var_name(p)
                        inner_state["master_weights"][k] = v

        layout = self._inner_opt.optimizer_state_layout()
        state_suffixes = list(layout.get("vector", [])) + list(
            layout.get("scalar", [])
        )
        for p in parameters:
            state_names = {f"{p.name}_{suffix}" for suffix in state_suffixes}
            for k, v in state_dict.items():
                if k in state_names or (
                    k.endswith(".SCALE_VALUE")
                    and k[: -len(".SCALE_VALUE")] in state_names
                ):
                    inner_state[k] = v

        self._inner_opt.set_state_dict(inner_state)

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def _set_inner_opt_attr(self, attr_name, value):
        inner_opt = self._inner_opt
        inner_opt_name = "_inner_opt"
        if not isinstance(attr_name, str):
            raise TypeError(
                f"attr_name should be str type, but is {type(attr_name)}"
            )
        while hasattr(inner_opt, attr_name):
            setattr(inner_opt, attr_name, value)
            inner_opt = getattr(inner_opt, inner_opt_name, None)
            if inner_opt is None:
                break

    def _create_accumulators(self, block, parameters):
        # Checkpoint restore passes only the local Stage1 parameters.
        self._inner_opt._create_accumulators(block, parameters)
        if self._fsdp_module_context is not None:
            self._fsdp_module_context.init_optimizer_state(self._inner_opt)

    def sharded_state_dict(self, model_sharded_state_dict):
        """Build a sharded optimizer state dict for flex checkpoint save/load.

        Reads the inner optimizer's runtime state via
        ``self._inner_opt.state_dict()`` and classifies each state tensor using
        the suffixes declared by ``self._inner_opt.optimizer_state_layout()``
        (any custom state layout works without editing this parser):
          - keep-whole (2D Muon/Hyperball) params: whole tensor, shape matches
            the model's local_shape;
          - element-wise (1D AdamW) params: accumulators are 1D shards (from
            reduce-scatter), wrapped with is_flattened=True + flattened_range,
            like V2.
        """
        import paddle as _paddle
        from paddle.distributed.flex_checkpoint.dcp.sharded_weight import (
            ShardedWeight,
            create_sharded_weight_with_new_local,
        )

        grouped_gemm_params = set()
        for k, v in model_sharded_state_dict.items():
            if getattr(v, "grouped_gemm_param", False):
                grouped_gemm_params.add(k)

        # ---- Step 1: Collect flattened_range for each 1D (AdamW) param ----
        # Identical logic to DygraphShardingOptimizerV2.sharded_state_dict.
        param_slice_info = {}  # param_name -> slice(begin, end)
        padded_param = set()
        for buffer in self._comm_buffer_list:
            for (
                param_name,
                grad_view,
            ) in buffer._sharding_param_grad_view.items():
                numel = grad_view._param.numel().item()
                param_begin = grad_view._param_begin
                param_end = grad_view._param_end
                index = grad_view._index
                padding_begin = index + numel
                flattened_range = slice(
                    param_begin - index,
                    max(
                        min(padding_begin - index, param_end - index),
                        param_begin - index,
                    ),
                )
                if param_end > padding_begin:
                    padded_param.add(param_name)
                param_slice_info[param_name] = flattened_range

        # ---- Step 2: Build static_name → struct_name mapping ----
        model_sharded_sorted = dict(sorted(model_sharded_state_dict.items()))
        static_to_struct = {}
        for struct_name, sw in model_sharded_sorted.items():
            if sw.local_tensor.name not in static_to_struct:
                static_to_struct[sw.local_tensor.name] = struct_name

        # ---- Step 3: Process all optimizer states ----
        # Read the state layout from the inner optimizer (MixedInnerOptimizer
        # unions its subs' layouts) instead of hard-coding AdamW/Muon suffixes.
        _layout = self._inner_opt.optimizer_state_layout()
        _FP32_MASTER = _layout.get("master") or "fp32_master_0"
        _optimizer_scalar_names = list(_layout.get("scalar", []))
        _optimizer_vector_names = list(_layout.get("vector", []))

        def _make_2d_entry(uname, t, sp):
            """Reshape tensor if numel matches but shape differs, then wrap as ShardedWeight."""
            target = sp.local_shape
            if (
                tuple(t.shape) != tuple(target)
                and t.numel() == _paddle.to_tensor(list(target)).prod().item()
            ):
                t = t.reshape(target)
            return create_sharded_weight_with_new_local(uname, t, sp)

        def _split_state_name(vname):
            if _FP32_MASTER in vname:
                return tuple(vname.split("_" + _FP32_MASTER + "_", 1))
            for suffix in _optimizer_scalar_names + _optimizer_vector_names:
                if vname.endswith(suffix):
                    return vname[: -(len(suffix) + 1)], suffix
            raise ValueError(
                f"Cannot parse optimizer state variable name: {vname!r}"
            )

        fsdp_ctx = self._fsdp_module_context
        if fsdp_ctx is None:
            optimizer_state_dict = self._inner_opt.state_dict()
        else:
            fsdp_state, optimizer_state_dict = (
                fsdp_ctx.split_optimizer_state_dict(self._inner_opt)
            )
        master_weights = optimizer_state_dict.pop("master_weights", None)
        optimizer_state_dict.pop("LR_Scheduler", None)

        sharded_state = {}

        for key, tensor in optimizer_state_dict.items():
            static_name, state_type = _split_state_name(key)
            if static_name not in static_to_struct:
                continue

            struct_name = static_to_struct[static_name]
            sharded_param = model_sharded_sorted[struct_name]
            unified_name = f"{struct_name}.{state_type}"

            is_1d_param = static_name in param_slice_info

            if state_type in _optimizer_vector_names:
                if is_1d_param:
                    # 1D AdamW shard: wrap with is_flattened=True (like V2)
                    flattened_range = param_slice_info[static_name]
                    if flattened_range.stop - flattened_range.start == 0:
                        continue
                    is_padded = static_name in padded_param
                    if is_padded:
                        local_tensor = _paddle.slice(
                            tensor,
                            axes=[0],
                            starts=[0],
                            ends=[flattened_range.stop - flattened_range.start],
                        )
                    else:
                        local_tensor = tensor
                    sharded_state[unified_name] = ShardedWeight(
                        key=unified_name,
                        local_tensor=local_tensor,
                        local_shape=sharded_param.local_shape,
                        global_shape=sharded_param.global_shape,
                        global_offset=sharded_param.global_offset,
                        is_flattened=True,
                        flattened_range=flattened_range,
                    )
                elif tensor.is_dist():
                    sharded_state[unified_name] = ShardedWeight(
                        key=unified_name,
                        local_tensor=tensor,
                        local_shape=tensor.shape,
                        global_shape=tensor.shape,
                        global_offset=sharded_param.global_offset,
                    )
                else:
                    # keep-whole param (non-MoE or MoE): shape may differ between
                    # Python param.shape (3D view) and model storage (2D).
                    if struct_name in grouped_gemm_params:
                        tensor = tensor.reshape(-1, tensor.shape[-1])
                    sharded_state[unified_name] = _make_2d_entry(
                        unified_name, tensor, sharded_param
                    )
            else:
                if is_1d_param:
                    # 1D AdamW shard: wrap with is_flattened=True (like V2)
                    flattened_range = param_slice_info[static_name]
                    if flattened_range.stop - flattened_range.start <= 0:
                        continue
                # Scalar states (beta_pow): replicated
                sharded_state[unified_name] = ShardedWeight(
                    key=unified_name,
                    local_tensor=tensor,
                    local_shape=(1,),
                    global_shape=(1,),
                    global_offset=(0,),
                )

        # FP32 master weights
        if master_weights:
            for weight_key, tensor in master_weights.items():
                if weight_key not in static_to_struct:
                    continue
                struct_name = static_to_struct[weight_key]
                sharded_param = model_sharded_sorted[struct_name]
                unified_name = f"{struct_name}.w_0"
                is_1d_param = weight_key in param_slice_info

                if is_1d_param:
                    flattened_range = param_slice_info[weight_key]
                    if flattened_range.stop - flattened_range.start == 0:
                        continue
                    is_padded = weight_key in padded_param
                    if is_padded:
                        local_tensor = _paddle.slice(
                            tensor,
                            axes=[0],
                            starts=[0],
                            ends=[flattened_range.stop - flattened_range.start],
                        )
                    else:
                        local_tensor = tensor
                    sharded_state[unified_name] = ShardedWeight(
                        key=unified_name,
                        local_tensor=local_tensor,
                        local_shape=sharded_param.local_shape,
                        global_shape=sharded_param.global_shape,
                        global_offset=sharded_param.global_offset,
                        is_flattened=True,
                        flattened_range=flattened_range,
                    )
                elif tensor.is_dist():
                    sharded_state[unified_name] = ShardedWeight(
                        key=unified_name,
                        local_tensor=tensor,
                        local_shape=tensor.shape,
                        global_shape=tensor.shape,
                        global_offset=sharded_param.global_offset,
                    )
                else:
                    # Same reshape logic as for optimizer vector states:
                    # FP32 master weight may be 3D (e.g. grouped_gemm_experts
                    # [n_experts, H, I]) while model storage is 2D [n_experts*H, I].
                    sharded_state[unified_name] = _make_2d_entry(
                        unified_name, tensor, sharded_param
                    )

        if fsdp_ctx is not None:
            sharded_state.update(fsdp_state)

        return sharded_state

    def __getattr__(self, item):
        return getattr(self._inner_opt, item)
