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

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    import paddle
    import paddle.distributed as dist
    from paddle.optimizer.mixed_inner_optimizer import MixedInnerOptimizer
import paddle
from paddle.distributed.auto_parallel.fully_shard import FullyShardAuto
from paddle.distributed.fleet.meta_parallel.meta_parallel_base import (
    MetaParallelBase,
)

from .fully_shard_fusion import FullyShardFusion


def in_auto_parallel_mode() -> bool:
    return getattr(
        paddle.base.framework.global_var, '_in_auto_parallel_', False
    )


@dataclass
class MixedPrecisionPolicy:
    param_dtype: paddle.dtype | None = None
    reduce_dtype: paddle.dtype | None = None
    output_dtype: paddle.dtype | None = None
    cast_forward_inputs: bool = True
    grad_comm_dtype: paddle.dtype | None = None


# @dataclass
class OffloadPolicy:
    pin_memory: bool = True


def _hyperball_shardable(param, info):
    shape = getattr(param, "original_shape", None) or param.shape
    return getattr(info, "split_concat_func", None) is None and len(shape) == 2


def _mark_params_for_mixed_optimizer(module, optimizer, decay_fun):
    # Buffers are split by owning sub; keep_whole subs take the whole-param path.
    route = optimizer._route
    sub_ids = {id(sub): i for i, sub in enumerate(optimizer._sub_opts)}
    missing = []
    for name, param in module.named_parameters():
        sub = route.get(param.name)
        # The owning sub decays its params with its own callback.
        fun = getattr(sub, "_apply_decay_param_fun", None) or decay_fun
        param.no_weight_decay = fun is not None and not fun(param.name)
        param.use_hyperball_sharded = False
        if sub is None:
            if not param.stop_gradient:
                missing.append(name)
            param.fsdp_optimizer_group = None
            param.keep_whole = False
            continue
        param.fsdp_optimizer_group = sub_ids[id(sub)]
        keep_whole = bool(sub.keep_whole_of(param.name))
        info = sub._param_info_map.get(param.name)
        param.use_hyperball_sharded = bool(
            sub.supports_sharded_hyperball and _hyperball_shardable(param, info)
        )
        param.keep_whole = keep_whole and not param.use_hyperball_sharded
    if missing:
        raise ValueError(
            f"MixedInnerOptimizer misses trainable params: {missing[:8]}"
        )


def _mark_params_for_optimizer(module, optimizer):
    decay_fun = getattr(optimizer, "_apply_decay_param_fun", None)
    if getattr(optimizer, "_sub_opts", None) is not None:
        _mark_params_for_mixed_optimizer(module, optimizer, decay_fun)
        return
    muon_info_map = getattr(optimizer, "_muon_param_info_map", None)
    missing = []
    for name, param in module.named_parameters():
        param.no_weight_decay = decay_fun is not None and not decay_fun(
            param.name
        )
        if muon_info_map is None:
            continue
        info = muon_info_map.get(param.name)
        if info is None and not param.stop_gradient:
            missing.append(name)
        hyperball = info is not None and getattr(info, "use_hyperball", False)
        # AdamW+Hyperball runs on shards with all-reduced norms.
        param.use_hyperball_sharded = bool(
            hyperball
            and not info.use_muon
            and _hyperball_shardable(param, info)
        )
        param.keep_whole = bool(
            info is not None
            and (info.use_muon or hyperball)
            and not param.use_hyperball_sharded
        )
    if missing:
        raise ValueError(
            f"muon_param_info_map misses trainable params: {missing[:8]}"
        )


def _build_fsdp_module_groups(degree):
    """Build dense shard and replica groups without changing Stage1's groups."""
    from paddle.distributed.fleet.base.topology import _split_fsdp_groups

    hcg = paddle.distributed.fleet.get_hybrid_communicate_group()
    group = hcg.get_sharding_parallel_group()
    if degree is None:
        return group, None
    if type(degree) is not int or degree < 1 or group.nranks % degree:
        raise ValueError(
            "fsdp_degree must be a positive divisor of sharding size "
            f"{group.nranks}, got {degree}."
        )
    if degree == group.nranks:
        return group, None
    # The topology helper takes the outer (replica) degree.
    inner, outer, _ = _split_fsdp_groups(
        [group], [hcg._fsdp_comm_lists()], group.nranks // degree
    )[0]
    return inner, outer


def _fully_shard_manual_parallel(
    module,
    mesh,
    reshard_after_forward,
    shard_placement_fn,
    mp_policy,
    offload_policy,
    ignored_params,
    enable_tensor_fusion_and_overlap,
    optimizer=None,
    grad_accum_steps=1,
    prefetch_units=1,
    comm_unit_size=None,
    reshard_policy="after_forward",
    reshard_filter="all",
    keep_non_unit_gathered=False,
    hsdp_outer="no_shard",
    stage1_optimizer=None,
    fsdp_degree=None,
    merge_small_groups_mb=None,
    balance_keep_whole=False,
):
    layers = module._layers if isinstance(module, MetaParallelBase) else module
    fsdp_module_groups = None
    if stage1_optimizer is not None:
        from paddle.optimizer.mixed_inner_optimizer import MixedInnerOptimizer

        if not isinstance(stage1_optimizer, MixedInnerOptimizer):
            raise TypeError(
                "stage1_optimizer must be a MixedInnerOptimizer before Stage1 wrapping."
            )
        # A second call would overwrite the first selection's context.
        if getattr(stage1_optimizer, "_fsdp_module_context", None) is not None:
            raise ValueError(
                "stage1_optimizer already has selected modules; pass them "
                "all in one LayerList instead of calling fully_shard twice."
            )
        fsdp_params = layers.parameters()
        fsdp_param_ids = {id(p) for p in fsdp_params}
        if not fsdp_param_ids or not fsdp_param_ids < {
            id(p) for p in stage1_optimizer._parameter_list
        }:
            raise ValueError(
                "Selected parameters must be a nonempty proper subset of optimizer parameters."
            )
        # BF16 needs an FP32 master in both the shell and the owning sub.
        if any(
            p.dtype != paddle.float32
            and not (
                p.dtype == paddle.bfloat16
                and stage1_optimizer._multi_precision
                and stage1_optimizer._route[p.name]._multi_precision
            )
            for p in fsdp_params
        ):
            raise ValueError(
                "Selected modules require FP32 parameters or BF16 parameters with FP32 master weights."
            )
        comm_dtypes = {mp_policy.grad_comm_dtype, mp_policy.reduce_dtype}
        if comm_dtypes - {None, paddle.float32}:
            raise ValueError(
                "Selected stage1 requires FP32 FSDP gradient shards."
            )
        fsdp_module_groups = _build_fsdp_module_groups(fsdp_degree)
        optimizer = stage1_optimizer
    if optimizer is not None:
        _mark_params_for_optimizer(layers, optimizer)
    # fp8 groups: fp32 main weight iff an fp32 master (default: yes).
    inner = optimizer
    while hasattr(inner, "_inner_opt"):
        inner = inner._inner_opt
    multi_precision = getattr(inner, "_multi_precision", True)
    layers._fsdp_context = FullyShardFusion(
        layers,
        fsdp_module_groups=fsdp_module_groups,
        enable_tensor_fusion_and_overlap=enable_tensor_fusion_and_overlap,
        mp_policy=mp_policy,
        fp8_main_dtype=paddle.float32 if multi_precision else None,
        prefetch_units=prefetch_units,
        comm_unit_size=comm_unit_size,
        reshard_policy=reshard_policy,
        reshard_filter=reshard_filter,
        keep_non_unit_gathered=keep_non_unit_gathered,
        hsdp_outer=hsdp_outer,
        merge_small_groups_mb=merge_small_groups_mb,
        balance_keep_whole=balance_keep_whole,
    )
    layers._fsdp_context.set_grad_accum_steps(grad_accum_steps)
    if stage1_optimizer is not None:
        layers._fsdp_context._bind_mixed_routes(stage1_optimizer)
        stage1_optimizer._fsdp_module_context = layers._fsdp_context
        # Stage1 steps the fused buffers instead. Edit in place because
        # ``_param_groups`` shares this list.
        stage1_optimizer._parameter_list[:] = [
            p
            for p in stage1_optimizer._parameter_list
            if id(p) not in fsdp_param_ids
        ]
    elif optimizer is not None:
        layers._fsdp_context.bind_optimizer(optimizer)
    module._fsdp_context = layers._fsdp_context
    return module


def _fully_shard_auto_parallel(
    module,
    mesh,
    reshard_after_forward,
    shard_placement_fn,
    mp_policy,
    offload_policy,
    ignored_params,
    enable_tensor_fusion_and_overlap,
    optimizer=None,
    grad_accum_steps=1,
    prefetch_units=1,
    comm_unit_size=None,
):
    if mp_policy.grad_comm_dtype is not None:
        raise NotImplementedError("grad_comm_dtype is manual parallel only.")
    module._fsdp_context = FullyShardAuto(
        module,
        mesh,
        enable_tensor_fusion_and_overlap=enable_tensor_fusion_and_overlap,
    )
    return module


def fully_shard(
    module: paddle.nn.Layer,
    *,
    mesh: dist.ProcessMesh = None,
    reshard_after_forward: bool | int | None = None,
    shard_placement_fn: Callable[[paddle.Tensor], dist.Shard | None]
    | None = None,
    mp_policy: MixedPrecisionPolicy | None = None,
    offload_policy: OffloadPolicy | None = None,
    ignored_params: Iterable[paddle.Tensor] | None = None,
    enable_tensor_fusion_and_overlap: bool = True,
    optimizer: paddle.optimizer.Optimizer | None = None,
    grad_accum_steps: int = 1,
    prefetch_units: int = 1,
    comm_unit_size: int | None = None,
    reshard_policy: str = "after_forward",
    reshard_filter: str | Callable[..., bool] = "all",
    keep_non_unit_gathered: bool = False,
    hsdp_outer: str = "no_shard",
    stage1_optimizer: MixedInnerOptimizer | None = None,
    fsdp_degree: int | None = None,
    merge_small_groups_mb: float | None = None,
    balance_keep_whole: bool = False,
) -> paddle.nn.Layer:
    """
    Apply fully sharded data parallel (FSDP) to the given module.

    This function wraps the input module with fully sharded data parallelism, which shards
    model parameters, gradients, and optimizer states across multiple devices. It supports
    both auto_parallel mode and manual_parallel mode.

    Args:
        module (Layer): The neural network module to be wrapped with fully sharded data parallelism.
        fsdp_degree (int, optional): Dense shard group size for stage1_optimizer.
            Defaults to the full sharding group.
        stage1_optimizer (MixedInnerOptimizer, optional): Manual parallel only.
            Register the selected modules (one LayerList) with this optimizer
            before it is wrapped for Stage1.
        mesh (dist.ProcessMesh, optional): The process mesh defining the device arrangement for sharding.
            Defaults to None, which uses the default mesh.
        reshard_after_forward (bool | int | None, optional): Controls when to reshard the parameters after forward pass.
            If True or 1, reshard after each forward pass. If False or 0, keep sharded.
            If None, use default strategy. Defaults to None.
        shard_placement_fn (Callable[[paddle.Tensor], dist.Shard | None] | None, optional):
            A function that determines how each tensor should be sharded. Takes a tensor as input
            and returns a Shard placement or None. If None, uses default sharding strategy.
            Defaults to None.
        mp_policy (MixedPrecisionPolicy | None, optional): Mixed precision policy configuration.
            If None, creates a default MixedPrecisionPolicy. Defaults to None.
            ``reduce_dtype`` is the grad accumulation dtype. ``grad_comm_dtype``
            is the grad reduce-scatter dtype (float32 or bfloat16), None means ``reduce_dtype``.
        offload_policy (OffloadPolicy | None, optional): Offload policy configuration for CPU offloading.
            If None, creates a default OffloadPolicy. Defaults to None.
        ignored_params (Iterable[paddle.Tensor] | None, optional): Parameters that should not be sharded.
            These parameters will be kept in full precision and not distributed. Defaults to None.
        enable_tensor_fusion_and_overlap (bool, optional): Whether to enable tensor fusion and
            communication/computation overlap optimization. When True, parameters are fused into
            contiguous buffers for more efficient communication and memory access, and enables
            prefetching and asynchronous communication to overlap with computation for better
            performance. Defaults to True.
        optimizer (Optimizer | None, optional): Manual parallel mode only. The optimizer
            built on ``module``'s parameters. Defaults to None, in which case
            ``param.no_weight_decay`` and ``param.keep_whole`` must be set beforehand
            if needed.
        grad_accum_steps (int, optional): Manual parallel mode only. Gradient
            accumulation steps. Defaults to 1.
        prefetch_units (int, optional): Number of FSDP units all_gathered
            ahead (prefetch by layer). 0 disables prefetch. Ignored when
            ``comm_unit_size`` is set. Defaults to 1.
        comm_unit_size (int | None, optional): If set, bound communication
            by size: params are all_gathered ``comm_unit_size // 2``
            elements ahead and at most ``comm_unit_size`` grad elements
            stay in reduce_scatter. 0 disables prefetch. Defaults to None
            (prefetch by layer).
        reshard_policy (str, optional): Manual parallel mode only. When the
            all-gathered (unsharded) parameters selected by ``reshard_filter``
            are freed again.

            - ``"after_forward"``: after forward; backward all-gathers them
              again. Lowest memory.
            - ``"after_backward"``: kept from forward until their unit's
              backward is done, so backward needs no all-gather.
            - ``"after_step"``: also kept across the micro-batches of a
              gradient accumulation step and freed before the optimizer step,
              so each layer is all-gathered once per step.

            The last two cost one full copy of each kept layer's local
            parameters. Defaults to ``"after_forward"``.
        reshard_filter (str | Callable, optional): Manual parallel mode only.
            Which parameters ``reshard_policy`` applies to; the others use
            ``"after_forward"``. ``"all"``: all sharded parameters;
            ``"expert"``: expert parameters (``is_moe_param``) only;
            ``"dense"``: non-expert parameters only. A callable for per-layer
            selection is reserved and not supported yet. Defaults to
            ``"all"``.
        keep_non_unit_gathered (bool, optional): Manual parallel mode only.
            Keep parameters outside every FSDP unit (embedding, LM head,
            small heads) all-gathered from the first forward of a step to
            its end, as in stage1, so code may read them without calling
            their owner's forward. Costs one full copy of these parameters.
            Defaults to False.
        hsdp_outer (str, optional): Manual parallel mode only. What the outer
            (replica) dimension shards. ``"no_shard"``: nothing (HSDP).
            ``"optim"``: optimizer state; each fused buffer group is stepped
            on one outer rank, which broadcasts the updated parameters to the
            others (HFSDP). Requires ``fsdp_outer_degree > 1``. Defaults to
            ``"no_shard"``.
        merge_small_groups_mb (float | None, optional): Manual parallel mode
            only. A unit may hold small buffer groups besides its main one
            (e.g. fp32 1-D params or gate weights), each costing one
            collective over the whole FSDP group per gather / reduce. Dense
            trainable per-unit groups of at most this many MB are moved out
            of their units, so the matching groups of all units fuse into
            one non-unit buffer: all-gathered once per step and
            reduce-scattered once after backward. Requires
            ``keep_non_unit_gathered=True``, and costs one full copy of the
            moved params plus their full grads during backward. The
            reduce-scatter then sums a different message, so results are not
            bitwise identical to the default. ``None`` or ``0`` disables it.
            Defaults to None.
        balance_keep_whole (bool, optional): In manual parallel mode, regroup
            eligible dense ``keep_whole`` matrices across units by size to
            balance optimizer work across ranks. Only takes effect for full
            models with ``keep_non_unit_gathered=True``, multiple FSDP ranks
            and no outer group. Regrouping can change floating-point reduction
            order and produce different results. Defaults to False.

    Returns:
        module: A wrapper module that applies FSDP to the input module.

    Examples:
        .. code-block:: pycon

            >>> # type: ignore
            >>> # doctest: +REQUIRES(env:DISTRIBUTED)
            >>> # python -m paddle.distributed.launch --device=0,1 train.py
            >>> import paddle
            >>> import paddle.distributed as dist
            >>> from paddle.distributed.fsdp import fully_shard

            >>> mesh = dist.ProcessMesh([0, 1], dim_names=["x"])
            >>> model = paddle.nn.Linear(10, 10)
            >>> inputs = paddle.rand(shape=[10, 10])
            >>> inputs = dist.shard_tensor(inputs, mesh, [dist.Shard(0)])
            >>> opt = paddle.optimizer.AdamW(parameters=model.parameters())
            >>> model = fully_shard(model, mesh)
            >>> tr_loss = model(inputs)
            >>> tr_loss.backward()
            >>> opt.step()
            >>> opt.clear_grad()
    """
    if mp_policy is None:
        mp_policy = MixedPrecisionPolicy()
    if mp_policy.grad_comm_dtype not in (None, paddle.float32, paddle.bfloat16):
        raise ValueError(
            f"grad_comm_dtype must be float32 or bfloat16, got {mp_policy.grad_comm_dtype}."
        )
    if offload_policy is None:
        offload_policy = OffloadPolicy()
    ignored_params_set: set[paddle.Tensor] = (
        set(ignored_params) if ignored_params else set()
    )

    args = (
        module,
        mesh,
        reshard_after_forward,
        shard_placement_fn,
        mp_policy,
        offload_policy,
        ignored_params_set,
        enable_tensor_fusion_and_overlap,
        optimizer,
        grad_accum_steps,
        prefetch_units,
        comm_unit_size,
    )

    if in_auto_parallel_mode():
        if hsdp_outer != "no_shard":
            raise NotImplementedError(
                "hsdp_outer is manual parallel only; auto parallel mode does "
                f"not support hsdp_outer={hsdp_outer!r}."
            )
        if merge_small_groups_mb:
            raise NotImplementedError(
                "merge_small_groups_mb is manual parallel only."
            )
        if balance_keep_whole:
            raise NotImplementedError(
                "balance_keep_whole is manual parallel only."
            )
        return _fully_shard_auto_parallel(*args)
    else:
        return _fully_shard_manual_parallel(
            *args,
            reshard_policy=reshard_policy,
            reshard_filter=reshard_filter,
            keep_non_unit_gathered=keep_non_unit_gathered,
            hsdp_outer=hsdp_outer,
            stage1_optimizer=stage1_optimizer,
            fsdp_degree=fsdp_degree,
            merge_small_groups_mb=merge_small_groups_mb,
            balance_keep_whole=balance_keep_whole,
        )
