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

"""Sharding stage 1 on two GPUs of one node (sharding_degree=2): training
runs of a small MLP with a sharding option on, compared with the same run
with the option off. Both runs start from the same weights and see the same
data; every run takes STEPS optimizer steps of ACCUMULATE_STEPS micro-batches.

The case is chosen by CASE_ENV (test_sharding_gin_overlap.py):

  PART_A_CASE (no gin_overlap needed)
    - DygraphShardingOptimizerV2 + AdamW, param_allgather_fuse_mb > 0 vs 0:
      the fused parameter all_gather must give bitwise equal parameters
      after every step (and runs several fused batches, one of them with
      more than one bucket).
    - MuonShardingOptimizer, muon_owner_partition_mb > 0 vs 0 (the 2D
      parameters move from two owners to one) and param_allgather_fuse_mb
      > 0 vs 0 (one fused batch: the biases and the head are the only
      reduce_scatter bucket): bitwise equal parameters after every step.
  GIN_CASES (Paddle built with WITH_GIN_OVERLAP)
    - gin_overlap=True with the default configuration (auto-sized recv
      pools, MB options 0) vs gin_overlap off, for AdamW and Muon, and AdamW
      with a dense recv pool at its lower bound, so that its slots are reused
      within a step and a bucket must wait for the credit of the slot's
      previous holder. After reduce_gradients the reduced gradients of this
      rank (its shard of each 1D bucket, the whole 2D bucket on its owner)
      must be bitwise equal to a reference computed here in the summation
      order of gin_overlap, and so must those of the run without gin; the
      parameters must be bitwise equal after every step.

Every rank asserts on its own, so a failure anywhere fails the launcher.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

import paddle
import paddle.distributed as dist
from paddle.distributed import fleet
from paddle.distributed.fleet.utils import (
    mix_precision_utils,
    tensor_fusion_helper,
)
from paddle.distributed.fleet.utils.tensor_fusion_helper import HOOK_ACTION
from paddle.optimizer.muon import MuonParamInfo

CASE_ENV = "SHARDING_GIN_OVERLAP_CASE"
PART_A_CASE = "fused_all_gather_and_owner_partition"
GIN_ADAMW_CASE = "gin_adamw"
GIN_ADAMW_RECV_POOL_WRAP_CASE = "gin_adamw_recv_pool_wrap"
GIN_ADAMW_EXPERT_PUT_CASE = "gin_adamw_expert_put"
GIN_ADAMW_TAIL_FULL_SM_CASE = "gin_adamw_tail_full_sm"
GIN_MUON_CASE = "gin_muon"
GIN_MUON_EXTRA_GRAD_SCALE_CASE = "gin_muon_extra_grad_scale"
GIN_CASES = (
    GIN_ADAMW_CASE,
    GIN_ADAMW_RECV_POOL_WRAP_CASE,
    GIN_ADAMW_EXPERT_PUT_CASE,
    GIN_ADAMW_TAIL_FULL_SM_CASE,
    GIN_MUON_CASE,
    GIN_MUON_EXTRA_GRAD_SCALE_CASE,
)

SHARDING_DEGREE = 2
STEPS = 3
ACCUMULATE_STEPS = 2
ROWS_PER_RANK = 2
# Gradient buckets of at most 1 MB (the option is in whole MB): the fp32
# model below has about 8 MB of parameters, so there are several buckets.
COMM_BUFFER_SIZE_MB = 1
# Fused parameter all_gather of at most 2.5 MB per batch: batches of more than
# one bucket, and more than one batch per step (group_0 1.5 MB + small-param
# group_1 ~0.51 MB fuse together while remaining buckets form another batch).
PARAM_ALLGATHER_FUSE_MB = 2.5
# Muon owner partition this large puts every 2D parameter on one owner,
# where comm_buffer_size_MB (1 MB) spreads them over both ranks.
MUON_OWNER_PARTITION_MB = 64.0
# Hidden sizes of the MLP: Linear(512, 768), Linear(768, 512),
# Linear(512, 512), then the head Linear(512, 256) without bias. The 2D
# weights of the hidden layers have different shapes, so Muon
# orthogonalizes each of them on its own whatever the owner partition.
HIDDEN_SIZES = (512, 768, 512, 512)
# Expert MLP width (2 MiB fp32 per weight -> 1 MiB shard per rank on 2 GPUs,
# exercising SubmitExpertPut -> LaunchPut -> PutKernel<<<1, 32>>>
# (ncclCoopThread) transfers on a single node).
EXPERT_INTERMEDIATE_SIZE = 1024
HEAD_SIZE = 256


@dataclass
class RunConfig:
    """One training run. dense_recv_pool_gb / expert_recv_pool_gb None keeps
    the configured pool size (by default auto-sized)."""

    name: str
    optimizer: str  # "adamw" or "muon"
    gin_overlap: bool = False
    param_allgather_fuse_mb: float = 0.0
    muon_owner_partition_mb: float = 0.0
    dense_recv_pool_gb: float | None = None
    expert_recv_pool_gb: float | None = None
    use_extra_grad_scales: bool = False
    use_expert_buckets: bool = False
    tail_full_sm_profile: bool = False


@dataclass
class RunRecord:
    """What a run leaves behind, per step: the parameters after the step,
    this rank's reduced gradients ({bucket index: values}), and (gin off
    only) every rank's gradients before the reduce ([bucket][rank])."""

    config: RunConfig
    sharding_optimizer: object = None
    params: list = field(default_factory=list)
    reduced_grads: list = field(default_factory=list)
    local_grads_by_rank: list = field(default_factory=list)
    all_gather_batches: list = field(default_factory=list)
    owners_2d: list = field(default_factory=list)


# Number of buckets of each fused all_gather call in the current step,
# recorded around tensor_fusion_helper._all_gather_chunk.
_current_all_gather_batches = []
_all_gather_chunk = tensor_fusion_helper._all_gather_chunk


def _all_gather_chunk_and_record(chunk, *args, **kwargs):
    _current_all_gather_batches.append(len(chunk))
    return _all_gather_chunk(chunk, *args, **kwargs)


tensor_fusion_helper._all_gather_chunk = _all_gather_chunk_and_record


class SmallMLP(paddle.nn.Layer):
    def __init__(self, initial_weights):
        super().__init__()
        self.hidden_layers = paddle.nn.LayerList()
        for weight, bias in initial_weights["hidden"]:
            self.hidden_layers.append(
                paddle.nn.Linear(
                    weight.shape[0],
                    weight.shape[1],
                    weight_attr=paddle.ParamAttr(
                        initializer=paddle.nn.initializer.Assign(weight)
                    ),
                    bias_attr=paddle.ParamAttr(
                        initializer=paddle.nn.initializer.Assign(bias)
                    ),
                )
            )
        self.expert_layers = None
        if "expert" in initial_weights:
            self.expert_layers = paddle.nn.LayerList()
            for weight in initial_weights["expert"]:
                self.expert_layers.append(
                    paddle.nn.Linear(
                        weight.shape[0],
                        weight.shape[1],
                        weight_attr=paddle.ParamAttr(
                            initializer=paddle.nn.initializer.Assign(weight)
                        ),
                        bias_attr=False,
                    )
                )
        head_weight = initial_weights["head"]
        self.head = paddle.nn.Linear(
            head_weight.shape[0],
            head_weight.shape[1],
            weight_attr=paddle.ParamAttr(
                initializer=paddle.nn.initializer.Assign(head_weight)
            ),
            bias_attr=False,
        )

    def forward(self, x):
        for layer in self.hidden_layers:
            x = paddle.tanh(layer(x))
        if self.expert_layers is not None:
            expert_x = x
            for layer in self.expert_layers:
                expert_x = paddle.tanh(layer(expert_x))
            x = x + expert_x
        return self.head(x)


def _initial_weights(include_expert=False):
    random_state = np.random.RandomState(2026)
    hidden = []
    for fan_in, fan_out in zip(HIDDEN_SIZES[:-1], HIDDEN_SIZES[1:]):
        weight = random_state.normal(0, fan_in**-0.5, (fan_in, fan_out))
        bias = random_state.normal(0, 0.1, (fan_out,))
        hidden.append((weight.astype("float32"), bias.astype("float32")))
    head = random_state.normal(
        0, HIDDEN_SIZES[-1] ** -0.5, (HIDDEN_SIZES[-1], HEAD_SIZE)
    )
    weights = {"hidden": hidden, "head": head.astype("float32")}
    if include_expert:
        expert_dims = (
            (HIDDEN_SIZES[-1], EXPERT_INTERMEDIATE_SIZE),
            (EXPERT_INTERMEDIATE_SIZE, HIDDEN_SIZES[-1]),
        )
        weights["expert"] = [
            random_state.normal(0, fan_in**-0.5, (fan_in, fan_out)).astype(
                "float32"
            )
            for fan_in, fan_out in expert_dims
        ]
    return weights


def _micro_batches(rank):
    """[step][micro-batch] inputs of this rank: its rows of the global batch."""
    random_state = np.random.RandomState(7)
    global_rows = SHARDING_DEGREE * ROWS_PER_RANK
    rows = slice(rank * ROWS_PER_RANK, (rank + 1) * ROWS_PER_RANK)
    return [
        [
            random_state.normal(0, 1, (global_rows, HIDDEN_SIZES[0])).astype(
                "float32"
            )[rows]
            for _ in range(ACCUMULATE_STEPS)
        ]
        for _ in range(STEPS)
    ]


def _init_fleet():
    strategy = fleet.DistributedStrategy()
    strategy.hybrid_configs = {
        "dp_degree": 1,
        "mp_degree": 1,
        "pp_degree": 1,
        "sharding_degree": SHARDING_DEGREE,
    }
    sharding_configs = strategy.hybrid_configs["sharding_configs"]
    sharding_configs.split_param = True
    sharding_configs.accumulate_steps = ACCUMULATE_STEPS
    sharding_configs.comm_buffer_size_MB = COMM_BUFFER_SIZE_MB
    assert sharding_configs.gin_overlap_contexts == 2, (
        sharding_configs.gin_overlap_contexts
    )
    fleet.init(is_collective=True, strategy=strategy)


def _apply_run_config(config):
    """The sharding optimizers read the options from the fleet strategy when
    they are built, so each run sets them there first."""
    strategy = fleet.fleet._user_defined_strategy
    strategy.use_muon_sharding = config.optimizer == "muon"
    sharding_configs = strategy.hybrid_configs["sharding_configs"]
    sharding_configs.gin_overlap = config.gin_overlap
    sharding_configs.param_allgather_fuse_mb = config.param_allgather_fuse_mb
    sharding_configs.muon_owner_partition_mb = config.muon_owner_partition_mb
    if config.dense_recv_pool_gb is not None:
        sharding_configs.gin_overlap_dense_recv_pool_gb = (
            config.dense_recv_pool_gb
        )
    if config.expert_recv_pool_gb is not None:
        sharding_configs.gin_overlap_expert_recv_pool_gb = (
            config.expert_recv_pool_gb
        )


def _build(config, initial_weights, moe_group=None):
    _apply_run_config(config)
    model = SmallMLP(initial_weights)
    if config.use_expert_buckets:
        assert moe_group is not None and model.expert_layers is not None
        for param in model.expert_layers.parameters():
            param.color = {"color": "moe_expert", "group": moe_group}
    if config.use_extra_grad_scales:
        # Mark one 2D hidden weight with a no-hook color so it becomes a
        # fallback (non-GIN) synchronous REDUCE bucket while the other 2D
        # hidden weights stay GIN-managed.
        sharding_group = (
            fleet.get_hybrid_communicate_group().get_sharding_parallel_group()
        )
        model.hidden_layers[2].weight.color = {
            "color": "dense_weight_no_hook",
            "group": sharding_group,
        }
    # fp32 parameters with an fp32 main_grad, which gin_overlap requires;
    # dtype only names the low precision type of the hook.
    model = mix_precision_utils.MixPrecisionLayer(model, dtype="bfloat16")
    if config.optimizer == "adamw":
        optimizer = mix_precision_utils.MixPrecisionOptimizer(
            paddle.optimizer.AdamW(
                learning_rate=1e-3,
                parameters=model.parameters(),
                weight_decay=0.01,
            )
        )
    else:
        # Muon for the 2D weights of the hidden layers, AdamW for the
        # biases and the head.
        muon_param_info_map = {
            param.name: MuonParamInfo(
                use_muon=len(param.shape) == 2 and "head" not in name
            )
            for name, param in model.named_parameters()
        }
        optimizer = paddle.optimizer.Muon(
            learning_rate=0.02,
            parameters=model.parameters(),
            weight_decay=0.01,
            muon_param_info_map=muon_param_info_map,
        )
    model = fleet.distributed_model(model)
    optimizer = fleet.distributed_optimizer(optimizer)
    return model, optimizer


def _sharding_optimizer(optimizer):
    """DygraphShardingOptimizerV2 or MuonShardingOptimizer under the fleet
    wrapper."""
    return optimizer._inner_opt


def _buckets(sharding_optimizer):
    """Gradient buckets in a fixed order: the Muon 2D buckets (reduced to
    their owner), then the reduce_scatter buckets."""
    return list(getattr(sharding_optimizer, "comm_buffer_2d", [])) + list(
        sharding_optimizer._comm_buffer_list
    )


def _bucket_numel(bucket):
    """Elements of the bucket's gradients; a gin_overlap Muon 2D bucket's
    grad_storage is padded beyond them (with zeros)."""
    owner_bucket = getattr(bucket, "_gin_owner_bucket", None)
    if owner_bucket is not None:
        return owner_bucket[0]
    return bucket.grad_storage._numel()


def _reduced_range(bucket, rank):
    """(begin, end) of the elements of a bucket that are reduced on this
    rank, or None: the rank's shard of a reduce_scatter bucket, the whole
    bucket on the owner of a 2D bucket."""
    numel = _bucket_numel(bucket)
    if bucket._act == HOOK_ACTION.REDUCE_SCATTER:
        shard_numel = numel // SHARDING_DEGREE
        return rank * shard_numel, (rank + 1) * shard_numel
    if bucket._dst == rank:
        return 0, numel
    return None


def _all_ranks_values(values):
    """[rank 0 values, rank 1 values] of a float32 numpy array."""
    gathered = []
    dist.all_gather(gathered, paddle.to_tensor(values))
    return [tensor.numpy() for tensor in gathered]


def _record_reduce(record, sharding_optimizer, rank):
    """Wraps reduce_gradients: records each bucket's gradients of every rank
    before the reduce (gin off only) and this rank's reduced gradients
    after it."""
    reduce_gradients = sharding_optimizer.reduce_gradients

    def reduce_gradients_and_record(*args, **kwargs):
        buckets = _buckets(sharding_optimizer)
        if not record.config.gin_overlap:
            record.local_grads_by_rank.append(
                [
                    _all_ranks_values(
                        bucket.grad_storage._slice(
                            0, _bucket_numel(bucket)
                        ).numpy()
                    )
                    for bucket in buckets
                ]
            )
        result = reduce_gradients(*args, **kwargs)
        reduced = {}
        for index, bucket in enumerate(buckets):
            reduced_range = _reduced_range(bucket, rank)
            if reduced_range is not None:
                reduced[index] = bucket.grad_storage._slice(
                    *reduced_range
                ).numpy()
        record.reduced_grads.append(reduced)
        return result

    sharding_optimizer.reduce_gradients = reduce_gradients_and_record


def _extra_grad_scales(model):
    """Power-of-two per-parameter scales covering all three bucket paths:
    pure GIN 2D weights (4.0 -> FINAL_SUM), fallback non-GIN 2D weight
    (0.5 -> owner-only apply_extra_grad_scale), and a mixed GIN 1D bucket
    (biases 2.0, head 1.0 -> per-param local shard apply_extra_grad_scale).
    """
    scales = {}
    for name, param in model.named_parameters():
        if "hidden_layers.2.weight" in name:
            scales[param.name] = 0.5
        elif "hidden_layers" in name and "weight" in name:
            scales[param.name] = 4.0
        elif "bias" in name:
            scales[param.name] = 2.0
        else:
            scales[param.name] = 1.0
    assert list(scales.values()).count(4.0) == 2, scales
    assert list(scales.values()).count(0.5) == 1, scales
    assert list(scales.values()).count(2.0) == 3, scales
    assert list(scales.values()).count(1.0) == 1, scales
    return scales


def _train(config, initial_weights, micro_batches, moe_group=None):
    rank = dist.get_rank()
    record = RunRecord(config)
    model, optimizer = _build(config, initial_weights, moe_group=moe_group)
    record.sharding_optimizer = _sharding_optimizer(optimizer)
    _record_reduce(record, record.sharding_optimizer, rank)
    if config.optimizer == "muon":
        record.owners_2d = _owners_of_2d_params(
            record.sharding_optimizer, model
        )
    extra_scales = (
        _extra_grad_scales(model) if config.use_extra_grad_scales else None
    )
    if extra_scales is not None and config.gin_overlap:
        handled = record.sharding_optimizer.set_extra_grad_scale(extra_scales)
        assert handled == {p.name for p in model.parameters()}, (
            handled,
            {p.name for p in model.parameters()},
        )
    for step_index, step_inputs in enumerate(micro_batches):
        scheduler = (
            getattr(record.sharding_optimizer, "_gin_scheduler", None)
            if config.gin_overlap
            else None
        )
        if scheduler is not None:
            if config.tail_full_sm_profile:
                scheduler.set_profiling(True)
                assert scheduler.is_profiling()
                scheduler.record_profile_anchor()
            elif step_index == 0:
                assert not scheduler.is_profiling()
            elif step_index == 1:
                scheduler.set_profiling(True)
                assert scheduler.is_profiling()
                scheduler.record_profile_anchor()
            elif step_index == 2:
                scheduler.set_profiling(False)
                assert not scheduler.is_profiling()
        for micro_index, inputs in enumerate(step_inputs):
            if (
                scheduler is not None
                and config.tail_full_sm_profile
                and step_index == 1
                and micro_index == len(step_inputs) - 1
            ):
                # Enter kRun before the final micro-batch reports buckets, and
                # verify repeated release_async() calls while kRun are no-ops.
                scheduler.release_async(32, 32)
                for _ in range(1500):
                    scheduler.release_async(8, 8)
            loss = model(paddle.to_tensor(inputs)).square().mean()
            loss.backward()
            if (
                scheduler is not None
                and not config.tail_full_sm_profile
                and step_index == 1
            ):
                gin_core = paddle.base.core.gin_overlap
                if micro_index == 0:
                    # Partial mask before buckets are full: exercises window
                    # blockers (not-ready / prev-pending / op-not-selected).
                    scheduler.release(
                        gin_core.INTRA_COPY | gin_core.INTRA_SUM, 16, 0
                    )
                elif micro_index == len(step_inputs) - 1:
                    all_ops = (
                        gin_core.INTRA_COPY
                        | gin_core.INTRA_SUM
                        | gin_core.PUT
                        | gin_core.FINAL_SUM
                        | gin_core.GATHER
                    )
                    scheduler.release(all_ops, 16, 64)
        if scheduler is not None and config.tail_full_sm_profile:
            # Drain backward kernels on the compute stream before recording
            # prof_bwd_end_event_ and entering FinishStep(). On step 1
            # (release_async), any op finishing before bwd_end_ms is causally
            # guaranteed to have launched before FinishStep().
            paddle.device.synchronize()
            if step_index == 1:
                dist.barrier()
            scheduler.record_profile_bwd_end()
            paddle.device.synchronize()
        elif scheduler is not None and step_index == 1:
            scheduler.record_profile_bwd_end()
        step_layout = (
            record.sharding_optimizer._gin_scheduler_state[0]
            if scheduler is not None and config.tail_full_sm_profile
            else None
        )
        if extra_scales is not None and not config.gin_overlap:
            with paddle.no_grad():
                for param in model.parameters():
                    c = extra_scales.get(param.name, 1.0)
                    if c != 1.0 and param.main_grad is not None:
                        param.main_grad.scale_(c)
        _current_all_gather_batches.clear()
        optimizer.step()
        optimizer.clear_grad()
        if scheduler is not None:
            prof = scheduler.get_step_profile()
            if config.tail_full_sm_profile:
                _assert_tail_full_sm_profile(
                    prof,
                    expected_step=step_index + 1,
                    layout=step_layout,
                    expect_upgraded=(step_index != 1),
                )
            elif step_index == 1:
                _assert_step_profile(
                    prof,
                    expected_step=step_index + 1,
                    num_buckets=len(record.sharding_optimizer._gin_buckets),
                    expect_2d=(config.optimizer == "muon"),
                    expect_expert=config.use_expert_buckets,
                )
            else:
                assert prof is None, (step_index, prof)
        record.all_gather_batches.append(list(_current_all_gather_batches))
        record.params.append([param.numpy() for param in model.parameters()])
    return record


def _assert_tail_full_sm_profile(prof, expected_step, layout, expect_upgraded):
    """Checks pre-FinishStep vs FinishStep full-SM block counts across steps.

    FinishStep() records bwd_end_event_ without blocking the host, and the
    proxy thread upgrades tail sum blocks lazily when cudaEventQuery returns
    cudaSuccess. Under direct FinishStep() handover (expect_upgraded=True) with
    intra-node recv-pool slot reuse, any bucket at or after the first same-step
    predecessor in layout.dense_order can only launch after the peer returns a
    credit for an earlier bucket's INTRA_COPY, which waited on handover_mark_
    recorded after bwd_end_event_ on the compute stream. That causal chain
    guarantees bwd_end_event_ has completed on the GPU, so every such bucket
    must strictly use the upgraded full-SM block counts, while earlier buckets
    may legally use either the initial or upgraded counts monotonically. Under
    release_async(32, 32) (expect_upgraded=False), every bucket must stay in
    {32, upgraded} (proving repeated release_async calls while kRun are
    no-ops), upgrade monotonically, and any op completing before bwd_end_ms
    must strictly use 32 blocks.
    """
    assert prof is not None, "expected step profile when profiling is enabled"
    assert prof["step"] == expected_step, prof["step"]
    dense_order = layout.dense_order
    num_buckets = len(dense_order)
    assert prof["num_buckets"] == num_buckets, prof["num_buckets"]
    assert len(prof["buckets"]) == num_buckets, len(prof["buckets"])
    assert prof["bwd_end_ms"] is not None, prof
    bwd_end_ms = prof["bwd_end_ms"]

    sm_count = paddle.device.cuda.get_device_properties().multi_processor_count
    full_intra = max(16, 2 * sm_count)
    full_final = max(64, 4 * sm_count)
    if expect_upgraded:
        init_intra, init_final = 16, 64
        upgraded_intra, upgraded_final = full_intra, full_final
        intra_distance = layout.distance[0]
        first_same_step_pos = next(
            (
                pos
                for pos, bucket_id in enumerate(dense_order)
                if intra_distance[bucket_id] <= pos
            ),
            None,
        )
        assert first_same_step_pos is not None, (dense_order, intra_distance)
    else:
        init_intra, init_final = 32, 32
        upgraded_intra = max(32, full_intra)
        upgraded_final = max(32, full_final)
        first_same_step_pos = None

    buckets_by_id = {bp["b"]: bp for bp in prof["buckets"]}
    saw_intra_upgrade = False
    saw_final_upgrade = False
    for pos, bucket_id in enumerate(dense_order):
        bp = buckets_by_id[bucket_id]
        ops = bp["ops"]
        assert "intra_sum" in ops and "final_sum" in ops, bp
        intra_rec = ops["intra_sum"]
        final_rec = ops["final_sum"]
        intra_blocks = intra_rec[4]
        final_blocks = final_rec[4]
        assert intra_rec[2] == 1 and final_rec[2] == 1, bp
        assert intra_blocks in (init_intra, upgraded_intra), (
            expected_step,
            expect_upgraded,
            sm_count,
            pos,
            bp,
        )
        assert final_blocks in (init_final, upgraded_final), (
            expected_step,
            expect_upgraded,
            sm_count,
            pos,
            bp,
        )
        if saw_intra_upgrade:
            assert intra_blocks == upgraded_intra, (expected_step, pos, bp)
        if saw_final_upgrade:
            assert final_blocks == upgraded_final, (expected_step, pos, bp)
        if intra_blocks == upgraded_intra and upgraded_intra > init_intra:
            saw_intra_upgrade = True
            assert final_blocks == upgraded_final, (expected_step, pos, bp)
        if final_blocks == upgraded_final and upgraded_final > init_final:
            saw_final_upgrade = True

        if expect_upgraded:
            if pos >= first_same_step_pos:
                assert intra_blocks == upgraded_intra, (
                    expected_step,
                    sm_count,
                    pos,
                    first_same_step_pos,
                    bp,
                )
                assert final_blocks == upgraded_final, (
                    expected_step,
                    sm_count,
                    pos,
                    first_same_step_pos,
                    bp,
                )
                assert intra_blocks >= 2 * sm_count, bp
                assert final_blocks >= 4 * sm_count, bp
        else:
            if intra_rec[1] < bwd_end_ms:
                assert intra_blocks == init_intra, (
                    expected_step,
                    bwd_end_ms,
                    pos,
                    bp,
                )
            if final_rec[1] < bwd_end_ms:
                assert final_blocks == init_final, (
                    expected_step,
                    bwd_end_ms,
                    pos,
                    bp,
                )


def _assert_step_profile(
    prof, expected_step, num_buckets, expect_2d, expect_expert=False
):
    """Checks the GPU-event step profile returned by get_step_profile()."""
    gin_core = paddle.base.core.gin_overlap
    partial_mask = gin_core.INTRA_COPY | gin_core.INTRA_SUM
    all_ops_mask = (
        gin_core.INTRA_COPY
        | gin_core.INTRA_SUM
        | gin_core.PUT
        | gin_core.FINAL_SUM
        | gin_core.GATHER
    )
    assert prof is not None, "expected step profile when profiling is enabled"
    assert prof["step"] == expected_step, prof["step"]
    assert prof["num_buckets"] == num_buckets, prof["num_buckets"]
    assert prof["bwd_end_ms"] is not None and prof["bwd_end_ms"] >= 0.0, prof
    assert prof["finish_end_ms"] >= prof["bwd_end_ms"], prof
    assert prof["finish_cpu_ms"]["total_ms"] >= 0.0, prof["finish_cpu_ms"]
    assert len(prof["windows"]) >= 2, prof["windows"]
    assert prof["window_marks_recorded"] == 1, prof
    w0, w1 = prof["windows"][0], prof["windows"][1]
    # w0 released 0 buckets, so the window mark was lazily skipped.
    assert w0["gpu_ms"] is None, w0
    assert w0["ops_mask"] == partial_mask, w0
    assert w0["intra_blocks"] == 16 and w0["final_blocks"] == 0, w0
    assert w0["max_bucket_bytes"] == 0, w0
    assert w0["released"] == [0] * 7, w0
    assert w0["blockers"] == [
        gin_core.PROF_BLOCKER_NOT_READY,
        gin_core.PROF_BLOCKER_PREV_OP_PENDING,
        gin_core.PROF_BLOCKER_OP_NOT_SELECTED,
        gin_core.PROF_BLOCKER_OP_NOT_SELECTED,
        gin_core.PROF_BLOCKER_OP_NOT_SELECTED,
        gin_core.PROF_BLOCKER_OP_NOT_SELECTED,
    ], w0
    assert w1["gpu_ms"] is not None and w1["gpu_ms"] >= 0.0, (w0, w1)
    assert w1["ops_mask"] == all_ops_mask, w1
    assert w1["intra_blocks"] == 16 and w1["final_blocks"] == 64, w1
    assert len(w1["released"]) == 7 and len(w1["blockers"]) == 6, w1
    assert 1 <= w1["released"][0] <= num_buckets, w1
    if expect_expert:
        assert prof["num_expert"] == 2, prof
        assert prof["expert_size"] == SHARDING_DEGREE, prof
        assert w1["released"][3] >= 1, w1
    else:
        assert w1["blockers"][3] == gin_core.PROF_BLOCKER_DONE, w1
        assert w1["blockers"][5] == gin_core.PROF_BLOCKER_DONE, w1
    assert len(prof["buckets"]) == num_buckets, len(prof["buckets"])
    saw_2d = False
    saw_expert = False
    for bp in prof["buckets"]:
        assert bp["ready_ms"] is not None and bp["ready_ms"] >= 0.0, bp
        ops = bp["ops"]
        if bp["kind"] == gin_core.EXPERT_BUCKET:
            saw_expert = True
            assert "intra_copy" not in ops and "intra_sum" not in ops, bp
            assert "put" in ops and "final_sum" in ops, bp
            assert bp["shard_bytes"] >= 1024 * 1024, bp
        else:
            assert "intra_copy" in ops and "intra_sum" in ops, bp
            assert "put" in ops and "final_sum" in ops, bp
        for op_name, rec in ops.items():
            expected_len = 5 if op_name in ("intra_sum", "final_sum") else 4
            assert len(rec) == expected_len, (op_name, rec)
            assert rec[1] >= rec[0], (op_name, rec)
            if expected_len == 5:
                assert rec[4] > 0, (op_name, rec)
        if bp["is_2d"]:
            saw_2d = True
            if not bp["is_owner"]:
                assert "gather" in ops, bp
    if expect_2d:
        assert saw_2d, "expected at least one 2D bucket in Muon profile"
    if expect_expert:
        assert saw_expert, "expected expert buckets in profile"


def _assert_bitwise_equal(actual, expected, what):
    assert actual.dtype == expected.dtype and actual.shape == expected.shape, (
        what,
        actual.dtype,
        expected.dtype,
        actual.shape,
        expected.shape,
    )
    if actual.tobytes() != expected.tobytes():
        differing = np.flatnonzero(
            actual.view(np.uint32) != expected.view(np.uint32)
        )
        first = differing[0]
        raise AssertionError(
            f"rank {dist.get_rank()}: {what}: {differing.size} of "
            f"{actual.size} elements differ, first at {first}: "
            f"{actual.flat[first]!r} vs {expected.flat[first]!r} (max abs "
            f"diff {np.max(np.abs(actual - expected))})"
        )


def _assert_same_params(run, baseline):
    for step, (params, baseline_params) in enumerate(
        zip(run.params, baseline.params)
    ):
        for index, (param, baseline_param) in enumerate(
            zip(params, baseline_params)
        ):
            _assert_bitwise_equal(
                param,
                baseline_param,
                f"{run.config.name} vs {baseline.config.name}: parameter "
                f"{index} after step {step}",
            )


def _gin_order_reference(local_grads_by_rank, rank, is_expert=False):
    """The reduced gradients as gin_overlap computes them on `rank` (sum.h):
    for dense buckets on one node, the intra-node sum from 0 over the sources
    in ring order starting at rank + 1 (here the peer, then this rank), then
    the final sum over the single node from 0, each term
    __fadd_rn(sum, __fmul_rn(value, 1/2)). For expert buckets, no intra-node
    sum runs: each rank puts its peer shard via PutKernel and runs final sum
    over the expert group in ring order starting at rank + 1.
    numpy float32 additions and multiplications round to nearest like
    __fadd_rn / __fmul_rn. With two sources the order cannot change a bit
    (IEEE addition is commutative), so the same formula holds for the
    shards of a 2D bucket that the other rank reduced before the gather."""
    zero = np.float32(0)
    peer = (rank + 1) % SHARDING_DEGREE
    scale = np.float32(1.0 / SHARDING_DEGREE)
    if is_expert:
        return (zero + local_grads_by_rank[peer] * scale) + (
            local_grads_by_rank[rank] * scale
        )
    node_sum = (zero + local_grads_by_rank[peer]) + local_grads_by_rank[rank]
    return zero + node_sum * scale


def _assert_reduced_grads_match_reference(run, baseline, moe_group=None):
    """The reduced gradients of `run` against the gin-order reference built
    from the gradients of every rank recorded by `baseline` (the run without
    gin_overlap, whose local gradients are the same as long as the
    parameters are)."""
    rank = dist.get_rank()
    buckets = _buckets(baseline.sharding_optimizer)
    for step, (reduced, local_grads) in enumerate(
        zip(run.reduced_grads, baseline.local_grads_by_rank)
    ):
        assert sorted(reduced) == sorted(
            index
            for index, bucket in enumerate(buckets)
            if _reduced_range(bucket, rank) is not None
        ), (run.config.name, step, sorted(reduced))
        for index, values in reduced.items():
            begin, end = _reduced_range(buckets[index], rank)
            is_expert = (
                moe_group is not None
                and buckets[index]._comm_group.id == moe_group.id
            )
            reference = _gin_order_reference(
                [grads[begin:end] for grads in local_grads[index]],
                rank,
                is_expert=is_expert,
            )
            _assert_bitwise_equal(
                values,
                reference,
                f"{run.config.name}: reduced gradients of bucket {index} in "
                f"step {step} vs the gin-order reference",
            )


def _assert_fused_all_gather_batches(run, expect_several_batches):
    """param_allgather_fuse_mb > 0: every reduce_scatter bucket goes
    through the fused all_gather in every step, and with
    expect_several_batches in more than one batch, at least one of them with
    several buckets; 0: no fused all_gather."""
    num_buckets = sum(
        bucket._act == HOOK_ACTION.REDUCE_SCATTER
        for bucket in _buckets(run.sharding_optimizer)
    )
    for step, batches in enumerate(run.all_gather_batches):
        if run.config.param_allgather_fuse_mb <= 0:
            assert batches == [], (run.config.name, step, batches)
            continue
        assert sum(batches) == num_buckets, (
            run.config.name,
            step,
            batches,
            num_buckets,
        )
        if expect_several_batches:
            assert len(batches) > 1 and max(batches) > 1, (
                run.config.name,
                step,
                batches,
            )


def _owners_of_2d_params(sharding_optimizer, model):
    """Owner (sharding rank) of each parameter of the model kept whole by
    MuonShardingOptimizer, None for the others, in parameter order."""
    owners = {
        param_name: owner
        for owners_of_color in (
            sharding_optimizer._param2rank_2d_by_color.values()
        )
        for param_name, owner in owners_of_color.items()
    }
    return [owners.get(param.name) for param in model.parameters()]


def run_fused_all_gather_and_owner_partition(initial_weights, micro_batches):
    """Part A: the sharding stage1 options of gin_overlap's PR that also work
    without gin_overlap, each against the same run with the option off."""
    adamw_baseline = _train(
        RunConfig("adamw", "adamw"), initial_weights, micro_batches
    )
    adamw_fused = _train(
        RunConfig(
            "adamw fused all_gather",
            "adamw",
            param_allgather_fuse_mb=PARAM_ALLGATHER_FUSE_MB,
        ),
        initial_weights,
        micro_batches,
    )
    _assert_fused_all_gather_batches(adamw_baseline, False)
    _assert_fused_all_gather_batches(adamw_fused, True)
    _assert_same_params(adamw_fused, adamw_baseline)

    muon_baseline = _train(
        RunConfig("muon", "muon"), initial_weights, micro_batches
    )
    muon_owner_partition = _train(
        RunConfig(
            "muon owner partition",
            "muon",
            muon_owner_partition_mb=MUON_OWNER_PARTITION_MB,
        ),
        initial_weights,
        micro_batches,
    )
    muon_fused = _train(
        RunConfig(
            "muon fused all_gather",
            "muon",
            param_allgather_fuse_mb=PARAM_ALLGATHER_FUSE_MB,
        ),
        initial_weights,
        micro_batches,
    )
    # comm_buffer_size_MB spreads the 2D weights over both ranks, the large
    # owner partition puts them all on one rank.
    baseline_owners = {o for o in muon_baseline.owners_2d if o is not None}
    partition_owners = {
        o for o in muon_owner_partition.owners_2d if o is not None
    }
    assert baseline_owners == {0, 1}, muon_baseline.owners_2d
    assert len(partition_owners) == 1, muon_owner_partition.owners_2d
    # Muon keeps only the biases and the head in reduce_scatter buckets
    # (one bucket), so its fused all_gather has a single batch.
    _assert_fused_all_gather_batches(muon_baseline, False)
    _assert_fused_all_gather_batches(muon_fused, False)
    _assert_same_params(muon_owner_partition, muon_baseline)
    _assert_same_params(muon_fused, muon_baseline)


def _dense_recv_pool_lower_bound(sharding_optimizer):
    """Smallest dense recv pool gin_overlap accepts for these buckets on one
    node: the largest intra-node slot (the peer's shard, 256 B aligned),
    rounded up to 4 KB (grad_comm_scheduler._Layout._recv_pool). The
    inter-node segment is empty with one node."""

    def round_up(nbytes, alignment):
        return (nbytes + alignment - 1) // alignment * alignment

    largest_slot = max(
        round_up(_bucket_numel(bucket) // SHARDING_DEGREE * 4, 256)
        for bucket in _buckets(sharding_optimizer)
    )
    return round_up(largest_slot, 4096)


def _expert_recv_pool_lower_bound(sharding_optimizer, moe_group):
    """Smallest expert recv pool gin_overlap accepts for expert buckets:
    the largest expert slot (expert_size rows of shard_numel floats, 256 B
    aligned), rounded up to 4 KB."""

    def round_up(nbytes, alignment):
        return (nbytes + alignment - 1) // alignment * alignment

    largest_slot = max(
        round_up(
            SHARDING_DEGREE * (_bucket_numel(bucket) // SHARDING_DEGREE) * 4,
            256,
        )
        for bucket in _buckets(sharding_optimizer)
        if bucket._comm_group.id == moe_group.id
    )
    return round_up(largest_slot, 4096)


def _assert_gin_run(
    run,
    expect_slot_reuse,
    expect_expert=False,
    expect_expert_slot_reuse=False,
):
    """The run went through gin_overlap: every bucket is in its scheduler,
    which completed every step; the intra-node recv segment reuses slots
    within a step only when the pool is that small."""
    sharding_optimizer = run.sharding_optimizer
    scheduler = sharding_optimizer._gin_scheduler
    assert scheduler is not None, run.config.name
    assert scheduler.completed_steps() == STEPS, scheduler.completed_steps()
    buckets = _buckets(sharding_optimizer)
    assert {id(b) for b in sharding_optimizer._gin_buckets} == {
        id(b) for b in buckets
    }
    layout, dense_windows, _ = sharding_optimizer._gin_scheduler_state
    assert dense_windows.gin_rail_only is True, dense_windows.gin_rail_only
    assert 1 <= dense_windows.gin_contexts <= 2, dense_windows.gin_contexts
    num_dense = len(layout.dense_order)
    intra_distance = layout.distance[0]
    assert len(intra_distance) == num_dense > 1, intra_distance
    if expect_slot_reuse:
        assert not layout.auto_sized[0], layout.auto_sized
        assert min(intra_distance.values()) < num_dense, intra_distance
    else:
        assert layout.auto_sized[0], layout.auto_sized
        assert set(intra_distance.values()) == {num_dense}, intra_distance
    if expect_expert:
        num_expert = len(layout.expert_order)
        assert num_expert == 2, layout.expert_order
        assert all(
            n // SHARDING_DEGREE * 4 >= 1024 * 1024
            for n in layout.expert_numels
        ), layout.expert_numels
        expert_distance = layout.distance[2]
        assert len(expert_distance) == num_expert, expert_distance
        if expect_expert_slot_reuse:
            assert not layout.auto_sized[2], layout.auto_sized
            assert min(expert_distance.values()) < num_expert, expert_distance


def _assert_gin_extra_grad_scale_run(run):
    sharding_optimizer = run.sharding_optimizer
    scheduler = sharding_optimizer._gin_scheduler
    assert scheduler is not None, run.config.name
    assert scheduler.completed_steps() == STEPS, scheduler.completed_steps()
    buckets = _buckets(sharding_optimizer)
    pure_gin = [
        b
        for b in buckets
        if b._gin_scheduler is not None and b._gin_extra_grad_scale == 4.0
    ]
    mixed_gin = [
        b
        for b in buckets
        if b._gin_scheduler is not None
        and b._gin_extra_grad_scale is None
        and b._post_extra_param_scales
    ]
    fallback_uniform = [
        b
        for b in buckets
        if b._gin_scheduler is None and b._post_extra_grad_scale == 0.5
    ]
    assert len(pure_gin) >= 1, pure_gin
    assert len(mixed_gin) == 1, mixed_gin
    assert len(fallback_uniform) == 1, fallback_uniform


def run_gin(case, initial_weights, micro_batches):
    """Part B: gin_overlap against the same run without it. One case per
    process: a process builds one GinGradCommScheduler."""
    if case == GIN_MUON_EXTRA_GRAD_SCALE_CASE:
        baseline = _train(
            RunConfig(
                "muon extra_grad_scale",
                "muon",
                False,
                use_extra_grad_scales=True,
            ),
            initial_weights,
            micro_batches,
        )
        gin_run = _train(
            RunConfig(
                "muon gin_overlap extra_grad_scale",
                "muon",
                True,
                use_extra_grad_scales=True,
            ),
            initial_weights,
            micro_batches,
        )
        _assert_gin_extra_grad_scale_run(gin_run)
        _assert_same_params(gin_run, baseline)
        return

    if case == GIN_ADAMW_EXPERT_PUT_CASE:
        moe_group = dist.new_group(list(range(SHARDING_DEGREE)))
        hcg = fleet.get_hybrid_communicate_group()
        hcg.get_moe_sharding_parallel_group = lambda: moe_group
        baseline = _train(
            RunConfig("adamw expert", "adamw", use_expert_buckets=True),
            initial_weights,
            micro_batches,
            moe_group=moe_group,
        )
        expert_pool_gb = (
            _expert_recv_pool_lower_bound(
                baseline.sharding_optimizer, moe_group
            )
            / 2**30
        )
        gin_run = _train(
            RunConfig(
                "adamw gin_overlap expert put",
                "adamw",
                gin_overlap=True,
                expert_recv_pool_gb=expert_pool_gb,
                use_expert_buckets=True,
            ),
            initial_weights,
            micro_batches,
            moe_group=moe_group,
        )
        _assert_gin_run(
            gin_run,
            expect_slot_reuse=False,
            expect_expert=True,
            expect_expert_slot_reuse=True,
        )
        _assert_reduced_grads_match_reference(
            baseline, baseline, moe_group=moe_group
        )
        _assert_reduced_grads_match_reference(
            gin_run, baseline, moe_group=moe_group
        )
        _assert_same_params(gin_run, baseline)
        return

    optimizer = "muon" if case == GIN_MUON_CASE else "adamw"
    baseline = _train(
        RunConfig(optimizer, optimizer), initial_weights, micro_batches
    )
    gin_config = RunConfig(
        f"{optimizer} gin_overlap",
        optimizer,
        True,
        tail_full_sm_profile=(case == GIN_ADAMW_TAIL_FULL_SM_CASE),
    )
    expect_slot_reuse = case in (
        GIN_ADAMW_RECV_POOL_WRAP_CASE,
        GIN_ADAMW_TAIL_FULL_SM_CASE,
    )
    if expect_slot_reuse:
        gin_config.name += " small recv pool"
        gin_config.dense_recv_pool_gb = (
            _dense_recv_pool_lower_bound(baseline.sharding_optimizer) / 2**30
        )
    gin_run = _train(gin_config, initial_weights, micro_batches)
    _assert_gin_run(gin_run, expect_slot_reuse)
    _assert_reduced_grads_match_reference(baseline, baseline)
    _assert_reduced_grads_match_reference(gin_run, baseline)
    _assert_same_params(gin_run, baseline)


def main():
    case = os.environ[CASE_ENV]
    _init_fleet()
    rank = dist.get_rank()
    initial_weights = _initial_weights(
        include_expert=(case == GIN_ADAMW_EXPERT_PUT_CASE)
    )
    micro_batches = _micro_batches(rank)
    if case == PART_A_CASE:
        run_fused_all_gather_and_owner_partition(initial_weights, micro_batches)
    elif case in GIN_CASES:
        run_gin(case, initial_weights, micro_batches)
    else:
        raise ValueError(f"unknown {CASE_ENV}={case}")
    dist.barrier()
    print(f"rank {rank}: {case} passed")


if __name__ == "__main__":
    main()
