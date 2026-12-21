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

import tempfile
import unittest

import numpy as np
from dygraph_group_fsdp import (
    HIDDEN,
    INTER,
    ElementwiseInner,
    GroupedNormClip,
    KeepWholeInner,
    StandardMLPExpert,
    init_moe_dist,
)

import paddle
from paddle import nn
from paddle.distributed import fleet
from paddle.distributed.fleet.utils.mix_precision_utils import MixPrecisionLayer
from paddle.distributed.fsdp.fully_shard import fully_shard
from paddle.optimizer.mixed_inner_optimizer import MixedInnerOptimizer


class SelfAttention(nn.Layer):
    def __init__(self, proj_name):
        super().__init__()
        self.qkv = nn.Linear(HIDDEN, 3 * HIDDEN, bias_attr=False)
        self.proj = nn.Linear(
            HIDDEN,
            HIDDEN,
            weight_attr=paddle.ParamAttr(name=proj_name),
            bias_attr=False,
        )

    def forward(self, x):
        q, k, v = self.qkv(x).chunk(3, axis=-1)
        scores = paddle.matmul(q, k, transpose_y=True) * HIDDEN**-0.5
        attention = nn.functional.softmax(scores, axis=-1)
        return self.proj(paddle.matmul(attention, v))


class Block(nn.Layer):
    def __init__(self):
        super().__init__()
        # Stage1's proj_extra shares a prefix with a fused buffer.
        proj_name = paddle.utils.unique_name.generate("fuse_params_0_proj")
        self.self_attn = SelfAttention(proj_name)
        self.proj_extra = nn.Linear(
            HIDDEN,
            HIDDEN,
            weight_attr=paddle.ParamAttr(name=proj_name + "_extra"),
            bias_attr=False,
        )
        self.mlp = StandardMLPExpert(HIDDEN, INTER)

    def forward(self, x):
        x = x + self.self_attn(x)
        return x + self.mlp(x) + self.proj_extra(x)


def build_model():
    return nn.Sequential(
        *(Block() for _ in range(3)), nn.Linear(HIDDEN, 1, bias_attr=False)
    )


def logical_state(model, opt, elementwise, ctx):
    # Stage1 and FSDP slice the same logical parameters at different offsets.
    # Drop padding and join the two ranks' slices before comparing bytes.
    pieces = {}
    bm = ctx.buffer_manager if ctx is not None else None
    for name, param in model.named_parameters():
        if bm is not None and param.name in bm.param_to_buffer_id:
            group = bm.buffer_groups[bm.param_to_buffer_id[param.name]]
            buf = group.params_buffer
            shard = buf.param_shard(param)
            if shard is None:
                continue
            lo, hi, part = shard
            offset = part.start
            weight = buf.data_buffer
            grad = group.grads_buffer.data_buffer
        else:
            (bucket,) = opt.param2bucket[param.name]
            view = bucket._sharding_param_grad_view[param.name]
            offset = view._param_begin - view._index
            lo = 0
            hi = min(
                view._param_end - view._param_begin,
                int(np.prod(param.shape)) - offset,
            )
            if hi <= 0:
                continue
            weight = opt._slice_params[param.name]
            grad = view._slice_grad
        for field, tensor in (
            ('weight', weight),
            ('gradient', grad),
            (
                'moment1',
                elementwise._get_accumulator(
                    elementwise._moment_acc_str, weight
                ),
            ),
        ):
            values = tensor.numpy().reshape(-1)[lo:hi].copy()
            pieces[name, field] = (offset, values)

    ranks = []
    paddle.distributed.all_gather_object(ranks, pieces)
    result = {}
    for name, param in model.named_parameters():
        for field in ('weight', 'gradient', 'moment1'):
            key = (name, field)
            parts = sorted(
                (r[key] for r in ranks if key in r), key=lambda p: p[0]
            )
            end = 0
            for offset, values in parts:
                assert offset == end, key
                end += values.size
            assert end == int(np.prod(param.shape)), key
            result[key] = np.concatenate([values for _, values in parts])
    return result


def train(
    model,
    batches,
    local,
    keep_whole,
    degree,
    checkpoint_dir,
    *,
    accum=1,
):
    whole, sliced = [], []
    for name, param in model.named_parameters():
        group = whole if keep_whole and name.endswith("qkv.weight") else sliced
        group.append(param)
    elementwise = ElementwiseInner(
        parameters=sliced, learning_rate=0.001, weight_decay=0.0
    )
    subs = [elementwise]
    clip = None
    if whole:
        subs.insert(
            0,
            KeepWholeInner(
                parameters=whole, learning_rate=0.001, weight_decay=0.0
            ),
        )
        clip = GroupedNormClip(1e6)
        clip.group_of = {p.name: 0 for p in model.parameters()}
        clip.comm_group = (
            fleet.get_hybrid_communicate_group().get_sharding_parallel_group()
        )
    inner = MixedInnerOptimizer(subs, learning_rate=0.001, grad_clip=clip)
    train_model = fleet.distributed_model(model)
    ctx = None
    if local:
        blocks = list(model.children())[:-1]
        units = nn.LayerList([block.self_attn for block in blocks])
        check = unittest.TestCase()
        for bad_degree in (0, -1, 2.0, True, False, 3):
            with check.assertRaisesRegex(ValueError, "positive divisor"):
                fully_shard(
                    units, stage1_optimizer=inner, fsdp_degree=bad_degree
                )
        fully_shard(
            units,
            stage1_optimizer=inner,
            fsdp_degree=degree,
            grad_accum_steps=accum,
        )
        ctx = units._fsdp_context
        for group in ctx.buffer_manager.buffer_groups:
            assert (
                inner._route[group.params_buffer.data_buffer.name]
                is inner._route[group.params[0].name]
            )
        with check.assertRaisesRegex(ValueError, "already has selected"):
            fully_shard(units, stage1_optimizer=inner)
        ctx.bind_checkpoint_model(model)
        ctx.bind_checkpoint_model(
            model
        )  # Wrapping the same model is idempotent.
    # Use the same FP32 main-gradient accumulation as the existing Fleet tests.
    train_model = MixPrecisionLayer(train_model)
    opt = fleet.distributed_optimizer(inner)
    steps = []
    for step, x in enumerate(batches):
        tokens_per_rank = 1 if keep_whole else 2 ** (step + 1)
        loss = train_model(x).square().mean()
        loss.backward()
        if accum == 2:
            if degree == 2:
                # Swap the two ranks' inputs so both local accumulation
                # and per-microbatch reduction sum the same pair (a + b).
                inputs = []
                paddle.distributed.all_gather(inputs, x)
                second = inputs[1 - paddle.distributed.get_rank()]
            else:
                second = x.flip([0])
            train_model(second).square().mean().backward()
        if local:
            # Trainer grad loops skip selected params by main_grad is None.
            for param in units.parameters():
                assert param.main_grad is None and param.grad is None
        if not keep_whole and not local:
            # Stage1 averages across ranks. Normalize only Attention here
            # to match FSDP's global token divisor on each step.
            for block in list(model.children())[:-1]:
                for param in block.self_attn.parameters():
                    param.main_grad.scale_(1.0 / tokens_per_rank)
        if local and (not keep_whole or step == 1 or degree == 1):
            tokens = tokens_per_rank * paddle.distributed.get_world_size()
            ctx.set_grad_sum_scale(1.0 / tokens)
        opt.step()
        if local:
            assert ctx.comm_manager.grad_sum_scale is None
        state = (
            {} if keep_whole else logical_state(model, opt, elementwise, ctx)
        )
        if step == 0 or keep_whole:
            if local and step == 0:
                selected_state = ctx.optimizer_sharded_state_dict(inner)
                assert selected_state or not ctx.model_checkpoint_keys
                for group in ctx.buffer_manager.buffer_groups:
                    assert ctx.owns_checkpoint_master(
                        group.params_buffer.data_buffer.name
                    )
            model_state = model.sharded_state_dict()
            checkpoint = opt.sharded_state_dict(model_state)
            if not keep_whole and accum == 1:
                tensors = {**model_state, **checkpoint}
                if local:
                    expected = {
                        key: value.local_tensor.numpy().copy()
                        for key, value in tensors.items()
                    }
                    with paddle.no_grad():
                        for value in tensors.values():
                            value.local_tensor.zero_()
                    paddle.distributed.load_state_dict(tensors, checkpoint_dir)
                    for key, value in tensors.items():
                        np.testing.assert_array_equal(
                            value.local_tensor.numpy(),
                            expected[key],
                            err_msg=key,
                        )
                else:
                    paddle.distributed.save_state_dict(tensors, checkpoint_dir)
                paddle.distributed.barrier()
            if keep_whole:
                pieces = {}
                for key, shard in {**model_state, **checkpoint}.items():
                    offset = (
                        shard.flattened_range.start if shard.is_flattened else 0
                    )
                    pieces[key] = (
                        offset,
                        shard.local_tensor.numpy().reshape(-1),
                    )
                gathered = []
                paddle.distributed.all_gather_object(gathered, pieces)
                for name, param in model.named_parameters():
                    for key in (name, f"{name}.moment1_0"):
                        parts = sorted(
                            (rank[key] for rank in gathered if key in rank),
                            key=lambda part: part[0],
                        )
                        unique = {}
                        for start, value in parts:
                            if start in unique:
                                np.testing.assert_array_equal(
                                    unique[start], value
                                )
                            else:
                                unique[start] = value
                        end = 0
                        for offset, value in unique.items():
                            assert offset == end, key
                            end += value.size
                        values = np.concatenate(list(unique.values()))
                        assert values.size == int(np.prod(param.shape)), key
                        state[key] = values
            keys = []
            paddle.distributed.all_gather_object(keys, list(checkpoint))
            all_keys = set().union(*keys)
            assert all_keys == {
                f"{name}.moment1_0" for name, _ in model.named_parameters()
            }
            model_keys = []
            paddle.distributed.all_gather_object(model_keys, list(model_state))
            assert set().union(*model_keys) == {
                name for name, _ in model.named_parameters()
            }
        state['loss'] = loss.numpy()
        steps.append(state)
        opt.clear_grad()
    return steps


def test_stage1_with_fsdp_modules():
    paddle.distributed.init_parallel_env()
    init_moe_dist(2)
    for keep_whole, degree, accum in (
        (False, None, 1),
        (True, 2, 1),
        (True, 1, 2),
        (False, 2, 2),
    ):
        with paddle.utils.unique_name.guard():
            compare_training(keep_whole, degree, accum)


def compare_training(keep_whole, degree, accum):
    paddle.seed(42)
    reference, model = build_model(), build_model()
    model.set_state_dict(reference.state_dict())
    paddle.seed(77 + paddle.distributed.get_rank())
    batches = [paddle.randn([2, 4, HIDDEN]) for _ in range(2)]
    with tempfile.TemporaryDirectory() as tmpdir:
        path = [tmpdir]
        paddle.distributed.broadcast_object_list(path, src=0)
        baseline = train(
            reference, batches, False, keep_whole, degree, path[0], accum=accum
        )
        selected = train(
            model, batches, True, keep_whole, degree, path[0], accum=accum
        )
        paddle.distributed.barrier()
    for step, (expected, actual) in enumerate(zip(baseline, selected), 1):
        assert expected.keys() == actual.keys()
        for key in expected:
            ref, got = expected[key], actual[key]
            if isinstance(key, tuple) and key[1] == "gradient":
                assert np.any(ref), (step, key)
            assert ref.dtype == got.dtype and ref.shape == got.shape
            np.testing.assert_array_equal(
                ref.reshape(-1).view(np.uint8),
                got.reshape(-1).view(np.uint8),
                err_msg=f"step {step}: {key}",
            )


if __name__ == '__main__':
    test_stage1_with_fsdp_modules()
