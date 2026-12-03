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

import os
import shutil
import tempfile

import numpy as np
from dygraph_group_fsdp import ACCUM_STEPS, TransformerLayer

import paddle
import paddle.nn.functional as F
from paddle import nn
from paddle.autograd import PyLayer
from paddle.distributed import fleet
from paddle.distributed.fsdp._fp8_utils import sync_ckpt_weight_to_main
from paddle.distributed.fsdp._fsdp_context import register_fsdp_context
from paddle.distributed.fsdp.fully_shard import fully_shard
from paddle.optimizer.muon import Muon, MuonParamInfo

EXPERTS, HIDDEN, INTER, TOKENS, LAYERS, STEPS = 4, 128, 128, 256, 3, 4
BLOCK = 128
FP8_ATTRS = (
    ("fp8_weight", "fp8_scale", False),
    ("fp8_weight_t", "fp8_scale_t", True),
)


def rand_data(seed, steps):
    paddle.seed(seed)
    return [paddle.randn([TOKENS, HIDDEN]) for _ in range(steps * ACCUM_STEPS)]


def block_quant(weights, transpose):
    w = weights.astype("float32")
    if transpose:
        w = w.transpose([0, 2, 1])
    num, rows, cols = w.shape
    blocks = w.reshape([num, rows // BLOCK, BLOCK, cols // BLOCK, BLOCK])
    scale = blocks.abs().max(axis=[2, 4], keepdim=True).clip(min=1e-12) / 448.0
    fp8 = (blocks / scale).astype(paddle.float8_e4m3fn)
    return (
        fp8.reshape([num * rows, cols]),
        scale.reshape([num * rows // BLOCK, cols // BLOCK]),
    )


def BlockQuantizer(
    keep_transpose, scale_dtype=paddle.float32, keep_expert_dim=False
):
    def quantize(weights, transpose):
        data, scale = block_quant(weights, transpose)
        scale = scale.astype(scale_dtype)
        if keep_expert_dim:
            num = weights.shape[0]
            data = data.reshape([num, -1, data.shape[-1]])
            scale = scale.reshape([num, -1, scale.shape[-1]])
        return data, scale

    quantize.block = BLOCK
    quantize.attrs = FP8_ATTRS if keep_transpose else FP8_ATTRS[:1]
    quantize.scale_dtype = scale_dtype
    quantize.keep_expert_dim = keep_expert_dim
    return quantize


def dequant(fp8, scale):
    s = paddle.repeat_interleave(scale.astype("float32"), BLOCK, axis=-2)
    out = fp8.astype("float32") * paddle.repeat_interleave(s, BLOCK, axis=-1)
    return out.reshape([EXPERTS, -1, out.shape[-1]])


class FP8ExpertGEMM(PyLayer):
    @staticmethod
    def forward(ctx, x, weight):
        ctx.save_for_backward(x)
        ctx.weight = weight
        if getattr(weight, "fp8_weight_t", None) is not None:
            w_nk = dequant(weight.fp8_weight_t, weight.fp8_scale_t)
        else:
            w_nk = dequant(weight.fp8_weight, weight.fp8_scale).transpose(
                [0, 2, 1]
            )
        return paddle.matmul(x, w_nk, transpose_y=True)

    @staticmethod
    def backward(ctx, dy):
        (x,) = ctx.saved_tensor()
        w = dequant(ctx.weight.fp8_weight, ctx.weight.fp8_scale)
        dx = paddle.matmul(dy, w, transpose_y=True)
        dw = paddle.matmul(x, dy, transpose_x=True)
        if getattr(ctx.weight, "_test_fp32_grad", False):
            assert dw.dtype == paddle.float32
            grad = dw
            if hasattr(ctx.weight, "_fsdp_grad_to_param_layout"):
                grad = dw.transpose([0, 2, 1])
            ctx.weight._fused_kernel_fp32_grad = grad
        # Autograd must see the parameter's original shape in both layouts.
        return dx, dw.astype("bfloat16")


class GroupedExpertLayer(TransformerLayer):
    def __init__(self, fp8):
        nn.Layer.__init__(self)
        self.gemm = FP8ExpertGEMM.apply if fp8 else paddle.matmul
        self.attn = nn.Linear(HIDDEN, HIDDEN, bias_attr=False)
        self.weight1 = self.create_parameter(
            [EXPERTS, HIDDEN, 2 * INTER], dtype="bfloat16"
        )
        self.weight2 = self.create_parameter(
            [EXPERTS, INTER, HIDDEN], dtype="bfloat16"
        )

    def forward(self, x):
        x = x + self.attn(x)
        h = self.gemm(x.reshape([EXPERTS, -1, HIDDEN]), self.weight1)
        h = F.silu(h[..., :INTER]) * h[..., INTER:]
        return x + 0.1 * self.gemm(h, self.weight2).reshape([-1, HIDDEN])


class GroupedExpertModel(nn.Layer):
    def __init__(self, fp8, layers=LAYERS):
        super().__init__()
        self.embed = nn.Linear(HIDDEN, HIDDEN, bias_attr=False)
        self.layers = nn.LayerList(
            [GroupedExpertLayer(fp8) for _ in range(layers)]
        )
        self.head = nn.Linear(HIDDEN, 1, bias_attr=False)
        # Alone in its (bf16) buffer, so rank 1's shard is only padding.
        self.scale = self.create_parameter(
            [1],
            dtype="bfloat16",
            default_initializer=nn.initializer.Constant(1.0),
        )

    def forward(self, x):
        x = self.embed(x)
        for layer in self.layers:
            x = layer(x)
        x = self.head(x)
        return x * self.scale.astype(x.dtype)


def experts(model):
    return [w for layer in model.layers for w in (layer.weight1, layer.weight2)]


def build_grouped(
    fp8,
    quantizer=None,
    muon=False,
    multi_precision=True,
    group=None,
    layers=LAYERS,
    **fsdp_kwargs,
):
    if group is None:
        hcg = fleet.get_hybrid_communicate_group()
        group = hcg.get_sharding_parallel_group()
    paddle.seed(2026)
    model = GroupedExpertModel(fp8, layers=layers)
    for p in experts(model):
        p.is_moe_param = True
        p.expert = True
        p.color = {"color": "moe_expert", "group": group}
        if quantizer is not None:
            p._fsdp_fp8_quantizer = quantizer
    params = model.parameters()
    if muon:
        names = {p.name for p in experts(model)}
        for p in params:
            p.keep_whole = p.name in names
        opt = Muon(
            learning_rate=1e-3,
            parameters=params,
            weight_decay=0.0,
            muon_param_info_map={
                p.name: MuonParamInfo(use_muon=p.keep_whole) for p in params
            },
            ns_per_matrix=True,
            multi_precision=multi_precision,
        )
    else:
        opt = paddle.optimizer.AdamW(
            learning_rate=1e-3,
            parameters=params,
            weight_decay=0.0,
            multi_precision=multi_precision,
        )
    model = fully_shard(
        model,
        optimizer=opt,
        grad_accum_steps=ACCUM_STEPS,
        **fsdp_kwargs,
    )
    return model, opt, model._fsdp_context


def train_steps(model, opt, data, steps):
    losses = []
    for step in steps:
        for x in data[step * ACCUM_STEPS :][:ACCUM_STEPS]:
            loss = (model(x) ** 2).mean()
            losses.append(loss._md5sum())
            loss.backward()
        opt.step()
        opt.clear_grad()
    return losses


@paddle.no_grad()
def expected_caches(ctx, model, quantizer):
    bm, fulls, caches = ctx.buffer_manager, {}, {}
    for layer in model.layers:
        for w in (layer.weight1, layer.weight2):
            buf = bm.buffer_groups[bm.param_to_buffer_id[w.name]].params_buffer
            if buf.unique_key not in fulls:
                if not buf.is_sharded:  # one-rank group: the shard is whole
                    fulls[buf.unique_key] = buf.data_buffer
                else:
                    parts = []
                    paddle.distributed.all_gather(
                        parts, buf.data_buffer, group=buf.fsdp_group
                    )
                    fulls[buf.unique_key] = paddle.concat(parts)
            begin = buf.param_offsets[w.name]
            full = fulls[buf.unique_key][begin : begin + int(np.prod(w.shape))]
            full = full.astype(w.dtype).reshape(w.shape)
            caches[w.name] = [
                quantizer(full, transpose)
                for _, _, transpose in quantizer.attrs
            ]
    return caches


@paddle.no_grad()
def check_caches(layer, expected, quantizer):
    md5s = []
    for w in (layer.weight1, layer.weight2):
        num, kn, nn = w.shape
        for (d, s, transpose), (ref_data, ref_scale) in zip(
            quantizer.attrs, expected[w.name]
        ):
            rows, cols = (nn, kn) if transpose else (kn, nn)
            data, scale = getattr(w, d), getattr(w, s)
            if quantizer.keep_expert_dim:
                data_shape = [num, rows, cols]
                scale_shape = [num, rows // BLOCK, cols // BLOCK]
            else:
                data_shape = [num * rows, cols]
                scale_shape = [num * rows // BLOCK, cols // BLOCK]
            assert data.shape == data_shape, (d, data.shape, data_shape)
            assert scale.shape == scale_shape, (s, scale.shape, scale_shape)
            assert data.dtype == paddle.float8_e4m3fn, data.dtype
            assert scale.dtype == quantizer.scale_dtype, scale.dtype
            # Compare flat content independently of the 2D/3D view shapes.
            actual = [t.flatten()._md5sum() for t in (data, scale)]
            reference = [t.flatten()._md5sum() for t in (ref_data, ref_scale)]
            assert actual == reference, (w.name, d, "fp8 cache differs")
            np.testing.assert_array_equal(
                dequant(data, scale).numpy(),
                dequant(ref_data, ref_scale).numpy(),
                err_msg=f"{w.name}: {d} dequantization",
            )
            md5s += actual
    return md5s


def train_fp8(
    keep_transpose,
    fp8_gather,
    data,
    muon=False,
    mp=True,
    group=None,
    **fsdp_kwargs,
):
    quantizer = BlockQuantizer(keep_transpose)
    model, opt, ctx = build_grouped(
        True,
        quantizer=quantizer if fp8_gather else None,
        muon=muon,
        multi_precision=mp,
        group=group,
        **fsdp_kwargs,
    )
    groups = ctx.buffer_manager.buffer_groups
    fp8_groups = [g for g in groups if g.params_buffer.fp8 is not None]
    assert len(fp8_groups) == LAYERS * fp8_gather
    if muon:
        assert all(g.keep_whole and g.whole_shard_numel for g in fp8_groups)
    ctx.all_gather_params()

    attrs = [a for d, s, _ in quantizer.attrs for a in (d, s)]
    n_caches = len(experts(model)) * len(attrs)

    def record_caches(layer, *_):
        # Within the unit: caches are released once it is done.
        if len(caches[-1]) < n_caches:
            caches[-1] += check_caches(layer, expected, quantizer)

    for layer in model.layers:
        layer.register_forward_post_hook(record_caches)
    losses, caches = [], []
    for step in range(STEPS):
        if not fp8_gather:  # reference: quantize the full bf16 weight
            expected = {}
            with paddle.no_grad(), ctx.unshard_params(experts(model)):
                for w in experts(model):
                    expected[w.name] = []
                    for d, s, transpose in quantizer.attrs:
                        fp8, scale = quantizer(w, transpose)
                        setattr(w, d, fp8)
                        setattr(w, s, scale)
                        expected[w.name].append((fp8, scale))
        else:
            expected = expected_caches(ctx, model, quantizer)
        caches.append([])
        losses += train_steps(model, opt, data, [step])
        assert len(caches[-1]) == n_caches, f"step {step}: missing fp8 caches"
        if fp8_gather:
            assert not hasattr(model.layers[0].weight1, "fp8_weight")
            for g in fp8_groups:  # fp32 main iff an fp32 master; no master
                main = g.params_buffer.data_buffer
                main_dtype = paddle.float32 if mp else g.dtype
                assert main.dtype == main_dtype, main.dtype
                names = [main.name] + [p.name for p in g.params]
                assert not set(names) & set(opt._master_weights)
                assert all(p.dtype == g.dtype for p in g.params)
    if fp8_gather:
        try:
            with ctx.unshard_params(list(model.parameters())):
                pass
        except RuntimeError:
            pass
        else:
            raise AssertionError("unshard_params must refuse fp8 groups")
    return losses, caches


def run_fp8_gather():
    """Shard quantization + fp8 gather == quantizing the full weight."""
    data = rand_data(7, STEPS)
    for keep_transpose, muon, mp in (
        (True, False, True),
        (False, False, True),
        (True, True, True),
        (True, False, False),
    ):
        ref = train_fp8(keep_transpose, False, data, muon, mp)
        new = train_fp8(keep_transpose, True, data, muon, mp)
        tag = f"{keep_transpose=} {muon=} {mp=}"
        # Only step 0 across runs: after an optimizer step, bf16 param +
        # master vs fp32 main may round differently on some archs (Volta).
        assert ref[1][0] == new[1][0], f"{tag}: fp8 caches differ"
        assert ref[0][:ACCUM_STEPS] == new[0][:ACCUM_STEPS], tag
        pooled = train_fp8(
            keep_transpose, True, data, muon, mp, buffer_pool="all"
        )
        assert pooled == new, f"{tag}: buffer pool changed the run"


def run_fp8_layout_pair():
    """FP16 scales and 3D caches with real fp32 gradient-layout conversion."""
    data = rand_data(17 + paddle.distributed.get_rank(), 2)
    quantizers = [
        BlockQuantizer(True, paddle.float16, keep_expert_dim=keep)
        for keep in (False, True)
    ]
    # One non-square expert layer suffices without expanding the CI matrix.
    runs = [build_grouped(True, quantizer=q, layers=1) for q in quantizers]
    expected, observed = [{}, {}], [[], []]
    calls, changed = {}, {}
    candidate, _, candidate_ctx = runs[1]
    bm = candidate_ctx.buffer_manager

    def make_converter(param):
        group = bm.buffer_groups[bm.param_to_buffer_id[param.name]]
        buf = group.grads_buffer
        shard = buf.param_shard(param)
        assert shard == group.params_buffer.param_shard(param)
        calls[param.name] = 0
        changed[param.name] = 0
        _, kn, nn = param.shape
        matrix_numel = kn * nn
        if shard is not None:
            lo, hi, param_slice = shard
            offset = buf.param_offsets[param.name]
            assert param_slice.start == buf.shard_start + lo - offset
            assert param_slice.stop == buf.shard_start + hi - offset
            assert hi - lo == param_slice.stop - param_slice.start
            assert param_slice.start % matrix_numel == 0
            assert param_slice.stop % matrix_numel == 0

        @paddle.no_grad()
        def convert(grad, param_slice):
            assert shard is not None, "conversion on a nonlocal parameter"
            lo, hi, expected_slice = shard
            assert param_slice == expected_slice
            assert grad.dtype == paddle.float32
            assert grad.shape == [hi - lo]
            assert grad.data_ptr() == buf.data_buffer.data_ptr() + lo * 4
            local_experts = (hi - lo) // matrix_numel
            restored = (
                grad.reshape([local_experts, nn, kn])
                .transpose([0, 2, 1])
                .flatten()
            )
            changed[param.name] += int(
                not np.array_equal(grad.numpy(), restored.numpy())
            )
            paddle.assign(restored, grad)
            calls[param.name] += 1

        return convert

    for param in experts(candidate):
        param._fsdp_grad_to_param_layout = make_converter(param)
    if paddle.distributed.get_world_size() == 2:
        if paddle.distributed.get_rank() == 0:
            assert any(
                bm.buffer_groups[
                    bm.param_to_buffer_id[p.name]
                ].grads_buffer.param_shard(p)
                is None
                for p in experts(candidate)
            ), "the pair must exercise a nonlocal expert parameter"

    def make_cache_hook(index):
        def record(layer, *_):
            observed[index] += check_caches(
                layer, expected[index], quantizers[index]
            )

        return record

    for index, (model, _, ctx) in enumerate(runs):
        for param in experts(model):
            param._test_fp32_grad = True
        for layer in model.layers:
            layer.register_forward_post_hook(make_cache_hook(index))
        ctx.all_gather_params()
    groups = [ctx.buffer_manager.buffer_groups for _, _, ctx in runs]
    assert len(groups[0]) == len(groups[1])
    for base, new in zip(*groups):
        assert [p.shape for p in base.params] == [p.shape for p in new.params]
        assert base.params_buffer.shard_start == new.params_buffer.shard_start
        assert base.params_buffer.shard_end == new.params_buffer.shard_end
        np.testing.assert_array_equal(
            base.params_buffer.data_buffer.astype("float32").numpy(),
            new.params_buffer.data_buffer.astype("float32").numpy(),
        )

    def check_calls(count):
        for param in experts(candidate):
            buf = bm.buffer_groups[
                bm.param_to_buffer_id[param.name]
            ].grads_buffer
            local = buf.param_shard(param) is not None
            assert calls[param.name] == count * local, (param.name, calls)

    for step in range(2):
        losses, grads = [], []
        before = [
            g.params_buffer.data_buffer.astype("float32").numpy().copy()
            for g in groups[0]
        ]
        check_calls(step)
        for index, (model, _, ctx) in enumerate(runs):
            # Requantize the current main weights, not the initialization.
            expected[index] = expected_caches(ctx, model, quantizers[index])
            observed[index] = []
            step_losses = []
            for x in data[step * ACCUM_STEPS :][:ACCUM_STEPS]:
                loss = (model(x) ** 2).mean()
                step_losses.append(loss._md5sum())
                loss.backward()
                assert all(
                    p._fused_kernel_fp32_grad is None for p in experts(model)
                ), "the fp32 kernel grads were not consumed by FSDP"
            losses.append(step_losses)
            ctx.comm_manager.finish_grads_sync()
            grads.append(
                [
                    g.grads_buffer.data_buffer.numpy().copy()
                    for g in groups[index]
                    if g.grads_buffer is not None
                ]
            )
            if index == 1:
                check_calls(step + 1)
            ctx.comm_manager.finish_grads_sync()
            for grad, group in zip(
                grads[index],
                [g for g in groups[index] if g.grads_buffer is not None],
            ):
                np.testing.assert_array_equal(
                    group.grads_buffer.data_buffer.numpy(), grad
                )
        check_calls(step + 1)
        assert any(n == step + 1 for n in changed.values()), (
            "layout conversion must change real grads on every step"
        )
        assert losses[0] == losses[1], f"step {step}: losses differ"
        assert len(observed[0]) == (
            len(experts(runs[0][0])) * len(FP8_ATTRS) * 2 * ACCUM_STEPS
        ), "missing forward cache checks"
        assert observed[0] == observed[1], f"step {step}: 2D/3D caches differ"
        assert len(grads[0]) == len(grads[1])
        for base, new in zip(*grads):
            np.testing.assert_array_equal(new, base)
        for model, opt, ctx in runs:
            # Optimizer.step routes through the globally registered context.
            register_fsdp_context(ctx)
            opt.step()  # Its internal sync must not transpose a second time.
            opt.clear_grad()
            assert not hasattr(model.layers[0].weight1, "fp8_weight")
        check_calls(step + 1)
        updated = False
        for gid, (base, new) in enumerate(zip(*groups)):
            mains = [g.params_buffer.data_buffer for g in (base, new)]
            np.testing.assert_array_equal(
                mains[1].astype("float32").numpy(),
                mains[0].astype("float32").numpy(),
            )
            if base.params_buffer.fp8 is not None:
                updated |= not np.array_equal(before[gid], mains[0].numpy())
            if mains[0].stop_gradient:
                continue
            opts = [opt for _, opt, _ in runs]
            for tag in (
                opts[0]._moment1_acc_str,
                opts[0]._moment2_acc_str,
                opts[0]._beta1_pow_acc_str,
                opts[0]._beta2_pow_acc_str,
            ):
                states = [
                    opt._get_accumulator_master(tag, main)
                    for opt, main in zip(opts, mains)
                ]
                np.testing.assert_array_equal(
                    states[1].numpy(), states[0].numpy(), err_msg=tag
                )
            masters = [
                opt._master_weights.get(main.name)
                for opt, main in zip(opts, mains)
            ]
            assert (masters[0] is None) == (masters[1] is None)
            if masters[0] is not None:
                np.testing.assert_array_equal(
                    masters[1].numpy(), masters[0].numpy()
                )
        assert updated, f"step {step}: FP8 main shards were not updated"


def fp8_slices(ctx):
    for group in ctx.buffer_manager.buffer_groups:
        if group.params_buffer.fp8 is not None:
            main = group.params_buffer.data_buffer
            for key, info in ctx._shard_descs[main.name].items():
                yield key, info, main


def check_fp8_checkpoint(ckpt_path, muon, mp=True, group=None):
    data = rand_data(7, 3)

    def build():
        return build_grouped(
            True,
            quantizer=BlockQuantizer(True),
            muon=muon,
            multi_precision=mp,
            group=group,
        )

    model, opt, ctx = build()
    train_steps(model, opt, data, [0, 1])
    # A padding-only shard gets no optimizer state.
    padding = [
        g.params_buffer.data_buffer
        for g in ctx.buffer_manager.buffer_groups
        if not any(g.params_buffer.param_shard(p) for p in g.params)
    ]
    assert padding or paddle.distributed.get_rank() == 0
    for buf in padding:
        assert buf.stop_gradient
        assert all(buf.name not in a for a in opt._accumulators.values())
    state = dict(model.sharded_state_dict())
    state.update(opt.sharded_state_dict())
    keys = [key for key, _, _ in fp8_slices(ctx)]
    assert keys, "no fp8 shard on this rank"
    for key in keys:
        weight = state[key].local_tensor
        assert weight.dtype == paddle.bfloat16, (key, weight.dtype)
        if not mp:  # bf16 main weight, no master to save
            assert f"{key}.w_0" not in state, key
            continue
        master = state[f"{key}.w_0"].local_tensor
        assert master.dtype == paddle.float32, (key, master.dtype)
        np.testing.assert_array_equal(
            weight.numpy(), master.astype("bfloat16").numpy(), err_msg=key
        )
    saved = {
        k: v.local_tensor.astype("float32").numpy() for k, v in state.items()
    }
    paddle.distributed.save_state_dict(state, ckpt_path)
    paddle.distributed.barrier()
    expected = train_steps(model, opt, data, [2])

    model, opt, ctx = build()
    opt.init_state_for_load()
    state = dict(model.sharded_state_dict())
    state.update(opt.sharded_state_dict())
    assert sorted(state) == sorted(saved), sorted(set(state) ^ set(saved))
    # Another call before loading (as EMA does) must reuse the fp8 copies.
    model.sharded_state_dict()
    paddle.distributed.load_state_dict(state, ckpt_path)
    for key, sharded in state.items():
        np.testing.assert_array_equal(
            sharded.local_tensor.astype("float32").numpy(), saved[key], key
        )
    assert train_steps(model, opt, data, [2]) == expected, f"{muon=}"

    model, opt, ctx = build()
    state = dict(model.sharded_state_dict())
    paddle.distributed.load_state_dict(state, ckpt_path)
    for group in ctx.buffer_manager.buffer_groups:
        if group.params_buffer.fp8 is not None:
            sync_ckpt_weight_to_main(group.params_buffer)
    for key, info, main in fp8_slices(ctx):
        restored = ctx._create_sharded_weight(key, main, info).local_tensor
        np.testing.assert_array_equal(
            restored.astype("bfloat16").astype("float32").numpy(),
            saved[key],
            err_msg=key,
        )


class OddExpertLayer(TransformerLayer):
    # 3 experts: weight2 is 1.5 alignment units, so the buffer can't shard.
    def __init__(self):
        nn.Layer.__init__(self)
        self.weight1 = self.create_parameter([3, HIDDEN, 2 * INTER])
        self.weight2 = self.create_parameter([3, INTER, HIDDEN])


def check_unaligned_fp8_raises():
    layer = OddExpertLayer()
    quantizer = BlockQuantizer(True)
    for p in (layer.weight1, layer.weight2):
        p.expert = True
        p._fsdp_fp8_quantizer = quantizer
    try:
        fully_shard(nn.LayerList([layer]))
    except ValueError as e:
        assert "is not sharded" in str(e), e
    else:
        raise AssertionError("unaligned fp8 group must be refused")


def run_fp8_checkpoint(group=None):
    rank = paddle.distributed.get_rank()
    ckpt_root = [tempfile.mkdtemp() if rank == 0 else None]
    paddle.distributed.broadcast_object_list(ckpt_root, src=0)
    ckpt_root = ckpt_root[0]
    try:
        for muon, mp in ((False, True), (True, True), (False, False)):
            path = os.path.join(ckpt_root, f"{muon=}_{mp=}")
            check_fp8_checkpoint(path, muon, mp, group=group)
    finally:
        paddle.distributed.barrier()
        if rank == 0:
            shutil.rmtree(ckpt_root, ignore_errors=True)


def run_fp8_single_rank():
    """A one-rank fsdp group keeps the fp8 buffer unsharded."""
    # Every rank creates every group, in the same order.
    world_size = paddle.distributed.get_world_size()
    groups = [paddle.distributed.new_group([r]) for r in range(world_size)]
    group = groups[paddle.distributed.get_rank()]
    data = rand_data(9, STEPS)
    for keep_transpose, mp in ((True, True), (False, True), (True, False)):
        ref = train_fp8(keep_transpose, False, data, mp=mp, group=group)
        new = train_fp8(keep_transpose, True, data, mp=mp, group=group)
        tag = f"single rank {keep_transpose=} {mp=}"
        assert ref[1][0] == new[1][0], f"{tag}: fp8 caches differ"
        assert ref[0][:ACCUM_STEPS] == new[0][:ACCUM_STEPS], tag
    run_fp8_checkpoint(group=group)


if __name__ == '__main__':
    paddle.distributed.init_parallel_env()
    strategy = fleet.DistributedStrategy()
    strategy.hybrid_configs = {
        "dp_degree": 1,
        "mp_degree": 1,
        "pp_degree": 1,
        "sharding_degree": paddle.distributed.get_world_size(),
    }
    fleet.init(is_collective=True, strategy=strategy)
    check_unaligned_fp8_raises()
    run_fp8_gather()
    run_fp8_layout_pair()
    run_fp8_checkpoint()
    run_fp8_single_rank()
