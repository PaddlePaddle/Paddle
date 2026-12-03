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

"""Single-process unit tests for ``paddle.distributed.fsdp.fully_shard_fusion``.

The three behaviours covered here are pure/host-side logic that needs no
distributed launch:

* ``_find_exposed_param_names`` -- which of a layer's own parameters leak into
  its outputs, including the bounded-depth walk.
* the fused-kernel fp32 gradient hand-off inside the grad hook.
* the tuple branch of the forward post hook that splices exposed parameters
  back untouched while routing the rest through the backward all_gather hook.
* the dict branch of the forward post hook, which must route all hookable
  values through a single backward hook so the unit is all-gathered once.
* ``unshard_params`` -- the synchronous gather / reshard context manager and
  the double-buffer bookkeeping it restores on exit.
* the grads buffer ``grad_div`` under context parallel.
* ``full`` -- export through CPU copies of the released params.
* summing sequence-parallel grads over tensor parallel.
* the unit-change release in backward, which must wait for the grad hooks
  of a unit whose branch is cut from the unit input.
* converting gradient layouts once per gradient lifecycle.
"""

import contextlib
import types
import unittest
from unittest import mock

import numpy as np

import paddle
from paddle.distributed.fsdp import fully_shard_fusion as fsf


class _NoopCommManager:
    """comm_manager stand-in: the hooks only need these to be callable.

    ``buffer_manager.tie_param_name`` is read when registering the tie-weight
    pre hook; a value no real param name matches keeps that path dormant.
    """

    def __init__(self):
        self.buffer_manager = types.SimpleNamespace(tie_param_name=None)

    def _maybe_zero_grads(self):
        pass

    def _ensure_grads_writable(self, param):
        pass

    def shard_params(self, params, is_backward=False):
        pass

    def reduce_scatter_grads(self, param):
        pass


class _FakeParam:
    """Minimal fused parameter: a lazily sized ``main_grad`` plus a slot that
    captures the hook ``_register_grad_hook_once`` installs."""

    def __init__(self):
        self.main_grad = None
        self.registered_hook = None

    def get_main_grad(self, shape):
        if self.main_grad is None:
            self.main_grad = paddle.zeros(shape, dtype="float32")
        return self.main_grad

    def _register_grad_hook(self, hook):
        self.registered_hook = hook


class _NamedParam:
    def __init__(self, name):
        self.name = name


class _FakeLayer:
    def __init__(self, params):
        self._params = list(params)
        self.post_hook = None
        self.pre_hook = None

    def parameters(self, include_sublayers=True):
        return self._params

    def register_forward_post_hook(self, hook):
        self.post_hook = hook

    def register_forward_pre_hook(self, hook):
        self.pre_hook = hook


class TestFindExposedParamNames(unittest.TestCase):
    def _tensor(self):
        return paddle.to_tensor([1.0, 2.0])

    def test_empty_own_names_short_circuits(self):
        t = self._tensor()
        self.assertEqual(fsf._find_exposed_param_names(t, set()), set())

    def test_bare_tensor_hit_and_miss(self):
        t = self._tensor()
        self.assertEqual(fsf._find_exposed_param_names(t, {t.name}), {t.name})
        self.assertEqual(
            fsf._find_exposed_param_names(t, {"not-a-name"}), set()
        )

    def test_tuple_returns_only_exposed_members(self):
        hidden, weight, bias = self._tensor(), self._tensor(), self._tensor()
        found = fsf._find_exposed_param_names(
            (hidden, weight, bias), {weight.name, bias.name}
        )
        self.assertEqual(found, {weight.name, bias.name})

    def test_dict_values_are_scanned(self):
        hidden, weight = self._tensor(), self._tensor()
        found = fsf._find_exposed_param_names(
            {"h": hidden, "w": weight}, {weight.name}
        )
        self.assertEqual(found, {weight.name})

    def test_non_container_returns_empty(self):
        self.assertEqual(fsf._find_exposed_param_names(123, {"x"}), set())

    def test_depth_bound_stops_deep_nesting(self):
        # A tensor two container levels deep is still found (the tensor check
        # precedes the guard); one level deeper trips ``_depth >= 2``.
        t = self._tensor()
        self.assertEqual(
            fsf._find_exposed_param_names(((t,),), {t.name}), {t.name}
        )
        self.assertEqual(
            fsf._find_exposed_param_names((((t,),),), {t.name}), set()
        )


class TestFusedKernelGradHook(unittest.TestCase):
    """Covers the fp32 hand-off in the grad hook from ``_register_grad_hook_once``."""

    def _make_hooked_param(self):
        fsdp = object.__new__(fsf.FullyShardFusion)
        fsdp.comm_manager = _NoopCommManager()
        param = _FakeParam()
        fsdp._register_grad_hook_once(param)
        self.assertIsNotNone(param.registered_hook)
        return param

    def test_single_fp32_grad_wins_over_autograd_grad(self):
        param = self._make_hooked_param()
        param._fused_kernel_fp32_grad = paddle.to_tensor([1.0, 2.0, 3.0])
        # The autograd-delivered (bf16-rounded) grad must be ignored and freed.
        incoming = paddle.to_tensor([9.0, 9.0, 9.0])
        param.registered_hook(incoming)
        np.testing.assert_array_equal(param.main_grad.numpy(), [1.0, 2.0, 3.0])
        self.assertIsNone(param._fused_kernel_fp32_grad)
        self.assertFalse(incoming._is_initialized())

    def test_fp32_grad_list_added_in_order(self):
        param = self._make_hooked_param()
        param._fused_kernel_fp32_grad = [
            paddle.to_tensor([1.0, 1.0]),
            paddle.to_tensor([10.0, 20.0]),
        ]
        param.registered_hook(None)
        np.testing.assert_array_equal(param.main_grad.numpy(), [11.0, 21.0])
        self.assertIsNone(param._fused_kernel_fp32_grad)

    def test_without_fp32_grad_falls_back_to_autograd_grad(self):
        param = self._make_hooked_param()
        incoming = paddle.to_tensor([2.0, 4.0])
        param.registered_hook(incoming)
        np.testing.assert_array_equal(param.main_grad.numpy(), [2.0, 4.0])
        self.assertFalse(incoming._is_initialized())


class TestForwardPostHookTupleBranch(unittest.TestCase):
    """Covers the tuple branch of the forward post hook built by
    ``_register_fusion_layer_hooks``."""

    def _capture_post_hook(self, param_names):
        fsdp = object.__new__(fsf.FullyShardFusion)
        fsdp.comm_manager = _NoopCommManager()
        layer = _FakeLayer([_NamedParam(n) for n in param_names])
        fsdp._register_fusion_layer_hooks(layer, recursive=False)
        self.assertIsNotNone(layer.post_hook)
        return layer

    def test_exposed_param_spliced_back_untouched(self):
        hidden = paddle.to_tensor([1.0, 2.0])
        weight = paddle.to_tensor([3.0, 4.0])  # exposed LM-head weight
        layer = self._capture_post_hook([weight.name])
        result = layer.post_hook(layer, (), (hidden, weight))
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 2)
        # Exposed param returned by identity; it must be the very same object.
        self.assertIs(result[1], weight)
        # The activation is routed through the (identity) backward hook.
        np.testing.assert_array_equal(result[0].numpy(), hidden.numpy())

    def test_all_exposed_returns_outputs_unchanged(self):
        weight = paddle.to_tensor([3.0, 4.0])
        layer = self._capture_post_hook([weight.name])
        outputs = (weight,)
        result = layer.post_hook(layer, (), outputs)
        self.assertIs(result, outputs)

    def test_no_exposed_params_routes_all_through_hook(self):
        a = paddle.to_tensor([1.0])
        b = paddle.to_tensor([2.0])
        layer = self._capture_post_hook([])  # nothing exposed
        result = layer.post_hook(layer, (), (a, b))
        self.assertEqual(len(result), 2)
        np.testing.assert_array_equal(result[0].numpy(), a.numpy())
        np.testing.assert_array_equal(result[1].numpy(), b.numpy())


class _GatherCountingCommManager(_NoopCommManager):
    """Counts the backward all_gather calls issued by ``FusionBackwardHook``."""

    def __init__(self):
        super().__init__()
        self.backward_gathers = 0

    def all_gather_params(self, params, is_backward=False):
        if is_backward:
            self.backward_gathers += 1


class TestForwardPostHookDictBranch(unittest.TestCase):
    """Covers the dict branch of the forward post hook built by
    ``_register_fusion_layer_hooks``."""

    def _capture_post_hook(self, param_names):
        fsdp = object.__new__(fsf.FullyShardFusion)
        fsdp.comm_manager = _GatherCountingCommManager()
        layer = _FakeLayer([_NamedParam(n) for n in param_names])
        fsdp._register_fusion_layer_hooks(layer, recursive=False)
        self.assertIsNotNone(layer.post_hook)
        return fsdp, layer

    def test_multiple_values_all_gather_once_in_backward(self):
        # A PyLayer per value would all-gather the unit once per value, the
        # first time as soon as any single value's gradient arrives.
        fsdp, layer = self._capture_post_hook([])
        x = paddle.to_tensor([1.0, 2.0], stop_gradient=False)
        outputs = {"a": x * 1.0, "b": x * 2.0}
        result = layer.post_hook(layer, (), outputs)
        (result["a"].sum() + result["b"].sum()).backward()
        self.assertEqual(fsdp.comm_manager.backward_gathers, 1)
        np.testing.assert_allclose(x.grad.numpy(), [3.0, 3.0])

    def test_unhookable_values_kept_untouched(self):
        hidden = paddle.to_tensor([1.0, 2.0], stop_gradient=False) * 1.0
        frozen = paddle.to_tensor([5.0])  # stop_gradient=True
        weight = paddle.to_tensor([3.0, 4.0])  # exposed LM-head weight
        _, layer = self._capture_post_hook([weight.name])
        outputs = {"h": hidden, "frozen": frozen, "w": weight, "n": 7}
        result = layer.post_hook(layer, (), outputs)
        self.assertEqual(list(result.keys()), ["h", "frozen", "w", "n"])
        self.assertIs(result["frozen"], frozen)
        self.assertIs(result["w"], weight)
        self.assertEqual(result["n"], 7)
        np.testing.assert_array_equal(result["h"].numpy(), [1.0, 2.0])

    def test_nothing_hookable_returns_outputs_without_hook(self):
        _, layer = self._capture_post_hook([])
        outputs = {"frozen": paddle.to_tensor([1.0]), "n": 3}
        with mock.patch.object(fsf.FusionBackwardHook, "apply") as apply:
            result = layer.post_hook(layer, (), outputs)
        apply.assert_not_called()
        self.assertIs(result, outputs)

    def test_single_hookable_value_written_back(self):
        # FusionBackwardHook.forward returns a bare tensor for one input.
        fsdp, layer = self._capture_post_hook([])
        x = paddle.to_tensor([1.0, 2.0], stop_gradient=False)
        outputs = {"a": x * 2.0, "n": 1}
        result = layer.post_hook(layer, (), outputs)
        self.assertIsInstance(result["a"], paddle.Tensor)
        result["a"].sum().backward()
        self.assertEqual(fsdp.comm_manager.backward_gathers, 1)
        np.testing.assert_allclose(x.grad.numpy(), [2.0, 2.0])


class _FakeParamsBuffer:
    def __init__(self, status, is_sharded=True):
        self.status = status
        self.is_sharded = is_sharded
        self.fp8 = None
        self.clear_calls = 0

    def clear_tmp_buffer(self):
        self.clear_calls += 1


class _RecordingCommManager:
    """comm_manager stand-in that mimics the double-buffer accounting of a
    real gather (FREED -> USING, count += 1) and records how it was called."""

    def __init__(
        self, buffer_manager, buffer_cnt_in_using=0, fail_gather=False
    ):
        self.buffer_manager = buffer_manager
        self.enable_overlap = True
        self.prefetch_by_size = False
        self.buffer_cnt_in_using = buffer_cnt_in_using
        self.fail_gather = fail_gather
        self.gathered = None
        self.sharded = None
        self.overlap_during_gather = None
        self.grad_enabled_during_gather = None

    def all_gather_params(self, params):
        self.overlap_during_gather = self.enable_overlap
        self.grad_enabled_during_gather = paddle.is_grad_enabled()
        if self.fail_gather:
            raise RuntimeError("gather failed")
        self.gathered = list(params)
        bm = self.buffer_manager
        for gid in {bm.param_to_buffer_id[p.name] for p in params}:
            buf = bm.buffer_groups[gid].params_buffer
            if buf.status == fsf.BufferState.FREED:
                buf.status = fsf.BufferState.USING
                self.buffer_cnt_in_using += 1

    def shard_params(self, params, is_backward=False):
        # The real shard_params only drops the param views; buffer state is
        # left for unshard_params to restore.
        self.sharded = list(params)

    def _keeps_non_unit_gathered(self, group):
        return getattr(group, "keep_non_unit_gathered", False)

    _free_params_buffer = fsf.FSDPCommManager._free_params_buffer


class TestUnshardParams(unittest.TestCase):
    """Covers ``FullyShardFusion.unshard_params``."""

    def _make_fsdp(self, statuses, param_to_gid, **cm_kwargs):
        groups = [
            types.SimpleNamespace(params_buffer=_FakeParamsBuffer(*s))
            for s in statuses
        ]
        bm = types.SimpleNamespace(
            param_to_buffer_id=dict(param_to_gid), buffer_groups=groups
        )
        fsdp = object.__new__(fsf.FullyShardFusion)
        fsdp.buffer_manager = bm
        fsdp.comm_manager = _RecordingCommManager(bm, **cm_kwargs)
        return fsdp, groups

    def test_freed_buffer_gathered_then_restored(self):
        fsdp, groups = self._make_fsdp(
            [(fsf.BufferState.FREED,)], {"w0": 0, "w1": 0}
        )
        cm = fsdp.comm_manager
        params = [_NamedParam("w0"), _NamedParam("w1")]
        with fsdp.unshard_params(params):
            self.assertEqual(cm.gathered, params)
            self.assertIsNone(cm.sharded)
            self.assertEqual(
                groups[0].params_buffer.status, fsf.BufferState.USING
            )
            self.assertEqual(cm.buffer_cnt_in_using, 1)
            # Overlap is restored and grad re-enabled once the gather returns.
            self.assertTrue(cm.enable_overlap)
            self.assertTrue(paddle.is_grad_enabled())
        # Gather is synchronous and runs without autograd.
        self.assertFalse(cm.overlap_during_gather)
        self.assertFalse(cm.grad_enabled_during_gather)
        self.assertEqual(cm.sharded, params)
        buf = groups[0].params_buffer
        self.assertEqual(buf.status, fsf.BufferState.FREED)
        self.assertEqual(buf.clear_calls, 1)
        self.assertEqual(cm.buffer_cnt_in_using, 0)

    def test_already_gathered_buffer_left_untouched(self):
        # A buffer that was live before entry belongs to the caller's
        # schedule: no clear, no state change, no count change.
        fsdp, groups = self._make_fsdp(
            [(fsf.BufferState.READY,)], {"w": 0}, buffer_cnt_in_using=1
        )
        cm = fsdp.comm_manager
        params = [_NamedParam("w")]
        with fsdp.unshard_params(params):
            pass
        buf = groups[0].params_buffer
        self.assertEqual(cm.sharded, params)
        self.assertEqual(buf.status, fsf.BufferState.READY)
        self.assertEqual(buf.clear_calls, 0)
        self.assertEqual(cm.buffer_cnt_in_using, 1)

    def test_unmanaged_params_are_ignored(self):
        fsdp, groups = self._make_fsdp([(fsf.BufferState.FREED,)], {"w": 0})
        cm = fsdp.comm_manager
        managed = _NamedParam("w")
        with fsdp.unshard_params([managed, _NamedParam("not-fsdp")]):
            pass
        self.assertEqual(cm.gathered, [managed])
        self.assertEqual(cm.sharded, [managed])

    def test_mixed_groups_only_freed_ones_restored(self):
        fsdp, groups = self._make_fsdp(
            [(fsf.BufferState.FREED,), (fsf.BufferState.USING,)],
            {"a": 0, "b": 1},
            buffer_cnt_in_using=1,
        )
        cm = fsdp.comm_manager
        with fsdp.unshard_params([_NamedParam("a"), _NamedParam("b")]):
            self.assertEqual(cm.buffer_cnt_in_using, 2)
        self.assertEqual(groups[0].params_buffer.status, fsf.BufferState.FREED)
        self.assertEqual(groups[0].params_buffer.clear_calls, 1)
        self.assertEqual(groups[1].params_buffer.status, fsf.BufferState.USING)
        self.assertEqual(groups[1].params_buffer.clear_calls, 0)
        self.assertEqual(cm.buffer_cnt_in_using, 1)

    def test_unsharded_buffer_does_not_decrement_count(self):
        fsdp, groups = self._make_fsdp(
            [(fsf.BufferState.FREED, False)], {"w": 0}
        )
        cm = fsdp.comm_manager
        cm.buffer_cnt_in_using = 3
        with fsdp.unshard_params([_NamedParam("w")]):
            cm.buffer_cnt_in_using = 3
        self.assertEqual(groups[0].params_buffer.status, fsf.BufferState.FREED)
        self.assertEqual(groups[0].params_buffer.clear_calls, 1)
        self.assertEqual(cm.buffer_cnt_in_using, 3)

    def test_count_never_goes_negative(self):
        fsdp, groups = self._make_fsdp([(fsf.BufferState.FREED,)], {"w": 0})
        cm = fsdp.comm_manager
        with fsdp.unshard_params([_NamedParam("w")]):
            cm.buffer_cnt_in_using = 0
        self.assertEqual(cm.buffer_cnt_in_using, 0)
        self.assertEqual(groups[0].params_buffer.status, fsf.BufferState.FREED)

    def test_body_exception_still_reshards(self):
        fsdp, groups = self._make_fsdp([(fsf.BufferState.FREED,)], {"w": 0})
        cm = fsdp.comm_manager
        params = [_NamedParam("w")]
        with self.assertRaises(ValueError), fsdp.unshard_params(params):
            raise ValueError("boom")
        self.assertEqual(cm.sharded, params)
        self.assertEqual(groups[0].params_buffer.status, fsf.BufferState.FREED)
        self.assertEqual(groups[0].params_buffer.clear_calls, 1)
        self.assertEqual(cm.buffer_cnt_in_using, 0)

    def test_gather_exception_restores_overlap(self):
        fsdp, groups = self._make_fsdp(
            [(fsf.BufferState.FREED,)], {"w": 0}, fail_gather=True
        )
        cm = fsdp.comm_manager
        params = [_NamedParam("w")]
        with self.assertRaises(RuntimeError), fsdp.unshard_params(params):
            self.fail("body must not run when the gather fails")
        self.assertTrue(cm.enable_overlap)
        self.assertTrue(paddle.is_grad_enabled())
        self.assertIsNone(cm.sharded)

    def test_empty_params_is_noop_pair(self):
        fsdp, groups = self._make_fsdp([(fsf.BufferState.FREED,)], {"w": 0})
        cm = fsdp.comm_manager
        with fsdp.unshard_params([]):
            pass
        self.assertEqual(cm.gathered, [])
        self.assertEqual(cm.sharded, [])
        self.assertEqual(groups[0].params_buffer.clear_calls, 0)

    def test_buffer_freed_inside_block_not_freed_twice(self):
        # A buffer already freed inside the block (e.g. by a reshard) must
        # not be freed again on exit.
        fsdp, groups = self._make_fsdp([(fsf.BufferState.FREED,)], {"w": 0})
        cm = fsdp.comm_manager
        with fsdp.unshard_params([_NamedParam("w")]):
            cm._free_params_buffer(groups[0].params_buffer)
        self.assertEqual(cm.buffer_cnt_in_using, 0)
        self.assertEqual(groups[0].params_buffer.status, fsf.BufferState.FREED)
        self.assertEqual(groups[0].params_buffer.clear_calls, 1)

    def test_non_unit_kept_group_unbound_then_freed(self):
        # shard_params leaves a keep_non_unit_gathered group bound, so on exit
        # unshard_params unbinds its params itself and marks the non-unit
        # params for a fresh gather in the next forward.
        fsdp, groups = self._make_fsdp([(fsf.BufferState.FREED,)], {"w": 0})
        cm = fsdp.comm_manager
        cm._non_unit_ready = True
        param = paddle.create_parameter([2, 3], "float32")
        param.name = "w"
        groups[0].keep_non_unit_gathered = True
        groups[0].params = [param]
        with fsdp.unshard_params([param]):
            self.assertTrue(param._is_initialized())
        self.assertFalse(param._is_initialized())
        self.assertEqual(param.shape, [2, 3])
        self.assertFalse(param.stop_gradient)
        self.assertFalse(cm._non_unit_ready)
        self.assertEqual(groups[0].params_buffer.status, fsf.BufferState.FREED)
        self.assertEqual(groups[0].params_buffer.clear_calls, 1)
        self.assertEqual(cm.buffer_cnt_in_using, 0)


def _make_comm_manager(layout, **kwargs):
    # layout: (fsdp_unit_id, is_expert, numel, is_sharded, trainable) per bucket.
    groups = [
        types.SimpleNamespace(
            fsdp_unit_id=unit,
            is_expert_param=expert,
            params_buffer=types.SimpleNamespace(
                is_sharded=sharded,
                total_buffer_size=numel,
                trainable=trainable,
                status=fsf.BufferState.FREED,
                fp8=None,
                clear_tmp_buffer=lambda: None,
            ),
        )
        for unit, expert, numel, sharded, trainable in layout
    ]
    bm = types.SimpleNamespace(buffer_groups=groups)
    return fsf.FSDPCommManager(bm, **kwargs)


# Units 0..3, each a dense + an expert bucket of 10 + 30 elements.
_LAYOUT = [
    (u, e, n, True, True)
    for u in range(4)
    for e, n in ((False, 10), (True, 30))
]


def _fake_grads_buffer(numel, waited, i):
    return types.SimpleNamespace(
        comm_task=types.SimpleNamespace(wait=lambda: waited.append(i)),
        total_buffer_size=numel,
        is_sharded=False,
        accumulate_reduced_grad=lambda: None,
    )


class TestFullToCpu(unittest.TestCase):
    def test_model_full_sees_cpu_params_then_they_are_released(self):
        w = paddle.create_parameter([2, 3], "float32")
        w._clear_data()
        w.get_tensor()._set_dims([2, 3])
        fsdp = object.__new__(fsf.FullyShardFusion)
        params_buffer = types.SimpleNamespace(
            data_buffer=paddle.arange(6, dtype="float32"),
            fp8=None,
            is_sharded=False,
            param_offsets={w.name: 0},
        )
        group = types.SimpleNamespace(params=[w], params_buffer=params_buffer)
        fsdp.buffer_manager = types.SimpleNamespace(
            buffer_groups=[group], hcg=None
        )
        fsdp.model = types.SimpleNamespace()
        fsdp._model_sharded_state_dict = dict
        fsdp._model_full = lambda aoa_config=None: iter([(w.name, w.numpy())])
        ((name, value),) = fsdp.full()
        np.testing.assert_array_equal(value, np.arange(6).reshape(2, 3))
        self.assertFalse(w._is_initialized())
        self.assertEqual(fsdp.model.sharded_state_dict, fsdp.sharded_state_dict)


class TestPrefetchByLayer(unittest.TestCase):
    """Covers the default per-unit prefetch of FSDPCommManager."""

    def test_default_is_by_layer(self):
        cm = _make_comm_manager(_LAYOUT)
        self.assertFalse(cm.prefetch_by_size)
        self.assertEqual(cm.prefetch_units, 1)
        # 2 sharded groups per unit.
        self.assertEqual(cm.gather_buffer_limit, 4)
        # Up to 2 units (4 buffers) in flight after queuing the next one.
        self.assertEqual(cm.grad_queue_limit, 3)

    def test_prefetch_units_ahead(self):
        cm = _make_comm_manager(_LAYOUT)
        self.assertEqual(cm._next_buffer_id([0, 1], False), [2, 3])
        self.assertEqual(cm._next_buffer_id([6, 7], True), [5, 4])
        cm = _make_comm_manager(_LAYOUT, prefetch_units=2)
        self.assertEqual(cm._next_buffer_id([0, 1], False), [2, 3, 4, 5])

    def test_zero_disables_prefetch(self):
        cm = _make_comm_manager(_LAYOUT, prefetch_units=0)
        self.assertEqual(cm._next_buffer_id([0, 1], False), [])

    def test_free_counts_buffers(self):
        cm = _make_comm_manager(_LAYOUT)
        buf = cm.buffer_manager.buffer_groups[0].params_buffer
        cm._count_gathered(buf)
        self.assertEqual(cm.buffer_cnt_in_using, 1)
        self.assertEqual(cm.gathered_numel, 0)
        cm._free_params_buffer(buf)
        cm._free_params_buffer(buf)
        self.assertEqual(cm.buffer_cnt_in_using, 0)

    def test_grad_queue_bounded_by_count(self):
        cm = _make_comm_manager(_LAYOUT)
        waited = []
        for i in range(5):
            cm.grad_reduce_queue.append(_fake_grads_buffer(100, waited, i))
            cm._grad_queue_numel += 100
        cm._wait_for_grad_comm()
        self.assertEqual(waited, [0, 1])
        cm._wait_for_grad_comm(queue_limit=0)
        self.assertEqual(waited, [0, 1, 2, 3, 4])
        self.assertEqual(cm._grad_queue_numel, 0)


class TestPrefetchBySize(unittest.TestCase):
    """Covers the by-size (element count) prefetch of FSDPCommManager."""

    def test_sizes_derived_from_unit_size(self):
        cm = _make_comm_manager(_LAYOUT, comm_unit_size=80)
        self.assertTrue(cm.prefetch_by_size)
        self.assertEqual(cm.grad_queue_capacity, 80)
        self.assertEqual(cm.gather_prefetch_size, 40)

    def test_forward_prefetches_next_unit(self):
        cm = _make_comm_manager(_LAYOUT, comm_unit_size=80)
        self.assertEqual(cm._extend_by_prefetch_size([0, 1], False), [2, 3])
        self.assertEqual(cm._extend_by_prefetch_size([6, 7], False), [])

    def test_backward_walks_in_reverse(self):
        cm = _make_comm_manager(_LAYOUT, comm_unit_size=80)
        self.assertEqual(cm._extend_by_prefetch_size([6, 7], True), [5, 4])

    def test_at_least_one_bucket_group_when_positive(self):
        cm = _make_comm_manager(_LAYOUT, comm_unit_size=2)
        self.assertEqual(cm._extend_by_prefetch_size([0], False), [1])

    def test_zero_disables_prefetch(self):
        cm = _make_comm_manager(_LAYOUT, comm_unit_size=0)
        self.assertEqual(cm._extend_by_prefetch_size([0, 1], False), [])

    def test_prefetch_units_ignored(self):
        cm = _make_comm_manager(_LAYOUT, prefetch_units=3, comm_unit_size=80)
        self.assertEqual(cm._extend_by_prefetch_size([0, 1], False), [2, 3])

    def test_backward_skips_frozen_buckets(self):
        layout = list(_LAYOUT)
        layout[4] = (2, False, 10, True, False)
        cm = _make_comm_manager(layout, comm_unit_size=80)
        self.assertEqual(cm._extend_by_prefetch_size([6, 7], True), [5, 3])

    def test_skips_unsharded_buckets(self):
        layout = list(_LAYOUT)
        layout[2] = (1, False, 1000, False, True)
        cm = _make_comm_manager(layout, comm_unit_size=80)
        self.assertEqual(cm._extend_by_prefetch_size([0, 1], False), [3, 4])
        _, _, limit = cm._prefetch_plan([2, 3], False)
        self.assertEqual(limit, 80)

    def test_plan_keep_and_limit(self):
        cm = _make_comm_manager(_LAYOUT, comm_unit_size=20)
        targets, keep, limit = cm._prefetch_plan([0, 1], False)
        self.assertEqual(targets, (2,))
        self.assertEqual(keep, frozenset({0, 1, 2}))
        # Window (50) exceeds one communication unit (20).
        self.assertEqual(limit, 50)
        self.assertIs(cm._prefetch_plan([0, 1], False)[1], keep)

    def test_free_counts_numel(self):
        cm = _make_comm_manager(_LAYOUT, comm_unit_size=80)
        buf = cm.buffer_manager.buffer_groups[1].params_buffer
        cm._count_gathered(buf)
        self.assertEqual(cm.gathered_numel, 30)
        self.assertEqual(cm.buffer_cnt_in_using, 0)
        cm._free_params_buffer(buf)
        self.assertEqual(cm.gathered_numel, 0)

    def test_grad_queue_bounded_by_numel(self):
        cm = _make_comm_manager(_LAYOUT, comm_unit_size=25)
        waited = []
        for i in range(4):
            cm.grad_reduce_queue.append(_fake_grads_buffer(10, waited, i))
            cm._grad_queue_numel += 10
        cm._wait_for_grad_comm()
        self.assertEqual(waited, [0, 1])
        self.assertEqual(cm._grad_queue_numel, 20)
        cm._wait_for_grad_comm(queue_limit=0)
        self.assertEqual(waited, [0, 1, 2, 3])
        self.assertEqual(cm._grad_queue_numel, 0)

    def test_grad_queue_reserves_next_numel(self):
        cm = _make_comm_manager(_LAYOUT, comm_unit_size=25)
        waited = []
        for i in range(2):
            cm.grad_reduce_queue.append(_fake_grads_buffer(10, waited, i))
            cm._grad_queue_numel += 10
        # 20 + 10 > 25: retire one so the next buffer fits.
        cm._wait_for_grad_comm(next_numel=10)
        self.assertEqual(waited, [0])
        self.assertEqual(cm._grad_queue_numel, 10)
        # A buffer larger than the capacity drains the queue and stops.
        cm._wait_for_grad_comm(next_numel=100)
        self.assertEqual(waited, [0, 1])
        self.assertEqual(cm._grad_queue_numel, 0)
        cm._wait_for_grad_comm(next_numel=100)
        self.assertEqual(waited, [0, 1])

    def test_release_ready_buffers_oldest_first(self):
        cm = _make_comm_manager(_LAYOUT, comm_unit_size=80)
        bufs = [g.params_buffer for g in cm.buffer_manager.buffer_groups]
        # gid 0, 1, 3 READY (70), gid 2 SYNCING (10), gid 4 USING (10).
        statuses = {
            0: fsf.BufferState.READY,
            1: fsf.BufferState.READY,
            2: fsf.BufferState.SYNCING,
            3: fsf.BufferState.READY,
            4: fsf.BufferState.USING,
        }
        for gid, status in statuses.items():
            bufs[gid].status = status
            cm.gathered_numel += bufs[gid].total_buffer_size
        self.assertEqual(cm.gathered_numel, 90)

        # Fits already: nothing freed.
        cm._release_ready_buffers(10, 100)
        self.assertEqual(cm.gathered_numel, 90)

        # gid 0 is kept, so gid 1 (30) goes first and is enough.
        cm._release_ready_buffers(10, 70, keep={0})
        self.assertEqual(bufs[1].status, fsf.BufferState.FREED)
        self.assertEqual(bufs[0].status, fsf.BufferState.READY)
        self.assertEqual(bufs[3].status, fsf.BufferState.READY)
        self.assertEqual(cm.gathered_numel, 60)

        # Only READY buffers are freed, even if the limit stays exceeded.
        cm._release_ready_buffers(10, 0)
        self.assertEqual(bufs[0].status, fsf.BufferState.FREED)
        self.assertEqual(bufs[3].status, fsf.BufferState.FREED)
        self.assertEqual(bufs[2].status, fsf.BufferState.SYNCING)
        self.assertEqual(bufs[4].status, fsf.BufferState.USING)
        self.assertEqual(cm.gathered_numel, 20)


class _FakeTask:
    def __init__(self, log, gid):
        self.log = log
        self.gid = gid

    def wait(self):
        self.log.append(self.gid)


class _GatherParamsBuffer:
    """Sharded params buffer whose "gathered" storage is filled with its
    gid, so a bound param shows which buffer it was viewed from."""

    def __init__(self, gid, params, is_sharded, issued, waited):
        self.gid = gid
        self.is_sharded = is_sharded
        self.trainable = True
        self.status = (
            fsf.BufferState.FREED if is_sharded else fsf.BufferState.USING
        )
        self.comm_task = None
        self.fp8 = None
        self.param_offsets = {}
        offset = 0
        for param in params:
            self.param_offsets[param.name] = offset
            offset += param._numel()
        self.total_buffer_size = offset
        self.tmp_data_buffer = None
        self._issued = issued
        self._waited = waited

    def get_tmp_buffer(self):
        if self.tmp_data_buffer is None:
            self.tmp_data_buffer = paddle.full(
                [self.total_buffer_size], float(self.gid), dtype="float32"
            )
        return self.tmp_data_buffer

    def do_all_gather(self):
        self.get_tmp_buffer()
        self._issued.append(self.gid)
        return _FakeTask(self._waited, self.gid)

    def clear_tmp_buffer(self):
        self.tmp_data_buffer = None


class TestPrefetchBySizeSequence(unittest.TestCase):
    """Drives FSDPCommManager.all_gather_params / shard_params through whole
    forward + backward passes in prefetch-by-size mode."""

    def _build(self, comm_unit_size, layout=_LAYOUT):
        self.issued, self.waited = [], []
        groups, param_to_gid = [], {}
        for gid, (unit, expert, numel, sharded, _) in enumerate(layout):
            params = [
                paddle.create_parameter([numel // 2], "float32"),
                paddle.create_parameter([numel - numel // 2], "float32"),
            ]
            for param in params:
                param_to_gid[param.name] = gid
            groups.append(
                types.SimpleNamespace(
                    fsdp_unit_id=unit,
                    is_expert_param=expert,
                    params=params,
                    grads_buffer=None,
                    params_buffer=_GatherParamsBuffer(
                        gid, params, sharded, self.issued, self.waited
                    ),
                )
            )
        bm = types.SimpleNamespace(
            buffer_groups=groups, param_to_buffer_id=param_to_gid
        )
        self.cm = fsf.FSDPCommManager(bm, comm_unit_size=comm_unit_size)
        self.units = {}
        for gid, g in enumerate(groups):
            self.units.setdefault(g.fsdp_unit_id, []).append(gid)
        return groups

    def _unit_params(self, unit):
        groups = self.cm.buffer_manager.buffer_groups
        return [p for gid in self.units[unit] for p in groups[gid].params]

    def _check_accounting(self):
        live = sum(
            g.params_buffer.total_buffer_size
            for g in self.cm.buffer_manager.buffer_groups
            if g.params_buffer.is_sharded
            and g.params_buffer.status != fsf.BufferState.FREED
        )
        self.assertEqual(self.cm.gathered_numel, live)

    def _gather(self, unit, is_backward):
        params = self._unit_params(unit)
        self.cm.all_gather_params(params, is_backward=is_backward)
        _, _, limit = self.cm._prefetch_plan(self.units[unit], is_backward)
        self.assertLessEqual(self.cm.gathered_numel, limit)
        self._check_accounting()
        groups = self.cm.buffer_manager.buffer_groups
        for gid in self.units[unit]:
            buf = groups[gid].params_buffer
            if buf.is_sharded:
                self.assertEqual(buf.status, fsf.BufferState.USING)
            # Each param is a view of its own gathered buffer.
            for param in groups[gid].params:
                np.testing.assert_array_equal(
                    param.numpy(), np.full(param.shape, gid, "float32")
                )
        return params

    def _run_step(self):
        groups = self.cm.buffer_manager.buffer_groups
        order = sorted(self.units)
        statuses_before = {}
        for unit in order:
            statuses_before[("fwd", unit)] = [
                groups[gid].params_buffer.status for gid in self.units[unit]
            ]
            params = self._gather(unit, is_backward=False)
            self.cm.shard_params(params)
            self._check_accounting()
        for unit in reversed(order):
            statuses_before[("bwd", unit)] = [
                groups[gid].params_buffer.status for gid in self.units[unit]
            ]
            params = self._gather(unit, is_backward=True)
            # Sharded units after this one were released on entering it.
            for later in order:
                if later <= unit:
                    continue
                for gid in self.units[later]:
                    buf = groups[gid].params_buffer
                    if not buf.is_sharded:
                        continue
                    self.assertEqual(buf.status, fsf.BufferState.FREED)
            self.cm.shard_params(params, is_backward=True)
            self._check_accounting()
        self.cm.reset_params_buffer_status()
        self.assertEqual(self.cm.gathered_numel, 0)
        for g in groups:
            if g.params_buffer.is_sharded:
                self.assertEqual(g.params_buffer.status, fsf.BufferState.FREED)
        # Every issued all_gather was waited on exactly once.
        self.assertEqual(sorted(self.issued), sorted(self.waited))
        return statuses_before

    def test_window_fits_limit(self):
        # One unit = 40 elements; 80 holds the current and the next unit.
        self._build(comm_unit_size=80)
        for _ in range(2):
            self.issued.clear()
            self.waited.clear()
            before = self._run_step()
            self.assertLessEqual(self.cm.gathered_numel, 80)
            # Forward units after the first were prefetched by the previous
            # call (SYNCING); the last unit is reused at backward start.
            for unit in (1, 2, 3):
                self.assertEqual(
                    before[("fwd", unit)], [fsf.BufferState.SYNCING] * 2
                )
            self.assertEqual(before[("bwd", 3)], [fsf.BufferState.READY] * 2)
            self.assertEqual(before[("bwd", 2)], [fsf.BufferState.READY] * 2)
            self.assertEqual(before[("bwd", 1)], [fsf.BufferState.SYNCING] * 2)
            # 8 forward gathers; backward regathers units 1 and 0 only.
            self.assertEqual(self.issued, [0, 1, 2, 3, 4, 5, 6, 7, 3, 2, 1, 0])

    def test_small_limit(self):
        # Window larger than comm_unit_size: bounded by the plan's limit.
        self._build(comm_unit_size=20)
        for _ in range(2):
            self.issued.clear()
            self.waited.clear()
            self._run_step()

    def test_zero_disables_prefetch(self):
        self._build(comm_unit_size=0)
        before = self._run_step()
        for unit in (1, 2, 3):
            self.assertEqual(before[("fwd", unit)], [fsf.BufferState.FREED] * 2)
        # Gathered on demand, waited right away.
        self.assertEqual(self.issued, self.waited)

    def test_large_limit(self):
        # Everything prefetched; no READY buffer is ever freed in forward.
        self._build(comm_unit_size=1000)
        before = self._run_step()
        self.assertEqual(self.issued[:8], list(range(8)))
        for unit in (1, 2, 3):
            self.assertEqual(
                before[("fwd", unit)], [fsf.BufferState.SYNCING] * 2
            )

    def test_unsharded_buckets_not_counted(self):
        layout = list(_LAYOUT)
        layout[2] = (1, False, 10, False, True)
        self._build(comm_unit_size=80, layout=layout)
        self._run_step()
        self.assertNotIn(2, self.issued)


class TestReshardPolicy(unittest.TestCase):
    """Covers reshard_policy / reshard_filter of FSDPCommManager."""

    def _kept(self, cm):
        return [
            g.params_buffer.keep_gathered
            for g in cm.buffer_manager.buffer_groups
        ]

    def test_invalid_args(self):
        with self.assertRaises(ValueError):
            _make_comm_manager(_LAYOUT, reshard_policy="never")
        with self.assertRaises(ValueError):
            _make_comm_manager(_LAYOUT, reshard_filter="moe")
        with self.assertRaises(NotImplementedError):
            _make_comm_manager(_LAYOUT, reshard_filter=lambda unit: True)

    def test_default_keeps_nothing(self):
        cm = _make_comm_manager(_LAYOUT)
        self.assertEqual(self._kept(cm), [False] * 8)

    def test_filter_selects_groups(self):
        # Even gids are dense, odd gids are expert.
        for reshard_filter, expected in (
            ("all", [True] * 8),
            ("expert", [False, True] * 4),
            ("dense", [True, False] * 4),
        ):
            for policy in ("after_backward", "after_step"):
                cm = _make_comm_manager(
                    _LAYOUT,
                    reshard_policy=policy,
                    reshard_filter=reshard_filter,
                )
                self.assertEqual(self._kept(cm), expected)
                groups = cm.buffer_manager.buffer_groups
                self.assertEqual(
                    [cm._keep_after_backward(g) for g in groups],
                    [k and policy == "after_step" for k in expected],
                )

    def test_kept_buffers_outside_budget(self):
        for comm_unit_size in (None, 80):
            cm = _make_comm_manager(
                _LAYOUT,
                comm_unit_size=comm_unit_size,
                reshard_policy="after_backward",
                reshard_filter="expert",
            )
            groups = cm.buffer_manager.buffer_groups
            for gid in (0, 1):
                cm._count_gathered(groups[gid].params_buffer)
            # Only the dense bucket (gid 0) is counted.
            self.assertEqual(cm.buffer_cnt_in_using, 0 if comm_unit_size else 1)
            self.assertEqual(cm.gathered_numel, 10 if comm_unit_size else 0)
            for gid in (0, 1):
                cm._free_params_buffer(groups[gid].params_buffer)
            self.assertEqual(cm.buffer_cnt_in_using, 0)
            self.assertEqual(cm.gathered_numel, 0)

    def test_release_skips_kept_buffers(self):
        cm = _make_comm_manager(
            _LAYOUT, reshard_policy="after_backward", reshard_filter="expert"
        )
        bufs = [g.params_buffer for g in cm.buffer_manager.buffer_groups]
        for buf in bufs:
            buf.status = fsf.BufferState.READY
        cm.buffer_cnt_in_using = cm.gather_buffer_limit + 4
        cm._release_one_buffer_if_needed()
        self.assertEqual(
            [b.status == fsf.BufferState.READY for b in bufs],
            [False, True] * 4,
        )

        cm = _make_comm_manager(
            _LAYOUT,
            comm_unit_size=80,
            reshard_policy="after_backward",
            reshard_filter="expert",
        )
        bufs = [g.params_buffer for g in cm.buffer_manager.buffer_groups]
        for buf in bufs:
            buf.status = fsf.BufferState.READY
        cm.gathered_numel = 40
        cm._release_ready_buffers(10, 0)
        self.assertEqual(
            [b.status == fsf.BufferState.READY for b in bufs],
            [False, True] * 4,
        )
        self.assertEqual(cm.gathered_numel, 0)

    def test_after_step_keeps_through_backward(self):
        for policy, expected in (
            ("after_backward", [False, False]),
            ("after_step", [False, True]),
        ):
            cm = _make_comm_manager(
                _LAYOUT, reshard_policy=policy, reshard_filter="expert"
            )
            groups = cm.buffer_manager.buffer_groups
            for g in groups:
                g.params = []
                g.params_buffer.status = fsf.BufferState.USING
            # Backward of unit 2 is done: unit 3 (gid 6, 7) is released.
            cm._release_params_after_unit(2)
            self.assertEqual(
                [
                    groups[gid].params_buffer.status == fsf.BufferState.USING
                    for gid in (6, 7)
                ],
                expected,
            )
            for gid in range(6):
                self.assertEqual(
                    groups[gid].params_buffer.status, fsf.BufferState.USING
                )

    def test_non_unit_gather_without_non_unit_groups(self):
        cm = _make_comm_manager(_LAYOUT, keep_non_unit_gathered=True)
        cm.all_gather_params = mock.Mock()
        cm._ensure_non_unit_gathered()
        self.assertTrue(cm._non_unit_ready)
        cm.all_gather_params.assert_not_called()


class TestReleaseWaitsForGradHook(unittest.TestCase):
    """``_release_params_after_unit`` keeps a group whose hooked params are
    still bound: their grad hooks have not fired, so they may still be read."""

    def _unit3_bound(self, hooked=True):
        cm = _make_comm_manager(_LAYOUT)
        groups = cm.buffer_manager.buffer_groups
        for g in groups:
            g.params = []
            g.params_buffer.status = fsf.BufferState.USING
        params = []
        for gid in (6, 7):  # Unit 3: dense, expert.
            param = paddle.create_parameter([2], "float32")
            param._fsdp_grad_hooked = hooked
            groups[gid].params = [param]
            params.append(param)
        return cm, groups, params

    def test_bound_dense_param_defers_release(self):
        cm, groups, (dense, expert) = self._unit3_bound()
        cm._release_params_after_unit(2)
        self.assertEqual(groups[6].params_buffer.status, fsf.BufferState.USING)
        self.assertTrue(dense._is_initialized())
        # Expert grads bypass the grad hook: released as before.
        self.assertEqual(groups[7].params_buffer.status, fsf.BufferState.FREED)
        self.assertFalse(expert._is_initialized())

        # The grad hook reshards the param; the next unit change frees it.
        dense._clear_data()
        cm._release_params_after_unit(1)
        self.assertEqual(groups[6].params_buffer.status, fsf.BufferState.FREED)

    def test_param_without_grad_hook_is_released(self):
        cm, groups, params = self._unit3_bound(hooked=False)
        cm._release_params_after_unit(2)
        for gid, param in zip((6, 7), params):
            self.assertEqual(
                groups[gid].params_buffer.status, fsf.BufferState.FREED
            )
            self.assertFalse(param._is_initialized())

    def test_reset_frees_deferred_group(self):
        cm, groups, (dense, _) = self._unit3_bound()
        cm._release_params_after_unit(2)
        cm.reset_params_buffer_status()
        self.assertEqual(groups[6].params_buffer.status, fsf.BufferState.FREED)
        self.assertFalse(dense._is_initialized())


class _SavedParamsBuffer(_GatherParamsBuffer):
    """All-gather restores the values the params had at build time."""

    def __init__(self, gid, params):
        super().__init__(gid, params, True, [], [])
        self._full = np.concatenate([p.numpy().reshape(-1) for p in params])

    def get_tmp_buffer(self):
        if self.tmp_data_buffer is None:
            self.tmp_data_buffer = paddle.to_tensor(self._full)
        return self.tmp_data_buffer


class _AttachAuxLoss(paddle.autograd.PyLayer):
    """Hangs an auxiliary loss on a unit's output."""

    @staticmethod
    def forward(ctx, out, loss):
        ctx.save_for_backward(loss)
        return paddle.assign(out)

    @staticmethod
    def backward(ctx, grad):
        (loss,) = ctx.saved_tensor()
        return grad, paddle.ones_like(loss)


class _UnitWithCutBranch(paddle.nn.Layer):
    """A unit with an auxiliary branch cut from the unit input by detach, so
    no node upstream of the unit waits for the branch in backward."""

    def __init__(self):
        super().__init__()
        self.main = paddle.nn.Linear(4, 4)
        self.branch = paddle.nn.LayerList(
            [paddle.nn.Linear(4, 4) for _ in range(4)]
        )

    def forward(self, x):
        out = self.main(x)
        h = x.detach()
        h.stop_gradient = False
        for layer in self.branch:
            h = paddle.tanh(layer(h))
        return _AttachAuxLoss.apply(out, h.sum())


class TestBackwardBranchCutFromUnitInput(unittest.TestCase):
    """Real autograd through the layer and grad hooks: the cut branch of a
    unit may run after backward entered the previous unit, and must still
    read the unit's params."""

    def _run(self, comm_unit_size):
        paddle.seed(0)
        units = paddle.nn.LayerList([_UnitWithCutBranch() for _ in range(4)])
        model = paddle.nn.Sequential(*units)
        x = paddle.randn([2, 4])
        model(x).sum().backward()
        expected = {p.name: p.grad.numpy() for p in model.parameters()}
        model.clear_gradients()

        groups, param_to_gid, grads = [], {}, {}
        for gid, unit in enumerate(units):
            params = unit.parameters()
            for param in params:
                param_to_gid[param.name] = gid

                def get_main_grad(shape=None, param=param):
                    grads.setdefault(
                        param.name, paddle.zeros(param.shape, "float32")
                    )
                    param.main_grad = grads[param.name]
                    return param.main_grad

                param.get_main_grad = get_main_grad
            groups.append(
                types.SimpleNamespace(
                    fsdp_unit_id=gid,
                    is_expert_param=False,
                    params=params,
                    grads_buffer=None,
                    grads_use_cnt=0,
                    params_buffer=_SavedParamsBuffer(gid, params),
                )
            )
        bm = types.SimpleNamespace(
            buffer_groups=groups,
            param_to_buffer_id=param_to_gid,
            tie_param_name=None,
            is_fsdp_unit=lambda layer: isinstance(layer, _UnitWithCutBranch),
        )
        cm = fsf.FSDPCommManager(bm, comm_unit_size=comm_unit_size)
        fsdp = object.__new__(fsf.FullyShardFusion)
        fsdp.buffer_manager, fsdp.comm_manager = bm, cm
        fsdp.register_tensor_fusion_hooks(model)
        # Sharded params hold no data outside their unit.
        cm.shard_params(model.parameters())

        for _ in range(2):
            grads.clear()
            model(x).sum().backward()
            cm.reset_params_buffer_status()
            for param in model.parameters():
                self.assertFalse(param._is_initialized())
                np.testing.assert_array_equal(
                    grads[param.name].numpy(), expected[param.name]
                )
            for g in groups:
                self.assertEqual(g.params_buffer.status, fsf.BufferState.FREED)
            self.assertEqual(cm.buffer_cnt_in_using, 0)
            self.assertEqual(cm.gathered_numel, 0)

    def test_prefetch_by_layer(self):
        self._run(comm_unit_size=None)

    def test_prefetch_by_size(self):
        self._run(comm_unit_size=80)


class TestClipParamsGrads(unittest.TestCase):
    """Covers ``FullyShardFusion.clip_params_grads`` and its stand-ins."""

    def _clip_params_grads(self, rank, is_sharded=False, outer_group=None):
        w, frozen, other = (
            paddle.create_parameter([4], "float32") for _ in range(3)
        )
        w.need_clip = False
        frozen.stop_gradient = True
        buf = paddle.arange(8, dtype="float32")
        ns = types.SimpleNamespace
        grads_buffer = ns(
            is_sharded=is_sharded,
            data_buffer=buf,
            param_shard=lambda p: (0, 4, None) if p is w else None,
        )
        group = ns(
            keep_whole=False,
            grads_buffer=grads_buffer,
            params_buffer=ns(data_buffer=ns(stop_gradient=False)),
            params=[w, frozen, other],
            whole_owner_rank=None,
            fsdp_group=ns(nranks=2),
            outer_group=outer_group,
        )
        fsdp = object.__new__(fsf.FullyShardFusion)
        fsdp.buffer_manager = ns(buffer_groups=[group])
        fsdp._clip_slice_params = {}
        with mock.patch.object(
            paddle.distributed, "get_rank", return_value=rank
        ):
            out = fsdp.clip_params_grads()
            self.assertIs(fsdp.clip_params_grads()[0][0], out[0][0])
        self.assertEqual(len(out), 1)
        return w, buf, *out[0]

    def test_rank0_counts_the_model_param(self):
        w, _, param, _ = self._clip_params_grads(rank=0)
        self.assertIs(param, w)

    def test_other_ranks_get_stand_in(self):
        w, buf, stand_in, grad = self._clip_params_grads(rank=1)
        self.assertIsNot(stand_in, w)
        self.assertEqual(stand_in.name, w.name)
        self.assertFalse(stand_in.is_firstly_shared)
        self.assertFalse(stand_in.need_clip)
        grad.scale_(2.0)  # a view: the scale reaches the fused buffer
        np.testing.assert_array_equal(buf.numpy(), [0, 2, 4, 6, 4, 5, 6, 7])

    def test_outer_replica_gets_stand_in(self):
        outer = types.SimpleNamespace(rank=1)
        w, _, stand_in, _ = self._clip_params_grads(
            rank=0, is_sharded=True, outer_group=outer
        )
        self.assertIsNot(stand_in, w)
        self.assertFalse(stand_in.is_firstly_shared)

    def test_outer_rank0_counts_the_model_param(self):
        outer = types.SimpleNamespace(rank=0)
        w, _, param, _ = self._clip_params_grads(
            rank=0, is_sharded=True, outer_group=outer
        )
        self.assertIs(param, w)


class TestOffloadedStateViews(unittest.TestCase):
    """Optimizer states must be sliced in place regardless of placement."""

    def _pinned(self, numel=8):
        if not paddle.device.is_compiled_with_cuda():
            self.skipTest("pinned memory needs CUDA")
        t = paddle.zeros([numel], dtype="float32").pin_memory()
        self.assertEqual(t.place, paddle.CUDAPinnedPlace())
        return t

    def test_create_sharded_weight_slices_in_place(self):
        tensor = self._pinned()
        sw = fsf.FullyShardFusion._create_sharded_weight(
            object.__new__(fsf.FullyShardFusion),
            "buf",
            tensor,
            (2, 6, None, [4], [8], [0]),
        )
        self.assertEqual(sw.local_tensor.place, paddle.CUDAPinnedPlace())
        sw.local_tensor.copy_(paddle.full([4], 7.0), False)
        np.testing.assert_array_equal(tensor.numpy(), [0, 0, 7, 7, 7, 7, 0, 0])

    def test_whole_state_sharded_weight_views_in_place(self):
        tensor = self._pinned()
        sw = fsf.FullyShardFusion._whole_state_sharded_weight(
            object.__new__(fsf.FullyShardFusion),
            "buf",
            tensor,
            (None, [2, 4], [2, 4], [0, 0], None),
        )
        self.assertEqual(sw.local_tensor.place, paddle.CUDAPinnedPlace())
        sw.local_tensor.copy_(paddle.full([2, 4], 3.0), False)
        np.testing.assert_array_equal(tensor.numpy(), [3.0] * 8)

    def test_gpu_tensor_stays_on_gpu(self):
        """GPU tensors should not be affected by pinned-memory fixes."""
        if not paddle.device.is_compiled_with_cuda():
            self.skipTest("needs CUDA")
        tensor = paddle.zeros([8], dtype="float32").cuda()
        sw1 = fsf.FullyShardFusion._create_sharded_weight(
            object.__new__(fsf.FullyShardFusion),
            "a",
            tensor,
            (2, 6, None, [4], [8], [0]),
        )
        sw2 = fsf.FullyShardFusion._whole_state_sharded_weight(
            object.__new__(fsf.FullyShardFusion),
            "b",
            tensor,
            (None, [2, 4], [2, 4], [0, 0], None),
        )
        self.assertTrue(sw1.local_tensor.place.is_gpu_place())
        self.assertTrue(sw2.local_tensor.place.is_gpu_place())

    def test_whole_state_scalar_state_returned_as_is(self):
        """A 1-element state is passed through, not reshaped."""
        tensor = self._pinned(numel=1)
        sw = fsf.FullyShardFusion._whole_state_sharded_weight(
            object.__new__(fsf.FullyShardFusion),
            "scalar",
            tensor,
            (None, [4], [4], [0], None),
        )
        self.assertIs(sw.local_tensor, tensor)
        self.assertEqual(sw.local_shape, (1,))
        self.assertEqual(sw.global_shape, (1,))
        self.assertEqual(sw.global_offset, (0,))

    def test_whole_state_flattened_state_views_in_place(self):
        """Flattened states are re-viewed on the pinned buffer."""
        tensor = self._pinned()
        flattened_range = slice(0, 8)
        sw = fsf.FullyShardFusion._whole_state_sharded_weight(
            object.__new__(fsf.FullyShardFusion),
            "flat",
            tensor,
            (None, [3], [3], [0], flattened_range),
        )
        self.assertTrue(sw.is_flattened)
        self.assertEqual(sw.flattened_range, flattened_range)
        self.assertEqual(sw.local_tensor.place, paddle.CUDAPinnedPlace())
        self.assertEqual(sw.local_tensor.shape, [8])

    def test_whole_state_rejects_unmappable_state(self):
        """Unmappable shape/range raises and restores the flag."""
        flag = "FLAGS_pinned_memory_as_cpu_backend"
        old = paddle.get_flags([flag])[flag]
        tensor = self._pinned()
        with self.assertRaises(ValueError):
            fsf.FullyShardFusion._whole_state_sharded_weight(
                object.__new__(fsf.FullyShardFusion),
                "bad",
                tensor,
                (None, [3], [3], [0], None),
            )
        self.assertEqual(paddle.get_flags([flag])[flag], old)


class _FakeGroup:
    def __init__(self, nranks):
        self.nranks = nranks
        self.id = 0


class _FakeHcg:
    def __init__(self, sharding_nranks, cp_degree, tp_degree=1):
        self._group = _FakeGroup(sharding_nranks)
        self._cp_degree = cp_degree
        self.tp_group = _FakeGroup(tp_degree)

    def get_sharding_parallel_group(self):
        return self._group

    def get_fsdp_group(self, is_expert=False):
        return self._group

    def get_fsdp_inner_group(self, is_expert=False):
        return self._group

    def get_fsdp_outer_group(self, is_expert=False):
        return None

    def get_data_parallel_world_size(self):
        return 1

    def get_expert_parallel_world_size(self):
        return 1

    def get_context_parallel_world_size(self):
        return self._cp_degree

    def get_model_parallel_world_size(self):
        return self.tp_group.nranks

    def get_model_parallel_group(self):
        return self.tp_group


class _RecordingFusionBuffer:
    """Records grad_div instead of allocating buffers."""

    def __init__(self, gid, params, fsdp_group, dtype, **kwargs):
        self.grad_div = kwargs.get("grad_div", 1)
        self.is_sharded = True
        self.total_buffer_size = 0
        self.shard_align_numel = None
        self.data_buffer = types.SimpleNamespace()

    def param_shard(self, param):
        return True


class _OffsetFusionBuffer(_RecordingFusionBuffer):
    """Lays params out back to back; this rank owns the whole buffer."""

    def __init__(self, gid, params, fsdp_group, dtype, **kwargs):
        super().__init__(gid, params, fsdp_group, dtype, **kwargs)
        self.param_offsets = {}
        for p in params:
            self.param_offsets[p.name] = self.total_buffer_size
            self.total_buffer_size += int(np.prod(p.shape))

    def param_shard(self, param):
        offset = self.param_offsets[param.name]
        numel = int(np.prod(param.shape))
        return offset, offset + numel, slice(0, numel)


def _build_manager(model, hcg, buffer_cls=_RecordingFusionBuffer):
    with contextlib.ExitStack() as stack:
        stack.enter_context(
            mock.patch.object(
                fsf.fleet, "get_hybrid_communicate_group", return_value=hcg
            )
        )
        stack.enter_context(
            mock.patch.object(fsf, "TensorFusionBuffer", buffer_cls)
        )
        stack.enter_context(
            mock.patch.object(
                fsf.FSDPBufferManager, "_comm_stream", return_value=None
            )
        )
        return fsf.FSDPBufferManager(model)


class TestCpGradDiv(unittest.TestCase):
    """The grads buffer divisor must sum cp-partial grads over cp."""

    def _build(self, cp_degree, sharding_nranks=4):
        model = paddle.nn.Layer()
        params = {}
        for name in ("plain", "dense_rep", "expert", "expert_rep"):
            params[name] = model.create_parameter([4, 4])
            setattr(model, name, params[name])
        params["dense_rep"].context_parallel_disable_scale_grad = True
        params["expert"].is_moe_param = True
        params["expert_rep"].is_moe_param = True
        params["expert_rep"].expert_cp_replicated = True

        manager = _build_manager(model, _FakeHcg(sharding_nranks, cp_degree))

        def group_of(name):
            gid = manager.param_to_buffer_id[params[name].name]
            return manager.buffer_groups[gid]

        return manager.buffer_groups, group_of

    def test_cp_partial_grads_summed_over_cp(self):
        groups, group_of = self._build(cp_degree=2)
        # cp-partial grads: divide by sharding / cp.
        self.assertEqual(group_of("plain").grads_buffer.grad_div, 2)
        self.assertEqual(group_of("expert").grads_buffer.grad_div, 2)
        # cp-replicated grads: average over the whole sharding group.
        self.assertEqual(group_of("dense_rep").grads_buffer.grad_div, 4)
        self.assertEqual(group_of("expert_rep").grads_buffer.grad_div, 4)
        self.assertEqual(len(groups), 4)

    def test_cp_one_keeps_grouping(self):
        groups, group_of = self._build(cp_degree=1)
        # cp marks must not split buffers when cp is disabled.
        self.assertIs(group_of("plain"), group_of("dense_rep"))
        self.assertIs(group_of("expert"), group_of("expert_rep"))
        self.assertEqual(len(groups), 2)
        for group in groups:
            self.assertEqual(group.grads_buffer.grad_div, 4)


class TestSpGradSumOverTp(unittest.TestCase):
    """Only sequence-parallel grads are summed over tp."""

    def _build(self, numel=3, shard=None):
        names = ("sp_a", "sp_b", "plain", "sp_c")
        params = []
        for name in names:
            p = paddle.create_parameter([numel], "float32")
            p.sequence_parallel = name.startswith("sp")
            params.append(p)
        # CPU-only CI builds report device "unknown", which has no alignment.
        with mock.patch.object(
            fsf, "get_current_device_type", return_value="gpu"
        ):
            buf = fsf.TensorFusionBuffer(
                0, params, _FakeGroup(1), paddle.float32, grad_div=1
            )
        if shard is not None:
            # Stand in for this rank's shard of an fsdp_degree > 1 buffer.
            buf.shard_start, buf.shard_end = shard
            buf.data_buffer = paddle.zeros([shard[1] - shard[0]], "float32")
        group = types.SimpleNamespace(params=params, grads_buffer=buf)
        return buf, params, [group]

    def _fake_tp_sum(self, calls):
        def fake_all_reduce(t, op=None, group=None, sync_op=True):
            calls.append(group)
            t.scale_(2.0)  # tp=2

        return mock.patch.object(
            fsf.paddle.distributed, "all_reduce", fake_all_reduce
        )

    def test_slices_merge_adjacent_sp_params(self):
        buf, params, groups = self._build()
        slices = fsf._sp_grad_slices(groups)
        offs = buf.param_offsets
        self.assertEqual(
            [(lo, hi) for _, lo, hi in slices],
            [
                (offs[params[0].name], offs[params[1].name] + 3),
                (offs[params[3].name], offs[params[3].name] + 3),
            ],
        )

    def test_sum_touches_only_sp_slices(self):
        buf, params, groups = self._build()
        buf.data_buffer = paddle.ones_like(buf.data_buffer)
        calls = []
        with self._fake_tp_sum(calls):
            fsf._sum_slices_over_group(fsf._sp_grad_slices(groups), "tp")
        self.assertEqual(calls, ["tp"])
        out = buf.data_buffer.numpy()
        for p in params:
            off = buf.param_offsets[p.name]
            expected = 2.0 if p.sequence_parallel else 1.0
            np.testing.assert_array_equal(out[off : off + 3], [expected] * 3)

    def test_slices_clipped_to_local_shard(self):
        # numel 100 pads to 128: sp_a@0, sp_b@128, plain@256, sp_c@384.
        cases = [
            # sp_a clipped at the shard start, merged with sp_b.
            ((64, 320), [(0, 164)]),
            # sp_b clipped; sp_c clipped at the shard end; plain between
            # them keeps the two apart.
            ((192, 448), [(0, 36), (192, 256)]),
            # sp_a lies wholly before the shard and is skipped.
            ((128, 256), [(0, 100)]),
            # Only plain and padding are local; sp_c starts at shard_end.
            ((256, 384), []),
        ]
        for shard, expected in cases:
            with self.subTest(shard=shard):
                buf, params, groups = self._build(numel=100, shard=shard)
                self.assertEqual(
                    [buf.param_offsets[p.name] for p in params],
                    [0, 128, 256, 384],
                )
                slices = fsf._sp_grad_slices(groups)
                self.assertEqual([(lo, hi) for _, lo, hi in slices], expected)
                for b, _, hi in slices:
                    self.assertIs(b, buf)
                    self.assertLessEqual(hi, shard[1] - shard[0])

    def test_sum_on_clipped_shard(self):
        buf, _, groups = self._build(numel=100, shard=(192, 448))
        buf.data_buffer = paddle.ones([256], "float32")
        calls = []
        with self._fake_tp_sum(calls):
            fsf._sum_slices_over_group(fsf._sp_grad_slices(groups), "tp")
        # Two slices of one dtype go out in a single all_reduce.
        self.assertEqual(calls, ["tp"])
        expected = np.ones([256], "float32")
        expected[0:36] = 2.0
        expected[192:256] = 2.0
        np.testing.assert_array_equal(buf.data_buffer.numpy(), expected)

    def test_released_buffer_skipped(self):
        buf, _, groups = self._build()
        buf._data_released = True
        calls = []
        with self._fake_tp_sum(calls):
            fsf._sum_slices_over_group(fsf._sp_grad_slices(groups), "tp")
        self.assertEqual(calls, [])

    def test_no_slices_without_sp_params(self):
        _, params, groups = self._build()
        for p in params:
            p.sequence_parallel = False
        self.assertEqual(fsf._sp_grad_slices(groups), [])


class TestSpGradSlicesInManager(unittest.TestCase):
    """FSDPBufferManager collects sp slices only when tp > 1."""

    def _build(self, tp_degree):
        model = paddle.nn.Layer()
        params = {}
        for name in ("sp_a", "plain", "sp_b"):
            params[name] = model.create_parameter([4, 4])
            params[name].sequence_parallel = name.startswith("sp")
            setattr(model, name, params[name])
        hcg = _FakeHcg(1, 1, tp_degree=tp_degree)
        manager = _build_manager(model, hcg, _OffsetFusionBuffer)
        return manager, params, hcg

    def test_tp_collects_sp_slices(self):
        manager, params, hcg = self._build(tp_degree=2)
        self.assertIs(manager.tp_group, hcg.tp_group)
        covered = set()
        for buf, lo, hi in manager.sp_grad_slices:
            covered |= {(id(buf), i) for i in range(lo, hi)}
        expected = set()
        for name in ("sp_a", "sp_b"):
            p = params[name]
            buf = manager.buffer_groups[
                manager.param_to_buffer_id[p.name]
            ].grads_buffer
            off = buf.param_offsets[p.name]
            expected |= {(id(buf), i) for i in range(off, off + 16)}
        self.assertEqual(covered, expected)

    def test_tp_one_skips_sum(self):
        manager, _, _ = self._build(tp_degree=1)
        self.assertIsNone(manager.tp_group)
        self.assertEqual(manager.sp_grad_slices, [])


class TestFinishGradsSyncLayoutConversion(unittest.TestCase):
    """Exercise real CPU grad buffers without distributed collectives."""

    def setUp(self):
        device = paddle.get_device()
        paddle.set_device("cpu")
        self.addCleanup(paddle.set_device, device)

    def _build(self, sharded=False, num_params=1):
        params = [
            paddle.create_parameter([4], "float32") for _ in range(num_params)
        ]
        with (
            mock.patch.object(
                fsf, "get_current_device_type", return_value="gpu"
            ),
            mock.patch.object(paddle.distributed, "get_rank", return_value=0),
        ):
            buf = fsf.TensorFusionBuffer(
                0,
                params,
                _FakeGroup(2 if sharded else 1),
                paddle.float32,
                grad_div=2,
            )
        bm = types.SimpleNamespace(
            buffer_groups=[],
            sp_grad_slices=[],
            tp_group="tp",
            model=_FakeLayer(params),
        )
        cm = fsf.FSDPCommManager(bm)
        bm.buffer_groups = [fsf.BufferGroup(params=params, grads_buffer=buf)]
        self.assertFalse(buf.grad_layout_converted)
        cm._maybe_zero_grads()
        return cm, buf, params

    def _seed_grad(self, buf, param):
        lo, hi, _ = buf.param_shard(param)
        paddle.assign(
            paddle.to_tensor([1.0, 2.0, 3.0, 4.0]),
            fsf._view_slice(buf.data_buffer, lo, hi),
        )
        # Stand in for the completed SUM-path reduction on a sharded buffer.
        buf.grad_scale_pending = buf.is_sharded

    def _converter(self):
        def convert(grad, param_slice):
            self.assertEqual(param_slice, slice(0, 4))
            # Non-idempotent: applying this transpose twice restores the input.
            paddle.assign(grad.reshape([2, 2]).T.flatten(), grad)

        return mock.Mock(side_effect=convert)

    def test_repeated_sync_without_backward_converts_once(self):
        for sharded in (False, True):
            with self.subTest(sharded=sharded):
                cm, buf, (param,) = self._build(sharded=sharded)
                convert = self._converter()
                param._fsdp_grad_to_param_layout = convert
                self._seed_grad(buf, param)
                cm.finish_grads_sync()
                expected = buf.data_buffer.numpy().copy()
                np.testing.assert_array_equal(
                    expected[:4], [0.5, 1.5, 1.0, 2.0]
                )
                cm.finish_grads_sync()
                convert.assert_called_once()
                self.assertTrue(buf.grad_layout_converted)
                np.testing.assert_array_equal(buf.data_buffer.numpy(), expected)

    def test_next_step_zero_resets_and_reconverts(self):
        for sharded in (False, True):
            with self.subTest(sharded=sharded):
                cm, buf, (param,) = self._build(sharded=sharded)
                convert = self._converter()
                param._fsdp_grad_to_param_layout = convert
                self._seed_grad(buf, param)
                cm.finish_grads_sync()
                # A no-op zero check must not reset the current lifecycle.
                cm._maybe_zero_grads()
                self.assertTrue(buf.grad_layout_converted)
                cm.need_zero_grads = True
                cm._maybe_zero_grads()
                self.assertFalse(buf.grad_layout_converted)
                self.assertFalse(buf.grad_scaled)
                self.assertFalse(buf.grad_scale_pending)
                np.testing.assert_array_equal(
                    buf.data_buffer.numpy(), np.zeros(buf.data_buffer.shape)
                )
                self._seed_grad(buf, param)
                cm.finish_grads_sync()
                cm.finish_grads_sync()
                self.assertEqual(convert.call_count, 2)
                np.testing.assert_array_equal(
                    buf.data_buffer.numpy()[:4], [0.5, 1.5, 1.0, 2.0]
                )

    def test_mark_only_after_all_params_succeed(self):
        cm, buf, params = self._build(num_params=2)
        first = mock.Mock()
        last = mock.Mock(side_effect=RuntimeError("conversion failed"))
        params[0]._fsdp_grad_to_param_layout = first
        params[1]._fsdp_grad_to_param_layout = last
        with self.assertRaisesRegex(RuntimeError, "conversion failed"):
            cm.finish_grads_sync()
        first.assert_called_once()
        last.assert_called_once()
        self.assertFalse(buf.grad_layout_converted)
        last.side_effect = None
        cm.finish_grads_sync()
        self.assertTrue(buf.grad_layout_converted)
        cm.finish_grads_sync()
        self.assertEqual(first.call_count, 2)
        self.assertEqual(last.call_count, 2)

    def test_released_and_missing_buffers_are_skipped(self):
        cm, buf, (param,) = self._build()
        param._fsdp_grad_to_param_layout = mock.Mock()
        buf._data_released = True
        cm.buffer_manager.buffer_groups.append(fsf.BufferGroup())
        cm.finish_grads_sync()
        param._fsdp_grad_to_param_layout.assert_not_called()
        self.assertFalse(buf.grad_layout_converted)

    def test_conversion_precedes_tp_sum(self):
        cm, buf, (param,) = self._build(sharded=True)
        param._fsdp_grad_to_param_layout = self._converter()
        self._seed_grad(buf, param)
        slices = [(buf, 0, 4)]
        cm.buffer_manager.sp_grad_slices = slices

        def tp_sum(actual_slices, group):
            self.assertEqual(actual_slices, slices)
            self.assertEqual(group, "tp")
            self.assertTrue(buf.grad_layout_converted)
            np.testing.assert_array_equal(
                buf.data_buffer.numpy()[:4], [0.5, 1.5, 1.0, 2.0]
            )

        with mock.patch.object(
            fsf, "_sum_slices_over_group", side_effect=tp_sum
        ) as sum_mock:
            cm.finish_grads_sync()
        sum_mock.assert_called_once_with(slices, "tp")


class TestFinishGradsSyncTpSum(unittest.TestCase):
    """finish_grads_sync sums the sp slices over tp after the reduce."""

    def _run(self, sp_grad_slices):
        bm = types.SimpleNamespace(
            buffer_groups=[],
            sp_grad_slices=sp_grad_slices,
            tp_group="tp",
            model=paddle.nn.Layer(),
        )
        cm = fsf.FSDPCommManager(bm)
        calls = []
        with mock.patch.object(
            fsf,
            "_sum_slices_over_group",
            lambda slices, group: calls.append((slices, group)),
        ):
            cm.finish_grads_sync()
        return calls

    def test_sums_sp_slices_over_tp(self):
        slices = [("buf", 0, 4)]
        self.assertEqual(self._run(slices), [(slices, "tp")])

    def test_no_sum_without_sp_slices(self):
        self.assertEqual(self._run([]), [])


def _outer_group(rank, first):
    return types.SimpleNamespace(rank=rank, ranks=[first])


class _HsdpHcg(_FakeHcg):
    """Dense buffers replicated over an outer group (this rank: rank 1),
    experts optionally over their own (this rank: rank 0)."""

    def __init__(self, expert_outer, **kwargs):
        super().__init__(**kwargs)
        self.expert_group = _FakeGroup(self._group.nranks)
        self.expert_group.id = 1
        self.outer = _outer_group(rank=1, first=8)
        self.expert_outer = (
            _outer_group(rank=0, first=0) if expert_outer else None
        )

    def get_fsdp_group(self, is_expert=False):
        return self.expert_group if is_expert else self._group

    def get_fsdp_inner_group(self, is_expert=False):
        return self.get_fsdp_group(is_expert)

    def get_fsdp_outer_group(self, is_expert=False):
        return self.expert_outer if is_expert else self.outer


class TestHsdp(unittest.TestCase):
    """HSDP replicas: outer broadcast of params, outer sum of grads, and
    grad clip counting each replica once. Single process with faked comm."""

    def _manager(self, hcg):
        model = paddle.nn.Layer()
        for name, shape in (
            ("dense", [4, 4]),
            ("whole", [2, 2, 4]),
            ("expert", [4, 4]),
        ):
            param = model.create_parameter(shape)
            param.expert = name == "expert"
            param.keep_whole = name == "whole"
            setattr(model, name, param)
        with mock.patch.object(paddle.distributed, "broadcast") as broadcast:
            manager = _build_manager(model, hcg)
        return manager, broadcast.call_args_list

    def _finish_grads_sync(
        self, is_sharded, fsdp_degree, keep_whole, outer_rank
    ):
        waited = []
        grads_buffer = types.SimpleNamespace(
            is_sharded=is_sharded,
            fsdp_degree=fsdp_degree,
            tmp_data_buffer=object() if is_sharded else None,
            comm_task=None,
            do_reduce_scatter=lambda: _FakeTask(waited, 0),
            accumulate_reduced_grad=lambda: None,
            grad_scaled=False,
            grad_layout_converted=False,
            grad_scale=1.0,
            grad_scale_pending=False,
            data_buffer=paddle.zeros([4]),
        )
        group = types.SimpleNamespace(
            params=[],
            grads_buffer=grads_buffer,
            params_buffer=types.SimpleNamespace(
                is_sharded=False,
                status=fsf.BufferState.FREED,
                fp8=None,
                clear_tmp_buffer=lambda: None,
            ),
            fsdp_unit_id=None,
            is_expert_param=False,
            whole_shard_numel=None,
            whole_owner_rank=None,
            keep_whole=keep_whole,
            outer_group=_outer_group(outer_rank, 8) if outer_rank else None,
        )
        bm = types.SimpleNamespace(
            buffer_groups=[group],
            sp_grad_slices=[],
            tp_group=None,
            model=paddle.nn.Layer(),
        )
        cm = fsf.FSDPCommManager(bm)
        reduced = []

        def all_reduce(tensor, group):
            reduced.append((tensor, group))

        with (
            mock.patch.object(paddle.distributed, "all_reduce", all_reduce),
            mock.patch.object(cm, "_release_reduced_grad_views"),
        ):
            cm.finish_grads_sync()
        return waited, reduced, grads_buffer

    @staticmethod
    def _clipped_grad(shared):
        param = paddle.create_parameter([4], "float32")
        param.grad = paddle.full([4], 3.0)
        param.is_firstly_shared = shared
        clip = paddle.nn.ClipGradByGlobalNorm(1.0, auto_skip_clip=True)
        ((_, grad),) = clip._dygraph_clip([(param, param.grad)])
        return grad

    def test_groups_take_their_inner_group_and_outer(self):
        hcg = _HsdpHcg(True, sharding_nranks=16, cp_degree=1)
        manager, calls = self._manager(hcg)
        dense, whole, expert = manager.buffer_groups
        self.assertIs(dense.fsdp_group, hcg.get_fsdp_group())
        self.assertIs(dense.outer_group, hcg.outer)
        self.assertIs(expert.fsdp_group, hcg.expert_group)
        self.assertIs(expert.outer_group, hcg.expert_outer)
        self.assertEqual(len(calls), 3)
        for group, call in zip((dense, whole, expert), calls):
            self.assertIs(call.args[0], group.params_buffer.data_buffer)
            self.assertEqual(call.kwargs["src"], group.outer_group.ranks[0])
            self.assertIs(call.kwargs["group"], group.outer_group)
        # Replicas skip the global norm; keep-whole params clip themselves.
        for buffer in (dense, whole):
            self.assertFalse(buffer.params_buffer.data_buffer.is_firstly_shared)
        self.assertFalse(whole.params[0].is_firstly_shared)
        self.assertTrue(
            getattr(expert.params_buffer.data_buffer, "is_firstly_shared", True)
        )

    def test_no_expert_outer_keeps_experts_sharded(self):
        manager, _ = self._manager(
            _HsdpHcg(False, sharding_nranks=16, cp_degree=1)
        )
        dense, _, expert = manager.buffer_groups
        self.assertIs(dense.outer_group, manager.hcg.outer)
        self.assertIsNone(expert.outer_group)

    def test_no_outer_group_changes_nothing(self):
        manager, calls = self._manager(_FakeHcg(16, 1))
        self.assertEqual(calls, [])
        for group in manager.buffer_groups:
            self.assertIsNone(group.outer_group)
            self.assertTrue(
                getattr(
                    group.params_buffer.data_buffer, "is_firstly_shared", True
                )
            )

    def _assert_summed_over_outer(self, reduced, grads_buffer):
        ((tensor, outer),) = reduced
        self.assertIs(tensor, grads_buffer.data_buffer)
        self.assertEqual(outer.rank, 1)

    def test_sharded_grads_wait_then_sum_over_outer(self):
        waited, reduced, grads_buffer = self._finish_grads_sync(
            True, 16, False, 1
        )
        self.assertEqual(waited, [0])
        self.assertIsNone(grads_buffer.comm_task)
        self._assert_summed_over_outer(reduced, grads_buffer)

    def test_replicated_grads_sum_over_outer(self):
        _, reduced, grads_buffer = self._finish_grads_sync(False, 1, False, 1)
        self._assert_summed_over_outer(reduced, grads_buffer)

    def test_keep_whole_grads_sum_over_outer(self):
        _, reduced, grads_buffer = self._finish_grads_sync(False, 2, True, 1)
        self._assert_summed_over_outer(reduced, grads_buffer)

    def test_partial_replicated_grads_stay_local(self):
        _, reduced, _ = self._finish_grads_sync(False, 2, False, 1)
        self.assertEqual(reduced, [])

    def test_no_outer_group_no_outer_sum(self):
        _, reduced, _ = self._finish_grads_sync(True, 16, False, None)
        self.assertEqual(reduced, [])

    def test_shared_param_counts_and_is_clipped(self):
        grad = self._clipped_grad(True)
        np.testing.assert_allclose(grad.numpy(), [0.5] * 4)

    def test_unshared_param_adds_zero_and_is_kept(self):
        grad = self._clipped_grad(False)
        np.testing.assert_allclose(grad.numpy(), [3.0] * 4)


if __name__ == "__main__":
    unittest.main()
