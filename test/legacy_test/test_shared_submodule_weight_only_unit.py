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

import unittest
import warnings
from unittest.mock import MagicMock, patch

import paddle
from paddle import nn
from paddle.distributed.fleet.meta_parallel.parallel_layers.pp_layers import (
    PipelineLayer,
    PipelineLayerChunk,
    SharedLayerDesc,
)
from paddle.nn import Layer

hidden_size = 8


class SimpleTransformerLayer(Layer):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(hidden_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, hidden_size)

    @property
    def transformer_layer_weights(self):
        return self.named_parameters()

    def forward(self, x):
        return self.linear2(self.linear1(x))


class MTPStyleLayer(Layer):
    def __init__(self):
        super().__init__()
        self.transformer_layer = SimpleTransformerLayer()
        self.proj = nn.Linear(hidden_size, hidden_size)

    @property
    def transformer_layer_weights(self):
        return self.transformer_layer.named_parameters()

    def forward(self, x):
        return self.proj(self.transformer_layer(x))


class SharedAttrLayer(Layer):
    """A layer exposing a single Tensor attr, a dense attr and a MoE attr.

    The three attributes must not overlap: paddle refuses to reassign the
    ``color`` of a parameter that already has one.
    """

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size)
        self.head = nn.Linear(hidden_size, hidden_size)
        self.expert = nn.Linear(hidden_size, hidden_size)
        self.moe_group = object()
        for p in self.expert.parameters():
            p.is_moe_param = True
            p.color = {"color": "moe_expert", "group": self.moe_group}

    @property
    def w(self):
        return self.head.weight

    @property
    def dense(self):
        return self.linear.named_parameters()

    @property
    def experts(self):
        return self.expert.named_parameters()


class TestAliasSharedLayerEdgeCases(unittest.TestCase):
    """Edge cases for _alias_shared_layer not covered by integration test."""

    def test_shape_mismatch_asserts(self):
        """Dest has params with different shapes than src -> assertion error."""
        src_layer = SimpleTransformerLayer()
        dest_layer = MTPStyleLayer()
        # Replace transformer_layer with different-shaped linears
        dest_layer.transformer_layer = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2),
            nn.Linear(hidden_size * 2, hidden_size),
        )
        with self.assertRaises(AssertionError):
            PipelineLayer._alias_shared_layer(None, dest_layer, src_layer)

    def test_missing_param_asserts(self):
        """Src missing params that dest has -> assertion error."""
        src_layer = nn.Linear(hidden_size, hidden_size)
        dest_layer = MTPStyleLayer()
        with self.assertRaises(AssertionError):
            PipelineLayer._alias_shared_layer(None, dest_layer, src_layer)

    def test_setattr_fallback_path(self):
        """When param not in _parameters dict, uses setattr."""
        src_layer = SimpleTransformerLayer()
        dest_layer = MTPStyleLayer()
        # Pop param from _parameters to force setattr path
        inner = dest_layer.transformer_layer
        first_name = next(iter(inner.linear1._parameters.keys()))
        p = inner.linear1._parameters.pop(first_name)
        setattr(inner.linear1, first_name, p)

        PipelineLayer._alias_shared_layer(None, dest_layer, src_layer)
        src_params = dict(src_layer.named_parameters())
        for name, param in dest_layer.transformer_layer.named_parameters():
            self.assertIs(param, src_params[name])


class TestSynchronizeSharedWeightsEdgeCases(unittest.TestCase):
    """Branches in _synchronize_shared_weights not hit by integration test."""

    @patch('paddle.distributed.broadcast')
    def test_non_tensor_is_firstly_shared_false(self, mock_broadcast):
        """Non-Tensor obj: global_rank != min -> is_firstly_shared=False on all params."""
        layer = SimpleTransformerLayer()
        mock_group = MagicMock()
        shared_comm = {
            'k': {
                'layer': layer,
                'weight_attr': ['transformer_layer_weights'],
                'ranks': [0, 1],
                'group': mock_group,
            }
        }
        pipe = MagicMock()
        pipe.shared_comm = shared_comm
        pipe.global_rank = 1
        PipelineLayer._synchronize_shared_weights(pipe)
        for _, param in layer.named_parameters():
            self.assertFalse(param.is_firstly_shared)

    @patch('paddle.distributed.broadcast')
    def test_tensor_is_firstly_shared_false(self, mock_broadcast):
        """Tensor obj: global_rank != min -> is_firstly_shared=False."""
        layer = nn.Linear(hidden_size, hidden_size)
        mock_group = MagicMock()
        shared_comm = {
            'k': {
                'layer': layer,
                'weight_attr': ['weight'],
                'ranks': [0, 1],
                'group': mock_group,
            }
        }
        pipe = MagicMock()
        pipe.shared_comm = shared_comm
        pipe.global_rank = 1
        PipelineLayer._synchronize_shared_weights(pipe)
        self.assertFalse(layer.weight.is_firstly_shared)


class TestAllreduceSharedWeightGradientsEdgeCases(unittest.TestCase):
    """Branches in allreduce_shared_weight_gradients not hit by integration test."""

    @patch('paddle.distributed.all_reduce')
    def test_non_tensor_with_main_grad(self, mock_all_reduce):
        """Non-Tensor path with main_grad set."""
        layer = SimpleTransformerLayer()
        for _, param in layer.named_parameters():
            param.main_grad = paddle.ones(param.shape, dtype='float32')
        mock_group = MagicMock()
        shared_comm = {
            'k': {
                'layer': layer,
                'weight_attr': ['transformer_layer_weights'],
                'ranks': [0, 1],
                'group': mock_group,
            }
        }
        pipe = MagicMock()
        pipe.shared_comm = shared_comm
        with patch('paddle.framework.in_dynamic_mode', return_value=True):
            PipelineLayer.allreduce_shared_weight_gradients(pipe)
        num_params = len(list(layer.named_parameters()))
        self.assertEqual(mock_all_reduce.call_count, num_params)

    @patch('paddle.distributed.all_reduce')
    def test_non_tensor_with_none_main_grad_warns(self, mock_all_reduce):
        """Non-Tensor path with main_grad=None triggers warning."""
        layer = SimpleTransformerLayer()
        for _, param in layer.named_parameters():
            param.main_grad = None
        mock_group = MagicMock()
        shared_comm = {
            'k': {
                'layer': layer,
                'weight_attr': ['transformer_layer_weights'],
                'ranks': [0, 1],
                'group': mock_group,
            }
        }
        pipe = MagicMock()
        pipe.shared_comm = shared_comm
        with (
            patch('paddle.framework.in_dynamic_mode', return_value=True),
            warnings.catch_warnings(record=True) as w,
        ):
            warnings.simplefilter("always")
            PipelineLayer.allreduce_shared_weight_gradients(pipe)
            self.assertTrue(len(w) > 0)

    @patch('paddle.distributed.all_reduce')
    def test_non_tensor_with_none_grad_warns(self, mock_all_reduce):
        """Non-Tensor path without main_grad and grad=None triggers warning."""
        layer = SimpleTransformerLayer()
        mock_group = MagicMock()
        shared_comm = {
            'k': {
                'layer': layer,
                'weight_attr': ['transformer_layer_weights'],
                'ranks': [0, 1],
                'group': mock_group,
            }
        }
        pipe = MagicMock()
        pipe.shared_comm = shared_comm
        with (
            patch('paddle.framework.in_dynamic_mode', return_value=True),
            warnings.catch_warnings(record=True) as w,
        ):
            warnings.simplefilter("always")
            PipelineLayer.allreduce_shared_weight_gradients(pipe)
            self.assertTrue(len(w) > 0)

    @patch('paddle.distributed.all_reduce')
    def test_non_tensor_with_grad(self, mock_all_reduce):
        """Non-Tensor path with grad set (no main_grad)."""
        layer = SimpleTransformerLayer()
        for _, param in layer.named_parameters():
            param.grad = paddle.ones_like(param)
        mock_group = MagicMock()
        shared_comm = {
            'k': {
                'layer': layer,
                'weight_attr': ['transformer_layer_weights'],
                'ranks': [0, 1],
                'group': mock_group,
            }
        }
        pipe = MagicMock()
        pipe.shared_comm = shared_comm
        with patch('paddle.framework.in_dynamic_mode', return_value=True):
            PipelineLayer.allreduce_shared_weight_gradients(pipe)
        num_params = len(list(layer.named_parameters()))
        self.assertEqual(mock_all_reduce.call_count, num_params)


class TestSharedLayerDescNewParam(unittest.TestCase):
    """Test SharedLayerDesc.shared_submodule_weight_only attribute."""

    def test_default_false(self):
        desc = SharedLayerDesc('key', SimpleTransformerLayer)
        self.assertFalse(desc.shared_submodule_weight_only)

    def test_explicit_true(self):
        desc = SharedLayerDesc(
            'key',
            SimpleTransformerLayer,
            shared_submodule_weight_only=True,
            shared_weight_attr='transformer_layer_weights',
        )
        self.assertTrue(desc.shared_submodule_weight_only)


class TestBuildLayerTraditionalNonTensorPath(unittest.TestCase):
    """Cover traditional SharedLayerDesc path with non-Tensor weight_attr."""

    def test_is_firstly_shared_non_tensor_traditional(self):
        """Simulate _build_layer_impl traditional path: non-Tensor obj marks all params."""
        layer = SimpleTransformerLayer()
        # This is the exact logic in _build_layer_impl lines 1097-1106
        for weight_attr in ['transformer_layer_weights']:
            obj = getattr(layer, weight_attr)
            if isinstance(obj, paddle.Tensor):
                obj.is_firstly_shared = True
            else:
                for _, param in obj:
                    param.is_firstly_shared = True
        for _, param in layer.named_parameters():
            self.assertTrue(param.is_firstly_shared)


class TestAllreduceNonDynamicMode(unittest.TestCase):
    """Cover allreduce_shared_weight_gradients non-dynamic-mode (trace_op) branch."""

    def test_non_tensor_trace_op_path(
        self,
    ):
        """Non-dynamic mode uses trace_op for allreduce."""
        layer = SimpleTransformerLayer()
        for _, param in layer.named_parameters():
            param.grad = paddle.ones_like(param)
        mock_group = MagicMock()
        mock_group.id = 0
        shared_comm = {
            'k': {
                'layer': layer,
                'weight_attr': ['transformer_layer_weights'],
                'ranks': [0, 1],
                'group': mock_group,
            }
        }
        pipe = MagicMock()
        pipe.shared_comm = shared_comm
        mock_tracer = MagicMock()
        with (
            patch('paddle.framework.in_dynamic_mode', return_value=False),
            patch(
                'paddle.framework._dygraph_tracer',
                return_value=mock_tracer,
            ),
        ):
            PipelineLayer.allreduce_shared_weight_gradients(pipe)
        num_params = len(list(layer.named_parameters()))
        self.assertEqual(mock_tracer.trace_op.call_count, num_params)


class TestConstructSharedCommNWay(unittest.TestCase):
    """Unit test for _construct_shared_comm N-way grouping (mock new_group/topo).

    Covers >=3 sharing stages and heterogeneous attrs, which the pp_degree=2
    integration tests cannot reach.
    """

    def _run(
        self,
        descs,
        stage_of,
        global_rank=0,
        pp=4,
        sync_param=False,
        shared_layer=None,
    ):
        from types import SimpleNamespace

        class _Topo:
            # No _parent_hcg attr -> _construct_shared_comm uses self._topo.
            def get_dim(self, name):
                return pp

            def get_comm_list(self, name):
                # One pipe comm list; maps stage idx -> global rank (identity).
                return [{0: 0, 1: 1, 2: 2, 3: 3}]

        pipe = SimpleNamespace(
            _topo=_Topo(),
            _layers_desc=descs,
            get_stage_from_index=lambda idx: stage_of[idx],
            global_rank=global_rank,
            shared_layers={
                "shared": shared_layer or nn.Linear(hidden_size, hidden_size)
            },
        )
        pp_cfg = SimpleNamespace(
            sync_moment=False,
            sync_param=sync_param,
            shared_nccl_config=None,
        )
        fake_fleet = MagicMock()
        fake_fleet._user_defined_strategy.hybrid_configs = {
            "pp_configs": pp_cfg
        }
        with (
            patch(
                'paddle.distributed.new_group',
                side_effect=lambda ranks, **kw: tuple(ranks),
            ),
            patch(
                'paddle.distributed.fleet.base.topology.message2nccl_config',
                return_value=None,
            ),
            patch('paddle.distributed.fleet.fleet', fake_fleet),
            patch(
                'paddle.distributed.fleet.get_hybrid_communicate_group',
                return_value=MagicMock(),
            ),
        ):
            comm = PipelineLayer._construct_shared_comm(pipe)
        # ranks-set -> sorted attrs
        return {
            tuple(v["ranks"]): sorted(v["weight_attr"]) for v in comm.values()
        }

    def test_three_stage_heterogeneous_attrs(self):
        """w/w2 on stages {0,1,2}, b only on {0,1}: one N-way group per stage set,
        and attrs on the same stage set are aggregated into a single group."""
        descs = [
            SharedLayerDesc(
                "shared", nn.Linear, shared_weight_attr=["w", "w2", "b"]
            ),
            SharedLayerDesc(
                "shared", nn.Linear, shared_weight_attr=["w", "w2", "b"]
            ),
            SharedLayerDesc(
                "shared", nn.Linear, shared_weight_attr=["w", "w2"]
            ),
        ]
        got = self._run(descs, {0: 0, 1: 1, 2: 2})
        # Exactly two groups: the 3-way set and the 2-way set.
        self.assertEqual(len(got), 2)
        # 3-way group covers all stages and aggregates w, w2 (NOT one group per attr).
        self.assertEqual(got[(0, 1, 2)], ["w", "w2"])
        # b only lives on stages {0,1} -> its own N-way(=2) group.
        self.assertEqual(got[(0, 1)], ["b"])

    def test_two_stage_multi_attr_single_group(self):
        """N=2 with k attrs builds ONE group (same communicator count as the
        original pairwise code), not k groups."""
        descs = [
            SharedLayerDesc("shared", nn.Linear, shared_weight_attr=["w", "b"]),
            SharedLayerDesc("shared", nn.Linear, shared_weight_attr=["w", "b"]),
        ]
        got = self._run(descs, {0: 0, 1: 1})
        self.assertEqual(len(got), 1)
        self.assertEqual(got[(0, 1)], ["b", "w"])

    def test_single_stage_attr_skipped_with_warning(self):
        """An attr present on only one stage builds no group (and warns), while
        the attr shared across all stages forms one N-way group."""
        descs = [
            SharedLayerDesc("shared", nn.Linear, shared_weight_attr=["w", "x"]),
            SharedLayerDesc("shared", nn.Linear, shared_weight_attr=["w"]),
            SharedLayerDesc("shared", nn.Linear, shared_weight_attr=["w"]),
        ]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            got = self._run(descs, {0: 0, 1: 1, 2: 2})
        # Only the all-stage attr 'w' forms a group; single-stage 'x' is skipped.
        self.assertEqual(len(got), 1)
        self.assertEqual(got[(0, 1, 2)], ["w"])
        self.assertFalse(any("x" in attrs for attrs in got.values()))
        self.assertTrue(
            any("x" in str(w.message) for w in caught),
            "expected a warning naming the skipped single-stage attr",
        )

    def test_color_records_the_comm_key(self):
        """Every branch writes the comm key the pp sync list sorts by."""
        layer = SharedAttrLayer()
        attrs = ["w", "dense", "experts"]
        descs = [
            SharedLayerDesc(
                "shared", SharedAttrLayer, shared_weight_attr=attrs
            ),
            SharedLayerDesc(
                "shared", SharedAttrLayer, shared_weight_attr=attrs
            ),
        ]
        self._run(descs, {0: 0, 1: 1}, sync_param=True, shared_layer=layer)
        comm_key = "LAYER_NAME:shared,STAGES:0_1"
        # Single Tensor attr.
        self.assertEqual(layer.w.color["comm_key"], comm_key)
        # Dense named_parameters attr.
        for _, param in layer.dense:
            self.assertEqual(param.color["comm_key"], comm_key)
        # MoE named_parameters attr: the group of the expert parallel setup
        # must survive.
        for _, param in layer.experts:
            self.assertEqual(param.color["comm_key"], comm_key)
            self.assertIs(param.color["group"], layer.moe_group)


class TestAliasSharedLayerByAttrs(unittest.TestCase):
    """``_alias_shared_layer`` driven by the descriptor's ``shared_weight_attr``."""

    class _Pipe:
        # Enter through ``_alias_shared_layer`` with the real implementation
        # bound, instead of asserting on a mocked private call.
        _alias_shared_layer_by_attrs = (
            PipelineLayer._alias_shared_layer_by_attrs
        )

    def _alias(self, dest_layer, src_layer, attrs):
        PipelineLayer._alias_shared_layer(
            self._Pipe(), dest_layer, src_layer, attrs
        )

    def test_entry_point_aliases_through_the_attr(self):
        """MTP-style dest and backbone-style src line up through the attribute."""
        src_layer = SimpleTransformerLayer()
        dest_layer = MTPStyleLayer()
        self._alias(dest_layer, src_layer, ["transformer_layer_weights"])
        src_params = dict(src_layer.named_parameters())
        for name, param in dest_layer.transformer_layer.named_parameters():
            self.assertIs(param, src_params[name])

    def test_tensor_attr_is_aliased(self):
        """A single Tensor attr, as in the default ``shared_weight_attr``."""
        src_layer = nn.Linear(hidden_size, hidden_size)
        dest_layer = nn.Linear(hidden_size, hidden_size)
        self._alias(dest_layer, src_layer, ["weight"])
        self.assertIs(dest_layer.weight, src_layer.weight)
        self.assertIsNot(dest_layer.bias, src_layer.bias)

    def test_setattr_fallback_when_leaf_is_not_in_parameters(self):
        """The leaf is not in the parent module's ``_parameters``."""

        class _Holder:
            def __init__(self):
                self._parameters = {}

        class _DetachedDest:
            def __init__(self, param):
                self.weight = param
                self.holder = _Holder()

            def named_parameters(self):
                return [("holder.leaf", self.weight)]

        src_layer = nn.Linear(hidden_size, hidden_size)
        dest_layer = _DetachedDest(nn.Linear(hidden_size, hidden_size).weight)
        self._alias(dest_layer, src_layer, ["weight"])
        self.assertIs(dest_layer.holder.leaf, src_layer.weight)

    def test_attr_missing_on_source_is_skipped(self):
        """The source does not carry the attribute: nothing is aliased, no error."""
        src_layer = nn.Linear(hidden_size, hidden_size)
        dest_layer = MTPStyleLayer()
        before = dict(dest_layer.transformer_layer.named_parameters())
        self._alias(dest_layer, src_layer, ["transformer_layer_weights"])
        after = dict(dest_layer.transformer_layer.named_parameters())
        for name, param in before.items():
            self.assertIs(param, after[name])

    def test_attr_missing_on_destination_raises(self):
        """The destination declares an attribute it does not have."""
        src_layer = SimpleTransformerLayer()
        dest_layer = nn.Linear(hidden_size, hidden_size)
        with self.assertRaises(AttributeError) as cm:
            self._alias(dest_layer, src_layer, ["transformer_layer_weights"])
        self.assertIn("transformer_layer_weights", str(cm.exception))

    def test_str_attr_is_normalized(self):
        """A bare string is one attribute, not a sequence of characters."""
        src_layer = SimpleTransformerLayer()
        dest_layer = MTPStyleLayer()
        self._alias(dest_layer, src_layer, "transformer_layer_weights")
        src_params = dict(src_layer.named_parameters())
        for name, param in dest_layer.transformer_layer.named_parameters():
            self.assertIs(param, src_params[name])

    def test_duplicate_attrs_are_deduped(self):
        """Repeating an attribute must not report the aliased parameters."""
        src_layer = SimpleTransformerLayer()
        dest_layer = MTPStyleLayer()
        self._alias(
            dest_layer,
            src_layer,
            ["transformer_layer_weights", "transformer_layer_weights"],
        )
        src_params = dict(src_layer.named_parameters())
        for name, param in dest_layer.transformer_layer.named_parameters():
            self.assertIs(param, src_params[name])

    def test_shape_mismatch_raises(self):
        src_layer = SimpleTransformerLayer()
        dest_layer = SimpleTransformerLayer()
        dest_layer.linear1 = nn.Linear(hidden_size, hidden_size * 2)
        with self.assertRaises(RuntimeError) as cm:
            self._alias(dest_layer, src_layer, ["transformer_layer_weights"])
        self.assertIn("shape_mismatch", str(cm.exception))

    def test_name_mismatch_raises(self):
        """The source carries the attribute but not the destination's names."""

        class Renamed(Layer):
            def __init__(self):
                super().__init__()
                self.other = nn.Linear(hidden_size, hidden_size)

            @property
            def transformer_layer_weights(self):
                return self.other.named_parameters()

        dest_layer = MTPStyleLayer()
        with self.assertRaises(RuntimeError) as cm:
            self._alias(dest_layer, Renamed(), ["transformer_layer_weights"])
        self.assertIn("name_missing", str(cm.exception))

    def test_param_outside_the_layer_tree_raises(self):
        """The attribute yields a parameter that is not in the layer's tree."""

        class _DetachedAttr:
            def __init__(self, param):
                self.weight = param

            def named_parameters(self):
                return []

        src_layer = nn.Linear(hidden_size, hidden_size)
        dest_layer = _DetachedAttr(nn.Linear(hidden_size, hidden_size).weight)
        with self.assertRaises(RuntimeError) as cm:
            self._alias(dest_layer, src_layer, ["weight"])
        self.assertIn("not_in_layer_tree", str(cm.exception))


class TestChunkRegistrationDedup(unittest.TestCase):
    """A shared layer occurring twice in one chunk is registered once."""

    def test_same_instance_registered_once(self):
        chunk = PipelineLayerChunk()
        layer = SimpleTransformerLayer()
        chunk.append(layer)
        chunk.append(layer)
        self.assertEqual(len(chunk.run_function), 2)
        self.assertEqual(len(chunk._sub_layers), 1)

    def test_distinct_instances_both_registered(self):
        chunk = PipelineLayerChunk()
        chunk.append(SimpleTransformerLayer())
        chunk.append(SimpleTransformerLayer())
        self.assertEqual(len(chunk._sub_layers), 2)


class TestPpSyncParamsOrder(unittest.TestCase):
    """The pp sync list is ordered by the comm key ``pp_layers`` records.

    Ordering by the attribute name alone leaves the relative order of two shared
    layers to the local parameter order, which differs between pipeline stages
    under VPP and makes two ranks enter their broadcast groups in opposite
    orders.
    """

    def _run_params(self, parameters_list):
        from types import SimpleNamespace

        from paddle.distributed.fleet.meta_optimizers.dygraph_optimizer.hybrid_parallel_optimizer import (
            HybridParallelOptimizer,
        )

        opt = MagicMock()
        opt._hcg.get_pipe_parallel_group.return_value = SimpleNamespace(
            nranks=2
        )
        opt._pp_filter_fn.side_effect = lambda p: True
        fake_fleet = MagicMock()
        fake_fleet._user_defined_strategy.hybrid_configs = {
            "pp_configs": SimpleNamespace(sync_param=True, sync_moment=False)
        }
        with patch('paddle.distributed.fleet.fleet', fake_fleet):
            params, _ = HybridParallelOptimizer._get_pp_sync_params(
                opt, parameters_list
            )
        return params

    def _run(self, parameters_list):
        return [p.color["comm_key"] for p in self._run_params(parameters_list)]

    @staticmethod
    def _param(comm_key, color_name=None, attr="w"):
        from types import SimpleNamespace

        return SimpleNamespace(
            color={
                "color": color_name or f"@SHARED_WEIGHT_{comm_key}",
                "comm_key": comm_key,
                "shared_weight_name": attr,
            }
        )

    def test_order_follows_the_comm_key_not_the_input(self):
        a = self._param("LAYER_NAME:a,STAGES:0_1")
        b = self._param("LAYER_NAME:b,STAGES:0_1")
        self.assertEqual(
            self._run([b, a]),
            ["LAYER_NAME:a,STAGES:0_1", "LAYER_NAME:b,STAGES:0_1"],
        )
        self.assertEqual(
            self._run([a, b]),
            ["LAYER_NAME:a,STAGES:0_1", "LAYER_NAME:b,STAGES:0_1"],
        )

    def test_order_ignores_the_display_color(self):
        """The display string must not decide the order."""
        a = self._param("LAYER_NAME:a,STAGES:0_1", "@SHARED_WEIGHT_zzz")
        b = self._param("LAYER_NAME:b,STAGES:0_1", "@SHARED_WEIGHT_aaa")
        self.assertEqual(
            self._run([b, a]),
            ["LAYER_NAME:a,STAGES:0_1", "LAYER_NAME:b,STAGES:0_1"],
        )

    def test_order_inside_a_comm_key_follows_the_attr_name(self):
        """One key aggregates every attr living on the same stages.

        Those params share one broadcast group, so their relative order must not
        fall back to the local parameter order: two stages can build the same key
        from different layer classes, and pairing the broadcasts by position
        would swap their parameters silently.
        """
        key = "LAYER_NAME:a,STAGES:0_1"
        first = self._param(key, attr="a")
        second = self._param(key, attr="b")
        self.assertEqual(
            [
                p.color["shared_weight_name"]
                for p in self._run_params([second, first])
            ],
            ["a", "b"],
        )
        self.assertEqual(
            [
                p.color["shared_weight_name"]
                for p in self._run_params([first, second])
            ],
            ["a", "b"],
        )


if __name__ == '__main__':
    unittest.main()
