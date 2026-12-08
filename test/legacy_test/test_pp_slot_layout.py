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

"""Unit tests for the PP engine slot layout (seg_padding).

Covers:
  - SlotLayout parsing/validation (legal/illegal seg_padding)
  - segmentation equivalence: materialized-EmptyLayer descs vs pure-unit descs
    + equivalent seg_padding, over a pp/vpp/h/t grid
  - empty-segment projection (over-filled tail slots)
  - backward compatibility (no seg_padding -> legacy path untouched)
  - seg_method mutual exclusion with empty-layer class patterns
  - legacy `layer_NN` archive mapping and disk round-trip
All tests are offline (single process, no fleet.init required).
"""

import itertools
import tempfile
import unittest
from pathlib import Path

import numpy as np

import paddle
from paddle import nn
from paddle.distributed.fleet.meta_parallel.parallel_layers import pp_layers


def _has_distributed_support():
    """Return True if the current Paddle build supports distributed.

    ``PipelineLayer.__init__`` reads ``ParallelEnv().device_id``, which is
    unset on CPU-only builds (macOS/Linux CPU CI). Probe the exact attribute
    instead of only constructing the object.
    """
    try:
        import paddle.distributed as dist

        device_id = dist.ParallelEnv().device_id
        dist.get_world_size()
        dist.get_rank()
        return device_id is not None
    except Exception:
        return False


_HAS_DIST = _has_distributed_support()

# In CI the binary dir is prepended to PYTHONPATH, so this import resolves to
# the built implementation. Local runs against the source tree need the same
# PYTHONPATH setup (see the PR description).
LayerDesc = pp_layers.LayerDesc
SegmentLayers = pp_layers.SegmentLayers
SlotLayout = pp_layers.SlotLayout


class Emb(nn.Layer):
    pass


class Trans(nn.Layer):
    pass


class Head(nn.Layer):
    pass


class EmptyLayer(nn.Layer):
    def forward(self, x):
        return x


class SharedLinear(nn.Linear):
    def __init__(self, weight=None):
        super().__init__(2, 2, bias_attr=False)
        if weight is not None:
            self.weight = weight


# doc §1.2 example: emb + 6 backbone + head units, h=2, t'=4
LEGACY_DESCS = (
    [LayerDesc(Emb)]
    + [LayerDesc(EmptyLayer) for _ in range(2)]
    + [LayerDesc(Trans) for _ in range(6)]
    + [LayerDesc(EmptyLayer) for _ in range(4)]
    + [LayerDesc(Head)]
)
UNIT_DESCS = (
    [LayerDesc(Emb)] + [LayerDesc(Trans) for _ in range(6)] + [LayerDesc(Head)]
)
# head unit is unit 7; tail slots are inserted before it
PAD = [(1, 2), (7, 4)]


def legacy_span_names(legacy_descs, cuts):
    """Per-segment real-unit names from legacy cuts (descs positions)."""
    out = []
    for a, b in zip(cuts, cuts[1:]):
        seg = [
            d
            for d in legacy_descs[a:b]
            if not (isinstance(d, LayerDesc) and d.layer_func is EmptyLayer)
        ]
        out.append([d.layer_func.__name__ for d in seg])
    return out


def unit_span_names(unit_descs, cuts):
    """Per-segment unit names from unit cuts."""
    return [
        [d.layer_func.__name__ for d in unit_descs[a:b]]
        for a, b in zip(cuts, cuts[1:])
    ]


class TestSlotLayout(unittest.TestCase):
    def test_doc_example_mapping(self):
        """doc §1.3 example: units emb,L0..L3,head (6 units), h=2, t'=1."""
        lay = SlotLayout(6, [(1, 2), (5, 1)])
        self.assertEqual(lay.num_slots(), 9)
        self.assertEqual(
            lay._slot_to_unit, [0, None, None, 1, 2, 3, 4, None, 5]
        )
        self.assertEqual(lay._unit_to_slot, [0, 3, 4, 5, 6, 8])
        self.assertTrue(lay.slot_is_empty(1))
        self.assertTrue(lay.slot_is_empty(2))
        self.assertTrue(lay.slot_is_empty(7))
        self.assertFalse(lay.slot_is_empty(0))
        self.assertEqual(lay.slot_of_unit(0), 0)
        self.assertEqual(lay.slot_of_unit(5), 8)

    def test_unit_cut_projection(self):
        lay = SlotLayout(6, [(1, 2), (5, 1)])
        self.assertEqual(lay.unit_cut_of(0), 0)
        self.assertEqual(lay.unit_cut_of(4), 2)
        self.assertEqual(lay.unit_cut_of(7), 5)
        self.assertEqual(lay.unit_cut_of(9), 6)

    def test_zero_count_and_empty_padding(self):
        lay0 = SlotLayout(3, [(1, 0)])
        self.assertEqual(lay0.num_slots(), 3)
        self.assertEqual(lay0._paddings, [])
        laye = SlotLayout(3, [])
        self.assertEqual(laye.num_slots(), 3)

    def test_unsorted_padding_rejected(self):
        with self.assertRaises(ValueError):
            SlotLayout(6, [(5, 1), (1, 2)])

    def test_all_cuts_and_boundary_padding(self):
        for n, padding in (
            (0, []),
            (0, [(0, 3)]),
            (3, [(0, 2), (3, 4)]),
            (6, [(1, 2), (5, 1)]),
        ):
            with self.subTest(n=n, padding=padding):
                layout = SlotLayout(n, padding)
                for cut in range(layout.num_slots() + 1):
                    expected = sum(
                        u is not None for u in layout._slot_to_unit[:cut]
                    )
                    self.assertEqual(layout.unit_cut_of(cut), expected)
                for u in range(n):
                    self.assertEqual(
                        layout._slot_to_unit[layout.slot_of_unit(u)], u
                    )
                with self.assertRaises(ValueError):
                    layout.slot_of_unit(n)
                for cut in (-1, layout.num_slots() + 1):
                    with self.assertRaises(ValueError):
                        layout.unit_cut_of(cut)

    def test_invalid_raw_items(self):
        for padding in (
            [(True, 1)],
            [(1, False)],
            [(1, 1.5)],
            [(2, 0), (1, 1)],
            [(1, 0), (1, 1)],
            [(1, 0), (1, 0)],
        ):
            with self.subTest(padding=padding), self.assertRaises(ValueError):
                SlotLayout(3, padding)
        for n in (-1, True, 1.5):
            with self.subTest(n=n), self.assertRaises(ValueError):
                SlotLayout(n, [])

    def test_illegal_padding(self):
        def expect_err(fn):
            with self.assertRaises(ValueError):
                fn()

        expect_err(lambda: SlotLayout(3, [(-1, 1)]))  # negative pos
        expect_err(lambda: SlotLayout(3, [(4, 1)]))  # pos > num_units
        expect_err(lambda: SlotLayout(3, [(1, -1)]))  # negative count
        expect_err(lambda: SlotLayout(3, [(1, 1), (1, 1)]))  # duplicated pos
        expect_err(lambda: SlotLayout(3, 'bad'))  # not a list
        expect_err(lambda: SlotLayout(3, [(1,)]))  # malformed item
        expect_err(lambda: SlotLayout(3, [(1.5, 1)]))  # non-int pos


class TestSegmentationEquivalence(unittest.TestCase):
    def assert_equivalent(self, legacy_descs, unit_descs, pad, cases):
        for pp, vpp in cases:
            kw = {'num_virtual_pipeline_stage': vpp} if vpp > 1 else {}
            leg = SegmentLayers(
                legacy_descs,
                num_parts=pp,
                method='layer:Trans|EmptyLayer',
                **kw,
            )
            slo = SegmentLayers(
                unit_descs,
                num_parts=pp,
                method='layer:Trans',
                seg_padding=pad,
                **kw,
            )
            leg_cuts = leg.do_segment()
            unit_cuts = slo.do_segment()
            # legacy descs positions == slot positions
            self.assertEqual(leg_cuts, slo.slot_segment_parts, (pp, vpp))
            # per-segment real-unit sequences identical
            self.assertEqual(
                legacy_span_names(legacy_descs, leg_cuts),
                unit_span_names(unit_descs, unit_cuts),
                (pp, vpp),
            )

    def test_doc_example_grid(self):
        """doc §1.2: N=6, h=2, t'=4; parts must divide the 12 weighted slots."""
        cases = [
            (4, 1),
            (2, 1),
            (2, 2),
            (1, 2),
            (1, 3),
            (3, 1),
            (1, 4),
            (1, 6),
            (1, 12),
            (6, 1),
        ]
        self.assert_equivalent(LEGACY_DESCS, UNIT_DESCS, PAD, cases)

    def test_full_equivalence_grid(self):
        valid = rejected = 0
        grid = itertools.product(
            (1, 2, 4, 8), (1, 2, 4), (0, 1, 2, 3, 4, 14), (0, 1, 2, 3, 4, 14)
        )
        for pp, vpp, h, t in grid:
            with self.subTest(pp=pp, vpp=vpp, h=h, t=t):
                units = (
                    [LayerDesc(Emb)]
                    + [LayerDesc(Trans) for _ in range(6)]
                    + [LayerDesc(Head)]
                )
                legacy = (
                    units[:1]
                    + [LayerDesc(EmptyLayer) for _ in range(h)]
                    + units[1:7]
                    + [LayerDesc(EmptyLayer) for _ in range(t)]
                    + units[7:]
                )
                old = SegmentLayers(legacy, pp, 'layer:Trans|EmptyLayer', vpp)
                new = SegmentLayers(
                    units, pp, 'layer:Trans', vpp, [(1, h), (7, t)]
                )
                if (6 + h + t) % (pp * vpp):
                    # Legacy assertions intentionally remain unchanged under -O.
                    if __debug__:
                        with self.assertRaises(AssertionError):
                            old.do_segment()
                    with self.assertRaises(ValueError):
                        new.do_segment()
                    rejected += 1
                    continue
                old_cuts, new_cuts = old.do_segment(), new.do_segment()
                self.assertEqual(old_cuts, new.slot_segment_parts)
                old_spans = [
                    [
                        id(d)
                        for d in legacy[a:b]
                        if d.layer_func is not EmptyLayer
                    ]
                    for a, b in zip(old_cuts, old_cuts[1:])
                ]
                new_spans = [
                    [id(d) for d in units[a:b]]
                    for a, b in zip(new_cuts, new_cuts[1:])
                ]
                self.assertEqual(old_spans, new_spans)
                valid += 1
        self.assertEqual((valid, rejected), (121, 311))

    def test_segment_layers_reuses_validated_layout(self):
        layout = SlotLayout(len(UNIT_DESCS), PAD)
        segment = SegmentLayers(
            UNIT_DESCS,
            4,
            'uniform',
            seg_padding=PAD,
            slot_layout=layout,
        )
        self.assertIs(segment._slot_layout, layout)
        with self.assertRaises(ValueError):
            SegmentLayers(
                UNIT_DESCS[:-1],
                4,
                'uniform',
                seg_padding=PAD,
                slot_layout=layout,
            )

    def test_list_projection_and_invalid_cuts(self):
        for cuts in ([0, 4, 7, 10, 14], [0, 4, 7, 10]):
            seg = SegmentLayers(UNIT_DESCS, 4, cuts, seg_padding=PAD)
            self.assertEqual(seg.do_segment(), [0, 2, 5, 7, 8])
            self.assertEqual(seg.slot_segment_parts, [0, 4, 7, 10, 14])
        for cuts in (
            [],
            [1, 4, 7, 10],
            [0, 7, 4, 10],
            [0, True, 7, 10],
            [0, 4, 7, 15],
            [0, 4, 7, 10, 13],
        ):
            with self.subTest(cuts=cuts), self.assertRaises(ValueError):
                SegmentLayers(UNIT_DESCS, 4, cuts, seg_padding=PAD).do_segment()
        uniform = SegmentLayers(UNIT_DESCS, 4, 'uniform', seg_padding=PAD)
        self.assertEqual(
            uniform.do_segment(),
            [
                SlotLayout(8, PAD).unit_cut_of(s)
                for s in SegmentLayers(LEGACY_DESCS, 4, 'uniform').do_segment()
            ],
        )

    def test_invalid_segment_counts_and_indivisibility(self):
        for method in ('uniform', 'layer:Trans', [0, 14]):
            for parts in (0, -1, 1.5, True):
                with (
                    self.subTest(method=method, parts=parts),
                    self.assertRaises(ValueError),
                ):
                    SegmentLayers(UNIT_DESCS, parts, method, seg_padding=PAD)
        for vpp in (0, -1, 1.5, True):
            with self.subTest(vpp=vpp), self.assertRaises(ValueError):
                SegmentLayers(UNIT_DESCS, 2, 'layer:Trans', vpp, PAD)
        with self.assertRaises(ValueError):
            SegmentLayers(
                UNIT_DESCS, 4, 'layer:Trans', seg_padding=[]
            ).do_segment()

    def test_doc_example_projection(self):
        """doc §1.2: slot_cuts [0,4,7,10,14] -> unit_cuts [0,2,5,7,8]."""
        slo = SegmentLayers(
            UNIT_DESCS, num_parts=4, method='layer:Trans', seg_padding=PAD
        )
        self.assertEqual(slo.do_segment(), [0, 2, 5, 7, 8])
        self.assertEqual(slo.slot_segment_parts, [0, 4, 7, 10, 14])
        self.assertEqual(slo.unit_segment_parts, [0, 2, 5, 7, 8])

    def test_overfill_empty_segments(self):
        """doc: over-filled tail slots (t=14) can produce empty segments."""
        legacy_big = (
            [LayerDesc(Emb)]
            + [LayerDesc(EmptyLayer) for _ in range(2)]
            + [LayerDesc(Trans) for _ in range(6)]
            + [LayerDesc(EmptyLayer) for _ in range(14)]
            + [LayerDesc(Head)]
        )
        unit_big = (
            [LayerDesc(Emb)]
            + [LayerDesc(Trans) for _ in range(6)]
            + [LayerDesc(Head)]
        )
        pad_big = [(1, 2), (7, 14)]
        cases = [(2, 1), (1, 2), (1, 11), (1, 22), (11, 1), (22, 1)]
        self.assert_equivalent(legacy_big, unit_big, pad_big, cases)
        # at least one empty segment appears
        slo = SegmentLayers(
            unit_big,
            num_parts=22,
            method='layer:Trans',
            seg_padding=pad_big,
        )
        unit_cuts = slo.do_segment()
        self.assertTrue(any(a == b for a, b in zip(unit_cuts, unit_cuts[1:])))

    @unittest.skipUnless(
        _HAS_DIST, "PipelineLayer requires distributed support"
    )
    def test_empty_segment_build_interval_safe(self):
        """A unit interval [a, a) builds an empty run without crash."""
        model = pp_layers.PipelineLayer(
            [LayerDesc(Trans)],
            num_stages=1,
            seg_method='layer:Trans',
            seg_padding=[(0, 3)],
            num_virtual_pipeline_stages=2,
        )
        self.assertEqual(model.segment_parts, [0, 0, 1])
        self.assertEqual(len(model._model_chunks[0].get_run_function()), 0)
        x = paddle.to_tensor([1.0, 2.0], stop_gradient=False)
        y = model(x, chunk_id=0)
        self.assertIs(y, x)
        y.sum().backward()
        self.assertEqual(x.grad.numpy().tolist(), [1.0, 1.0])
        z = paddle.to_tensor([3.0, 4.0], stop_gradient=False)
        result = model((x, z), chunk_id=0)
        self.assertIs(result[0], x)
        self.assertIs(result[1], z)
        x.clear_gradient()
        (result[0].sum() + result[1].sum()).backward()
        self.assertEqual(x.grad.numpy().tolist(), [1.0, 1.0])
        self.assertEqual(z.grad.numpy().tolist(), [1.0, 1.0])
        # Overlap scheduling on a padding-only chunk yields one identity
        # schedule node, matching the materialized EmptyLayer it replaces.
        schedule = model.get_schedule_chunk(0)
        self.assertEqual(len(schedule.nodes), 1)
        y_node = schedule.nodes[0].forward(x)
        np.testing.assert_array_equal(y_node.numpy(), x.numpy())
        schedule.nodes[0].backward()


@unittest.skipUnless(_HAS_DIST, "PipelineLayer requires distributed support")
class TestPipelineSegmentation(unittest.TestCase):
    def setUp(self):
        paddle.set_device('cpu')
        pp_layers.logger.setLevel(50)

    def test_real_chunked_construction(self):
        units = [LayerDesc(Trans) for _ in range(8)]
        for kwargs in (
            {'num_virtual_pipeline_stages': 2},
            {'use_dualpipev': True},
        ):
            with self.subTest(kwargs=kwargs):
                model = pp_layers.PipelineLayer(
                    units,
                    num_stages=1,
                    seg_method='layer:Trans',
                    seg_padding=[(1, 4)],
                    **kwargs,
                )
                self.assertEqual(model.segment_parts, [0, 2, 8])
                self.assertEqual(
                    [len(c.get_run_function()) for c in model._model_chunks],
                    [2, 6],
                )
                self.assertEqual(
                    [model.get_stage_from_index(u) for u in range(8)], [0] * 8
                )

    def test_archive_entry_mapping_and_guards(self):
        units = (
            [LayerDesc(Emb)]
            + [LayerDesc(nn.Linear, 2, 2) for _ in range(4)]
            + [LayerDesc(Head)]
        )
        model = pp_layers.PipelineLayer(
            units,
            num_stages=1,
            seg_method='layer:Linear',
            seg_padding=[(1, 2), (5, 1)],
        )
        self.assertEqual(
            [model._archive_index(i) for i in range(6)], [0, 3, 4, 5, 6, 8]
        )
        for i in (-1, 6, None, True):
            with self.assertRaises(ValueError):
                model._archive_index(i)
        chunked = pp_layers.PipelineLayer(
            [LayerDesc(nn.Linear, 2, 2)] * 8,
            num_stages=1,
            seg_method='layer:Linear',
            seg_padding=[(1, 4)],
            num_virtual_pipeline_stages=2,
        )
        self.assertEqual(chunked._model_chunks[0]._archive_indices, [0, 5])
        self.assertEqual(
            chunked._model_chunks[1]._archive_indices, list(range(6, 12))
        )
        for chunk in (-1, 2, None, True):
            with self.assertRaises(ValueError):
                chunked._archive_index(0, chunk)
        model.use_cudagraph = True
        with self.assertRaisesRegex(ValueError, 'CUDA Graph'):
            model.save_state_dict('/must-not-be-created')
        with self.assertRaisesRegex(ValueError, 'CUDA Graph'):
            model.set_state_dir('/must-not-be-read')
        callable_model = pp_layers.PipelineLayer(
            [
                LayerDesc(nn.Linear, 2, 2),
                lambda x: x,
                LayerDesc(nn.Linear, 2, 2),
            ],
            num_stages=1,
            seg_method='uniform',
            seg_padding=[(1, 2)],
        )
        self.assertEqual(callable_model._archive_indices, [0, 3, 4])

    def test_vpp_validation_is_independent_of_padding(self):
        units = [LayerDesc(Trans)] * 2
        for padding in (None, [(1, 1)]):
            for value in (True, 0, -1, 1.5):
                with (
                    self.subTest(padding=padding, value=value),
                    self.assertRaises(ValueError),
                ):
                    pp_layers.PipelineLayer(
                        units,
                        num_stages=1,
                        num_virtual_pipeline_stages=value,
                        seg_padding=padding,
                    )

    def test_mixed_layer_registration_uses_unit_names(self):
        units = [
            LayerDesc(nn.Linear, 2, 2),
            nn.Linear(2, 2),
            LayerDesc(nn.Linear, 2, 2),
        ]
        model = pp_layers.PipelineLayer(
            units,
            num_stages=1,
            seg_method='uniform',
            seg_padding=[(1, 1)],
        )
        self.assertTrue({'0', '1', '2'}.issubset(model._sub_layers))
        self.assertEqual(
            set(model.state_dict()),
            {
                '0.weight',
                '0.bias',
                '1.weight',
                '1.bias',
                '2.weight',
                '2.bias',
            },
        )

    def test_slot_seed_and_unit_names(self):
        # Seeds follow the SLOT position (identical to a list that
        # materializes the empty layers), names follow the UNIT index.
        units = (
            [LayerDesc(Emb)]
            + [LayerDesc(nn.Linear, 2, 2) for _ in range(4)]
            + [LayerDesc(Head)]
        )
        model = pp_layers.PipelineLayer(
            units,
            num_stages=1,
            seg_method='layer:Linear',
            seg_padding=[(1, 2), (5, 1)],
        )
        self.assertIn('1.weight', model.state_dict())
        self.assertNotIn('8.weight', model.state_dict())
        # unit 1 is the first Linear; slots 1 and 2 are padding, so it
        # sits at slot 3.
        self.assertEqual(model._slot_layout.slot_of_unit(1), 3)
        paddle.seed(model._base_seed + 3)
        expected = nn.Linear(2, 2)
        self.assertTrue(
            bool(
                paddle.equal_all(model.run_function[1].weight, expected.weight)
            )
        )
        self.assertIs(model._sub_layers['1'], model.run_function[1])

    def test_shared_and_local_shared_construction(self):
        shared = [
            pp_layers.SharedLayerDesc(
                'tie', nn.Linear, in_features=2, out_features=2
            )
            for _ in range(2)
        ]
        model = pp_layers.PipelineLayer(
            shared,
            num_stages=1,
            seg_method='layer:Linear',
            seg_padding=[(0, 2)],
        )
        self.assertIs(model.run_function[0], model.run_function[1])
        self.assertIn('tie', model.shared_layers)
        local = [
            pp_layers.LocalSharedLayerDesc('tie', SharedLinear)
            for _ in range(2)
        ]
        model = pp_layers.PipelineLayer(
            local,
            num_stages=1,
            seg_method='layer:SharedLinear',
            seg_padding=[(1, 2)],
            use_dualpipev=True,
        )
        self.assertIs(
            model._model_chunks[0].run_function[0].weight,
            model._model_chunks[1].run_function[0].weight,
        )

    def test_dualpipev_bound_counts_padding_slots(self):
        # One real unit plus one padding slot meets the DualPipeV lower bound
        # (two chunks for one stage), exactly like a legacy list holding one
        # real layer and one empty layer; a single slot must still be rejected.
        local = [pp_layers.LocalSharedLayerDesc('tie', SharedLinear)]
        model = pp_layers.PipelineLayer(
            local,
            num_stages=1,
            seg_method='layer:SharedLinear',
            seg_padding=[(1, 1)],
            use_dualpipev=True,
        )
        self.assertEqual(len(model._model_chunks), 2)
        self.assertEqual(len(model._model_chunks[0].run_function), 1)
        self.assertEqual(len(model._model_chunks[1].run_function), 0)
        if __debug__:
            with self.assertRaises(AssertionError):
                pp_layers.PipelineLayer(
                    local,
                    num_stages=1,
                    seg_method='layer:SharedLinear',
                    use_dualpipev=True,
                )

    def test_shared_alias_branch(self):
        class AliasLayer(nn.Layer):
            def __init__(self):
                super().__init__()
                self.transformer_layer = nn.Linear(2, 2)

            @property
            def weight(self):
                return self.transformer_layer.weight

            def forward(self, x):
                return self.transformer_layer(x)

        aliases = [
            pp_layers.SharedLayerDesc(
                'alias',
                nn.Linear,
                shared_weight_attr='weight',
                shared_submodule_weight_only=True,
                in_features=2,
                out_features=2,
            ),
            pp_layers.SharedLayerDesc(
                'alias',
                AliasLayer,
                shared_weight_attr='weight',
                shared_submodule_weight_only=True,
            ),
        ]
        model = pp_layers.PipelineLayer(
            aliases,
            num_stages=1,
            seg_method='layer:AliasLayer',
            seg_padding=[(1, 2)],
        )
        self.assertIs(
            model.run_function[0].weight, model.run_function[1].weight
        )
        self.assertIs(model._sub_layers['1'], model.run_function[1])

    def test_public_invalid_vpp_and_unmatched_regex(self):
        for vpp in (0, -1, True, 1.5):
            with self.subTest(vpp=vpp), self.assertRaises(ValueError):
                pp_layers.PipelineLayer(
                    [LayerDesc(nn.Linear, 2, 2)],
                    num_stages=1,
                    seg_method='layer:Linear',
                    seg_padding=[],
                    num_virtual_pipeline_stages=vpp,
                )
        for padding in ([], [(0, 2)]):
            with self.subTest(padding=padding), self.assertRaises(ValueError):
                SegmentLayers(
                    [LayerDesc(nn.Identity)] * 2,
                    1,
                    'layer:Linear',
                    seg_padding=padding,
                ).do_segment()

    def test_public_regex_validation(self):
        with self.assertRaisesRegex(ValueError, 'EmptyLayer'):
            pp_layers.PipelineLayer(
                UNIT_DESCS,
                num_stages=1,
                seg_method='layer:Trans|EmptyLayer',
                seg_padding=[],
            )

    def test_actual_stage_cut_methods(self):
        # Construction is real; topology metadata is varied without mocking segmentation.
        model = pp_layers.PipelineLayer(
            UNIT_DESCS, num_stages=1, seg_method='layer:Trans', seg_padding=PAD
        )
        model._num_stages = 4
        model._stage_id = 0
        model._segment_network('layer:Trans')
        self.assertEqual(model.segment_parts, [0, 2, 5, 7, 8])
        self.assertEqual(
            [model.get_stage_from_index(u) for u in range(8)],
            [0, 0, 1, 1, 1, 2, 2, 3],
        )

    def test_terminal_empty_stage_metadata(self):
        for padding in (None, []):
            model = pp_layers.PipelineLayer(
                [LayerDesc(Trans)] * 4,
                num_stages=1,
                seg_method='layer:Trans',
                seg_padding=padding,
            )
            model._num_stages = 2
            model._stage_id = 1
            model._segment_network([0, 4, 4])
            self.assertEqual((model._start_pos, model._end_pos), (4, 4))
        model = pp_layers.PipelineLayer(
            [LayerDesc(Trans)] * 4,
            num_stages=1,
            seg_method='uniform',
            seg_padding=[(4, 4)],
        )
        model._num_stages = 4
        model._stage_id = 3
        model._segment_network('uniform')
        self.assertEqual((model._start_pos, model._end_pos), (4, 4))


@unittest.skipUnless(_HAS_DIST, "PipelineLayer requires distributed support")
class TestLegacyCheckpoint(unittest.TestCase):
    def setUp(self):
        paddle.set_device('cpu')
        pp_layers.logger.setLevel(50)

    def test_disk_hot_start_and_training(self):
        for vpp in (1, 2):
            with self.subTest(vpp=vpp):
                units = [LayerDesc(nn.Linear, 2, 2) for _ in range(8)]
                legacy = (
                    units[:1]
                    + [LayerDesc(EmptyLayer)] * 2
                    + units[1:7]
                    + [LayerDesc(EmptyLayer)] * 2
                    + units[7:]
                )
                old = pp_layers.PipelineLayer(
                    legacy,
                    num_stages=1,
                    seg_method='layer:Linear|EmptyLayer',
                    num_virtual_pipeline_stages=vpp,
                )
                new = pp_layers.PipelineLayer(
                    units,
                    num_stages=1,
                    seg_method='layer:Linear',
                    seg_padding=[(1, 2), (7, 2)],
                    num_virtual_pipeline_stages=vpp,
                )
                # Single-process checkpoint fixture must use the saving data rank.
                old.global_rank = new.global_rank = 0
                old_runs = (
                    old.run_function
                    if vpp == 1
                    else [
                        f
                        for c in old._model_chunks
                        for f in c.get_run_function()
                    ]
                )
                new_runs = (
                    new.run_function
                    if vpp == 1
                    else [
                        f
                        for c in new._model_chunks
                        for f in c.get_run_function()
                    ]
                )
                old_real = [f for f in old_runs if isinstance(f, nn.Linear)]
                for i, layer in enumerate(old_real):
                    for p in layer.parameters():
                        p.set_value(
                            paddle.full(p.shape, (i + 1) / 20, dtype=p.dtype)
                        )
                with tempfile.TemporaryDirectory(
                    dir=Path(__file__).parent
                ) as directory:
                    old.save_state_dict(directory)
                    new.set_state_dir(directory)
                    for a, b in zip(old_real, new_runs):
                        self.assertEqual(
                            list(a.state_dict()), list(b.state_dict())
                        )
                        for key in a.state_dict():
                            np.testing.assert_array_equal(
                                a.state_dict()[key].numpy(),
                                b.state_dict()[key].numpy(),
                            )
                    new.save_state_dict(directory)
                    # Reverse load into the existing legacy directory, retaining empty files.
                    for layer in old_real:
                        for p in layer.parameters():
                            p.set_value(paddle.zeros_like(p))
                    old.set_state_dir(directory)
                    for left, right in zip(old_real, new_runs):
                        for p, q in zip(left.parameters(), right.parameters()):
                            np.testing.assert_array_equal(p.numpy(), q.numpy())
                    x = paddle.to_tensor([[0.2, -0.3], [0.5, 0.7]])
                    a = x
                    b = x
                    for chunk in range(vpp):
                        a = old(a, chunk_id=chunk if vpp > 1 else None)
                        b = new(b, chunk_id=chunk if vpp > 1 else None)
                    np.testing.assert_array_equal(a.numpy(), b.numpy())
                    loss_a, loss_b = a.square().mean(), b.square().mean()
                    np.testing.assert_array_equal(
                        loss_a.numpy(), loss_b.numpy()
                    )
                    loss_a.backward()
                    loss_b.backward()
                    for left, right in zip(old_real, new_runs):
                        for p, q in zip(left.parameters(), right.parameters()):
                            np.testing.assert_array_equal(
                                p.grad.numpy(), q.grad.numpy()
                            )
                    opt_a = paddle.optimizer.SGD(
                        0.01, parameters=old.parameters()
                    )
                    opt_b = paddle.optimizer.SGD(
                        0.01, parameters=new.parameters()
                    )
                    opt_a.step()
                    opt_b.step()
                    for left, right in zip(old_real, new_runs):
                        for p, q in zip(left.parameters(), right.parameters()):
                            np.testing.assert_array_equal(p.numpy(), q.numpy())


class TestBackwardCompatibility(unittest.TestCase):
    def test_no_padding_legacy_path_unchanged(self):
        """Without seg_padding, cuts equal the legacy descs positions."""
        leg = SegmentLayers(
            LEGACY_DESCS, num_parts=4, method='layer:Trans|EmptyLayer'
        )
        cuts = leg.do_segment()
        self.assertEqual(cuts, [0, 4, 7, 10, 14])
        self.assertIsNone(leg.unit_segment_parts)

    def test_zero_padding_equals_no_padding(self):
        """h=t'=0: the slot path must equal the no-padding path."""
        same = SegmentLayers(
            UNIT_DESCS, num_parts=2, method='layer:Trans', seg_padding=[]
        )
        plain = SegmentLayers(UNIT_DESCS, num_parts=2, method='layer:Trans')
        self.assertEqual(same.do_segment(), plain.do_segment())

    def test_uniform_method_with_padding(self):
        """uniform is weight-agnostic: slot and descs positions coincide."""
        u_leg = SegmentLayers(LEGACY_DESCS, num_parts=4, method='uniform')
        u_slo = SegmentLayers(
            UNIT_DESCS, num_parts=4, method='uniform', seg_padding=PAD
        )
        u_slo.do_segment()
        self.assertEqual(u_leg.do_segment(), u_slo.slot_segment_parts)

    def test_seg_method_empty_layer_excluded(self):
        """seg_padding + EmptyLayer regex must be rejected."""
        with self.assertRaises(ValueError):
            SegmentLayers(
                UNIT_DESCS,
                num_parts=4,
                method='layer:Trans|EmptyLayer',
                seg_padding=PAD,
            ).do_segment()


if __name__ == '__main__':
    unittest.main()
