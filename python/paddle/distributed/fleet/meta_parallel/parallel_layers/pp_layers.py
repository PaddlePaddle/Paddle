#   Copyright (c) 2021 PaddlePaddle Authors. All Rights Reserved.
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

# The file has been adapted from the file:
#     https://github.com/microsoft/DeepSpeed/blob/master/deepspeed/runtime/pipe/module.py
#     Git commit hash: fafc827d643b3eed611e282d909025f16be36601
# We retain the following license from the original files:
# MIT License

# Copyright (c) Microsoft Corporation.

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE

import glob
import math
import os
import re
import warnings
from collections import Counter, OrderedDict
from functools import partial

import paddle
import paddle.distributed as dist
from paddle import framework, nn
from paddle.device.cuda.cuda_graphed_layer import CUDAGraphedLayer
from paddle.distributed.fleet.meta_optimizers.dygraph_optimizer.hybrid_parallel_optimizer import (
    SHARED_WEIGHT_SYNC_PREFIX,
)
from paddle.distributed.fleet.utils.log_util import layer_to_str, logger
from paddle.framework import core
from paddle.incubate.distributed.fleet import recompute_hybrid

from ..pp_utils.forward_backward_overlap_utils import (
    ScheduleChunk,
    ScheduleNode,
)
from .spec_utils import LayerSpec, build_spec_layer

__all__ = []


def _write_aliased_param(root_module, full_name, source_param):
    """Point the parameter registered at ``full_name`` in ``root_module`` at
    ``source_param``.

    Both alias scopes write the same way; only the module the name is relative
    to differs.
    """
    name_parts = full_name.split(".")
    parent_module = root_module
    for submodule_name in name_parts[:-1]:
        parent_module = getattr(parent_module, submodule_name)
    leaf_param_name = name_parts[-1]
    if leaf_param_name in parent_module._parameters:
        parent_module._parameters[leaf_param_name] = source_param
    else:
        setattr(parent_module, leaf_param_name, source_param)


def _format_alias_failures(dest_layer, src_layer, aliased, failures, scope):
    """Report an alias that could not alias every parameter of ``scope``.

    ``failures`` holds ``(attr, param_name, reason)`` triples. Both alias
    scopes report the same way -- counts per reason plus a few examples -- and
    only name a different scope; what they raise is up to the caller.
    """
    counts = Counter(reason for _, _, reason in failures)
    examples = ", ".join(
        f"{attr}.{name}: {reason}" for attr, name, reason in failures[:3]
    )
    return (
        f"{dest_layer} can't be aliased to {src_layer} through {scope}: "
        f"{aliased} parameters aliased, {len(failures)} failed "
        f"({', '.join(f'{r}:{c}' for r, c in sorted(counts.items()))})."
        f" Examples: {examples}"
    )


class LayerDesc:
    def __init__(self, layer_func_or_spec, *inputs, **kwargs):
        self.kwargs = kwargs
        self.using_layer_spec = False

        if isinstance(layer_func_or_spec, LayerSpec):
            self.using_layer_spec = True
            self.layer_spec = layer_func_or_spec
        else:
            self.inputs = inputs
            self.layer_func = layer_func_or_spec
            if not issubclass(layer_func_or_spec, nn.Layer):
                raise TypeError(
                    "The input(layer_func) should be a derived class of Layer."
                )

    def build_layer(self, **extra_kwargs):
        if self.using_layer_spec:
            all_extra_kwargs = {
                **self.layer_spec.extra_kwargs,
                **self.kwargs,
                **extra_kwargs,
            }
            self.layer_spec.extra_kwargs = all_extra_kwargs
            return build_spec_layer(self.layer_spec)
        else:
            return self.layer_func(
                *self.inputs, **{**self.kwargs, **extra_kwargs}
            )

    def __repr__(self):
        if self.using_layer_spec:
            return layer_to_str(repr(self.layer_spec), **self.kwargs)
        else:
            return layer_to_str(
                self.layer_func.__name__, *self.inputs, **self.kwargs
            )


class SharedLayerDesc(LayerDesc):
    def __init__(
        self,
        key,
        layer_func,  # May be layer_func or layer_spec
        forward_func=None,
        shared_weight_attr='weight',
        shared_submodule_weight_only=False,
        *inputs,
        **kwargs,
    ):
        super().__init__(layer_func, *inputs, **kwargs)
        self.layer_name = key
        self.forward_func = forward_func
        self.shared_submodule_weight_only = shared_submodule_weight_only
        assert isinstance(shared_weight_attr, (str, list))
        if isinstance(shared_weight_attr, list):
            for weight_attr in shared_weight_attr:
                assert isinstance(weight_attr, str)
        if isinstance(shared_weight_attr, str):
            shared_weight_attr = [shared_weight_attr]
        self.shared_weight_attr = shared_weight_attr


# TODO: PaddleFleet LayerSpec Support dualpipev
class LocalSharedLayerDesc(LayerDesc):
    """
    Used for dualpipev, some layers can be shared locally
    """

    def __init__(
        self,
        key,
        layer_func,
        forward_func=None,
        shared_weight_attr='weight',
        *inputs,
        **kwargs,
    ):
        super().__init__(layer_func, *inputs, **kwargs)
        self.layer_name = key
        self.forward_func = forward_func
        assert isinstance(shared_weight_attr, (str, list))
        if isinstance(shared_weight_attr, list):
            for weight_attr in shared_weight_attr:
                assert isinstance(weight_attr, str)
        if isinstance(shared_weight_attr, str):
            shared_weight_attr = [shared_weight_attr]
        self.shared_weight_attr = shared_weight_attr


class SlotLayout:
    """Slot expansion of `seg_padding` over the unit (real-layer) sequence.

    The target design keeps `layers_desc` containing ONLY real units
    (embedding, backbone layers, MTP layers, head, loss, ...). Empty slots
    (the old EmptyLayer entries) are re-inserted at segmentation time as
    placeholders according to `seg_padding = [(head_pos, h), (tail_pos, t')]`,
    where each item `(unit_pos, count)` means "insert `count` empty slots
    BEFORE unit index `unit_pos`".

    Two index systems (engine-internal, invisible to model building code):
      - unit index  u: position in the real-unit sequence.
      - slot index  s: position after re-inserting empty slots. It equals the
        legacy index of the descs sequence that materialized empty layers.
    """

    def __init__(self, num_units, seg_padding):
        if type(num_units) is not int or num_units < 0:
            raise ValueError("num_units must be a nonnegative integer")
        self._num_units = num_units
        items = self._parse_and_validate(seg_padding)
        self._paddings = items

        # Expand the unit sequence into the slot sequence:
        # slot_to_unit[s] is None for an empty slot, otherwise the unit index.
        total_slots = num_units + sum(count for _, count in items)
        self._slot_to_unit = [None] * total_slots
        self._unit_to_slot = [None] * num_units
        slot_idx = 0
        unit_idx = 0
        pending = dict(items)
        while unit_idx < num_units or slot_idx < total_slots:
            if unit_idx in pending and pending[unit_idx] > 0:
                for _ in range(pending[unit_idx]):
                    self._slot_to_unit[slot_idx] = None
                    slot_idx += 1
                del pending[unit_idx]
            if unit_idx < num_units:
                self._unit_to_slot[unit_idx] = slot_idx
                self._slot_to_unit[slot_idx] = unit_idx
                slot_idx += 1
                unit_idx += 1
        self._unit_prefix = [0]
        for unit in self._slot_to_unit:
            self._unit_prefix.append(self._unit_prefix[-1] + (unit is not None))

    def _parse_and_validate(self, seg_padding):
        if seg_padding is None:
            return []
        if isinstance(seg_padding, tuple):
            seg_padding = list(seg_padding)
        if not isinstance(seg_padding, list):
            raise ValueError(
                f"seg_padding should be a list of (unit_pos, count) tuples, "
                f"but got {seg_padding!r}"
            )
        items = []
        previous_pos = -1
        for item in seg_padding:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError(
                    f"each item of seg_padding should be a (unit_pos, count) "
                    f"tuple, but got {item!r}"
                )
            unit_pos, count = item
            if type(unit_pos) is not int or type(count) is not int:
                raise ValueError(
                    f"unit_pos and count of seg_padding should be int, "
                    f"but got {item!r}"
                )
            if not 0 <= unit_pos <= self._num_units:
                raise ValueError(
                    f"unit_pos of seg_padding should be in "
                    f"[0, {self._num_units}] (num_units), but got {unit_pos}"
                )
            if count < 0:
                raise ValueError(
                    f"count of seg_padding should be >= 0, but got {count}"
                )
            if unit_pos <= previous_pos:
                raise ValueError(
                    "seg_padding positions must be strictly increasing"
                )
            previous_pos = unit_pos
            if count:
                items.append((unit_pos, count))
        return items

    def num_slots(self):
        """Return the total number of slots."""
        return len(self._slot_to_unit)

    def unit_cut_of(self, slot_pos):
        """Return the number of real units before a slot cut."""
        if not 0 <= slot_pos <= self.num_slots():
            raise ValueError("slot cut is out of bounds")
        return self._unit_prefix[slot_pos]

    def slot_of_unit(self, unit_idx):
        """Return the slot index of a real unit, excluding the terminal cut."""
        if not 0 <= unit_idx < self._num_units:
            raise ValueError("unit index is out of bounds")
        return self._unit_to_slot[unit_idx]


class SegmentLayers:
    def __init__(
        self,
        layers_desc,
        num_parts,
        method="uniform",
        num_virtual_pipeline_stage=None,
        seg_padding=None,
        slot_layout=None,
    ):
        self._layers_desc = layers_desc
        self.method = method
        self.num_parts = num_parts
        self._slot_layout = None
        if type(num_parts) is not int or num_parts <= 0:
            raise ValueError("num_parts must be a positive integer")
        if slot_layout is not None:
            self._slot_layout = slot_layout
        elif seg_padding is not None:
            self._slot_layout = SlotLayout(len(layers_desc), seg_padding)
        self.num_items = (
            len(layers_desc)
            if self._slot_layout is None
            else self._slot_layout.num_slots()
        )
        self.num_virtual_pipeline_stage = num_virtual_pipeline_stage
        if self.num_virtual_pipeline_stage is not None:
            self.total_parts = num_parts * self.num_virtual_pipeline_stage
        assert self.num_items >= self.num_parts, (
            "layer number should be greater than number of segments"
        )

    def do_segment(self):
        if isinstance(self.method, list):
            seg_method = self.method[:]
            source_num_parts = len(seg_method) - 1

            def check_sanity():
                if self._slot_layout is not None:
                    if not seg_method or seg_method[0] != 0:
                        raise ValueError("slot cuts must start at zero")
                    previous = 0
                    for part in seg_method:
                        if (
                            type(part) is not int
                            or not previous <= part <= self.num_items
                        ):
                            raise ValueError(
                                "slot cuts must be nondecreasing integers "
                                "within the layout"
                            )
                        previous = part
                    return
                assert seg_method[0] == 0, "seg_method[0] should be 0"
                for part in seg_method:
                    assert isinstance(part, int), "part should be int"
                    assert part >= 0, f"part[{part}] should be greater than 0"
                    assert part <= self.num_items, (
                        f"part[{part}] should be less than num_items[{self.num_items}]"
                    )

            check_sanity()

            if self.num_parts == source_num_parts + 1:
                seg_method.append(self.num_items)
                return self._project_cuts(seg_method)
            elif self.num_parts == source_num_parts:
                if (
                    self._slot_layout is not None
                    and seg_method[-1] != self.num_items
                ):
                    raise ValueError(
                        "slot cuts must end at the layout boundary"
                    )
                return self._project_cuts(seg_method)
            else:
                raise ValueError(
                    f"We set seg_method as {seg_method}, this length is {len(seg_method)}, but the number of stages is {self.num_parts}"
                )

        elif self.method == "uniform":
            slot_cuts = self.uniform(self.num_items, self.num_parts)
            return self._project_cuts(slot_cuts)

        elif self.method.startswith('layer:'):
            # Divide equally according to the specified layer
            layername = self.method.split(':')[1]
            weights = [0] * self.num_items
            if self._slot_layout is not None:
                # Empty slots weigh 1 like the materialized EmptyLayer did,
                # so the regex must not match them again.
                self._check_no_empty_layer_match(layername)
                for idx, unit in enumerate(self._slot_layout._slot_to_unit):
                    if unit is None:
                        weights[idx] = 1
            weight_idxs = self._gen_layer_weight(layername)
            for idx in weight_idxs:
                weights[
                    idx
                    if self._slot_layout is None
                    else self._slot_layout.slot_of_unit(idx)
                ] = 1

            actual_num_parts = (
                self.num_parts
                if self.num_virtual_pipeline_stage is None
                else self.total_parts
            )
            assert sum(weights) % actual_num_parts == 0, (
                f"number of layers ({sum(weights)}) should be divided by part number({actual_num_parts})"
            )
            part_size = sum(weights) // actual_num_parts
            result = [0 for _ in range(actual_num_parts + 1)]

            memory_counter = 0
            result_idx = 1
            for idx, weight in enumerate(weights):
                memory_counter += weight
                if memory_counter == part_size:
                    result[result_idx] = idx + 1
                    result_idx += 1
                    memory_counter = 0
            result[actual_num_parts] = len(weights)
            return self._project_cuts(result)
        else:
            raise ValueError(f"method {self.method} is not supported")

    def _check_no_empty_layer_match(self, layername):
        regex = re.compile(layername, re.IGNORECASE)
        if regex.search("EmptyLayer"):
            raise ValueError(
                f"seg_method '{self.method}' matches empty-layer class "
                f"names, which conflicts with seg_padding (empty slots "
                f"are placeholders and must not be counted twice). "
                f"Please remove the empty-layer pattern from seg_method."
            )

    def _project_cuts(self, slot_cuts):
        """Return the unit-space projection of slot cuts (identity without
        seg_padding)."""
        if self._slot_layout is None:
            return slot_cuts
        return [self._slot_layout.unit_cut_of(pos) for pos in slot_cuts]

    def _gen_layer_weight(self, layername):
        weight_idxs = []
        regex = re.compile(layername, re.IGNORECASE)
        for idx, layer in enumerate(self._layers_desc):
            name = None
            if isinstance(layer, nn.Layer):
                name = layer.__class__.__name__
            elif isinstance(layer, LayerDesc):
                if layer.using_layer_spec:
                    if not isinstance(layer.layer_spec.layer, tuple):
                        name = layer.layer_spec.layer.__name__
                    else:
                        continue
                else:
                    name = layer.layer_func.__name__
            else:
                try:
                    name = layer.__name__
                except AttributeError:
                    # it is not error
                    continue
            if regex.search(name):
                weight_idxs.append(idx)

        assert len(weight_idxs) > 0, (
            "weight_idxs' length should be greater than 0"
        )
        return weight_idxs

    def uniform(self, num_items, num_parts):
        result = [0 for _ in range(num_parts + 1)]
        part_size = math.floor(num_items / num_parts)
        extra_layers = num_items % num_parts
        for i in range(1, num_parts):
            offset = 1 if i > (num_parts - extra_layers) else 0
            result[i] = int(min(result[i - 1] + part_size + offset, num_items))
        result[num_parts] = num_items
        return result


class PipelineLayerChunk(nn.Layer):
    def __init__(self):
        super().__init__()
        self.run_function = []

    def append(self, sublayer):
        # This method is used to unify codes in _build_layer_impl.
        # For 1f1b scheduler, it will call append method of a List.
        # For interleave scheduler, it will call append method of this class.
        if isinstance(sublayer, nn.Layer):
            # A shared layer that occurs twice in one chunk (the same instance
            # replayed by a later desc) must be registered once: a second name
            # would put the same tensors in the state dict twice.
            if not any(sublayer is sub for sub in self._sub_layers.values()):
                self.add_sublayer(str(len(self.run_function)), sublayer)
        self.run_function.append(sublayer)

    def extend(self, layer_list):
        for layer in layer_list:
            self.append(layer)

    def get_run_function(self):
        return self.run_function

    def forward(self, *args, **kwargs):
        # Users shouldn't call PipelineLayerChunk directly, since all logics relating with recompute
        # are in the forward function of PipelineLayer. Any directly call will bring unexpected
        # behavior under recompute circumstance.
        raise PermissionError(
            "The forward function of PipelineLayerChunk cannot be called directly. "
            "Please call forward function of PipelineLayer."
        )

    def __iter__(self):
        return iter(self.run_function)


class PipelineSublayers(nn.Layer):
    def __init__(self, run_function):
        super().__init__()
        self.run_function = run_function
        for idx, sublayer in enumerate(self.run_function):
            if isinstance(sublayer, nn.Layer):
                self.add_sublayer(str(idx), sublayer)

    def forward(self, x):
        for layer in self.run_function:
            x = layer(x)
        return x

    def __iter__(self):
        return iter(self.run_function)


class PipelineLayer(nn.Layer):
    """PipelineLayer
    Args:
        layers(Iterable): A sequence of layers description to define the structure for pipeline.
        num_stages(int, optional): pp degree, if not specified, 'topology' parameter must be given.
        topology(CommunicateTopology, optional): topo of hybrid parallel, if it is None, 'num_stages' parameters must be given.
        loss_fn(callable, optional): Loss function.
        seg_method(str, optional): the method of splitting pp layer, default 'uniform', or use specific layer to split, method's name must be start with 'layer:'.
        recompute_interval(int, optional): the number of layers to be used recompute, the value of 0 represents no recompute. default 0.
        recompute_ctx(dict,optional): the context of recompute, when 'recompute_interval' > 0, the context must be given.
        num_virtual_pipeline_stages(int, optional): the num of virtual pipeline stages for interleave pp.
        use_cudagraph(bool, optional): enable CUDAGraphedLayer in pp layers.
        seg_padding(list, optional): a list of ``(unit_pos, count)`` tuples.
            Each item inserts ``count`` empty slots before the unit at
            ``unit_pos`` of the (materialized-empty-layer-free) layers list.
            The slots only participate in segmentation; construction, seeding
            and naming still use real units. Required only when ``layers``
            contains no materialized empty layers; it conflicts with a
            ``seg_method`` pattern that matches empty-layer classes.
    Examples:
        .. code-block:: pycon

            >>> # doctest: +REQUIRES(env:DISTRIBUTED)
            >>> import paddle.nn as nn
            >>> import paddle.nn.functional as F
            >>> from paddle.distributed import fleet
            >>> from paddle.distributed.fleet.meta_parallel import LayerDesc, PipelineLayer

            >>> pipeline_parallel_size = 2
            >>> strategy = fleet.DistributedStrategy()
            >>> strategy.hybrid_configs = {
            ...     "dp_degree": 1,
            ...     "mp_degree": 1,
            ...     "pp_degree": pipeline_parallel_size
            >>> }
            >>> strategy.pipeline_configs = {
            ...     "accumulate_steps": 4,
            ...     "micro_batch_size": 2
            >>> }

            >>> fleet.init(is_collective=True, strategy=strategy)

            >>> hcg = fleet.get_hybrid_communicate_group()

            >>> class ReshapeHelp(nn.Layer):
            ...     def __init__(self, shape):
            ...         super().__init__()
            ...         self.shape = shape
            ...
            ...     def forward(self, x):
            ...         return x.reshape(shape=self.shape)

            >>> class AlexNetPipeDesc(PipelineLayer):
            ...     def __init__(self, num_classes=10, **kwargs):
            ...         self.num_classes = num_classes
            ...         decs = [
            ...             LayerDesc(nn.Conv2D, 1, 64, kernel_size=11, stride=4, padding=5),
            ...             LayerDesc(nn.ReLU),
            ...             LayerDesc(nn.MaxPool2D, kernel_size=2, stride=2),
            ...             LayerDesc(nn.Conv2D, 64, 192, kernel_size=5, padding=2),
            ...             F.relu,
            ...             LayerDesc(nn.MaxPool2D, kernel_size=2, stride=2),
            ...             LayerDesc(nn.Conv2D, 192, 384, kernel_size=3, padding=1),
            ...             F.relu,
            ...             LayerDesc(nn.Conv2D, 384, 256, kernel_size=3, padding=1),
            ...             F.relu,
            ...             LayerDesc(nn.Conv2D, 256, 256, kernel_size=3, padding=1),
            ...             F.relu,
            ...             LayerDesc(nn.MaxPool2D, kernel_size=2, stride=2),
            ...             LayerDesc(ReshapeHelp, shape=[-1, 256]),
            ...             LayerDesc(nn.Linear, 256, self.num_classes),  # classifier
            ...         ]
            ...         super().__init__(layers=decs, loss_fn=nn.CrossEntropyLoss(), **kwargs)

            >>> model = AlexNetPipeDesc(num_stages=pipeline_parallel_size, topology=hcg._topo)

    """

    def __init__(
        self,
        layers,
        num_stages=None,
        topology=None,
        loss_fn=None,
        seg_method="uniform",
        recompute_interval=0,
        recompute_ctx=None,
        num_virtual_pipeline_stages=None,
        use_cudagraph=False,
        use_dualpipev=False,
        seg_padding=None,
    ):
        super().__init__()
        if num_stages is None and topology is None:
            raise ValueError("should provide num_stages or topology")

        if num_virtual_pipeline_stages is not None and (
            type(num_virtual_pipeline_stages) is not int
            or num_virtual_pipeline_stages <= 0
        ):
            raise ValueError(
                "num_virtual_pipeline_stages must be a positive integer"
            )
        if num_virtual_pipeline_stages and num_virtual_pipeline_stages > 1:
            logger.info(
                "set num_virtual_pipeline_stages > 1 means using interleave scheduler instead of 1f1b scheduler"
            )
            assert isinstance(seg_method, str), (
                "seg_method should be a str for interleave scheduler"
            )
            assert seg_method.startswith('layer:'), (
                "seg_method should be start with layer: for interleave scheduler"
            )

        self._num_virtual_pipeline_stages = (
            1
            if num_virtual_pipeline_stages is None
            else num_virtual_pipeline_stages
        )
        self._use_dualpipev = use_dualpipev
        assert not (
            self._use_dualpipev and self._num_virtual_pipeline_stages > 1
        ), "dualpipev is not compatible with virtual pipeline"

        # lazy import
        import paddle.distributed as dist
        from paddle.distributed import fleet

        self.device_id = dist.ParallelEnv().device_id
        self._loss_fn = loss_fn if isinstance(loss_fn, list) else [loss_fn]
        self._topo = topology
        self._recompute_interval = recompute_interval
        self.recompute_ctx = recompute_ctx
        self.use_cudagraph = use_cudagraph

        # Defaults to 1234 to initialize layer parameters
        self._base_seed = 1234

        if recompute_interval > 0:
            assert recompute_ctx is not None, (
                "recompute_ctx must be not None for recompute."
            )

            offload = recompute_ctx.get('offload', False)
            partition = recompute_ctx.get('partition', False)
            logger.info(
                f"Start Recompute for PipeLineParallel. recompute_offload: {offload}, recompute_partition: {partition}"
            )

        world_size = dist.get_world_size()
        self.global_rank = dist.get_rank()

        if self._topo:
            if hasattr(self._topo, "_parent_hcg"):
                self._stage_id = self._topo._parent_hcg.stage_id
                self._num_stages = self._topo._parent_hcg._pp_degree
            else:
                self._stage_id = self._topo.get_coord(self.global_rank).pipe
                self._num_stages = self._topo.get_dim_size("pipe")
            if num_stages:
                assert self._num_stages == num_stages, (
                    f"num_stages should be equal to be {self._num_stages}"
                )
        else:
            # construct default topology
            if world_size % num_stages != 0:
                raise ValueError(
                    f"should provide correct num_stages({num_stages}) "
                    f"which can be divided by world_size({world_size})"
                )
            dp_num = world_size // num_stages
            self._topo = fleet.CommunicateTopology(
                ["data", "pipe", "model"], [dp_num, num_stages, 1]
            )
            self._stage_id = self._topo.get_coord(self.global_rank).pipe
            self._num_stages = self._topo.get_dim_size("pipe")

        self._total_stages_with_virtual_stages = (
            self._num_stages * self._num_virtual_pipeline_stages
        )

        # initialize segment
        self._layers_desc = list(layers)
        self._num_layers = len(self._layers_desc)
        self._seg_padding = seg_padding
        self._slot_layout = (
            None
            if seg_padding is None
            else SlotLayout(self._num_layers, seg_padding)
        )
        if (
            self._slot_layout is not None
            and self._slot_layout.num_slots() == self._num_layers
        ):
            # No empty slot is inserted (empty list or all-zero counts):
            # behave exactly like a model without seg_padding.
            self._seg_padding = None
            self._slot_layout = None
        self.shared_layers = paddle.nn.LayerDict()
        self.local_shared_layers = paddle.nn.LayerDict()
        self.local_shared_weight_attrs = {}

        if self._use_dualpipev:
            self._start_poss = []
            self._end_poss = []
            self._segment_network_for_dualpipev(seg_method)
            self._model_chunks = []
            self._build_chunked_layer()
        elif self._num_virtual_pipeline_stages > 1:
            # interleaving pipeline segmentation
            self._start_poss = []
            self._end_poss = []
            self._segment_network_for_interleave(seg_method)
            # The _model_chunks is a list of PipelineLayerChunk,
            # while PipelineLayerChunk is a list of Layers relating with one model chunk.
            # Therefore, the _model_chunks is something like 'list of a list of layers'.
            self._model_chunks = []
            self._build_chunked_layer()
        else:
            # 1f1b pipeline segmentation
            self._start_pos = 0
            self._end_pos = self._num_layers - 1
            self._segment_network(seg_method)
            # construct layer
            self.run_function = []
            self._build_layer()

        self.comm_key_to_layer_name = {}
        self.shared_comm = self._construct_shared_comm()
        self._synchronize_shared_weights()

    def get_stage_from_index(self, layer_idx):
        assert 0 <= layer_idx < self._num_layers, "layer_idx is out of bound"
        # With seg_padding, indices are UNIT indexes and segment_parts are
        # UNIT cuts; without it, both are the legacy descs positions.
        for virtual_pp_rank in range(self._num_virtual_pipeline_stages):
            # Mapping the virtual pipeline stage to the real pipeline stage.
            # start_idx marks the start of a new virtual pp stage.
            start_idx = virtual_pp_rank * self._num_stages
            for stage in range(self._num_stages):
                # stage mark the real pp stage
                if (
                    self.segment_parts[start_idx + stage]
                    <= layer_idx
                    < self.segment_parts[start_idx + stage + 1]
                ):
                    return stage

    def get_num_virtual_stages(self):
        return self._num_virtual_pipeline_stages

    def _slot_of_unit(self, unit_idx):
        """Map a unit index to its slot index. Without seg_padding this is
        the identity (unit == slot == legacy descs position)."""
        if self._slot_layout is None:
            return unit_idx
        return self._slot_layout.slot_of_unit(unit_idx)

    def get_model_chunks(self):
        return (
            None
            if self._num_virtual_pipeline_stages == 1
            else self._model_chunks
        )

    def _construct_shared_comm(self):
        shared_comm = {}
        if self._topo.get_dim("pipe") == 1:
            return shared_comm

        # The first loop records, for each shared layer name, the stages holding
        # it and the shared attrs present on each of those stages.
        # Maps stage idx to all shared attrs of each different layer names on that stage.
        stage_idx_to_layer_name_to_attrs = {}
        # Maps one layer name to all stage idx that contain that layer.
        # Have to use OrderedDict here to keep the insertion order otherwise hang might be encountered.
        layer_name_to_stage_idx = OrderedDict()
        for idx, layer in enumerate(self._layers_desc):
            # Get different shared attrs patterns for each layer name.
            if isinstance(layer, SharedLayerDesc):
                current_layer_idx_to_stage_idx = self.get_stage_from_index(idx)
                all_stage_idx_contains_layer = layer_name_to_stage_idx.get(
                    layer.layer_name, []
                )
                all_stage_idx_contains_layer.extend(
                    [current_layer_idx_to_stage_idx]
                )
                # Have to keep the order here otherwise hang might be encountered.
                layer_name_to_stage_idx[layer.layer_name] = sorted(
                    set(all_stage_idx_contains_layer)
                )
                # Record the attrs for a specific layer on a specific stage.
                layer_name_to_attrs_on_stage_idx = (
                    stage_idx_to_layer_name_to_attrs.get(
                        current_layer_idx_to_stage_idx, {}
                    )
                )
                attrs_for_layer_name_on_stage_idx = (
                    layer_name_to_attrs_on_stage_idx.get(layer.layer_name, [])
                )
                attrs_for_layer_name_on_stage_idx.extend(
                    layer.shared_weight_attr
                )
                # Remove redundant attrs, each shared attr will share mem on the same stage idx.
                # Have to keep the order here otherwise hang might be encountered.
                layer_name_to_attrs_on_stage_idx[layer.layer_name] = sorted(
                    set(attrs_for_layer_name_on_stage_idx)
                )
                stage_idx_to_layer_name_to_attrs[
                    current_layer_idx_to_stage_idx
                ] = layer_name_to_attrs_on_stage_idx

        # The second loop generates comm keys. Grouping rule:
        #   * attrs that live on the SAME set of stages are aggregated into a
        #     single N-way comm group covering all those stages;
        #   * attrs on different stage sets each get their own N-way group;
        #   * an attr that lives on only one stage needs no cross-stage comm and
        #     is skipped (with a warning, as it is usually a misconfiguration).
        # Reducing the gradient over the full group is correct for any number
        # (>=2) of sharing stages.
        comm_keys = []
        # Maps comm key to layer name.
        comm_key_to_layer_name = {}
        # Maps comm key to the list of stage idx in the N-way comm group.
        comm_key_to_stage_idx = {}
        # Maps comm key to all shared attrs communicated by that comm group.
        comm_key_to_shared_attrs = {}
        for layer_name in layer_name_to_stage_idx.keys():
            all_stage_idx_contains_layer = layer_name_to_stage_idx[layer_name]
            # attr -> the set of stages that actually hold it.
            attr_to_stages = {}
            for stage_idx in all_stage_idx_contains_layer:
                for attr in stage_idx_to_layer_name_to_attrs[stage_idx][
                    layer_name
                ]:
                    attr_to_stages.setdefault(attr, set()).add(stage_idx)
            # Aggregate attrs by their stage set: one N-way group per stage set.
            stages_to_attrs = {}
            for attr, stages in attr_to_stages.items():
                stages_to_attrs.setdefault(tuple(sorted(stages)), []).append(
                    attr
                )
            # Deterministic order so all ranks create groups identically.
            for stages_tuple in sorted(stages_to_attrs.keys()):
                if len(stages_tuple) < 2:
                    # Only one stage holds these attrs, so no cross-stage sync
                    # is possible. This is usually a misconfiguration (an attr
                    # declared on a shared layer that no other stage shares);
                    # warn with context instead of silently dropping it.
                    warnings.warn(
                        f"Shared layer '{layer_name}' declares attr(s) "
                        f"{stages_to_attrs[stages_tuple]} only on stage "
                        f"{stages_tuple[0]}; they will NOT be synchronized "
                        f"across pipeline stages. Check the shared_weight_attr "
                        f"declarations if this is unexpected."
                    )
                    continue
                attrs = sorted(stages_to_attrs[stages_tuple])
                stages_tag = "_".join(str(s) for s in stages_tuple)
                comm_key = f'LAYER_NAME:{layer_name},STAGES:{stages_tag}'
                comm_keys.append(comm_key)
                comm_key_to_layer_name[comm_key] = layer_name
                comm_key_to_stage_idx[comm_key] = list(stages_tuple)
                comm_key_to_shared_attrs[comm_key] = attrs

        if len(comm_keys) == 0:
            warnings.warn(
                "No shared comm will be constructed, "
                "this may happen when all shared attrs are on a same stage."
            )

        from paddle.distributed import fleet
        from paddle.distributed.fleet.base.topology import message2nccl_config

        hybrid_configs = fleet.fleet._user_defined_strategy.hybrid_configs

        # The third loop generates comm group for each comm key.
        for comm_key in comm_keys:
            shared_stages = comm_key_to_stage_idx[comm_key]
            layer_name = comm_key_to_layer_name[comm_key]
            shared_attrs = comm_key_to_shared_attrs[comm_key]
            logger.info(
                f'Constructing shared comm for {comm_key} among pp stages {shared_stages}, '
                f'this shared comm will communicate attrs: {shared_attrs}.'
            )

            if hasattr(self._topo, "_parent_hcg"):
                topo = self._topo._parent_hcg._moe_topo
            else:
                topo = self._topo
            pp_comm_list = topo.get_comm_list("pipe")
            for comm in pp_comm_list:
                shared_ranks = [comm[s] for s in sorted(shared_stages)]

                logger.info(f"Building comm group among {shared_ranks}.")
                group = paddle.distributed.new_group(
                    ranks=shared_ranks,
                    nccl_config=message2nccl_config(
                        hybrid_configs["pp_configs"].shared_nccl_config,
                        "pp_shared",
                    ),
                )
                if self.global_rank in shared_ranks:
                    assert layer_name in self.shared_layers
                    shared_comm[comm_key] = {
                        "ranks": shared_ranks,
                        "group": group,
                        "weight_attr": shared_attrs,
                        "layer": self.shared_layers[layer_name],
                    }

                    if (
                        hybrid_configs["pp_configs"].sync_moment
                        or hybrid_configs["pp_configs"].sync_param
                    ):
                        # Set color for shared parameters to facilitate synchronization of parameters
                        # and optimizer states after each step
                        for weight_attr in shared_attrs:
                            shared_param = getattr(
                                self.shared_layers[layer_name], weight_attr
                            )
                            hcg = fleet.get_hybrid_communicate_group()
                            # shared_weight_name is set by the user, must be unique globally
                            # param_name is the parameter's name inside the attribute, so
                            # the pp sync list can order the parameters of one attribute
                            # the same way on every stage (an attribute returning
                            # named_parameters() gives them all the same comm key and
                            # attribute name).
                            if isinstance(shared_param, paddle.Tensor):
                                # Single Tensor shared attr (e.g. embedding/lm_head weight):
                                # keep the original behavior.
                                shared_param.color = {
                                    "color": f"{SHARED_WEIGHT_SYNC_PREFIX}_{comm_key}",
                                    "group": hcg.get_sharding_parallel_group(),
                                    "shared_weight_name": weight_attr,
                                    "comm_key": comm_key,
                                    "param_name": "",
                                    "broadcast_group": group,
                                }
                            else:
                                # named_parameters() generator: (name, param) pairs,
                                # e.g. transformer_layer_weights for mtp_shared_last_layer,
                                # which may mix dense params and MoE expert params.
                                for param_name, param in list(shared_param):
                                    if getattr(param, 'is_moe_param', False):
                                        # MoE expert shared parameter: it must already carry a
                                        # color dict whose 'group' (moe_grad_group) is assigned
                                        # by the MoE expert-parallel setup and MUST be preserved.
                                        # Nothing in the shared-weight-sync path can safely infer
                                        # this group, so require it up front and raise a clear
                                        # configuration error when it is missing instead of
                                        # failing later with an opaque KeyError/AttributeError.
                                        moe_color = getattr(
                                            param, "color", None
                                        )
                                        if (
                                            not isinstance(moe_color, dict)
                                            or "group" not in moe_color
                                        ):
                                            raise ValueError(
                                                f"MoE shared parameter {param.name} must provide a "
                                                f"color dict containing its MoE communication 'group' "
                                                f"(moe_grad_group) before shared-weight sync, but got "
                                                f"{moe_color!r}. Ensure the MoE expert-parallel setup "
                                                f"assigns param.color with a valid 'group' first."
                                            )
                                        moe_color["color"] = (
                                            f"{SHARED_WEIGHT_SYNC_PREFIX}_share_moe_experts_{comm_key}"
                                        )
                                        moe_color["shared_weight_name"] = (
                                            weight_attr
                                        )
                                        moe_color["comm_key"] = comm_key
                                        moe_color["param_name"] = param_name
                                        moe_color["broadcast_group"] = group
                                    else:
                                        # Dense param inside the shared layer: no pre-existing
                                        param.color = {
                                            "color": f"{SHARED_WEIGHT_SYNC_PREFIX}_share_dense_{comm_key}",
                                            "group": hcg.get_sharding_parallel_group(),
                                            "shared_weight_name": weight_attr,
                                            "comm_key": comm_key,
                                            "param_name": param_name,
                                            "broadcast_group": group,
                                        }
        return shared_comm

    def _synchronize_shared_weights(self):
        for key, comm in self.shared_comm.items():
            with paddle.framework.no_grad():
                for weight_attr in comm['weight_attr']:
                    obj = getattr(comm['layer'], weight_attr)
                    if isinstance(obj, paddle.Tensor):
                        paddle.distributed.broadcast(
                            obj, src=min(comm['ranks']), group=comm['group']
                        )
                    else:
                        # named_parameters() generator: (name, param) pairs
                        for _, param in obj:
                            paddle.distributed.broadcast(
                                param,
                                src=min(comm['ranks']),
                                group=comm['group'],
                            )

            if self.global_rank != min(comm['ranks']):
                for weight_attr in comm['weight_attr']:
                    obj = getattr(comm['layer'], weight_attr)
                    if isinstance(obj, paddle.Tensor):
                        obj.is_firstly_shared = False
                    else:
                        for _, param in obj:
                            param.is_firstly_shared = False

    def allreduce_shared_weight_gradients(self):
        for key, comm in self.shared_comm.items():
            for weight_attr in comm['weight_attr']:
                obj = getattr(comm['layer'], weight_attr)
                if isinstance(obj, paddle.Tensor):
                    params = [('', obj)]
                else:
                    params = list(obj)
                for _, param in params:
                    if framework.in_dynamic_mode():
                        if hasattr(param, "main_grad"):
                            if param.main_grad is None:
                                warnings.warn(
                                    f"The param {param.name} doesn't contain main grad, "
                                    f"a zero tensor will be used for allreduce."
                                )
                                param.main_grad = core.eager.Tensor(
                                    value=paddle.zeros_like(
                                        param, dtype='float32'
                                    ).value(),
                                    place=param.place,
                                    name="main_grad@" + param.name,
                                )
                            grad_var = param.main_grad
                        else:
                            if param.grad is None:
                                warnings.warn(
                                    f"The param {param.name} doesn't contain grad, "
                                    f"a zero tensor will be used for allreduce."
                                )
                                param.grad = core.eager.Tensor(
                                    value=paddle.zeros_like(param).value(),
                                    place=param.place,
                                    name="grad@" + param.name,
                                )
                            grad_var = param.grad
                        with paddle.framework.no_grad():
                            paddle.distributed.all_reduce(
                                grad_var.contiguous(),
                                group=comm['group'],
                            )
                    else:
                        with paddle.framework.no_grad():
                            framework._dygraph_tracer().trace_op(
                                type="all_reduce",
                                inputs={'x': param._grad_ivar()},
                                outputs={'out': param._grad_ivar()},
                                attrs={
                                    'ring_id': comm['group'].id,
                                    'reduce_type': dist.ReduceOp.SUM,
                                },
                            )

    def _segment_layers(
        self, seg_method, num_parts, num_virtual_pipeline_stage=None
    ):
        seg = SegmentLayers(
            self._layers_desc,
            num_parts=num_parts,
            method=seg_method,
            num_virtual_pipeline_stage=num_virtual_pipeline_stage,
            seg_padding=self._seg_padding,
            slot_layout=self._slot_layout,
        )
        segment_parts = seg.do_segment()
        logger.info(
            f"segment with method: {seg_method}; result: "
            + ", ".join(str(arg) for arg in segment_parts)
        )
        return segment_parts

    def _segment_network_for_interleave(self, seg_method):
        logger.info("start segment network for interleave scheduler")
        self.segment_parts = self._segment_layers(
            seg_method,
            self._num_stages,
            self._num_virtual_pipeline_stages,
        )

        for i in range(
            self._stage_id,
            self._total_stages_with_virtual_stages,
            self._num_stages,
        ):
            # If there are 2 real pp stages and 2 virtual pp stages, and the model has 8 layers.
            # Layers [0, 1], [4, 5] will be assigned to the first real pp stage.
            # Layers [2, 3], [6, 7] will be assigned to the second real pp stage.
            # Layers [0, 1] and [2, 3] are the first virtual pp stage in each real pp stage.
            # Layers [4, 5] and [6, 7] are the second virtual pp stage in each real pp stage.
            assert self.segment_parts[i] <= self.segment_parts[i + 1]
            self._start_poss.append(self.segment_parts[i])
            self._end_poss.append(self.segment_parts[i + 1])

        assert len(self._start_poss) == len(self._end_poss)

        self._print_segmentation_for_debug()

    def _segment_network_for_dualpipev(self, seg_method):
        logger.info("start segment network for dualpipev")
        # NOTE(zhangyuqin1998): Due to the V schedule, each device has two chunks.
        # Padding slots count towards the bound, exactly as materialized
        # empty layers do in a legacy layers list.
        num_items = (
            self._slot_layout.num_slots()
            if self._slot_layout is not None
            else len(self._layers_desc)
        )
        assert num_items >= self._num_stages * 2, (
            f"In dualpipev, layer number must be at least twice "
            f"of the stage number, but got layer number={num_items} "
            f"and stage number={self._num_stages}."
        )
        self.segment_parts = self._segment_layers(
            seg_method,
            self._num_stages * 2,
            1,
        )
        first_start_pos = self.segment_parts[self._stage_id]
        first_end_pos = self.segment_parts[self._stage_id + 1]
        second_start_pos = self.segment_parts[
            self._num_stages * 2 - self._stage_id - 1
        ]
        second_end_pos = self.segment_parts[
            self._num_stages * 2 - self._stage_id
        ]

        self._start_poss = [first_start_pos, second_start_pos]
        self._end_poss = [first_end_pos, second_end_pos]
        self._print_segmentation_for_debug()

    def _segment_network(self, seg_method):
        logger.info("start segment network..")
        self.segment_parts = self._segment_layers(
            seg_method,
            self._num_stages,
        )

        self._start_pos = self.segment_parts[self._stage_id]
        self._end_pos = self.segment_parts[self._stage_id + 1]
        self._print_segmentation_for_debug()

    def _print_segmentation_for_debug(self):
        # print information for debug
        virtual_degree = self._num_virtual_pipeline_stages
        if self._use_dualpipev:
            virtual_degree = 2
        for stage in range(self._num_stages * virtual_degree):
            start = self.segment_parts[stage]
            end = self.segment_parts[stage + 1]
            logger.info(
                f"stage={stage}, global_rank={self.global_rank} ,layer_number={end - start}"
            )

            for index, layer in enumerate(self._layers_desc[start:end]):
                logger.info(f"{index + start}: {layer}")

        if self._num_virtual_pipeline_stages > 1:
            for stage in range(self._num_stages):
                stage_to_virtual_stage_info = (
                    f"stage {stage} contains virtual stages: "
                )
                for i in range(
                    stage,
                    self._total_stages_with_virtual_stages,
                    self._num_stages,
                ):
                    stage_to_virtual_stage_info += f" {i},"
                logger.info(stage_to_virtual_stage_info)

        if self._loss_fn[0]:
            loss_fn_names = []
            for idx in range(len(self._loss_fn)):
                try:
                    loss_fn_names.append(self._loss_fn[idx].__name__)
                except AttributeError:
                    loss_fn_names.append(self._loss_fn[idx].__class__.__name__)
            logger.info(f"loss: {', '.join(loss_fn_names)}")

    def _build_chunked_layer(self):
        from paddle.distributed.fleet.meta_parallel.parallel_layers.random import (
            get_rng_state_tracker,
        )

        orig_rng_state = paddle.get_rng_state()
        orig_rng_tracker = get_rng_state_tracker().get_states_tracker()

        for i in range(len(self._start_poss)):
            start = self._start_poss[i]
            end = self._end_poss[i]
            # Get a model chunk
            chunk = self._build_layer_impl(start, end)
            assert isinstance(chunk, PipelineLayerChunk)

            # Add the chunk to all chunks and add this chunk to the sublayer
            self._model_chunks.append(chunk)
            self.add_sublayer(str(start), chunk)

        paddle.set_rng_state(orig_rng_state)
        get_rng_state_tracker().set_states_tracker(orig_rng_tracker)

        if self._use_dualpipev:
            assert len(self._model_chunks) == 2, (
                "Only support two model chunks when using dualpipev"
            )
        logger.info(f"model_chunks: {self._model_chunks}")

    def _build_layer(self):
        from paddle.distributed.fleet.meta_parallel.parallel_layers.random import (
            get_rng_state_tracker,
        )

        orig_rng_state = paddle.get_rng_state()
        orig_rng_tracker = get_rng_state_tracker().get_states_tracker()

        start = self._start_pos
        end = self._end_pos
        self.run_function = self._build_layer_impl(start, end)

        paddle.set_rng_state(orig_rng_state)
        get_rng_state_tracker().set_states_tracker(orig_rng_tracker)

    def _alias_shared_layer(self, dest_layer, src_layer, attrs=None):
        """Alias parameters of layer to share weights with src_layer.

        ``attrs`` holds the ``shared_weight_attr`` names the destination
        descriptor declares, and the only production call site
        (``_build_layer_impl``) always passes it: both sides are resolved
        through the same attribute, so the names line up whatever the two
        layers are -- an MTP layer's ``transformer_layer_weights`` is relative
        to its ``transformer_layer`` while a backbone layer's is relative to
        the layer itself. An attribute the source does not carry is skipped --
        ``shared_comm`` synchronizes that one across stages instead.

        ``attrs=None`` is a compatibility entry, kept only for engines and
        overrides that still call this with two arguments. It uses the legacy
        scope: all parameters in layer.transformer_layer with the corresponding
        parameters from src_layer, matched by name and shape. This makes both
        layers share the same parameter memory. Asserts that all parameters are
        successfully aliased.

        Args:
            dest_layer: Destination layer whose shared parameters will be replaced.
            src_layer: Source layer providing the shared parameters.
            attrs: ``shared_weight_attr`` names of the destination descriptor.
        """
        if attrs is not None:
            self._alias_shared_layer_by_attrs(dest_layer, src_layer, attrs)
            return

        source_params = dict(src_layer.named_parameters())

        dest_module = dest_layer.transformer_layer
        dest_named_params = list(dest_module.named_parameters())
        aliased_count = 0
        failures = []
        for param_name, dest_param in dest_named_params:
            source_param = source_params.get(param_name)
            if source_param is None:
                failures.append(
                    ("transformer_layer", param_name, "name_missing")
                )
                continue
            if tuple(source_param.shape) != tuple(dest_param.shape):
                failures.append(
                    ("transformer_layer", param_name, "shape_mismatch")
                )
                continue

            _write_aliased_param(dest_module, param_name, source_param)
            aliased_count += 1

        total_params = len(dest_named_params)
        assert total_params == aliased_count, _format_alias_failures(
            dest_layer,
            src_layer,
            aliased_count,
            failures,
            "transformer_layer",
        )

    def _alias_shared_layer_by_attrs(self, dest_layer, src_layer, attrs):
        """Alias every parameter the destination declares through ``attrs``.

        The attribute decides the scope on both sides, so the names are in the
        same namespace whatever the layers are. The destination parameter is
        located by identity in the layer's own tree, which keeps the write
        independent of how deep the attribute's names start.
        """
        if isinstance(attrs, str):
            attrs = [attrs]
        # Aliasing one attribute twice would look up parameters the first pass
        # already replaced and report them as missing.
        attrs = list(dict.fromkeys(attrs))

        full_name_of = {
            id(param): name for name, param in dest_layer.named_parameters()
        }
        # Two attributes may reach the same destination parameter (one returns
        # a Tensor, another returns named_parameters() that contains it). Once
        # the first one replaced it, the destination slot holds that attribute's
        # source parameter, so the second one enumerates the source parameter
        # and can no longer find it in the layer tree. Remember which source
        # parameters were written: the same source again is idempotent, a
        # different one is a conflict.
        written_sources = {}
        aliased = 0
        failures = []
        for attr in attrs:
            src_obj = getattr(src_layer, attr, None)
            if src_obj is None:
                # The source does not carry this attribute: shared_comm keeps it
                # in sync across stages instead of the alias.
                continue
            dst_obj = getattr(dest_layer, attr, None)
            if dst_obj is None:
                raise AttributeError(
                    f"{dest_layer} declares shared attribute '{attr}' in "
                    f"shared_weight_attr but does not have it, while "
                    f"{src_layer} does. The first shared instance raises the "
                    f"same error, so the alias must not skip it silently."
                )
            source_params = (
                {attr: src_obj}
                if isinstance(src_obj, paddle.Tensor)
                else dict(src_obj)
            )
            dest_named = (
                [(attr, dst_obj)]
                if isinstance(dst_obj, paddle.Tensor)
                else list(dst_obj)
            )
            for param_name, dest_param in dest_named:
                source_param = source_params.get(param_name)
                if id(dest_param) in written_sources:
                    if written_sources[id(dest_param)] is not source_param:
                        failures.append((attr, param_name, "already_aliased"))
                    continue
                if source_param is None:
                    failures.append((attr, param_name, "name_missing"))
                    continue
                if tuple(source_param.shape) != tuple(dest_param.shape):
                    failures.append((attr, param_name, "shape_mismatch"))
                    continue
                full_name = full_name_of.get(id(dest_param))
                if full_name is None:
                    failures.append((attr, param_name, "not_in_layer_tree"))
                    continue
                _write_aliased_param(dest_layer, full_name, source_param)
                written_sources[id(source_param)] = source_param
                aliased += 1

        if failures:
            raise RuntimeError(
                _format_alias_failures(
                    dest_layer, src_layer, aliased, failures, attrs
                )
            )

    def _build_layer_impl(self, start, end):
        if self._num_virtual_pipeline_stages > 1 or self._use_dualpipev:
            # For interleave or dualpipev scheduler, all layers relating with one model chunk will be saved in PipelineLayerChunk
            run_function = PipelineLayerChunk()
        else:
            # For 1f1b scheduler, just use run_function list
            run_function = self.run_function

        self.groupable_layers = []

        def flush_into_run_function():
            if len(self.groupable_layers) > 0:
                logger.info(
                    f"flush {len(self.groupable_layers)} of layers into run_function"
                )
                if self.use_cudagraph:
                    pipeline_sublayer = PipelineSublayers(
                        self.groupable_layers.copy()
                    )
                    pipeline_sublayer = CUDAGraphedLayer(pipeline_sublayer)
                    run_function.append(pipeline_sublayer)
                else:
                    run_function.extend(self.groupable_layers)
                self.groupable_layers = []

        for index, layer in enumerate(self._layers_desc[start:end]):
            layer_index = start + index

            # NOTE(shenliang03): need set different seeds for pipeline parameters initialization.
            # Since the parameters of model_parallel are controlled by its own RNG_STATE_TRACKER,
            # only non-mp parameters in pp are controlled here.
            # With seg_padding, `layer_index` is a UNIT index; the seed base
            # uses the corresponding SLOT position so that every real layer
            # is initialized exactly as in a layers list that materializes
            # the empty layers. Without seg_padding, slot == unit and the
            # behavior is unchanged.
            seed_index = (
                self._slot_layout.slot_of_unit(layer_index)
                if self._slot_layout is not None
                else layer_index
            )
            paddle.seed(self._base_seed + seed_index)

            # Sublayer name: always the UNIT index, so padding slots never
            # take part in registration names or state_dict keys.
            layer_name = str(layer_index)

            if isinstance(layer, nn.Layer):
                self.groupable_layers.append(layer)
                if (
                    self._num_virtual_pipeline_stages == 1
                    and not self._use_dualpipev
                ):
                    # Only add sublayer for 1f1b scheduler,
                    # for interleave, PipelineLayerChunk will do this
                    self.add_sublayer(layer_name, layer)
            elif isinstance(layer, SharedLayerDesc):
                assert not self._use_dualpipev, (
                    "dualpipev scheduler does not support SharedLayerDesc yet"
                )
                flush_into_run_function()
                if layer.shared_submodule_weight_only:
                    instance = layer.build_layer()
                    if layer.layer_name not in self.shared_layers:
                        self.shared_layers[layer.layer_name] = instance
                        for weight_attr in layer.shared_weight_attr:
                            obj = getattr(instance, weight_attr)
                            if isinstance(obj, paddle.Tensor):
                                obj.is_firstly_shared = True
                            else:
                                for _, param in obj:
                                    param.is_firstly_shared = True
                    else:
                        # when vpp is enabled, layer instance will be registered
                        # by `run_function.append(instance)` as a sublayer of PipelineLayerChunk
                        if self._num_virtual_pipeline_stages == 1:
                            self.add_sublayer(str(layer_index), instance)
                        self._alias_shared_layer(
                            instance,
                            self.shared_layers[layer.layer_name],
                            layer.shared_weight_attr,
                        )
                    run_function.append(instance)
                else:
                    if layer.layer_name not in self.shared_layers:
                        self.shared_layers[layer.layer_name] = (
                            layer.build_layer()
                        )
                        for weight_attr in layer.shared_weight_attr:
                            obj = getattr(
                                self.shared_layers[layer.layer_name],
                                weight_attr,
                            )
                            if isinstance(obj, paddle.Tensor):
                                obj.is_firstly_shared = True
                            else:
                                for _, param in obj:
                                    param.is_firstly_shared = True

                    if layer.forward_func is None:
                        run_function.append(
                            self.shared_layers[layer.layer_name]
                        )
                    else:
                        run_function.append(
                            partial(
                                layer.forward_func,
                                self.shared_layers[layer.layer_name],
                            )
                        )
                        # Note: the PipelineLayerChunk won't add the partial function to the sub layer,
                        # will introduce error when calling chunk.parameters(). Have to manually add
                        # this layer to the chunk's sub layer.
                        if self._num_virtual_pipeline_stages > 1:
                            run_function.add_sublayer(
                                layer.layer_name,
                                self.shared_layers[layer.layer_name],
                            )
            elif isinstance(layer, LocalSharedLayerDesc):
                assert self._use_dualpipev, (
                    "Only dualpipev is supported to use LocalSharedLayerDesc yet"
                )
                flush_into_run_function()

                if layer.layer_name not in self.local_shared_layers:
                    layer_impl = layer.build_layer()
                    self.local_shared_layers[layer.layer_name] = layer_impl
                    self.local_shared_weight_attrs[layer.layer_name] = (
                        layer.shared_weight_attr
                    )
                else:
                    ref_layer_impl = self.local_shared_layers[layer.layer_name]
                    weight_attrs = self.local_shared_weight_attrs[
                        layer.layer_name
                    ]
                    weight_params = []
                    for attr in weight_attrs:
                        assert hasattr(ref_layer_impl, attr), (
                            f"The shared parameter {attr} is not in {layer.layer_name}."
                        )
                        param = getattr(ref_layer_impl, attr)
                        weight_params.append(param)
                    layer_impl = layer.build_layer(
                        **dict(zip(weight_attrs, weight_params))
                    )

                if layer.forward_func is None:
                    run_function.append(layer_impl)
                else:
                    run_function.append(
                        partial(
                            layer.forward_func,
                            layer_impl,
                        )
                    )

            elif isinstance(layer, LayerDesc):
                model = layer.build_layer()
                self.groupable_layers.append(model)
                if (
                    self._num_virtual_pipeline_stages == 1
                    and not self._use_dualpipev
                ):
                    # Only add sublayer for 1f1b scheduler,
                    # for interleave, PipelineLayerChunk will do this
                    self.add_sublayer(str(layer_index), model)
            else:
                flush_into_run_function()
                run_function.append(layer)

        flush_into_run_function()
        return run_function

    def build_schedule_nodes(self, start, end):
        run_function = self.run_function
        # An empty (padding-only) chunk keeps the overlap scheduler running by
        # yielding one identity schedule node, matching the behavior of the
        # materialized EmptyLayer it replaces.
        if not run_function[start:end]:
            return ScheduleChunk(
                nodes=[ScheduleNode(lambda x: x, name="EmptyChunk")]
            )

        def check_overlap_schedule_mode():
            overlap_schedule_mode = False
            for layer in run_function[start:end]:
                if hasattr(layer, "build_schedule_node"):
                    overlap_schedule_mode = True
                    break
            for layer in run_function[start:end]:
                assert not (
                    overlap_schedule_mode
                    and not hasattr(layer, "build_schedule_node")
                )
            return overlap_schedule_mode

        assert check_overlap_schedule_mode()
        nodes = []
        for layer in run_function[start:end]:
            nodes.append(layer.build_schedule_node())
        schedule_chunk = ScheduleChunk(nodes=nodes)
        return schedule_chunk

    def forward_function(self, start, end):
        run_function = self.run_function

        def execute_func(*x):
            if len(x) == 1:
                x = x[0]
            for idx, layer in enumerate(run_function[start:end]):
                x = layer(x)
            return x

        return execute_func

    def update_run_function(self, chunk_id):
        if chunk_id is not None:
            assert isinstance(chunk_id, int), "chunk_id should be an int"
            assert (
                self._num_virtual_pipeline_stages > 1 or self._use_dualpipev
            ), "chunk_id is only valid when using virtual pipeline stage"
            assert chunk_id < len(self._model_chunks), (
                f"The virtual pipeline only has {len(self._model_chunks)} chunks, "
                f"but received chunk_id {chunk_id}."
            )
            # Get the target model chunk.
            model_chunk = self._model_chunks[chunk_id]
            # Update the self.run_function to the target run functions.
            # Runs for 1f1b and interleave are similar, just handle all functions in self.run_function.
            # The only different is that, for 1f1b, self.run_function has already been inited during build_layer.
            # But for interleave, self.run_function will keep updating to the target functions at every run.
            self.run_function = model_chunk.get_run_function()

    def get_schedule_chunk(self, chunk_id):
        """
        Get the schedule chunk for the specified chunk_id and build schedule nodes.

        This method is used in pipeline parallel to retrieve the model chunk
        (run_function) corresponding to the chunk_id and build schedule nodes for that chunk.

        Args:
            chunk_id (int): The ID of the virtual pipeline chunk to retrieve

        Returns:
            list: The built schedule nodes list

        Raises:
            AssertionError: If recompute_interval is not 0, as overlap schedule
                mode requires recompute_interval to be 0
        """
        self.update_run_function(chunk_id)

        assert self._recompute_interval == 0, (
            "overlap_schedule_mode requires recompute_interval==0."
        )
        return self.build_schedule_nodes(0, len(self.run_function))

    def forward(self, input, chunk_id=None):
        self.update_run_function(chunk_id)

        if self._recompute_interval == 0:
            input = self.forward_function(0, len(self.run_function))(input)
        else:
            num_layers = len(self.run_function)
            for start_idx in range(0, num_layers, self._recompute_interval):
                end_idx = min(start_idx + self._recompute_interval, num_layers)
                funcs = self.run_function[start_idx:end_idx]

                if not isinstance(input, tuple):
                    input = (input,)

                if self._need_recompute(funcs, input):
                    input = recompute_hybrid(
                        self.recompute_ctx,
                        self.forward_function(start_idx, end_idx),
                        *input,
                    )
                else:
                    input = self.forward_function(start_idx, end_idx)(*input)

        return input

    def _need_recompute(self, funcs, inputs):
        if not any(
            not input_.stop_gradient
            for input_ in inputs
            if isinstance(input_, paddle.Tensor)
        ):
            return False

        params = [f.parameters() for f in funcs if isinstance(f, nn.Layer)]
        return any(len(list(p)) > 0 for p in params)

    def save_state_dict(self, path):
        if self._slot_layout is not None:
            # layer_NN numbering follows the materialized-empty-layer layout.
            raise ValueError(
                "save_state_dict does not support seg_padding; use "
                "state_dict() with the pipeline name mapping instead"
            )
        if self._topo.get_coord(self.global_rank).data != 0:
            return

        def _offset_dirname(ckpt_dir, local_layer_idx, local_chunk_id=None):
            if self._num_virtual_pipeline_stages == 1:
                pos_offset = self._start_pos
            else:
                assert hasattr(self, '_start_poss')
                assert local_chunk_id < len(self._start_poss)
                pos_offset = self._start_poss[local_chunk_id]
            idx = local_layer_idx + pos_offset
            model_rank = self._topo.get_coord(self.global_rank).model
            rank_message = "-tensor_" + f"{model_rank:0>2d}"
            virtual_pipeline_stage_message = ""
            if self._num_virtual_pipeline_stages > 1:
                # add virtual pipeline info to the save path
                assert local_chunk_id is not None
                virtual_pipeline_stage_message = (
                    f"-virtual_pp_stage_{local_chunk_id:0>2d}"
                )
            layer_save_path = os.path.join(ckpt_dir, f'layer_{idx:0>2d}')
            layer_save_path = (
                layer_save_path
                + virtual_pipeline_stage_message
                + rank_message
                + '-model_states.pdparams'
            )
            return layer_save_path

        def _save_model(run_functions, local_chunk_id=None):
            for idx, layer in enumerate(run_functions):
                model_save_path = _offset_dirname(path, idx, local_chunk_id)
                if not hasattr(layer, 'state_dict'):
                    continue
                paddle.save(layer.state_dict(), model_save_path)

        os.makedirs(path, exist_ok=True)
        if self._num_virtual_pipeline_stages > 1:
            logger.info("save model state for virtual pipeline stage...")
            for chunk_id in range(len(self._model_chunks)):
                run_function = self._model_chunks[chunk_id].get_run_function()
                _save_model(run_function, chunk_id)
        else:
            _save_model(self.run_function)

        logger.info("save model state successfully...")

    def set_state_dir(self, path):
        assert os.path.exists(path), f"{path} not found, please check the path"
        if self._slot_layout is not None:
            raise ValueError(
                "set_state_dir does not support seg_padding; use "
                "set_state_dict() with the pipeline name mapping instead"
            )

        def _load_model(run_functions, local_chunk_id=None):
            for idx, layer in enumerate(run_functions):
                if not hasattr(layer, 'set_state_dict'):
                    continue
                if self._num_virtual_pipeline_stages == 1:
                    pos_offset = self._start_pos
                else:
                    assert hasattr(self, '_start_poss')
                    assert local_chunk_id < len(self._start_poss)
                    pos_offset = self._start_poss[local_chunk_id]
                layer_idx = idx + pos_offset
                layer_save_path = os.path.join(path, f'layer_{layer_idx:0>2d}')
                if self._num_virtual_pipeline_stages > 1:
                    # add virtual pipeline info to the path
                    assert local_chunk_id is not None
                    layer_save_path = (
                        layer_save_path
                        + f"-virtual_pp_stage_{local_chunk_id:0>2d}"
                    )
                model_files = glob.glob(
                    layer_save_path + "*model_states.pdparams"
                )
                model_files.sort()
                mp_rank = self._topo.get_coord(self.global_rank).model
                mp_world_size = self._topo.get_dim('model')
                num_files = len(model_files)

                load_param_path = model_files[
                    mp_rank * num_files // mp_world_size
                ]
                model_state_dict = paddle.load(load_param_path)
                layer.set_state_dict(model_state_dict)

        if self._num_virtual_pipeline_stages > 1:
            logger.info("load model state for virtual pipeline stage...")
            for chunk_id in range(len(self._model_chunks)):
                run_function = self._model_chunks[chunk_id].get_run_function()
                _load_model(run_function, chunk_id)
        else:
            _load_model(self.run_function)

        self._synchronize_shared_weights()
        logger.info("load model state successfully...")
