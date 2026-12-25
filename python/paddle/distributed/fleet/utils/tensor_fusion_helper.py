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
import enum
import functools
import itertools
import math
import os
import weakref
from collections import OrderedDict

import numpy as np

import paddle
from paddle.base import unique_name
from paddle.base.framework import EagerParamBase
from paddle.framework import (
    _current_expected_place_,
    base as imperative_base,
    core,
)
from paddle.framework.recall_error import check_naninf
from paddle.utils import strtobool

from . import shared_param_window
from .log_util import logger


def _share_tensor_ipc_meta(tensor):
    if tensor is None:
        return None

    if paddle.is_compiled_with_xpu():
        return tensor.value().get_tensor()._share_xpu()

    if core.is_compiled_with_cuda() and not core.is_compiled_with_rocm():
        return tensor.value().get_tensor()._share_cuda()
    return None


class HOOK_ACTION:
    ALL_REDUCE = 0
    REDUCE = 1
    REDUCE_SCATTER = 2


alignment = {
    "gpu": 256,
    "npu": 256,
    "xpu": 256,
}

align = {
    paddle.float16: 2,
    paddle.bfloat16: 2,
    paddle.float32: 4,
}


__current_device_type__ = None


def get_current_device_type():
    global __current_device_type__
    if __current_device_type__ is None:
        if paddle.is_compiled_with_cuda():
            device_type = "gpu"
        elif paddle.is_compiled_with_xpu():
            device_type = "xpu"
        else:
            current_device = _current_expected_place_()
            try:
                device_type = current_device.get_device_type()
            except:
                device_type = "unknown"
        assert device_type in alignment.keys(), (
            f"tensor fusion helper now only support {alignment.keys()}, but got device {device_type} instead."
        )
        __current_device_type__ = device_type
    return __current_device_type__


def assign_group_by_size(parameters, group_size=128 * 1024 * 1024):
    # Keep any parameter whose own byte size already reaches group_size in its
    # own group so it is not appended into an unfinished small group before
    # closing, while letting surrounding small parameters continue packing
    # without fragmentation.
    is_standalone = [
        int(np.prod(p.shape)) * core.size_of_dtype(p.dtype) >= group_size
        for p in parameters
    ]

    group_indices = core.eager_assign_group_by_size(
        parameters, is_standalone, [group_size, group_size]
    )

    var_groups = OrderedDict()
    group_msg = []
    for group_idx, indices in enumerate(group_indices):
        total_numel = 0
        for index in indices:
            var_groups.setdefault(group_idx, []).append(parameters[index])
            total_numel += np.prod(parameters[index].shape)
        dtype = parameters[indices[0]].dtype
        nbytes = total_numel * core.size_of_dtype(dtype)
        msg = f"group_{group_idx}: {nbytes / 1024**2:.4f} MB, dtype: {dtype!s}"
        group_msg.append(msg)

    logger.info(f"Tensor Fusion Group Info:\n{group_msg}\n")
    return var_groups


def get_group_size(parameters, group_size=128 * 1024 * 1024):
    is_sparse_gradient = [False] * len(parameters)

    group_indices = core.eager_assign_group_by_size(
        parameters, is_sparse_gradient, [group_size, group_size]
    )

    opt_states_sizes = []
    for group_idx, indices in enumerate(group_indices):
        group_size = 0
        for index in indices:
            group_size += np.prod(parameters[index].shape)
        dtype = parameters[indices[0]].dtype
        bytes = group_size * core.size_of_dtype(dtype)
        param_size_G = bytes / 1024**3
        opt_states_size_G = param_size_G * 12 / core.size_of_dtype(dtype)
        opt_states_sizes.append(opt_states_size_G)

    return opt_states_sizes


def flatten_dense_tensors(
    parameters,
    use_main_grad=False,
    fuse_param=True,
    warp_buffer=False,
    release_grad=False,
):
    from paddle.distributed.fleet.meta_parallel.sharding.group_sharded_storage import (
        GradStorage,
        ParamStorage,
    )

    _buffer_size = 0
    _param2align = {}
    _param2offset = {}
    dtype = parameters[0].dtype

    for param in parameters:
        assert param.trainable, "param must be trainable..."
        size = np.prod(param.shape) * align[dtype]
        remaining = size % alignment[get_current_device_type()]
        ali = (
            0
            if remaining == 0
            else alignment[get_current_device_type()] - remaining
        )
        align_ = ali // align[dtype]
        _param2offset[param.name] = _buffer_size
        _buffer_size += np.prod(param.shape) + align_
        _param2align[param.name] = align_

    if release_grad:
        return None, _buffer_size, _param2offset

    if fuse_param:
        param_storage = ParamStorage(
            size=_buffer_size, dtype=dtype, device=get_current_device_type()
        )
        param_storage.add_rank_params(parameters, _param2align)

    # process gradient
    grad_dtype = paddle.float32 if use_main_grad else dtype
    grad_storage = GradStorage(
        size=_buffer_size,
        dtype=grad_dtype,
        device=get_current_device_type(),
        destination="0",
        param2align=_param2align,
    )

    for param in parameters:
        grad_storage.add_grad(param, _param2align[param.name])

    if warp_buffer:
        if fuse_param:
            param_storage.warp_buffer()
        grad_storage.warp_buffer()

    outputs = (grad_storage,)
    if fuse_param:
        if not use_main_grad:
            # param_storage --> grad_storage
            param_storage.buffer._copy_gradient_from(grad_storage.buffer)
        else:
            param_storage.buffer.main_grad = grad_storage.buffer
        param_storage.buffer.stop_gradient = False
        outputs = (param_storage, *outputs)

    if release_grad:
        outputs = (*outputs, _buffer_size, _param2offset)

    return outputs


def bw_hook_func(buffer, param):
    @paddle.autograd.no_grad()
    def fused_comm(*_):
        buffer.add_grad(param)

    return fused_comm


class ShardingGradView:
    def __init__(
        self,
        param,
        param_buffer,
        grad_buffer,
        index,
        padded_size,
        sharding_degree,
        rank,
        use_main_grad=False,
        release_grad=False,
    ):
        self._param = param
        self._param_buffer = param_buffer
        self._grad_buffer = grad_buffer
        self._index = index
        self._padded_size = padded_size
        self._sharding_degree = sharding_degree
        self._rank = rank
        self._use_main_grad = use_main_grad
        self._release_grad = release_grad
        shard_size = param_buffer._numel() // sharding_degree
        rank_begin = max(rank, 0) * shard_size
        rank_end = rank_begin + shard_size

        param_begin = max(self._index, rank_begin)
        param_end = min(self._index + self._padded_size, rank_end)
        self._param_begin = param_begin
        self._param_end = param_end
        self._rank_begin = rank_begin

        self._slice_grad = None

        if not self._release_grad:
            self._link_grad_to_buffer()

        # share param buffer
        self._share_param_buffer()

    def _get_padding(self):
        if self._param_begin < self._param_end and self._slice_grad is not None:
            padding_start = self._index + self._param._numel()
            padding_end = self._index + self._padded_size
            padding_start = max(self._param_begin, padding_start)
            padding_end = min(self._param_end, padding_end)

            if padding_start >= padding_end:
                return None

            padding = padding_end - padding_start
            grad_numel = self._slice_grad._numel()
            assert grad_numel >= padding, f"{grad_numel} vs {padding}"
            padding_grad = self._slice_grad._slice(
                grad_numel - padding, grad_numel
            )
            return padding_grad
        else:
            return None

    def _slice_grad_from_buffer(self):
        assert self._grad_buffer is not None
        if self._param_begin < self._param_end:
            self._slice_grad = self._grad_buffer._slice(
                self._param_begin, self._param_end
            )
        tmp_grad = self._grad_buffer._slice(
            self._index, self._index + self._param._numel()
        )
        return tmp_grad

    def _link_grad_to_buffer(self):
        tmp_grad = self._slice_grad_from_buffer()
        tmp_grad.get_tensor()._set_dims(self._param.shape)
        if not self._use_main_grad:
            self._param._copy_gradient_from(tmp_grad)
        else:
            self._param.main_grad = tmp_grad

    def _share_param_buffer(self):
        param_shape = self._param.shape
        stop_gradient = self._param.stop_gradient
        self._param.stop_gradient = True
        self._param.flatten_()
        paddle.assign(
            self._param,
            self._param_buffer._slice(
                self._index, self._index + self._param._numel()
            ),
        )
        self._param.get_tensor()._set_dims(param_shape)
        self._param.stop_gradient = stop_gradient
        self._param_buffer._slice(
            self._index, self._index + self._param._numel()
        )._share_buffer_to(self._param)

    def fill_slice_param(self, slice_param):
        slice_begin = self._param_begin
        slice_end = self._param_end
        if slice_param._is_initialized():
            assert self._param_buffer._is_shared_buffer_with(slice_param)
            assert len(slice_param.shape) == 1
            assert slice_param.shape[0] == (slice_end - slice_begin)
        slice_begin = self._param_begin
        slice_end = self._param_end
        slice_buffer = self._param_buffer._slice(slice_begin, slice_end)
        slice_buffer._share_buffer_to(slice_param)
        slice_param.get_tensor()._set_dims([slice_end - slice_begin])

    def assign_slice_grad(self, slice_param):
        assert self._param_buffer._is_shared_buffer_with(self._param)
        slice_grad = self._slice_grad
        if slice_grad is None:
            return
        self.fill_slice_param(slice_param)
        if hasattr(self._param, "main_grad"):
            if not hasattr(slice_param, "main_grad"):
                slice_param.main_grad = slice_grad
            else:
                assert slice_param.main_grad is slice_grad
        elif slice_grad is not None:
            if slice_param.grad is None:
                slice_param._copy_gradient_from(slice_grad)
            else:
                assert slice_param.grad._is_shared_buffer_with(slice_grad)

    def _clear_param_buffer(self):
        self._param._clear_to_zero_allocation()
        self._param_buffer._clear_to_zero_allocation()

    def _reset_param_buffer(self, new_param_storage):
        new_param_storage._share_buffer_to(self._param_buffer)
        param_shape = self._param.shape
        self._param_buffer._slice(
            self._index, self._index + self._param._numel()
        )._share_buffer_to(self._param)
        self._param.get_tensor()._set_dims(param_shape)

    def _clear_grad_buffer(self):
        if self._slice_grad is not None:
            self._slice_grad._clear_dataptr()
            self._slice_grad = None

        if self._grad_buffer is not None:
            self._grad_buffer._clear_dataptr()
            self._grad_buffer = None

    def _reset_grad_buffer(self, slice_grad_buffer):
        self._clear_grad_buffer()
        self._grad_buffer = slice_grad_buffer
        if self._param_begin < self._param_end:
            self._slice_grad = self._grad_buffer._slice(
                self._param_begin - self._rank_begin,
                self._param_end - self._rank_begin,
            )

    @property
    def has_effective_slice_param(self):
        return self._param_begin < self._param_end


def build_reduce_scatter_buffer(
    parameters,
    sharding_degree,
    rank,
    use_main_grad=False,
    release_grad=False,
    init_slice_param=False,
    slice_params={},
):
    total_buffer_size = 0
    param2index = {}
    dtype = parameters[0].dtype

    def get_padded_size(param):
        size = np.prod(param.shape)
        align_size = alignment[get_current_device_type()] // align[dtype]
        align_size = align_size * sharding_degree
        padded_size = ((size + align_size - 1) // align_size) * align_size
        return padded_size

    for param in parameters:
        assert param.trainable, "param must be trainable..."
        param2index[param.name] = total_buffer_size
        total_buffer_size += get_padded_size(param)

    grad_dtype = paddle.float32 if use_main_grad else dtype

    param_buffer = paddle.zeros(shape=[total_buffer_size], dtype=dtype)
    param_buffer_ipc_meta = None
    grad_buffer = (
        paddle.zeros(shape=[total_buffer_size], dtype=grad_dtype)
        if not release_grad
        else None
    )

    sharding_grad_view = {}
    for param in parameters:
        padded_size = get_padded_size(param)
        grad_view = ShardingGradView(
            param,
            param_buffer,
            grad_buffer,
            param2index[param.name],
            padded_size,
            sharding_degree,
            rank,
            use_main_grad,
            release_grad,
        )
        if init_slice_param and grad_view.has_effective_slice_param:
            assert param.name in slice_params
            grad_view.fill_slice_param(slice_params[param.name])
        # hack main_grad
        sharding_grad_view[param.name] = grad_view
    return (
        sharding_grad_view,
        total_buffer_size,
        param_buffer,
        grad_buffer,
        param_buffer_ipc_meta,
    )


def get_grad_address(param, use_main_grad):
    addr = None
    if use_main_grad:
        if param.main_grad is not None:
            addr = param.main_grad.data_ptr()
    else:
        if (param.grad is not None) and param.grad._is_initialized():
            addr = param.grad.data_ptr()
    return addr


class FusedCommBuffer:
    class Status(enum.Enum):
        """Status of this bucket, Only useful when param allgather overlap is enabled"""

        # Parameters are sharded between processes
        SHARDED = enum.auto()
        # Asynchronous communication is in progress
        SYNCING = enum.auto()
        # Parameters are ready to use
        READY = enum.auto()

    def __init__(
        self,
        id,
        params,
        comm_group,
        acc_steps=1,
        act=None,
        dst=-1,
        use_main_grad=None,
        fuse_param=False,
        scale_after_comm=True,
        release_grads=False,
        use_reduce_avg=False,
        free_grads_in_comm=False,
        init_slice_param=False,
        slice_params={},
    ):
        self._id = id
        self._params = params
        self._acc_steps = acc_steps
        self._comm_group = comm_group
        self._scale_after_comm = scale_after_comm
        self._fuse_param = fuse_param
        self._release_grads = release_grads
        self._use_reduce_avg = use_reduce_avg
        self._free_grads_in_comm = free_grads_in_comm
        self._log_message_printed = False

        self.status = FusedCommBuffer.Status.READY
        self.sync_param_task = None

        if self._free_grads_in_comm:
            assert acc_steps == 1, (
                f"No need to use free_grads_in_comm when acc_steps `{acc_steps}` != 1"
            )
            assert act == HOOK_ACTION.REDUCE_SCATTER, (
                "Currently, only support reduce_scatter"
            )
            assert release_grads, "Currently, only support release_grads"

        assert not (self._fuse_param and self._release_grads), (
            "It's not supported when using fuse_param and release_grad at the same time."
        )

        self.use_main_grad = (
            use_main_grad
            if use_main_grad is not None
            else hasattr(self._params[0], "main_grad")
        )

        self._task = None
        self._dtype = (
            paddle.float32 if self.use_main_grad else self._params[0].dtype
        )
        self._params_step_dict = {}
        self._params_checked_in = 0
        self._grads_to_addr = {}

        self._param_buffer_meta_tensor = None
        self._param_buffer_ipc_meta = None
        self._param_buffer_ipc_meta_ptr = None

        self._act = act
        if self._act == HOOK_ACTION.ALL_REDUCE:
            assert dst == -1
        elif self._act == HOOK_ACTION.REDUCE_SCATTER:
            assert dst == -1
        elif self._act == HOOK_ACTION.REDUCE:
            assert dst != -1
        else:
            raise ValueError(
                "The act should be allreduce for dp or reduce for sharding."
            )
        self._dst = dst

        self._init_step_dict()
        if self._act != HOOK_ACTION.REDUCE_SCATTER:
            if self._fuse_param:
                self.param_storage, self.grad_storage = flatten_dense_tensors(
                    self._params,
                    use_main_grad=use_main_grad,
                    fuse_param=True,
                    warp_buffer=True,
                )
                self.param_storage = self.param_storage.buffer
                self.grad_storage = self.grad_storage.buffer
            elif self._release_grads:
                self.param_storage = None
                (
                    grad_storage,
                    self.buffer_size,
                    self.param2offset,
                ) = flatten_dense_tensors(
                    self._params,
                    use_main_grad=self.use_main_grad,
                    fuse_param=False,
                    warp_buffer=False,
                    release_grad=True,
                )
                self.grad_storage = (
                    None if grad_storage is None else grad_storage.buffer
                )
            else:
                self.param_storage = None
                self.grad_storage = flatten_dense_tensors(
                    self._params,
                    use_main_grad=self.use_main_grad,
                    fuse_param=False,
                    warp_buffer=False,
                )[0].buffer
        else:
            assert not self._fuse_param, "not supported"
            (
                self._sharding_param_grad_view,
                self.buffer_size,
                self.param_storage,
                self.grad_storage,
                _,
            ) = build_reduce_scatter_buffer(
                self._params,
                self._comm_group.nranks,
                self._comm_group.rank,
                use_main_grad=self.use_main_grad,
                release_grad=self._release_grads,
                init_slice_param=init_slice_param,
                slice_params=slice_params,
            )
            # hack, for parameter sync in dygraph sharding optimizer after step
            self._params[0].comm_buffer_ref = weakref.ref(self)
            self._param_buffer_meta_tensor = self.param_storage
        if not self._release_grads:
            self._record_addr()

        # GinGradCommScheduler that owns this bucket (gin_overlap), set by
        # build_grad_comm_scheduler; None for the collective path.
        self._gin_scheduler = None
        self._gin_reported = False
        # Extra post-reduce gradient scaling configured via
        # sharding_opt.set_extra_grad_scale(param_scales):
        # - _gin_extra_grad_scale: float folded into GIN FINAL_SUM, or None when
        #   not handled in FINAL_SUM (bucket_ready treats None as 1.0).
        # - _post_extra_grad_scale: scalar applied in apply_extra_grad_scale()
        #   for uniform fallback (non-GIN) buckets.
        # - _post_extra_param_scales: list of (param, scale) applied in
        #   apply_extra_grad_scale() for mixed-scale buckets (GIN or fallback).
        self._gin_extra_grad_scale = None
        self._post_extra_grad_scale = None
        self._post_extra_param_scales = None

    def _refresh_param_buffer_ipc_meta(self):
        meta_tensor = self._param_buffer_meta_tensor
        if meta_tensor is None:
            return None
        buffer_ptr = meta_tensor.data_ptr()
        if (
            getattr(self, "_param_buffer_ipc_meta", None) is None
            or getattr(self, "_param_buffer_ipc_meta_ptr", None) != buffer_ptr
        ):
            self._param_buffer_ipc_meta = _share_tensor_ipc_meta(meta_tensor)
            self._param_buffer_ipc_meta_ptr = buffer_ptr
        return self._param_buffer_ipc_meta

    @property
    def param_buffer_ipc_meta(self):
        return self._refresh_param_buffer_ipc_meta()

    def _record_addr(self):
        for param in self._params:
            self._grads_to_addr[param.name] = get_grad_address(
                param, self.use_main_grad
            )

    def _clear_param_storage(self):
        self._param_buffer_ipc_meta = None
        self._param_buffer_ipc_meta_ptr = None
        self.param_storage._clear_to_zero_allocation()
        for param in self._params:
            self._sharding_param_grad_view[param.name]._clear_param_buffer()

    def _reset_param_storage(self):
        new_param_storage = paddle.empty_like(self.param_storage)
        new_param_storage._share_buffer_to(self.param_storage)
        for param in self._params:
            grad_view = self._sharding_param_grad_view[param.name]
            grad_view._reset_param_buffer(new_param_storage)
        self._param_buffer_ipc_meta = None
        self._param_buffer_ipc_meta_ptr = None

    def _clear_grad_storage(self):
        self.grad_storage._clear_dataptr()
        self.grad_storage = None
        if self._act == HOOK_ACTION.REDUCE_SCATTER:
            for param in self._params:
                self._sharding_param_grad_view[param.name]._clear_grad_buffer()

    def _reset_grad_storage(self, slice_grad_buffer):
        self._clear_grad_storage()
        for param in self._params:
            self._sharding_param_grad_view[param.name]._reset_grad_buffer(
                slice_grad_buffer
            )
        self.grad_storage = slice_grad_buffer

    def _init_step_dict(self):
        for p in self._params:
            self._params_step_dict[p.name] = 0

    def _copy_grad_to_buffer(self, param):
        if self._params_step_dict[param.name] > 0:
            return

        if self.grad_storage is None:
            assert self._params_step_dict[param.name] == 0

            self.grad_storage = paddle.zeros(
                [self.buffer_size], dtype=self._dtype
            )

        if self._act == HOOK_ACTION.REDUCE_SCATTER:
            self._sharding_param_grad_view[
                param.name
            ]._grad_buffer = self.grad_storage
            tmp_var = self._sharding_param_grad_view[
                param.name
            ]._slice_grad_from_buffer()
        else:
            grad_end = self.param2offset[param.name] + np.prod(param.shape)
            assert grad_end <= self.buffer_size
            tmp_var = self.grad_storage._slice(
                self.param2offset[param.name], grad_end
            )

        grad_var = param.main_grad if self.use_main_grad else param.grad
        grad_shape = param.shape

        if grad_var is not None:
            grad_shape = grad_var.shape
            grad_var.stop_gradient = True
            grad_var.flatten_()
            tmp_var.add_(grad_var)
            grad_var._clear()

        tmp_var.get_tensor()._set_dims(grad_shape)
        if self.use_main_grad:
            if not self._free_grads_in_comm:
                param.main_grad = tmp_var
                param.main_grad.name = "main_grad@" + param.name
        else:
            if not self._free_grads_in_comm:
                param._copy_gradient_from(tmp_var)

        # record address for the following `acc_steps - 1` steps.
        self._grads_to_addr[param.name] = get_grad_address(
            param, self.use_main_grad
        )

    def _reset_params_checked_in(self):
        self._task = None
        self._init_step_dict()
        self._params_checked_in = 0

    @property
    def _all_params_checked_in(self):
        return (
            len(self._params) == self._params_checked_in
            and len(self._params_step_dict) == 0
        )

    def add_grad(self, param, use_comm=True):
        # A parameter that several independent backward graphs execute (a
        # replayed pass of the looped decoder, mtp_share, ...) calls this once
        # per graph, but only the last graph's gradient holds every
        # contribution. While another graph's backward region is open for this
        # parameter, skip the bookkeeping (no check-in, no communication); the
        # last call of the step does it. Outside a window nothing changes.
        if shared_param_window.active_for(param.name):
            return

        assert param.name in self._params_step_dict

        if not self._release_grads or self._params_step_dict[param.name] > 0:
            current_ptr = get_grad_address(param, self.use_main_grad)
            if self._grads_to_addr[param.name] != current_ptr:
                error_message = f"The address of the grad/main_grad of param {param.name} has been changed during training, which is not allowed for dp/sharding overlap with pp. This may be caused by some non-inplace operations on the grad/main_grad. Here are some examples: 1. The grad/main_grad of the param is changed by other operations, such as: clear_grad; 2. Using non-inplace operations on the grad/main_grad, such as: add, sub, mul, div, etc."
                logger.error(error_message)
                raise ValueError(error_message)
        else:
            # When release_grads is enabled, fusing of gradients only happen
            # in the 0-th gradient accumulation step, and remain unchanged for
            # the following `acc_steps - 1` steps.
            self._copy_grad_to_buffer(param)

        self._params_step_dict[param.name] += 1

        if self._params_step_dict[param.name] == self._acc_steps:
            self._params_checked_in += 1
            self._params_step_dict.pop(param.name)

        if self._all_params_checked_in and use_comm:
            self.comm_grads()

    @imperative_base.no_grad
    def assign_slice_grad(self, param, slice_param):
        assert self._act == HOOK_ACTION.REDUCE_SCATTER
        assert param.name in self._sharding_param_grad_view
        grad_view = self._sharding_param_grad_view[param.name]
        grad_view.assign_slice_grad(slice_param)

    @imperative_base.no_grad
    def sync_params(self, sync=True, param2task={}):
        if not self.need_reduce_scale_sync():
            return
        assert self._act == HOOK_ACTION.REDUCE_SCATTER
        full_buffer = self.param_storage
        group = self._comm_group
        shard_size = full_buffer._numel() // group.nranks

        begin = shard_size * max(group.rank, 0)
        end = begin + shard_size
        slice_buffer = full_buffer._slice(begin, end)
        if group.nranks == 1:
            return
        from paddle.distributed.fleet.meta_optimizers.sharding_event_hook import (
            get_sharding_event_hook,
        )

        hook = get_sharding_event_hook()
        nbytes = (
            full_buffer._numel() * full_buffer.element_size()
            if hook.enabled
            else 0
        )
        with hook.sync_1d_allgather(nbytes=nbytes):
            if sync:
                # default sync_op is False, so we need to wait here.
                # this will call distributed_py.cc in paddle. In distributed_py.cc, there defines two all gather function, their parameters are different.
                group.process_group.all_gather(slice_buffer, full_buffer).wait()
            else:
                # default sync_op is False, so we don't need to to set sync_op = false here.
                task = group.process_group.all_gather(slice_buffer, full_buffer)

                self.sync_param_task = task
                for param in self.params:
                    assert param.name not in param2task
                    param2task[param.name] = task

    @property
    def params(self):
        return self._params

    @imperative_base.no_grad
    def comm_grads(self):
        assert self._all_params_checked_in, (
            "Not all params checked in."
            f"Parameter number: {len(self._params)}, Check-in number: {self._params_checked_in}"
        )
        self._comm_grads()

    def need_reduce_scale_sync(self):
        stop_gradient_values = [param.stop_gradient for param in self.params]
        if all(stop_gradient_values):
            return False
        else:
            if any(stop_gradient_values) and not self._log_message_printed:
                logger.info(
                    "There is at least one parameter whose stop_gradient attribute is True"
                )
            self._log_message_printed = True
            return True

    @imperative_base.no_grad
    def _comm_grads(self):
        if not self.need_reduce_scale_sync():
            return

        reduce_op = (
            paddle.distributed.ReduceOp.AVG
            if self._use_reduce_avg
            else paddle.distributed.ReduceOp.SUM
        )
        # A bucket owned by the gin_overlap scheduler is reported to it
        # instead of calling a collective (once per step).
        if self._gin_scheduler is not None:
            from paddle.distributed.communication.gin_overlap.grad_comm_scheduler import (
                bucket_ready,
            )

            bucket_ready(self, reduce_op)
            return
        # scale will be skipped when reduce_avg comm operation is enabled.
        if not self._scale_after_comm and not self._use_reduce_avg:
            scale_factor = 1.0 / self._comm_group.nranks
            self.grad_storage.scale_(scale_factor)

        need_check = strtobool(os.getenv('FLAGS_pp_check_naninf', '0'))
        if need_check:
            err_msg = check_naninf(self.grad_storage)
            if err_msg is not None:
                raise ValueError(
                    f"{err_msg}. Tensor contains inf or nan values at rank {paddle.distributed.get_rank()} before gradient communication"
                )

        if self._act == HOOK_ACTION.ALL_REDUCE:
            task = paddle.distributed.all_reduce(
                self.grad_storage,
                op=reduce_op,
                group=self._comm_group,
                sync_op=False,
            )

        elif self._act == HOOK_ACTION.REDUCE:
            task = paddle.distributed.reduce(
                self.grad_storage,
                dst=self._dst,
                op=reduce_op,
                group=self._comm_group,
                sync_op=False,
            )

        elif self._act == HOOK_ACTION.REDUCE_SCATTER:
            # In align mode, we scale the grad in advance, so we need a SUM head
            if paddle.distributed.in_auto_parallel_align_mode():
                reduce_op = paddle.distributed.ReduceOp.SUM
            shard_size = self.grad_storage._numel() // self._comm_group.nranks
            begin = shard_size * max(self._comm_group.rank, 0)
            end = begin + shard_size
            reduce_scattered = (
                paddle.empty_like(self.grad_storage._slice(begin, end))
                if self._free_grads_in_comm
                else self.grad_storage._slice(begin, end)
            )
            # Deterministic reduce-scatter (opt-in via env ``HB_DET_RS``): accumulate
            # each rank's contribution to the fused gradient in a fixed rank order
            # (0..nranks-1) instead of relying on NCCL reduce_scatter's unspecified
            # cross-rank reduction order. This makes the fused gradient bit-reproducible
            # across runs whose fusion-buffer layout differs (e.g. a model that carries
            # extra parameter groups vs one that does not), at a small perf/memory cost.
            # Only engaged for a real multi-rank group.
            deterministic_rs = bool(
                os.getenv("HB_DET_RS")
                and self._comm_group is not None
                and self._comm_group.nranks > 1
                and self._comm_group.is_member()
            )
            if deterministic_rs:
                # ``alltoall_single`` brings back only this rank's shard slice from every
                # rank (output sized as the full buffer, viewed as nranks shards), then we
                # sum them in fixed rank order. Peak memory ~1x buffer, versus nranks x
                # buffer for an all_gather of the whole buffer.
                nranks = self._comm_group.nranks
                exchanged = paddle.empty_like(self.grad_storage)
                paddle.distributed.alltoall_single(
                    exchanged,
                    self.grad_storage,
                    group=self._comm_group,
                    sync_op=True,
                )
                parts = exchanged.reshape([nranks, shard_size])
                acc = parts[0].clone()
                for i in range(1, nranks):
                    acc = acc + parts[i]
                if reduce_op == paddle.distributed.ReduceOp.AVG:
                    acc = acc / nranks
                reduce_scattered.copy_(acc, False)
                # Lightweight async placeholder so the downstream ``self._task.wait()``
                # contract still holds.
                task = paddle.distributed.all_reduce(
                    paddle.zeros([1], dtype=self.grad_storage.dtype),
                    group=self._comm_group,
                    sync_op=False,
                )
            else:
                task = paddle.distributed.reduce_scatter(
                    reduce_scattered,
                    self.grad_storage,
                    op=reduce_op,
                    group=self._comm_group,
                    sync_op=False,
                )

            if self._free_grads_in_comm:
                self._reset_grad_storage(reduce_scattered)

        self._task = task

    @imperative_base.no_grad
    def scale_grads(self):
        if self._gin_scheduler is not None:
            # GinGradCommScheduler.FinishStep() already waited for the
            # bucket; only the post-communication scaling of a SUM reduce is
            # left.
            if (
                self.need_reduce_scale_sync()
                and self._scale_after_comm
                and not self._use_reduce_avg
            ):
                self.grad_storage.scale_(1.0 / self._comm_group.nranks)
            self._gin_reported = False
            self._reset_params_checked_in()
            return
        if self.need_reduce_scale_sync():
            if self._comm_group.nranks == 1 and self._task is None:
                self._reset_params_checked_in()
                return
            assert self._task is not None, "Task is not initialized."
            self._task.wait()

            # scale will be skipped when use reduce_avg comm operation
            if self._scale_after_comm and not self._use_reduce_avg:
                scale_factor = 1.0 / self._comm_group.nranks
                self.grad_storage.scale_(scale_factor)

        self._reset_params_checked_in()

    def configure_extra_grad_scale(self, param_scales):
        """Partition static per-parameter post-reduce grad scales for this bucket.

        Pure-scale GIN buckets fold the factor into ``_gin_extra_grad_scale``
        (applied in ``FINAL_SUM``). Mixed-scale buckets (GIN or fallback) and
        uniform fallback buckets defer scaling to ``apply_extra_grad_scale()``
        with ``_gin_extra_grad_scale`` left as ``None``.
        """
        self._gin_extra_grad_scale = None
        self._post_extra_grad_scale = None
        self._post_extra_param_scales = None
        if not self._params or not param_scales:
            return set()

        handled = {p.name for p in self._params}
        if not self.need_reduce_scale_sync():
            return handled

        coeffs = []
        for p in self._params:
            c = float(param_scales.get(p.name, 1.0))
            if not math.isfinite(c) or c < 0.0:
                raise ValueError(
                    f"Extra grad scale for parameter {p.name!r} must be finite "
                    f"and non-negative, got {c}"
                )
            coeffs.append(c)
        if len(set(coeffs)) == 1:
            c = coeffs[0]
            if c != 1.0:
                if self._gin_scheduler is not None:
                    self._gin_extra_grad_scale = c
                else:
                    self._post_extra_grad_scale = c
        else:
            pairs = [(p, c) for p, c in zip(self._params, coeffs) if c != 1.0]
            if pairs:
                self._post_extra_param_scales = pairs
        return handled

    @imperative_base.no_grad
    def apply_extra_grad_scale(self):
        """Apply deferred post-reduce extra grad scales not folded into FINAL_SUM.

        For ``HOOK_ACTION.REDUCE`` buckets, callers must invoke this only on the
        owner rank (``_dst == global_rank``); non-owner ranks hold discarded
        local gradients.
        """
        if not self.need_reduce_scale_sync():
            return

        if self._post_extra_grad_scale is not None:
            if self.grad_storage is None:
                return
            c = self._post_extra_grad_scale
            if self._act == HOOK_ACTION.REDUCE_SCATTER and not (
                self._free_grads_in_comm
                or self._comm_group is None
                or self._comm_group.nranks <= 1
            ):
                nranks = self._comm_group.nranks
                shard_size = self.grad_storage._numel() // nranks
                begin = shard_size * max(self._comm_group.rank, 0)
                self.grad_storage._slice(begin, begin + shard_size).scale_(c)
            else:
                self.grad_storage.scale_(c)
            return

        if not self._post_extra_param_scales:
            return
        if self._act == HOOK_ACTION.REDUCE_SCATTER and hasattr(
            self, "_sharding_param_grad_view"
        ):
            for p, c in self._post_extra_param_scales:
                view = self._sharding_param_grad_view.get(p.name)
                grad = (
                    view._slice_grad
                    if view is not None
                    else getattr(p, "main_grad", p.grad)
                )
                if grad is not None:
                    grad.scale_(c)
            return
        for p, c in self._post_extra_param_scales:
            grad = getattr(p, "main_grad", p.grad)
            if grad is not None:
                grad.scale_(c)


def obtain_storage(
    parameters,
    use_main_grad=False,
    clip=True,
    dist=False,
    fuse_param=True,
    comm_overlap=False,
    act=None,
    comm_group=None,
    dst=-1,
    acc_steps=1,
    scale_after_comm=False,
    use_reduce_avg=False,
    group_size=256 * 1024 * 1024,
):
    if len(parameters) < 1:
        return [], []

    var_groups = assign_group_by_size(parameters, group_size=group_size)
    storage = []
    buffers = []
    for group_idx, parameters in var_groups.items():
        comm_buffer = FusedCommBuffer(
            group_idx,
            parameters,
            comm_group=comm_group,
            acc_steps=acc_steps,
            act=act,
            dst=dst,
            use_main_grad=use_main_grad,
            fuse_param=fuse_param,
            scale_after_comm=scale_after_comm,
            use_reduce_avg=use_reduce_avg,
        )
        if fuse_param:
            param_buffer = comm_buffer.param_storage
            param_buffer.need_clip = clip
            param_buffer.is_distributed = dist
            storage.append(param_buffer)
        if comm_overlap:
            for param in parameters:
                param._register_backward_hook(bw_hook_func(comm_buffer, param))
            buffers.append(comm_buffer)

    return storage, buffers


def filter_params(params, is_fp32, is_distributed, need_clip):
    params = list(
        filter(
            lambda x: (
                x.is_distributed if is_distributed else (not x.is_distributed)
            ),
            params,
        )
    )
    params = list(
        filter(
            lambda x: (
                getattr(x, 'need_clip', True)
                if need_clip
                else (not getattr(x, 'need_clip', True))
            ),
            params,
        )
    )
    params = list(
        filter(
            lambda x: (
                x.dtype == paddle.float32
                if is_fp32
                else x.dtype != paddle.float32
            ),
            params,
        )
    )
    dtype = None
    for p in params:
        if dtype is None:
            dtype = p.dtype
        else:
            assert dtype == p.dtype

    return params, dtype


def _fused_parameters_impl(
    parameters,
    use_main_grad=False,
    fuse_param=True,
    comm_overlap=False,
    comm_group=None,
    act=None,
    dst=-1,
    acc_step=1,
    scale_after_comm=False,
    apply_decay_param_fun=None,
    use_reduce_avg=False,
    group_size=256 * 1024 * 1024,
):
    param_groups = []
    attrs = []

    is_fp32 = [True, False]
    is_distributed = [True, False]
    need_clip = [True, False]

    no_fp32_dtype = None
    for fp32, dist, clip in itertools.product(
        is_fp32, is_distributed, need_clip
    ):
        params, dtype = filter_params(parameters, fp32, dist, clip)
        if not fp32:
            if no_fp32_dtype is None:
                no_fp32_dtype = dtype
            elif dtype is not None:
                assert no_fp32_dtype == dtype
        attrs.append([dtype, dist, clip])
        param_groups.append(params)

    decay_fused = []
    all_fused = []
    all_buffers = []
    for params, attr in zip(param_groups, attrs):
        decay_params = []
        other_params = []

        for param in params:
            if apply_decay_param_fun is not None and apply_decay_param_fun(
                param.name
            ):
                decay_params.append(param)
            else:
                other_params.append(param)

        is_distributed = attr[1]
        need_clip = attr[2]
        decay, decay_buffers = obtain_storage(
            decay_params,
            use_main_grad=use_main_grad,
            clip=need_clip,
            dist=is_distributed,
            fuse_param=fuse_param,
            comm_overlap=comm_overlap,
            act=act,
            comm_group=comm_group,
            dst=dst,
            acc_steps=acc_step,
            scale_after_comm=scale_after_comm,
            use_reduce_avg=use_reduce_avg,
            group_size=group_size,
        )
        other, other_buffers = obtain_storage(
            other_params,
            fuse_param=fuse_param,
            comm_overlap=comm_overlap,
            use_main_grad=use_main_grad,
            clip=need_clip,
            dist=is_distributed,
            act=act,
            comm_group=comm_group,
            dst=dst,
            acc_steps=acc_step,
            scale_after_comm=scale_after_comm,
            use_reduce_avg=use_reduce_avg,
            group_size=group_size,
        )
        decay_fused += decay
        all_fused += decay
        all_fused += other
        all_buffers += decay_buffers
        all_buffers += other_buffers

    return decay_fused, all_fused, all_buffers


def fused_parameters(
    parameters,
    use_main_grad=False,
    fuse_param=True,
    comm_overlap=False,
    comm_group=None,
    act=None,
    dst=-1,
    acc_step=1,
    scale_after_comm=False,
    group_params=False,
    apply_decay_param_fun=None,
    use_reduce_avg=False,
    group_size=256 * 1024 * 1024,
):
    """
    Fuse gradients. Fuse parameters if be enabled. Prepare for comm overlap if be enabled.
    :param parameters: all parameters to be fused.
    :param use_main_grad: does the gradient use main grad or not
    :param comm_overlap: enable comm overlap or not
    :param comm_group: the comm group for comm overlap
    :param act: the comm operation, could be chosen from reduce and allreduce
    :param dst: the dst for comm overlap
    :param acc_step: acc steps, using for comm overlap
    :param fuse_param: fuse param or not
    :param scale_after_comm: if enable comm overlap, specify the location of grad scale
    :param group_params: the format of the input parameters is param group
    :param apply_decay_param_fun: the function to filter decay param
    :param use_reduce_avg: use reduce_avg comm operation instead of scale and reduce_sum
    :param group_size: the size of each group, default is 256MB
    :return: param storage if fused, comm buffers if comm overlap, param groups if use group params
    """
    if act is None:
        act = HOOK_ACTION.REDUCE

    if comm_overlap:
        if comm_group is None:
            assert act == HOOK_ACTION.ALL_REDUCE, (
                "Only allreduce action can use default comm group"
            )
            comm_group = paddle.distributed.collective._get_default_group()
    if act == HOOK_ACTION.REDUCE:
        assert dst != -1
    elif act == HOOK_ACTION.ALL_REDUCE:
        dst = -1

    if group_params:
        updated_parameters = []
        comm_buffers = []
        for idx, group_param in enumerate(parameters):
            assert isinstance(group_param, dict), (
                "For group params, each group should be a dictionary."
            )
            assert 'params' in group_param.keys(), (
                "For group params, each group should have parameters."
            )
            real_param = group_param['params']
            (
                group_decay_fused,
                group_all_fused,
                group_all_buffers,
            ) = _fused_parameters_impl(
                real_param,
                use_main_grad=use_main_grad,
                fuse_param=fuse_param,
                comm_overlap=comm_overlap,
                comm_group=comm_group,
                act=act,
                dst=dst,
                acc_step=acc_step,
                scale_after_comm=scale_after_comm,
                apply_decay_param_fun=apply_decay_param_fun,
                use_reduce_avg=use_reduce_avg,
                group_size=group_size,
            )
            if comm_overlap:
                comm_buffers.extend(group_all_buffers)
            for fused_tensor in group_all_fused:
                fused_tensor.optimize_attr = real_param[0].optimize_attr
            group_param['params'] = group_all_fused
            updated_parameters.append(group_param)
        return updated_parameters, comm_buffers
    else:
        decay_fused, all_fused, all_buffers = _fused_parameters_impl(
            parameters,
            use_main_grad=use_main_grad,
            fuse_param=fuse_param,
            comm_overlap=comm_overlap,
            comm_group=comm_group,
            act=act,
            dst=dst,
            acc_step=acc_step,
            scale_after_comm=scale_after_comm,
            apply_decay_param_fun=apply_decay_param_fun,
            use_reduce_avg=use_reduce_avg,
            group_size=group_size,
        )

        return decay_fused, all_fused, all_buffers


def fused_all_gather(buckets, fuse_mb):
    """Parameter all_gather of the REDUCE_SCATTER buckets, fused per (communication group, dtype): this rank's
    shards of a batch of buckets are concatenated, sent with one process_group.all_gather and split back into each
    bucket's param_storage (the same data as FusedCommBuffer.sync_params of each bucket). A batch holds at most
    fuse_mb MB (sharding_configs.param_allgather_fuse_mb; the sharding optimizers call this only when it is
    positive), and at least one bucket.
    param_storage of a bucket is [rank 0 part, rank 1 part, ...], so a bucket with part_numel elements per part
    takes columns [column, column + part_numel) of each row of recv[nranks, total] and row r goes to
    param_storage[r * part_numel, (r + 1) * part_numel)."""
    from paddle.distributed.fleet.meta_optimizers.sharding_event_hook import (
        get_sharding_event_hook,
    )

    hook = get_sharding_event_hook()
    if not hook.enabled:
        return _fused_all_gather_impl(buckets, fuse_mb)
    total_nbytes = sum(
        ps._numel() * ps.element_size()
        for b in buckets
        if b.need_reduce_scale_sync()
        and b._act == HOOK_ACTION.REDUCE_SCATTER
        and b._comm_group.nranks > 1
        and (ps := getattr(b, "param_storage", None)) is not None
    )
    with hook.sync_1d_allgather(nbytes=total_nbytes):
        return _fused_all_gather_impl(buckets, fuse_mb)


def _fused_all_gather_impl(buckets, fuse_mb):
    limit = fuse_mb * 2**20
    groups = {}
    for b in buckets:
        if (
            not b.need_reduce_scale_sync()
            or b._act != HOOK_ACTION.REDUCE_SCATTER
            or b._comm_group.nranks <= 1
        ):
            continue
        groups.setdefault(
            (b._comm_group.id, str(b.param_storage.dtype)), []
        ).append(b)
    for group_buckets in groups.values():
        group = group_buckets[0]._comm_group
        nranks, rank = group.nranks, max(group.rank, 0)
        chunk, nbytes = [], 0
        for b in [*group_buckets, None]:
            if b is not None:
                bucket_bytes = (
                    b.param_storage._numel() * b.param_storage.element_size()
                )
                if not chunk or nbytes + bucket_bytes <= limit:
                    chunk.append(b)
                    nbytes += bucket_bytes
                    continue
            _all_gather_chunk(chunk, group, nranks, rank)
            if b is None:
                break
            chunk, nbytes = [b], bucket_bytes


def _all_gather_chunk(chunk, group, nranks, rank):
    part_numels = [b.param_storage._numel() // nranks for b in chunk]
    for b, part_numel in zip(chunk, part_numels):
        if b.param_storage._numel() != nranks * part_numel:
            raise RuntimeError(
                f"fused_all_gather: param_storage of the bucket of {b._params[0].name} has {b.param_storage._numel()} "
                f"elements, not a multiple of the group size {nranks}"
            )
    send = paddle.concat(
        [
            b.param_storage._slice(part_numel * rank, part_numel * (rank + 1))
            for b, part_numel in zip(chunk, part_numels)
        ]
    )
    total = send._numel()
    recv = paddle.empty([nranks * total], dtype=send.dtype)
    group.process_group.all_gather(send, recv).wait()
    # recv is [nranks, total] and a bucket's param_storage is [nranks, part_numel], both row-major: the bucket is
    # the columns [column, column + part_numel) of every row of recv, so one strided row copy moves it.
    # _copy_rows_from (phi::CopyRows) is implemented for CPU and CUDA GPU tensors only; on other devices (XPU, NPU)
    # copy the rows of a bucket one rank at a time, as the sharding optimizer used to.
    use_copy_rows = send.place.is_cpu_place() or (
        send.place.is_gpu_place() and not core.is_compiled_with_rocm()
    )
    column = 0
    for b, part_numel in zip(chunk, part_numels):
        if part_numel:
            if use_copy_rows:
                b.param_storage._copy_rows_from(
                    recv._slice(column, nranks * total),
                    src_row_stride=total,
                    dst_row_stride=part_numel,
                    row_numel=part_numel,
                    num_rows=nranks,
                )
            else:
                for i in range(nranks):
                    b.param_storage._slice(
                        i * part_numel, (i + 1) * part_numel
                    ).copy_(
                        recv._slice(
                            column + i * total,
                            column + i * total + part_numel,
                        )
                    )
        column += part_numel
    del send, recv


# Copy parameter attributes, including ones attached from outside.
#
# The sharding optimizers create a placeholder slice parameter for each
# parameter (``_create_slice_param``) and used to copy a fixed list of attribute
# names onto it (``DEFAULT_COPY_ATTRS`` below). Code outside the optimizer often
# attaches more attributes to a parameter with ``setattr`` (``color``,
# ``split_axis``, ...). :func:`copy_param_attrs` copies both:
#
# 1. every name in ``DEFAULT_COPY_ATTRS`` that the source has;
# 2. every attribute attached from outside.
#
# Other attributes a parameter has on its own are not copied:
#
# * Python-level attributes that ``EagerParamBase.__init__`` creates and that are
#   not in ``DEFAULT_COPY_ATTRS`` (``regularizer``, ``_init_func``,
#   ``_init_op_creator``), even if outside code later reassigned them;
# * C-level tensor properties (``name``, ``grad``, ``stop_gradient``,
#   ``trainable``, ...), which live on the pybind type, not in ``__dict__``.
#
# Some attributes refer to the source parameter's own gradient, storage or
# runtime state; sharing them would make the destination read or write the
# source's data. They are never copied:
#
# * names in ``DEFAULT_EXCLUDE_ATTRS``;
# * values tied to the source object: methods bound to it (``__self__ is src``,
#   e.g. ``get_main_grad``) and weak references (e.g. ``comm_buffer_ref``).

# The names the sharding optimizers copied before external attributes were
# supported. Each is copied whenever ``hasattr(src, name)`` is true, so
# class-level or property-backed values on parameter subclasses are copied too.
DEFAULT_COPY_ATTRS = (
    "is_distributed",
    "optimize_attr",
    "do_model_average",
    "need_clip",
    "no_sync",
    "is_firstly_shared",
)

# Attributes Paddle's distributed code attaches that belong to the source
# parameter only.
DEFAULT_EXCLUDE_ATTRS = frozenset(
    {
        # Gradients and things derived from them.
        "grad",
        "main_grad",
        "_main_grad_addr",  # main_grad.data_ptr() of the source
        "get_main_grad",  # method bound to the source
        "_fused_kernel_fp32_grad",
        "master_weight",  # fp32 copy of the source's full value
        # References to the buffers that hold the source's data.
        "comm_buffer_ref",
        "fw_storage",
        "bw_storage",
        "_fusion_buffer",
        "_param_offsets",
        # Per-parameter runtime state.
        "_fsdp_grad_hooked",
        "use_count",
        "status",
        "unslice",
        # Markers that route a parameter to a sharding path. The slice param
        # is already sharded, so the inner optimizer must not see them.
        "_need_shard",  # mix_precision_utils.py -> FullyShardOptimizer
        "_need_shard_auto",  # optimizer.py -> fully_shard.shard_accumulators
    }
)

_WEAKREF_PROXY_TYPES = (weakref.ProxyType, weakref.CallableProxyType)


@functools.lru_cache(maxsize=1)
def _builtin_attr_names():
    """Names ``EagerParamBase.__init__`` puts into an instance's ``__dict__``.

    ``EagerParamBase.__init__`` has two paths, ``__init_by_shape__`` and
    ``__init_by_tensor__`` (which also sets ``_is_param``), so one probe is
    built through each and the union of their names is taken. This keeps the
    list in sync with the constructor. The probes are built under
    ``unique_name.guard()`` because the constructor calls
    ``unique_name.generate`` even when a name is passed; without the guard,
    names of parameters created later would shift.
    """
    with unique_name.guard():
        by_shape = EagerParamBase(shape=[1], dtype=paddle.float32)
        by_tensor = EagerParamBase(paddle.zeros([1], dtype=paddle.float32))
    return frozenset(vars(by_shape)) | frozenset(vars(by_tensor))


def _is_tied_to(value, src):
    """Whether ``value`` is a weak reference or a method bound to ``src``."""
    # Check proxies by exact type before anything else: attribute access on a
    # proxy (including the __class__ lookup isinstance does) is forwarded to
    # its referent and raises ReferenceError once the referent is dead.
    if type(value) in _WEAKREF_PROXY_TYPES or isinstance(value, weakref.ref):
        return True
    return getattr(value, "__self__", None) is src


def get_external_attr_names(param, exclude=DEFAULT_EXCLUDE_ATTRS):
    """Return the sorted names of attributes attached to ``param`` from outside.

    An attribute counts as attached from outside when it is in
    ``vars(param)`` but a freshly constructed ``EagerParamBase`` does not have
    it. Names in ``exclude`` are dropped.
    """
    try:
        names = vars(param).keys()
    except TypeError:  # no __dict__, so nothing can have been attached
        return []
    builtin = _builtin_attr_names()
    exclude = frozenset(exclude)
    return sorted(n for n in names if n not in builtin and n not in exclude)


def copy_param_attrs(
    src,
    dst,
    copy_attrs=DEFAULT_COPY_ATTRS,
    exclude=DEFAULT_EXCLUDE_ATTRS,
):
    """Shallow-copy parameter attributes from ``src`` to ``dst``.

    Copies, in this order:

    1. each name in ``copy_attrs`` that ``src`` has;
    2. each attribute attached to ``src`` from outside
       (see :func:`get_external_attr_names`).

    Each value is shared by reference
    (``setattr(dst, name, getattr(src, name))``). Existing values on ``dst``
    with the same name are overwritten.

    Never copied, even when listed in ``copy_attrs``: names in ``exclude``,
    and values that are weak references or methods bound to ``src``.

    Args:
        src: Source parameter.
        dst: Destination parameter.
        copy_attrs: Names to copy whenever ``src`` has them.
        exclude: Names that must never be copied. Extend the default with
            ``DEFAULT_EXCLUDE_ATTRS | {"other_name"}``.

    Returns:
        The list of copied attribute names, in copy order.
    """
    exclude = frozenset(exclude)
    candidates = [n for n in copy_attrs if n not in exclude and hasattr(src, n)]
    candidates += [
        n for n in get_external_attr_names(src, exclude) if n not in candidates
    ]
    copied = []
    for name in candidates:
        value = getattr(src, name)
        if _is_tied_to(value, src):
            continue
        setattr(dst, name, value)
        copied.append(name)
    return copied
