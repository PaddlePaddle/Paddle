# Copyright (c) 2023 PaddlePaddle Authors. All Rights Reserved.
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
from unittest import mock

import numpy as np

import paddle
from paddle.distributed.fleet.utils import tensor_fusion_helper
from paddle.distributed.fleet.utils.tensor_fusion_helper import (
    HOOK_ACTION,
    FusedCommBuffer,
    ShardingGradView,
    assign_group_by_size,
)


class TestFusedCommBufferGradChecker(unittest.TestCase):
    def test_fused_comm_buffer_grad_checker(self):
        linear = paddle.nn.Linear(10, 10)
        w = linear.weight
        b = linear.bias
        w.main_grad = None
        b.main_grad = None
        buffer = FusedCommBuffer(
            id=0,
            params=[w, b],
            comm_group=None,
            acc_steps=10,
            act=HOOK_ACTION.ALL_REDUCE,
        )
        assert buffer.use_main_grad
        buffer.add_grad(w)
        buffer.add_grad(b)
        w.main_grad = paddle.to_tensor([1], stop_gradient=True, dtype="float32")
        try:
            buffer.add_grad(w)
            raise AssertionError(
                "Above add_grad should raise value error, this assertion should be unreachable."
            )
        except ValueError:
            pass


class _FakeTensor:
    def __init__(self, ptr=1):
        self._ptr = ptr

    def data_ptr(self):
        return self._ptr

    def _share_buffer_to(self, other):
        self.shared_to = other

    def _clear_to_zero_allocation(self):
        self.cleared_to_zero = True


class _FakeParam:
    name = "fake_param"


class _FakeParamView:
    def __init__(self):
        self.clear_param_buffer_count = 0
        self.reset_param_buffer_arg = None

    def _clear_param_buffer(self):
        self.clear_param_buffer_count += 1

    def _reset_param_buffer(self, tensor):
        self.reset_param_buffer_arg = tensor


class TestFusedCommBufferIPCMeta(unittest.TestCase):
    def test_param_buffer_ipc_meta_cache_tracks_data_ptr(self):
        buffer = FusedCommBuffer.__new__(FusedCommBuffer)
        buffer._param_buffer_meta_tensor = _FakeTensor(ptr=10)
        buffer._param_buffer_ipc_meta = None
        buffer._param_buffer_ipc_meta_ptr = None

        with mock.patch.object(
            tensor_fusion_helper,
            "_share_tensor_ipc_meta",
            side_effect=["meta-10", "meta-20"],
        ) as share:
            self.assertEqual(buffer.param_buffer_ipc_meta, "meta-10")
            self.assertEqual(buffer.param_buffer_ipc_meta, "meta-10")
            self.assertEqual(share.call_count, 1)

            buffer._param_buffer_meta_tensor = _FakeTensor(ptr=20)
            self.assertEqual(buffer.param_buffer_ipc_meta, "meta-20")
            self.assertEqual(share.call_count, 2)

        buffer._param_buffer_meta_tensor = None
        self.assertIsNone(buffer.param_buffer_ipc_meta)

    def test_param_storage_clear_and_reset_clear_ipc_meta_cache(self):
        buffer = FusedCommBuffer.__new__(FusedCommBuffer)
        param = _FakeParam()
        view = _FakeParamView()
        buffer._params = [param]
        buffer._sharding_param_grad_view = {param.name: view}
        buffer._param_buffer_ipc_meta = "old-meta"
        buffer._param_buffer_ipc_meta_ptr = 123
        buffer.param_storage = _FakeTensor(ptr=1)

        buffer._clear_param_storage()
        self.assertIsNone(buffer._param_buffer_ipc_meta)
        self.assertIsNone(buffer._param_buffer_ipc_meta_ptr)
        self.assertTrue(buffer.param_storage.cleared_to_zero)
        self.assertEqual(view.clear_param_buffer_count, 1)

        buffer._param_buffer_ipc_meta = "old-meta"
        buffer._param_buffer_ipc_meta_ptr = 123
        with mock.patch.object(
            tensor_fusion_helper.paddle,
            "empty_like",
            return_value=_FakeTensor(ptr=2),
        ):
            buffer._reset_param_storage()

        self.assertIsNone(buffer._param_buffer_ipc_meta)
        self.assertIsNone(buffer._param_buffer_ipc_meta_ptr)
        self.assertIsNotNone(view.reset_param_buffer_arg)


class TestShardingGradViewResetParamBuffer(unittest.TestCase):
    def test_reset_param_buffer_shares_slice_without_empty_like_or_assign(self):
        param = paddle.create_parameter([4, 8], "float32", name="w_reset")
        param.stop_gradient = False
        param_storage = paddle.zeros([64], dtype="float32")
        grad_storage = paddle.zeros([64], dtype="float32")

        view = ShardingGradView(
            param=param,
            param_buffer=param_storage,
            grad_buffer=grad_storage,
            index=16,
            padded_size=32,
            sharding_degree=2,
            rank=0,
            use_main_grad=True,
        )
        view._clear_param_buffer()
        self.assertFalse(param._is_initialized())

        new_storage = paddle.arange(64, dtype="float32")
        with (
            mock.patch.object(
                tensor_fusion_helper.paddle,
                "empty_like",
                side_effect=AssertionError("empty_like must not be called"),
            ),
            mock.patch.object(
                tensor_fusion_helper.paddle,
                "assign",
                side_effect=AssertionError("assign must not be called"),
            ),
        ):
            view._reset_param_buffer(new_storage)

        self.assertTrue(view._param_buffer._is_shared_buffer_with(new_storage))
        self.assertTrue(view._param_buffer._is_shared_buffer_with(param))
        self.assertEqual(list(param.shape), [4, 8])
        self.assertFalse(param.stop_gradient)
        np.testing.assert_array_equal(
            param.numpy(), np.arange(16, 48, dtype="float32").reshape(4, 8)
        )


class TestAssignGroupBySizeOversizedIsolation(unittest.TestCase):
    """Tests for tensor_fusion_helper.assign_group_by_size oversized isolation."""

    def test_isolates_oversized_params_without_fragmenting_small_neighbors(
        self,
    ):
        group_size = 64 * 1024  # 64 KiB
        s0 = paddle.create_parameter([256], "float32", name="iso_norm0")
        s1 = paddle.create_parameter([256], "float32", name="iso_norm1")
        big0 = paddle.create_parameter(
            [256, 128], "float32", name="iso_embed"
        )  # 128 KiB
        s2 = paddle.create_parameter([256], "float32", name="iso_norm2")
        bf16_init = paddle.nn.initializer.Constant(0.0)
        big1 = paddle.create_parameter(
            [256, 256],
            "bfloat16",
            name="iso_head",
            default_initializer=bf16_init,
        )  # 128 KiB in bf16
        s3 = paddle.create_parameter(
            [256],
            "bfloat16",
            name="iso_norm3",
            default_initializer=bf16_init,
        )

        groups = assign_group_by_size([s0, s1, big0, s2, big1, s3], group_size)
        grouped_names = [[p.name for p in ps] for ps in groups.values()]
        # Oversized params (iso_embed, iso_head) each get their own group,
        # while same-dtype small neighbors (iso_norm0/1/2) stay packed together
        # instead of fragmenting into extra tiny buckets.
        self.assertEqual(
            grouped_names,
            [
                ["iso_norm0", "iso_norm1", "iso_norm2"],
                ["iso_embed"],
                ["iso_head"],
                ["iso_norm3"],
            ],
        )

    def test_no_oversized_params_matches_eager_assign_group_by_size(self):
        group_size = 64 * 1024
        params = [
            paddle.create_parameter([256], "float32", name=f"small_b{i}")
            for i in range(5)
        ]
        groups = assign_group_by_size(params, group_size)
        grouped_names = [[p.name for p in ps] for ps in groups.values()]
        self.assertEqual(grouped_names, [[p.name for p in params]])

    def test_empty_parameters_returns_empty_ordered_dict(self):
        groups = assign_group_by_size([], 64 * 1024)
        self.assertEqual(len(groups), 0)


if __name__ == "__main__":
    unittest.main()
