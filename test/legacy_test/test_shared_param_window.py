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

"""Single-process CPU tests for shared_param_window and FusedCommBuffer.add_grad."""

import unittest
from types import SimpleNamespace
from unittest import mock

import paddle
from paddle.distributed.fleet.utils import (
    recompute,
    shared_param_window,
    tensor_fusion_helper,
)
from paddle.distributed.fleet.utils.tensor_fusion_helper import (
    HOOK_ACTION,
    FusedCommBuffer,
)


class _FakeGroup:
    def __init__(self, ranks, rank=0, group_id=0):
        self.ranks = list(ranks)
        self.nranks = len(self.ranks)
        self.rank = rank
        self.id = group_id
        self.process_group = SimpleNamespace()


def _build_fused_comm_buffer(linear, acc_steps=1):
    for param in linear.parameters():
        param.main_grad = None
    with mock.patch.object(
        tensor_fusion_helper, "__current_device_type__", "gpu"
    ):
        return FusedCommBuffer(
            id=0,
            params=linear.parameters(),
            comm_group=_FakeGroup(range(4)),
            act=HOOK_ACTION.REDUCE_SCATTER,
            acc_steps=acc_steps,
            use_main_grad=True,
        )


class _WindowTestCase(unittest.TestCase):
    def setUp(self):
        self._saved_param_names_by_tag = dict(
            shared_param_window._param_names_by_tag
        )
        self._saved_tags_by_name = {
            name: set(tags)
            for name, tags in shared_param_window._tags_by_name.items()
        }
        self._saved_hook_pass_by_tag = dict(
            shared_param_window._hook_pass_by_tag
        )
        shared_param_window._param_names_by_tag.clear()
        shared_param_window._tags_by_name.clear()
        shared_param_window._hook_pass_by_tag.clear()

    def tearDown(self):
        shared_param_window._param_names_by_tag.clear()
        shared_param_window._param_names_by_tag.update(
            self._saved_param_names_by_tag
        )
        shared_param_window._tags_by_name.clear()
        shared_param_window._tags_by_name.update(self._saved_tags_by_name)
        shared_param_window._hook_pass_by_tag.clear()
        shared_param_window._hook_pass_by_tag.update(
            self._saved_hook_pass_by_tag
        )


class TestSharedParamWindowState(_WindowTestCase):
    def test_publish_starts_inactive(self):
        shared_param_window.publish("loop", {"weight", "bias"})
        self.assertFalse(shared_param_window.active_for("weight"))
        self.assertFalse(shared_param_window.active_for("bias"))
        self.assertFalse(shared_param_window.active_for("unregistered"))

    def test_republish_updates_reverse_index_and_preserves_other_tags(self):
        shared_param_window.publish("loop", {"param_a", "param_shared"})
        shared_param_window.publish("mtp", {"param_shared", "param_b"})

        # Replace loop's set: drop param_a (loop-only), keep param_shared, add param_c.
        shared_param_window.publish("loop", {"param_shared", "param_c"})
        self.assertNotIn("param_a", shared_param_window._tags_by_name)
        self.assertEqual(
            shared_param_window._tags_by_name["param_shared"], {"loop", "mtp"}
        )
        self.assertEqual(shared_param_window._tags_by_name["param_c"], {"loop"})

        # Drop param_shared from loop: mtp's ownership must remain intact.
        shared_param_window.publish("loop", {"param_c"})
        self.assertEqual(
            shared_param_window._tags_by_name["param_shared"], {"mtp"}
        )

        shared_param_window._enter("loop")
        self.assertFalse(shared_param_window.active_for("param_a"))
        self.assertFalse(shared_param_window.active_for("param_shared"))
        self.assertTrue(shared_param_window.active_for("param_c"))

        shared_param_window._enter("mtp")
        self.assertTrue(shared_param_window.active_for("param_shared"))
        self.assertTrue(shared_param_window.active_for("param_b"))

    def test_watch_requires_published_tag(self):
        tensor = paddle.randn([2, 4])
        tensor.stop_gradient = False
        with self.assertRaisesRegex(RuntimeError, "has not been published"):
            shared_param_window.watch_open(tensor, "missing")
        with self.assertRaisesRegex(RuntimeError, "has not been published"):
            shared_param_window.watch_close(tensor, "missing")

    def test_watch_rejects_stop_gradient_tensor(self):
        shared_param_window.publish("loop", {"weight"})
        tensor = paddle.randn([2, 4])
        tensor.stop_gradient = True
        with self.assertRaisesRegex(RuntimeError, "stop_gradient=True"):
            shared_param_window.watch_open(tensor, "loop")
        with self.assertRaisesRegex(RuntimeError, "stop_gradient=True"):
            shared_param_window.watch_close(tensor, "loop")

    def test_multiple_tags_and_reset_are_independent(self):
        shared_param_window.publish("loop", {"loop_only", "shared"})
        shared_param_window.publish("mtp", {"mtp_only", "shared"})

        shared_param_window._enter("loop")
        shared_param_window._enter("mtp")
        self.assertTrue(shared_param_window.active_for("loop_only"))
        self.assertTrue(shared_param_window.active_for("mtp_only"))
        self.assertTrue(shared_param_window.active_for("shared"))

        shared_param_window._exit("loop")
        self.assertFalse(shared_param_window.active_for("loop_only"))
        self.assertTrue(shared_param_window.active_for("mtp_only"))
        self.assertTrue(shared_param_window.active_for("shared"))

        shared_param_window._exit("mtp")
        self.assertFalse(shared_param_window.active_for("loop_only"))
        self.assertFalse(shared_param_window.active_for("mtp_only"))
        self.assertFalse(shared_param_window.active_for("shared"))

        # reset(tag) raises when that tag is still open (the previous backward
        # did not finish), clears only that tag, and is a no-op for
        # closed/unknown tags.
        shared_param_window._enter("loop")
        shared_param_window._enter("mtp")
        with self.assertRaisesRegex(RuntimeError, "still open"):
            shared_param_window.reset("loop")
        self.assertFalse(shared_param_window.active_for("loop_only"))
        self.assertTrue(shared_param_window.active_for("mtp_only"))
        self.assertTrue(shared_param_window.active_for("shared"))

        shared_param_window.reset("loop")
        shared_param_window.reset("never_opened")
        self.assertTrue(shared_param_window.active_for("mtp_only"))


class TestSharedParamWindowAutograd(_WindowTestCase):
    def _register_recorders(self, params):
        recorded = {param.name: [] for param in params}
        for param in params:
            name = param.name
            param._register_grad_hook(
                lambda _grad, param_name=name: recorded[param_name].append(
                    shared_param_window.active_for(param_name)
                )
            )
        return recorded

    def test_single_graph_without_recompute_fires_once_outside_window(self):
        shared_layer = paddle.nn.Linear(4, 4)
        fusion_layer = paddle.nn.Linear(4, 4)
        shared_names = {param.name for param in shared_layer.parameters()}
        shared_param_window.publish("loop", shared_names)

        recorded = self._register_recorders(
            list(shared_layer.parameters()) + list(fusion_layer.parameters())
        )

        input_tensor = paddle.randn([2, 4])
        input_tensor.stop_gradient = False
        first_output = paddle.tanh(shared_layer(input_tensor))
        fused_input = fusion_layer(first_output + input_tensor)
        shared_param_window.watch_close(fused_input, "loop")
        second_output = paddle.tanh(shared_layer(fused_input))
        shared_param_window.watch_open(second_output, "loop")
        second_output.sum().backward()

        for param in shared_layer.parameters():
            self.assertEqual(recorded[param.name], [False])
            self.assertFalse(shared_param_window.active_for(param.name))
        for param in fusion_layer.parameters():
            self.assertEqual(recorded[param.name], [False])

    def test_recompute_two_pass_and_three_pass_window_sequence(self):
        for num_passes in (2, 3):
            with self.subTest(num_passes=num_passes):
                shared_param_window.reset("loop")
                shared_layer = paddle.nn.Linear(4, 4)
                fusion_layer = paddle.nn.Linear(4, 4)
                shared_names = {
                    param.name for param in shared_layer.parameters()
                }
                shared_param_window.publish("loop", shared_names)

                recorded = self._register_recorders(
                    list(shared_layer.parameters())
                    + list(fusion_layer.parameters())
                )

                input_tensor = paddle.randn([2, 4])
                input_tensor.stop_gradient = False

                def run_shared_layer(hidden):
                    return paddle.tanh(shared_layer(hidden))

                hidden = recompute(run_shared_layer, input_tensor)
                for _ in range(2, num_passes + 1):
                    fused_input = fusion_layer(hidden + input_tensor)
                    shared_param_window.watch_close(fused_input, "loop")
                    hidden = recompute(run_shared_layer, fused_input)
                    shared_param_window.watch_open(hidden, "loop")

                hidden.sum().backward()

                expected_shared = [True] * (num_passes - 1) + [False]
                for param in shared_layer.parameters():
                    self.assertEqual(recorded[param.name], expected_shared)
                    self.assertFalse(shared_param_window.active_for(param.name))
                for param in fusion_layer.parameters():
                    self.assertTrue(len(recorded[param.name]) >= 1)
                    self.assertEqual(
                        recorded[param.name],
                        [False] * len(recorded[param.name]),
                    )


class TestFusedCommBufferSharedParamWindow(_WindowTestCase):
    def test_add_grad_skips_while_window_open_and_accounts_after_close(self):
        linear = paddle.nn.Linear(4, 4)
        buffer = _build_fused_comm_buffer(linear, acc_steps=1)
        weight, bias = linear.weight, linear.bias
        shared_param_window.publish("loop", {weight.name, bias.name})

        with mock.patch.object(buffer, "_comm_grads") as mock_comm_grads:
            shared_param_window._enter("loop")
            for _ in range(2):
                buffer.add_grad(weight)
                buffer.add_grad(bias)
            self.assertEqual(
                buffer._params_step_dict, {weight.name: 0, bias.name: 0}
            )
            self.assertEqual(buffer._params_checked_in, 0)
            mock_comm_grads.assert_not_called()

            shared_param_window._exit("loop")
            buffer.add_grad(weight)
            self.assertNotIn(weight.name, buffer._params_step_dict)
            self.assertIn(bias.name, buffer._params_step_dict)
            self.assertEqual(buffer._params_checked_in, 1)
            mock_comm_grads.assert_not_called()

            buffer.add_grad(bias)
            self.assertEqual(buffer._params_step_dict, {})
            self.assertEqual(buffer._params_checked_in, 2)
            mock_comm_grads.assert_called_once_with()

    def test_add_grad_with_multiple_acc_steps(self):
        linear = paddle.nn.Linear(4, 4)
        buffer = _build_fused_comm_buffer(linear, acc_steps=2)
        weight, bias = linear.weight, linear.bias
        shared_param_window.publish("loop", {weight.name})

        with mock.patch.object(buffer, "_comm_grads") as mock_comm_grads:
            # First micro-batch: skipped in replay window, counted once outside.
            shared_param_window._enter("loop")
            buffer.add_grad(weight)
            self.assertEqual(buffer._params_step_dict[weight.name], 0)
            shared_param_window._exit("loop")
            buffer.add_grad(weight)
            self.assertEqual(buffer._params_step_dict[weight.name], 1)
            self.assertEqual(buffer._params_checked_in, 0)

            # Second micro-batch: skipped in replay window, completes check-in outside.
            shared_param_window._enter("loop")
            buffer.add_grad(weight)
            self.assertEqual(buffer._params_step_dict[weight.name], 1)
            shared_param_window._exit("loop")
            buffer.add_grad(weight)
            self.assertNotIn(weight.name, buffer._params_step_dict)
            self.assertEqual(buffer._params_checked_in, 1)
            mock_comm_grads.assert_not_called()

            # Unregistered bias checks in normally across both micro-batches.
            buffer.add_grad(bias)
            self.assertEqual(buffer._params_step_dict[bias.name], 1)
            buffer.add_grad(bias)
            self.assertEqual(buffer._params_step_dict, {})
            self.assertEqual(buffer._params_checked_in, 2)
            mock_comm_grads.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
