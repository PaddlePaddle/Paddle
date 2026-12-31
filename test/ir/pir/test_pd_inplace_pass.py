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

import os
import tempfile
import unittest

import numpy as np

import paddle
import paddle.inference as pdi

paddle.enable_static()


class TestPdInplacePass(unittest.TestCase):
    def test_pd_inplace_pass(self):
        place = paddle.framework.core.Place()
        place.set_place(paddle.CPUPlace())
        new_scope = paddle.static.Scope()
        main_program = paddle.static.Program()
        with (
            paddle.static.scope_guard(new_scope),
            paddle.static.program_guard(main_program),
        ):
            x = paddle.static.data('x', [2, 2], dtype='float32')
            y = paddle.ones([2, 2], dtype='float32')
            z = paddle.divide(x, y)
            out = paddle.nn.functional.relu(z)

            exe = paddle.static.Executor()
            x_feed = np.ones([2, 2], dtype=np.float32) * 10
            (sum_value,) = exe.run(feed={'x': x_feed}, fetch_list=[out])
            np.testing.assert_allclose(
                sum_value, np.ones([2, 2], dtype="float32") * 10
            )


class TestInputsHasBeenInplaced(unittest.TestCase):
    def test_inputs_has_been_inplaced(self):
        place = paddle.framework.core.Place()
        place.set_place(paddle.CPUPlace())
        new_scope = paddle.static.Scope()
        main_program = paddle.static.Program()
        with (
            paddle.static.scope_guard(new_scope),
            paddle.static.program_guard(main_program),
        ):
            x = paddle.static.data('x', [2, 2], dtype='float32')
            y = paddle.static.data('y', [2, 2], dtype='float32')
            z = paddle.add(x, y)

            detached_z = z.detach()
            out = detached_z + 1

            exe = paddle.static.Executor()
            x_feed = np.ones([2, 2], dtype=np.float32) * 1
            y_feed = np.ones([2, 2], dtype=np.float32) * 2
            (z_data, out_data) = exe.run(
                feed={"x": x_feed, "y": y_feed},
                fetch_list=[z, out],
            )
            np.testing.assert_allclose(
                z_data, np.ones([2, 2], dtype="float32") * 3
            )
            np.testing.assert_allclose(
                out_data, np.ones([2, 2], dtype="float32") * 4
            )


class TestOneDNNLayoutSharedBufferInplace(unittest.TestCase):
    def _run_inference_case(self, include_original_in_output):
        if not paddle.base.core.is_compiled_with_onednn():
            return

        class SharedOneDNNTensorLayer(paddle.nn.Layer):
            def forward(self, x):
                a = paddle.concat([x, x], 1)
                if include_original_in_output:
                    return paddle.concat([paddle.cos(a), paddle.sin(a), a], 1)
                return paddle.concat([paddle.cos(a), paddle.sin(a)], 1)

        x_np = np.random.RandomState(0).rand(1, 1, 64).astype(np.float32)
        a_np = np.concatenate([x_np, x_np], 1)
        expected = (
            np.concatenate([np.cos(a_np), np.sin(a_np), a_np], 1)
            if include_original_in_output
            else np.concatenate([np.cos(a_np), np.sin(a_np)], 1)
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            model_prefix = os.path.join(tmpdir, "model_onednn_inplace")
            with paddle.base.dygraph.guard(paddle.CPUPlace()):
                paddle.jit.save(
                    SharedOneDNNTensorLayer(),
                    model_prefix,
                    input_spec=[
                        paddle.static.InputSpec([1, 1, 64], "float32")
                    ],
                )
            cfg = pdi.Config(
                model_prefix + ".json", model_prefix + ".pdiparams"
            )
            cfg.disable_glog_info()
            predictor = pdi.create_predictor(cfg)
            in_handle = predictor.get_input_handle(
                predictor.get_input_names()[0]
            )
            in_handle.copy_from_cpu(x_np)
            predictor.run()
            out_handle = predictor.get_output_handle(
                predictor.get_output_names()[0]
            )
            actual = out_handle.copy_to_cpu()
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)

    def test_onednn_layout_shared_buffer_not_overwritten_with_original(self):
        self._run_inference_case(include_original_in_output=True)

    def test_onednn_layout_shared_buffer_sibling_consumers(self):
        self._run_inference_case(include_original_in_output=False)


if __name__ == "__main__":
    unittest.main()
