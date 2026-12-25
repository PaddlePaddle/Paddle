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

import numpy as np

import paddle
from paddle.decomposition import decompose
from paddle.framework import core

paddle.enable_static()


def batch_norm_net(x, r_m, r_v, w, b, use_global_stats, data_format):
    return paddle.nn.functional.batch_norm(
        x,
        r_m,
        r_v,
        w,
        b,
        use_global_stats=use_global_stats,
        data_format=data_format,
    )


class TestBatchNormGlobalStatsDecomp(unittest.TestCase):
    """Coverage for the decomp skip in decomp_trans.cc.

    The in-place batch_norm with use_global_stats=True, NCHW, 4D and float32
    keeps the native kernel for CINN/eager alignment, while all other
    configurations keep being decomposed into prim ops.
    """

    def build_program(self, shape, data_format, use_global_stats, dtype):
        main_program, start_program = (
            paddle.static.Program(),
            paddle.static.Program(),
        )
        with paddle.static.program_guard(main_program, start_program):
            x = paddle.static.data("x", shape, dtype)
            x.stop_gradient = False
            c = shape[1] if data_format == "NCHW" else shape[-1]
            r_m = paddle.static.data("r_m", [c], dtype)
            r_v = paddle.static.data("r_v", [c], dtype)
            w = paddle.static.data("w", [c], dtype)
            b = paddle.static.data("b", [c], dtype)
            y = batch_norm_net(x, r_m, r_v, w, b, use_global_stats, data_format)
            _ = paddle.tanh(y)
        return main_program

    def decompose_and_collect_ops(self, main_program):
        with paddle.pir_utils.IrGuard():
            core._set_prim_forward_enabled(True)
            y = main_program.global_block().ops[-2].results()
            orig_shape = y[0].shape
            y_new = decompose(main_program, y)
            new_shape = y_new[0].shape
            core._set_prim_forward_enabled(False)
            ops = [op.name() for op in main_program.global_block().ops]
        return orig_shape, new_shape, ops

    def check_decomposed(self, shape, data_format, use_global_stats, dtype):
        prog = self.build_program(shape, data_format, use_global_stats, dtype)
        orig_shape, new_shape, ops = self.decompose_and_collect_ops(prog)
        self.assertEqual(
            orig_shape,
            new_shape,
            f"shape changed for {shape}/{data_format}/{dtype}",
        )
        self.assertNotIn("pd_op.batch_norm_", ops)
        self.assertNotIn("pd_op.batch_norm", ops)

    def test_global_stats_nchw_fp32_4d_preserved(self):
        prog = self.build_program([1, 64, 32, 32], "NCHW", True, "float32")
        orig_shape, new_shape, ops = self.decompose_and_collect_ops(prog)
        self.assertEqual(orig_shape, new_shape)
        self.assertIn("pd_op.batch_norm_", ops)

    def test_training_mode_decomposed(self):
        self.check_decomposed([1, 64, 32, 32], "NCHW", False, "float32")

    def test_global_stats_nhwc_decomposed(self):
        self.check_decomposed([1, 32, 32, 64], "NHWC", True, "float32")

    def test_global_stats_2d_decomposed(self):
        self.check_decomposed([16, 64], "NCHW", True, "float32")

    def test_global_stats_nchw_fp64_decomposed(self):
        self.check_decomposed([1, 64, 16, 16], "NCHW", True, "float64")


class TestBatchNormGlobalStatsBackward(unittest.TestCase):
    """Backward coverage: the native batch_norm_grad kernel is kept too.

    Runs the frozen-BN net through prim decomposition with backward
    decomposition enabled and checks that both forward and backward keep the
    native kernels, that gradients still match the reference and that a
    non-target configuration keeps being decomposed.
    """

    def setUp(self):
        paddle.disable_static()
        self.dtype = "float32"
        self.shape = [2, 16, 8, 8]

    def tearDown(self):
        paddle.enable_static()

    def build_fn(self, use_global_stats, data_format="NCHW"):
        def net(x, r_m, r_v, w, b):
            y = batch_norm_net(
                x, r_m, r_v, w, b, use_global_stats, data_format
            )
            return paddle.sum(y * y)

        return paddle.jit.to_static(
            net,
            input_spec=[
                paddle.static.InputSpec(
                    shape=[None, self.shape[1], None, None], dtype=self.dtype
                ),
                paddle.static.InputSpec(
                    shape=[self.shape[1]], dtype=self.dtype
                ),
                paddle.static.InputSpec(
                    shape=[self.shape[1]], dtype=self.dtype
                ),
                paddle.static.InputSpec(
                    shape=[self.shape[1]], dtype=self.dtype
                ),
                paddle.static.InputSpec(
                    shape=[self.shape[1]], dtype=self.dtype
                ),
            ],
            full_graph=True,
        )

    def make_tensors(self):
        paddle.seed(2023)
        x = paddle.rand(self.shape, dtype=self.dtype)
        x.stop_gradient = False
        r_m = paddle.zeros([self.shape[1]], dtype=self.dtype)
        r_v = paddle.ones([self.shape[1]], dtype=self.dtype)
        w = paddle.rand([self.shape[1]], dtype=self.dtype)
        b = paddle.rand([self.shape[1]], dtype=self.dtype)
        w.stop_gradient = False
        b.stop_gradient = False
        return [x, r_m, r_v, w, b]

    def run_with_prim(self, use_global_stats, enable_prim):
        core._set_prim_backward_enabled(enable_prim)
        fn = self.build_fn(use_global_stats)
        tensors = self.make_tensors()
        loss = fn(*tensors)
        loss.backward()
        concrete = fn.get_concrete_program(*tensors)[-1].program
        ops_bwd = [
            op.name() for op in concrete.backward_program.global_block().ops
        ]
        grads = [t.grad for t in tensors if not t.stop_gradient]
        core._set_prim_backward_enabled(False)
        return ops_bwd, loss, grads

    def test_frozen_bn_forward_and_backward_preserved(self):
        ops_bwd, _, grads = self.run_with_prim(True, True)
        self.assertIn("pd_op.batch_norm_grad", ops_bwd)
        self.assertEqual(len(grads), 3)
        self.assertTrue(all(g is not None for g in grads))

    def test_frozen_bn_grad_matches_reference(self):
        _, loss_ref, grads_ref = self.run_with_prim(True, False)
        _, loss, grads = self.run_with_prim(True, True)
        np.testing.assert_allclose(
            loss.numpy(), loss_ref.numpy(), rtol=1e-5, atol=1e-5
        )
        for ref, actual in zip(grads_ref, grads):
            np.testing.assert_allclose(
                ref.numpy(), actual.numpy(), rtol=1e-5, atol=1e-5
            )

    def test_training_mode_backward_decomposed(self):
        ops_bwd, _, _ = self.run_with_prim(False, True)
        self.assertNotIn("pd_op.batch_norm_grad", ops_bwd)



class TestBatchNormBoundaryConfigs(unittest.TestCase):
    """Boundary configurations must keep the original decomposition."""

    def setUp(self):
        paddle.disable_static()

    def tearDown(self):
        paddle.enable_static()

    def ops_of(self, data_format, dtype, shape, use_global_stats=True):
        paddle.seed(2023)
        x = paddle.rand(shape, dtype=dtype)
        x.stop_gradient = False
        c = shape[1]
        mean = paddle.zeros([c], dtype=dtype)
        var = paddle.ones([c], dtype=dtype)
        scale = paddle.rand([c], dtype=dtype)
        bias = paddle.rand([c], dtype=dtype)

        def net(x, mean, var, scale, bias):
            y = paddle.nn.functional.batch_norm(
                x,
                mean,
                var,
                scale,
                bias,
                training=True,
                use_global_stats=use_global_stats,
                data_format=data_format,
            )
            return paddle.sum(y * y)

        fn = paddle.jit.to_static(
            net,
            input_spec=[
                paddle.static.InputSpec(shape=shape, dtype=dtype),
                paddle.static.InputSpec(shape=[c], dtype=dtype),
                paddle.static.InputSpec(shape=[c], dtype=dtype),
                paddle.static.InputSpec(shape=[c], dtype=dtype),
                paddle.static.InputSpec(shape=[c], dtype=dtype),
            ],
            full_graph=True,
        )
        tensors = [x, mean, var, scale, bias]
        fn(*tensors)
        concrete = fn.get_concrete_program(*tensors)[-1].program
        return [op.name() for op in concrete.forward_program.global_block().ops]

    def test_fp64_is_decomposed(self):
        ops = self.ops_of("NCHW", "float64", [2, 16, 8, 8])
        self.assertNotIn("pd_op.batch_norm_", ops)

    def test_non_4d_is_decomposed(self):
        ops = self.ops_of("NCHW", "float32", [2, 16, 8])
        self.assertNotIn("pd_op.batch_norm_", ops)

    def test_mini_batch_is_decomposed(self):
        ops = self.ops_of(
            "NCHW", "float32", [2, 16, 8, 8], use_global_stats=False
        )
        self.assertNotIn("pd_op.batch_norm_", ops)


if __name__ == "__main__":
    unittest.main()
