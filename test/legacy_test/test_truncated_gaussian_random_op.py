#   Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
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

import math
import unittest

import numpy as np
from op_test import OpTest, convert_uint16_to_float, get_device_place

import paddle
from paddle import base
from paddle.base import core
from paddle.base.executor import Executor

paddle.enable_static()


def normal_cdf(x):
    """Cumulative distribution function for standard normal distribution."""
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def normal_pdf(x):
    """Probability density function for standard normal distribution."""
    return math.exp(-(x**2) / 2) / math.sqrt(2 * math.pi)


def truncated_normal_mean(mean, std, a, b):
    '''Reference: https://en.wikipedia.org/wiki/Truncated_normal_distribution'''
    alpha = (a - mean) / std
    beta = (b - mean) / std
    z = normal_cdf(beta) - normal_cdf(alpha)
    return mean + (normal_pdf(alpha) - normal_pdf(beta)) / z * std


def truncated_normal_var(mean, std, a, b):
    '''Reference: https://en.wikipedia.org/wiki/Truncated_normal_distribution'''
    alpha = (a - mean) / std
    beta = (b - mean) / std
    z = normal_cdf(beta) - normal_cdf(alpha)
    return std**2 * (
        1
        - (beta * normal_pdf(beta) - alpha * normal_pdf(alpha)) / z
        - ((normal_pdf(alpha) - normal_pdf(beta)) / z) ** 2
    )


class TestTruncatedGaussianRandomOp(OpTest):
    def init(self):
        self.dtype = np.float32
        self.place = get_device_place()
        self.__class__.op_type = "truncated_gaussian_random"

    def setUp(self):
        self.init()
        self.inputs = {}
        self.set_attrs()
        self.attrs = {
            "shape": self.shape,
            "mean": self.mean,
            "std": self.std,
            "seed": 10,
            "a": self.a,
            "b": self.b,
        }
        self.outputs = {'Out': np.zeros(self.shape, dtype=self.dtype)}

    def set_attrs(self):
        self.shape = [10000]
        self.mean = 0.0
        self.std = 1.0
        self.a = -2.0
        self.b = 2.0

    def test_check_output(self):
        if core.is_compiled_with_cuda():
            self.gaussian_random_test(place=base.CUDAPlace(0))
        else:
            self.gaussian_random_test(place=base.CPUPlace())

    def gaussian_random_test(self, place):
        with paddle.pir_utils.OldIrGuard():
            program = base.Program()
            block = program.global_block()
            vout = block.create_var(name="Out")
            op = block.append_op(
                type=self.op_type, outputs={"Out": vout}, attrs=self.attrs
            )

            op.desc.infer_var_type(block.desc)
            op.desc.infer_shape(block.desc)

            fetch_list = []
            for var_name in self.outputs:
                fetch_list.append(block.var(var_name))

            exe = Executor(place)
            outs = exe.run(program, fetch_list=fetch_list)
            tensor = outs[0]
            np.testing.assert_allclose(
                np.mean(tensor),
                truncated_normal_mean(self.mean, self.std, self.a, self.b),
                atol=0.05,
            )
            np.testing.assert_allclose(
                np.var(tensor),
                truncated_normal_var(self.mean, self.std, self.a, self.b),
                atol=0.05,
            )


class TestTruncatedGaussianRandomOp_1(TestTruncatedGaussianRandomOp):
    def set_attrs(self):
        self.shape = [4096, 2]
        self.mean = 5.0
        self.std = 1.0
        self.a = -2.0
        self.b = 2.0


class TestTruncatedGaussianRandomOp_2(TestTruncatedGaussianRandomOp):
    def set_attrs(self):
        self.shape = [1024]
        self.mean = -2.0
        self.std = 1.0
        self.a = -2.0
        self.b = 2.0


class TestTruncatedGaussianRandomOp_3(TestTruncatedGaussianRandomOp):
    def set_attrs(self):
        self.shape = [11 * 13 * 17]
        self.mean = -1.0
        self.std = 1.0
        self.a = -2.0
        self.b = 2.0


class TestTruncatedGaussianRandomOp_4(TestTruncatedGaussianRandomOp):
    def set_attrs(self):
        self.shape = [2049]
        self.mean = 5.1234
        self.std = 1.0
        self.a = -2.0
        self.b = 2.0


class TestTruncatedGaussianRandomOpFp64(TestTruncatedGaussianRandomOp):
    def init(self):
        self.dtype = np.float64
        self.place = get_device_place()
        self.__class__.op_type = "truncated_gaussian_random"


@unittest.skipIf(
    not core.is_compiled_with_cuda(),
    "core is not compiled with CUDA",
)
class TestTruncatedGaussianRandomOpBf16(TestTruncatedGaussianRandomOp):
    def init(self):
        self.dtype = np.uint16  # bfloat16 is represented as uint16 in numpy
        self.place = get_device_place()
        self.__class__.op_type = "truncated_gaussian_random"

    def set_attrs(self):
        self.shape = [10000]
        self.mean = 0.0
        self.std = 1.0
        self.a = -2.0
        self.b = 2.0

    def gaussian_random_test(self, place):
        from paddle.base import core

        with paddle.pir_utils.OldIrGuard():
            program = base.Program()
            block = program.global_block()
            vout = block.create_var(name="Out")
            # For bfloat16, need to specify dtype in attrs
            attrs_with_dtype = {
                **self.attrs,
                "dtype": core.VarDesc.VarType.BF16,
            }
            op = block.append_op(
                type=self.op_type, outputs={"Out": vout}, attrs=attrs_with_dtype
            )

            op.desc.infer_var_type(block.desc)
            op.desc.infer_shape(block.desc)

            fetch_list = []
            for var_name in self.outputs:
                fetch_list.append(block.var(var_name))

            exe = Executor(place)
            outs = exe.run(program, fetch_list=fetch_list)
            # bfloat16 output needs to be converted to float32 for verification
            tensor = convert_uint16_to_float(outs[0])
            np.testing.assert_allclose(
                np.mean(tensor),
                truncated_normal_mean(self.mean, self.std, self.a, self.b),
                atol=0.1,  # Relaxed tolerance due to lower precision of bfloat16
            )
            np.testing.assert_allclose(
                np.var(tensor),
                truncated_normal_var(self.mean, self.std, self.a, self.b),
                atol=0.15,  # Relaxed tolerance due to lower precision of bfloat16
            )


class TestTruncatedGaussianRandomOpGlobalSeed(TestTruncatedGaussianRandomOp):
    """seed == 0 draws from the global generator, a separate kernel branch that
    none of the op-seed cases above reaches."""

    def setUp(self):
        super().setUp()
        self.attrs["seed"] = 0


class TestTruncatedGaussianRandomOpGlobalSeedFp64(
    TestTruncatedGaussianRandomOpFp64
):
    def setUp(self):
        super().setUp()
        self.attrs["seed"] = 0


class TestTruncatedGaussianRandomOpGlobalSeedBf16(
    TestTruncatedGaussianRandomOpBf16
):
    def setUp(self):
        super().setUp()
        self.attrs["seed"] = 0


def head_tail_fingerprint(tensor, n=512):
    """Byte signature of a tensor's head and tail.

    Stream reuse shows up as *byte-identical* tensors, so slicing is enough to
    spot a repeat while keeping the memory footprint independent of how many
    draws are compared.
    """
    return tensor[:n].numpy().tobytes() + tensor[-n:].numpy().tobytes()


@unittest.skipIf(
    not core.is_compiled_with_cuda(),
    "core is not compiled with CUDA",
)
class TestTruncatedGaussianRandomNoStreamReuse(unittest.TestCase):
    """Large-scale initialization must never hand out the same numbers twice.

    The CUDA kernel used to seed a 31-bit LCG (``thrust::minstd_rand``) and to
    pass ``numel * offset`` through an ``int``, with ``offset`` advanced by only
    one per call. Consecutive draws on the same generator therefore wrapped
    around and repeated byte for byte every ``2**32 / numel`` calls -- a scale
    that real model initialization reaches easily.
    """

    def setUp(self):
        paddle.disable_static()
        paddle.set_device('gpu')
        paddle.seed(2026)

    def tearDown(self):
        paddle.enable_static()

    def draw(self, buf):
        paddle.nn.init.trunc_normal_(buf, mean=0.0, std=0.02)
        return buf

    def assert_draws_unique(self, numel, num_calls):
        buf = paddle.empty([numel], dtype='float32')
        first_seen = {}
        duplicates = []
        for call in range(1, num_calls + 1):
            fingerprint = head_tail_fingerprint(self.draw(buf))
            if fingerprint in first_seen:
                duplicates.append((first_seen[fingerprint], call))
            else:
                first_seen[fingerprint] = call
        self.assertEqual(
            duplicates,
            [],
            f"truncated_gaussian_random reused its random stream: with "
            f"numel={numel} these pairs of draws are identical: {duplicates}",
        )

    def test_no_repeat_across_one_offset_wraparound(self):
        # 2**32 / 2**22 == 1024 calls was the old repeat period; go past it.
        numel = 1 << 22
        self.assert_draws_unique(numel, (1 << 32) // numel + 8)

    def test_no_repeat_at_moe_expert_weight_scale(self):
        # numel of grouped_gemm_experts.weight1 under EP=64 in the report; the
        # old period was 2**32 / 2**26 == 64 calls, so every 32nd MoE layer got
        # a byte-identical copy of an earlier one.
        numel = 1 << 26
        self.assert_draws_unique(numel, (1 << 32) // numel + 8)

    def test_no_shifted_repeat_at_half_a_wraparound(self):
        """Half a wraparound used to repeat the sequence shifted by two.

        ``2**31 % (2**31 - 2) == 2``, so the draw ``2**31 / numel`` calls later
        was the earlier draw moved over by two elements -- a repeat that a plain
        equality check does not catch.
        """
        numel = 1 << 22
        buf = paddle.empty([numel], dtype='float32')
        first = self.draw(buf).numpy().copy()
        for _ in range((1 << 31) // numel - 1):
            self.draw(buf)
        later = self.draw(buf).numpy()
        for shift in range(5):
            self.assertFalse(
                np.array_equal(first[shift:], later[: numel - shift]),
                f"truncated_gaussian_random repeated an earlier draw shifted "
                f"by {shift} elements after half an offset wraparound",
            )


def _stable_truncated_normal_stats(mean, std, a, b):
    alpha = (a - mean) / std
    beta = (b - mean) / std
    sqrt2 = math.sqrt(2.0)
    if alpha >= 0.5:
        z = 0.5 * (math.erfc(alpha / sqrt2) - math.erfc(beta / sqrt2))
    elif beta <= -0.5:
        z = 0.5 * (math.erfc(-beta / sqrt2) - math.erfc(-alpha / sqrt2))
    else:
        z = 0.5 * (math.erf(beta / sqrt2) - math.erf(alpha / sqrt2))
    pa = normal_pdf(alpha)
    pb = normal_pdf(beta)
    m = mean + (pa - pb) / z * std
    v = (std**2) * (
        1.0 - (beta * pb - alpha * pa) / z - ((pa - pb) / z) ** 2
    )
    return m, v


@unittest.skipIf(
    not core.is_compiled_with_cuda(),
    "core is not compiled with CUDA",
)
class TestTruncatedGaussianRandomOpFp64Precision(unittest.TestCase):
    def _assert_fp64_samples_valid(self, vals, a, b, mean_atol, var_atol):
        self.assertEqual(vals.dtype, np.float64)
        self.assertTrue(np.all(np.isfinite(vals)))
        self.assertTrue(np.all(vals >= a))
        self.assertTrue(np.all(vals <= b))
        self.assertFalse(
            np.allclose(
                vals,
                vals.astype(np.float32).astype(np.float64),
                rtol=0.0,
                atol=1e-12,
            ),
            f"GPU seeded float64 samples on [{a}, {b}] lost double precision.",
        )
        ref_mean, ref_var = _stable_truncated_normal_stats(0.0, 1.0, a, b)
        np.testing.assert_allclose(np.mean(vals), ref_mean, atol=mean_atol)
        np.testing.assert_allclose(np.var(vals), ref_var, atol=var_atol)

    def test_dygraph_seeded_fp64_preserves_double_precision_and_tails(self):
        with base.dygraph.guard(base.CUDAPlace(0)):
            # Wide symmetric interval [-10, 10]
            out = paddle._C_ops.truncated_gaussian_random(
                [10000],
                0.0,
                1.0,
                10,
                -10.0,
                10.0,
                paddle.float64,
                base.CUDAPlace(0),
            )
            vals = out.numpy()
            self._assert_fp64_samples_valid(vals, -10.0, 10.0, 0.05, 0.05)
            self.assertEqual(int(np.sum(vals == 10.0)), 0)

            # Right-tail interval [9, 10] where erf(x / sqrt(2)) rounds to 1.0
            out_right = paddle._C_ops.truncated_gaussian_random(
                [10000],
                0.0,
                1.0,
                10,
                9.0,
                10.0,
                paddle.float64,
                base.CUDAPlace(0),
            )
            vals_right = out_right.numpy()
            self._assert_fp64_samples_valid(vals_right, 9.0, 10.0, 0.01, 0.003)
            self.assertEqual(int(np.sum(vals_right == 10.0)), 0)
            self.assertGreater(float(np.std(vals_right)), 0.05)

            # Left-tail interval [-10, -9] where 2 * cdf - 1 rounds to -1.0
            out_left = paddle._C_ops.truncated_gaussian_random(
                [10000],
                0.0,
                1.0,
                10,
                -10.0,
                -9.0,
                paddle.float64,
                base.CUDAPlace(0),
            )
            vals_left = out_left.numpy()
            self._assert_fp64_samples_valid(vals_left, -10.0, -9.0, 0.01, 0.003)
            self.assertEqual(int(np.sum(vals_left == -10.0)), 0)
            self.assertGreater(float(np.std(vals_left)), 0.05)

            # Legacy float32 path sanity check
            out_f32 = paddle._C_ops.truncated_gaussian_random(
                [4096],
                0.0,
                1.0,
                10,
                -2.0,
                2.0,
                paddle.float32,
                base.CUDAPlace(0),
            )
            vals_f32 = out_f32.numpy()
            self.assertEqual(vals_f32.dtype, np.float32)
            self.assertTrue(np.all(vals_f32 >= -2.0))
            self.assertTrue(np.all(vals_f32 <= 2.0))

    def test_static_seeded_fp64_preserves_double_precision_and_tails(self):
        was_dynamic = paddle.in_dynamic_mode()
        paddle.enable_static()
        try:
            cases = [
                (-10.0, 10.0, 0.05, 0.05),
                (9.0, 10.0, 0.015, 0.004),
                (-10.0, -9.0, 0.015, 0.004),
            ]
            for a, b, mean_atol, var_atol in cases:
                with paddle.pir_utils.OldIrGuard():
                    program = base.Program()
                    block = program.global_block()
                    vout = block.create_var(name="Out")
                    op = block.append_op(
                        type="truncated_gaussian_random",
                        outputs={"Out": vout},
                        attrs={
                            "shape": [4096],
                            "mean": 0.0,
                            "std": 1.0,
                            "seed": 10,
                            "a": a,
                            "b": b,
                            "dtype": core.VarDesc.VarType.FP64,
                        },
                    )
                    op.desc.infer_var_type(block.desc)
                    op.desc.infer_shape(block.desc)
                    exe = Executor(base.CUDAPlace(0))
                    vals = exe.run(program, fetch_list=[vout])[0]
                    self._assert_fp64_samples_valid(
                        vals, a, b, mean_atol, var_atol
                    )
                    if a >= 9.0:
                        self.assertEqual(int(np.sum(vals == b)), 0)
                    elif b <= -9.0:
                        self.assertEqual(int(np.sum(vals == a)), 0)
        finally:
            if was_dynamic:
                paddle.disable_static()


if __name__ == "__main__":
    unittest.main()
