# Copyright (c) 2024 PaddlePaddle Authors. All Rights Reserved.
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
import re
import subprocess
import sys
import tempfile
import textwrap
import unittest

import numpy
import utils

os.environ['FLAGS_prim_all'] = 'true'
os.environ['FLAGS_prim_enable_dynamic'] = 'true'
os.environ['FLAGS_use_cinn'] = '1'

import paddle


def generate_input_spec(rank_dtype_list):
    input_spec = []
    for rank, dtype in rank_dtype_list:
        input_spec.append(
            paddle.static.InputSpec(shape=[None] * rank, dtype=dtype)
        )
    return input_spec


class TestReduceFusion(unittest.TestCase):
    def setUp(self):
        pass

    def tearDown(self):
        pass

    def check_accuracy_and_kernel_num(
        self, data_init, dy_compute, kernel_num=None, input_spec=None
    ):
        inputs = data_init()
        dy_out = dy_compute(*inputs)
        static_compute = paddle.jit.to_static(
            full_graph=True,
            backend="CINN",
            input_spec=input_spec,
        )(dy_compute)
        st_out = static_compute(*inputs)
        for a, b in zip(
            paddle.utils.flatten(dy_out), paddle.utils.flatten(st_out)
        ):
            numpy.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-5)
        if kernel_num is not None:
            utils.check_jit_kernel_number(static_compute, kernel_num)

    def test_reduce_tree_grown(self):
        #  R -> B -> R
        def func(x):
            b = paddle.max(x, axis=-1)
            c = paddle.expand(b, [128, 32, 32])
            d = paddle.sum(c, axis=0)
            return d

        def init():
            x = paddle.rand((32, 32, 128))
            return (x,)

        self.check_accuracy_and_kernel_num(init, func, kernel_num=1)

    def test_reduce_broadcast_fusion(self):
        #  R -> B
        def func(x):
            b = paddle.max(x, axis=-1)
            c = paddle.expand(b, [128, 32, 32])
            return c

        def init():
            x = paddle.rand((32, 32, 128))
            return (x,)

        self.check_accuracy_and_kernel_num(init, func, kernel_num=1)

    def test_reduce_tree_plus_trivial(self):
        #  T -> R -> T
        def func(x):
            a = x + 1
            b = paddle.max(a, axis=-1)
            c = b / 3.0
            return c

        def init():
            x = paddle.rand((32, 32, 128))
            return (x,)

        self.check_accuracy_and_kernel_num(init, func, kernel_num=1)

    def test_reduce_fusion_without_axis_reuse(self):
        #     R
        #    / \
        #   T   T
        #    \ /
        #     T
        #     |
        #     B
        #     |
        #     R
        def func(x):
            b = paddle.max(x, axis=-1)
            c = b * 2
            d = b / 2
            e = c + d
            f = paddle.expand(e, [96, 32, 32])
            g = paddle.sum(f, axis=0)
            return g

        def init():
            x = paddle.rand((32, 32, 128))
            return (x,)

        self.check_accuracy_and_kernel_num(init, func, kernel_num=2)

    def test_reduce_all_reshape(self):
        # R(reduce all) -> reshape
        def func(x):
            a = paddle.max(x, axis=[0, 1, 2], keepdim=False)
            b = paddle.reshape(a, [1])
            return b

        def init():
            x = paddle.rand((8, 16, 32))
            return (x,)

        self.check_accuracy_and_kernel_num(init, func, kernel_num=1)

    def test_cast_int32_reduce(self):
        def func(x):
            a = paddle.cast(x, dtype='int32')
            b = paddle.max(a, axis=[2], keepdim=False)
            return b

        def init():
            x = paddle.rand((3, 128, 96), dtype='float32')
            return (x,)

        self.check_accuracy_and_kernel_num(init, func, kernel_num=1)

    def test_reduce_horizontal_fusion_with_same_loop_but_different_reduce_dim(
        self,
    ):
        def func(x):
            a = paddle.max(x, axis=[2])
            b = paddle.sum(x, axis=[1, 2])
            return a, b

        def init():
            x = paddle.rand((64, 128, 96), dtype='float32')
            return (x,)

        self.check_accuracy_and_kernel_num(init, func, kernel_num=2)

    def test_RT_fusion_with_different_fake_reduce_dim(self):
        def func(x):
            a = paddle.max(x, axis=[0, 1])
            b = paddle.expand(a, shape=[128, 96])
            return b

        def init():
            x = paddle.rand((64, 128, 96), dtype='float32')
            return (x,)

        self.check_accuracy_and_kernel_num(init, func, kernel_num=1)

    def test_horizontal_fusion_with_reduce_dim_equals_one(self):
        def func(x):
            a = x + 1
            a = paddle.max(a, axis=[0])
            b = x * 2
            b = paddle.max(b, axis=[2])
            return a, b

        def init():
            x = paddle.rand((1, 32, 8), dtype='float32')
            return (x,)

        self.check_accuracy_and_kernel_num(init, func)

    def test_reduce_select_branch_slice_concat_no_oob(self):
        # Regression test for #80074: downstream concat of sliced halves
        # generates select(c < 32, R[c + 32], R[c - 32]) + R[c]; hoisted
        # loop-aligned reductions must keep branch predicates so channel
        # reads stay within [0, 63].
        def func(x):
            r = paddle.sum(x, axis=-1)
            half = r.shape[-1] // 2
            rotated = paddle.concat([-r[..., half:], r[..., :half]], axis=-1)
            return r + rotated

        def init():
            x = paddle.rand((2, 4, 64, 16), dtype='float32')
            return (x,)

        self.check_accuracy_and_kernel_num(init, func, kernel_num=1)

        if paddle.is_compiled_with_cuda():
            with tempfile.TemporaryDirectory() as tmpdir:
                src_path = os.path.join(tmpdir, "cinn_reduce_guard.cu")
                env = os.environ.copy()
                env["FLAGS_prim_all"] = "true"
                env["FLAGS_prim_enable_dynamic"] = "true"
                env["FLAGS_use_cinn"] = "1"
                env["FLAGS_enable_cinn_compile_cache"] = "0"
                env["FLAGS_enable_cinn_kernel_cache"] = "false"
                env["FLAGS_cinn_source_code_save_path"] = src_path
                probe = textwrap.dedent(
                    """
                    import paddle

                    def func(x):
                        r = paddle.sum(x, axis=-1)
                        half = r.shape[-1] // 2
                        rotated = paddle.concat(
                            [-r[..., half:], r[..., :half]], axis=-1
                        )
                        return r + rotated

                    x = paddle.rand((2, 4, 64, 16), dtype='float32')
                    static_fn = paddle.jit.to_static(
                        full_graph=True, backend="CINN"
                    )(func)
                    _ = static_fn(x)
                    """
                )
                try:
                    subprocess.run(
                        [sys.executable, "-c", probe],
                        env=env,
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                except subprocess.CalledProcessError as exc:
                    self.fail(
                        "CINN CUDA source dump subprocess failed "
                        f"(returncode={exc.returncode}).\n"
                        f"STDOUT:\n{exc.stdout}\nSTDERR:\n{exc.stderr}"
                    )
                self.assertTrue(
                    os.path.exists(src_path),
                    "Expected CINN to dump generated CUDA source code.",
                )
                with open(src_path, encoding="utf-8") as f:
                    cuda_src = f.read()
                input_names = sorted(
                    set(
                        re.findall(
                            r"const\s+float\*\s+__restrict__\s+(\w+)", cuda_src
                        )
                    )
                )
                if not input_names:
                    preview = "\n".join(cuda_src.splitlines()[:200])
                    self.fail(
                        "Expected at least one const float* input parameter "
                        f"in generated CINN CUDA source:\n{preview}"
                    )
                # func(x) reduces x over axis=-1 (channel dim=64) and concats
                # [-r[..., 32:], r[..., :32]] + r. That splits the channel loop
                # at half=32 into 2 disjoint conditional branches (c < 32 and
                # c >= 32), creating 2 hoisted conditional sum reductions of x
                # (plus 1 unconditional reduction for r). GuardReduceBodyWithPredicate
                # must wrap both conditional loads from the upstream input
                # tensor in a ternary Select falling back to the sum identity 0.
                input_alt = "|".join(re.escape(name) for name in input_names)
                guarded_loads = re.findall(
                    rf"\([^?\n]*\b(?:31|32)\b[^?\n]*\)\s*\?\s*"
                    rf"\(?(?:{input_alt})\[[^\]\n]+\]\)?\s*:\s*\(?0(?:\.0+)?f?\)?",
                    cuda_src,
                )
                if len(guarded_loads) < 2:
                    preview = "\n".join(cuda_src.splitlines()[:200])
                    self.fail(
                        "Expected >= 2 Select-guarded reduction loads on "
                        f"upstream input tensor(s) {input_names} with "
                        "channel-split predicate (half=32) in generated CINN "
                        f"CUDA source, got {len(guarded_loads)}:\n{preview}"
                    )


if __name__ == "__main__":
    unittest.main()
