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

"""Tensor._copy_rows_from: num_rows rows of row_numel elements, row i read at element i * src_row_stride of the source
and written at element i * dst_row_stride of the destination."""

import unittest

import numpy as np

import paddle
from paddle.base import core

DTYPES = ("float32", "float16", "bfloat16", "int64")


# CopyRows has a GPU branch in CUDA builds only; on a ROCm build it raises Unimplemented for GPU places.
CUDA_GPU = core.is_compiled_with_cuda() and not core.is_compiled_with_rocm()
DEVICES = ("cpu", "gpu") if CUDA_GPU else ("cpu",)


def tensor(values, dtype):
    """A tensor on the current device. values are small integers, exact in every dtype of DTYPES."""
    return paddle.to_tensor(np.asarray(values, dtype="float32")).astype(dtype)


def raw(t):
    """The elements as float32 (bfloat16 has no numpy dtype of its own)."""
    return t.astype("float32").numpy()


class TestCopyRows(unittest.TestCase):
    def setUp(self):
        # _slice gives a tensor on the current device, so each case runs with its device as the current one
        self.addCleanup(paddle.set_device, paddle.get_device())

    def check(
        self, dtype, src_numel, dst_numel, src_stride, dst_stride, row_numel, num_rows, src_begin=0, dst_begin=0
    ):  # fmt: skip
        src = tensor(np.arange(src_numel), dtype)
        dst = tensor(-np.ones(dst_numel), dtype)
        expected = -np.ones(dst_numel, dtype="float32")
        for row in range(num_rows):
            read = src_begin + row * src_stride
            write = dst_begin + row * dst_stride
            expected[write : write + row_numel] = np.arange(
                read, read + row_numel
            )
        dst._slice(dst_begin, dst_numel)._copy_rows_from(
            src._slice(src_begin, src_numel),
            src_row_stride=src_stride,
            dst_row_stride=dst_stride,
            row_numel=row_numel,
            num_rows=num_rows,
        )
        self.assertEqual(dst.dtype, src.dtype)
        np.testing.assert_array_equal(raw(dst), expected)
        # the source is left as it was
        np.testing.assert_array_equal(raw(src), np.arange(src_numel))

    def test_copies_the_rows(self):
        # (case, src_numel, dst_numel, src_stride, dst_stride, row_numel, num_rows, src_begin, dst_begin)
        cases = (
            ("columns [0, 3) of a [4, 10] matrix into [4, 3]", 40, 12, 10, 3, 3, 4, 0, 0),
            ("columns [7, 10) of a [4, 10] matrix into [4, 3]", 40, 12, 10, 3, 3, 4, 7, 0),
            ("a [4, 3] matrix into columns [2, 5) of [4, 10]", 12, 40, 3, 10, 3, 4, 0, 2),
            ("whole rows, equal strides", 12, 12, 3, 3, 3, 4, 0, 0),
            ("one row", 10, 10, 10, 10, 4, 1, 3, 5),
            ("one element per row", 9, 3, 3, 1, 1, 3, 2, 0),
        )  # fmt: skip
        for device in DEVICES:
            paddle.set_device(device)
            for dtype in DTYPES:
                for case, *shape in cases:
                    with self.subTest(device=device, dtype=dtype, case=case):
                        self.check(dtype, *shape)

    def test_matches_per_row_slice_copies(self):
        """The same destination as copying each row with _slice().copy_(), on a size with many rows."""
        num_rows, src_stride, row_numel, column = 32, 1000, 37, 411
        for device in DEVICES:
            paddle.set_device(device)
            for dtype in DTYPES:
                with self.subTest(device=device, dtype=dtype):
                    src = tensor(np.arange(num_rows * src_stride) % 251, dtype)
                    per_row = paddle.zeros([num_rows * row_numel], dtype)
                    at_once = paddle.zeros([num_rows * row_numel], dtype)
                    for row in range(num_rows):
                        begin = row * src_stride + column
                        per_row._slice(
                            row * row_numel, (row + 1) * row_numel
                        ).copy_(src._slice(begin, begin + row_numel), False)
                    at_once._copy_rows_from(
                        src._slice(column, num_rows * src_stride),
                        src_row_stride=src_stride,
                        dst_row_stride=row_numel,
                        row_numel=row_numel,
                        num_rows=num_rows,
                    )
                    self.assertEqual(at_once._md5sum(), per_row._md5sum())

    def test_invalid_arguments_raise(self):
        def copy(dst, src, src_stride=4, dst_stride=2, row_numel=2, num_rows=3):
            dst._copy_rows_from(
                src,
                src_row_stride=src_stride,
                dst_row_stride=dst_stride,
                row_numel=row_numel,
                num_rows=num_rows,
            )

        for device in DEVICES:
            paddle.set_device(device)
            src = tensor(np.arange(12), "float32")
            dst = tensor(np.zeros(6), "float32")
            buffer = tensor(np.arange(12), "float32")
            cases = (
                ("dtype", lambda: copy(tensor(np.zeros(6), "float16"), src), ValueError, "src is .* but dst is"),
                ("row_numel 0", lambda: copy(dst, src, row_numel=0), ValueError, "must be positive"),
                ("num_rows 0", lambda: copy(dst, src, num_rows=0), ValueError, "must be positive"),
                ("negative num_rows", lambda: copy(dst, src, num_rows=-1), ValueError, "must be positive"),
                ("src stride below row_numel", lambda: copy(dst, src, src_stride=1), ValueError, "row stride must be at least"),
                ("dst stride below row_numel", lambda: copy(dst, src, dst_stride=1), ValueError, "row stride must be at least"),
                ("src too short", lambda: copy(dst, src, src_stride=6), IndexError, "do not fit in the 12 elements of src"),
                ("dst too short", lambda: copy(dst, src, dst_stride=3), IndexError, "do not fit in the 6 elements of dst"),
                ("src stride that overflows", lambda: copy(dst, src, src_stride=2**62), IndexError, "do not fit in the 12 elements of src"),
                ("overlap", lambda: copy(buffer._slice(1, 12), buffer), ValueError, "overlap"),
                ("uninitialized src", lambda: copy(dst, paddle.Tensor()), RuntimeError, "must be initialized"),
            )  # fmt: skip
            for case, call, error, message in cases:
                with (
                    self.subTest(device=device, case=case),
                    self.assertRaisesRegex(error, message),
                ):
                    call()
            # nothing was written by the rejected calls
            np.testing.assert_array_equal(raw(dst), np.zeros(6))

    def test_non_contiguous_raises(self):
        paddle.set_device("cpu")
        matrix = paddle.arange(12, dtype="float32").reshape([3, 4])
        dst = paddle.zeros([6], dtype="float32")
        with self.assertRaisesRegex(ValueError, "must be contiguous"):
            dst._copy_rows_from(
                matrix.transpose([1, 0]),
                src_row_stride=4,
                dst_row_stride=2,
                row_numel=2,
                num_rows=3,
            )

    def test_places_must_match_and_be_cpu_or_gpu(self):
        if not CUDA_GPU:
            # A CPU build has no CUDAPlace / CUDAPinnedPlace to mix in and a
            # ROCm build has no GPU branch of CopyRows; the CPU branch is
            # covered by the other cases.
            self.skipTest("needs a CUDA GPU build")
        cpu = paddle.to_tensor(
            np.arange(12, dtype="float32"), place=paddle.CPUPlace()
        )
        gpu = paddle.to_tensor(
            np.zeros(6, dtype="float32"), place=paddle.CUDAPlace(0)
        )
        with self.assertRaisesRegex(ValueError, "src is on .* but dst is on"):
            gpu._copy_rows_from(
                cpu, src_row_stride=4, dst_row_stride=2, row_numel=2, num_rows=3
            )
        pinned_src = paddle.to_tensor(
            np.arange(12, dtype="float32"), place=paddle.CUDAPinnedPlace()
        )
        pinned_dst = paddle.to_tensor(
            np.zeros(6, dtype="float32"), place=paddle.CUDAPinnedPlace()
        )
        with self.assertRaisesRegex(
            Exception, "CopyRows supports CPU and CUDA GPU tensors"
        ):
            pinned_dst._copy_rows_from(
                pinned_src,
                src_row_stride=4,
                dst_row_stride=2,
                row_numel=2,
                num_rows=3,
            )


if __name__ == "__main__":
    unittest.main()
