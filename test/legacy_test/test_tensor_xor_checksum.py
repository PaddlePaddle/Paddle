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

import json
import os
import tempfile
import unittest
from functools import reduce

import numpy as np

import paddle


def ref_layout(nbytes, regions):
    # OpGuard flat-u32-le-v1: earlier regions take the remainder words.
    base, rem = divmod((nbytes + 3) // 4, regions)
    ranges, start = [], 0
    for r in range(regions):
        end = start + base + (r < rem)
        ranges.append([min(4 * start, nbytes), min(4 * end, nbytes)])
        start = end
    return ranges


def ref_signature(raw, regions):
    nbytes = len(raw)
    padded = raw + b"\0" * (-nbytes % 4)
    words = np.frombuffer(padded, dtype="<u4")
    base, rem = divmod(len(words), regions)
    sig, start = [], 0
    for r in range(regions):
        end = start + base + (r < rem)
        sig.append(int(np.bitwise_xor.reduce(words[start:end], initial=0)))
        start = end
    return sig


def raw_bytes(t):
    # numpy() returns the logical (contiguous) order; bf16 keeps its bits.
    return np.ascontiguousarray(t.numpy()).tobytes()


class TestTensorXorChecksum(unittest.TestCase):
    def setUp(self):
        paddle.disable_static()
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "checksum.txt")

    def tearDown(self):
        paddle.set_flags(
            {
                "FLAGS_tensor_checksum_output_path": "",
                "FLAGS_tensor_checksum_output_format": "text",
                "FLAGS_tensor_checksum_regions": 4,
                "FLAGS_tensor_checksum_algo": "xor",
            }
        )
        self.tmp.cleanup()

    def dump(self, fn, fmt="jsonl", regions=4, algo="xor"):
        if os.path.exists(self.path):
            os.remove(self.path)
        paddle.set_flags(
            {
                "FLAGS_tensor_checksum_output_format": fmt,
                "FLAGS_tensor_checksum_regions": regions,
                "FLAGS_tensor_checksum_algo": algo,
                "FLAGS_tensor_checksum_output_path": self.path,
            }
        )
        try:
            out = fn()
        finally:
            paddle.set_flags({"FLAGS_tensor_checksum_output_path": ""})
        with open(self.path) as f:
            lines = f.read().splitlines()
        return out, lines

    def record(self, fn, regions=4):
        out, lines = self.dump(fn, regions=regions)
        recs = [json.loads(line) for line in lines]
        rec = [r for r in recs if r["name"] == out.name]
        self.assertEqual(len(rec), 1, lines)
        return out, rec[0]

    def check(self, fn, regions=4):
        out, rec = self.record(fn, regions)
        raw = raw_bytes(out)
        layout = rec["xor_sig_layout"]
        self.assertEqual(rec["xor_sig_mode"], "bytes")
        self.assertEqual(layout["scheme"], "flat-u32-le-v1")
        self.assertEqual(layout["regions"], regions)
        self.assertEqual(layout["logical_nbytes"], len(raw))
        self.assertEqual(layout["byte_ranges"], ref_layout(len(raw), regions))
        self.assertEqual(rec["xor_signature"], ref_signature(raw, regions))
        self.assertEqual(rec["shape"], list(out.shape))
        self.assertEqual(rec["numel"], out.size)
        return rec

    def places(self):
        places = ["cpu"]
        if paddle.is_compiled_with_cuda():
            places.append("gpu")
        return places

    def test_word_tail_and_regions(self):
        for place in self.places():
            paddle.set_device(place)
            # >= 4096 bytes takes the GPU kernel, smaller ones the host copy
            for nbytes in [1, 2, 4, 5, 8, 37, 4095, 4096, 4099, 65537]:
                x = paddle.to_tensor(
                    (np.arange(1, nbytes + 1) * 37).astype("uint8")
                )
                for regions in [1, 2, 3, 4, 64]:
                    with self.subTest(place=place, n=nbytes, r=regions):
                        rec = self.check(lambda: paddle.assign(x), regions)
                        self.assertEqual(rec["dtype"], "torch.uint8")

    def test_dtypes_and_identity(self):
        rng = np.random.default_rng(0)
        for place in self.places():
            paddle.set_device(place)
            for dtype in ["float32", "float16", "bfloat16", "int64", "bool"]:
                x = paddle.to_tensor(rng.standard_normal((3, 7))).astype(dtype)
                with self.subTest(place=place, dtype=dtype):
                    rec = self.check(lambda: paddle.assign(x), 4)
                    self.assertEqual(rec["dtype"], "torch." + dtype)
                    one = self.check(lambda: paddle.assign(x), 1)
                    self.assertEqual(
                        reduce(lambda a, b: a ^ b, rec["xor_signature"]),
                        one["xor_signature"][0],
                    )

    def test_empty(self):
        for place in self.places():
            paddle.set_device(place)
            x = paddle.zeros([0, 3], dtype="float32")
            rec = self.check(lambda: paddle.assign(x), 4)
            self.assertEqual(rec["xor_signature"], [0, 0, 0, 0])

    def test_non_contiguous_and_offset(self):
        for place in self.places():
            paddle.set_device(place)
            x = paddle.arange(24, dtype="float32").reshape([4, 6])
            self.check(lambda: paddle.transpose(x, [1, 0]), 4)
            b = paddle.to_tensor(np.arange(1, 12, dtype="int8"))
            # small tensor: GPU copies to the host (see the size threshold)
            self.check(lambda: b[1:], 3)
            # >= 4096 bytes but byte offset 1 is not 4-aligned: the GPU copy
            # also takes the host path
            c = paddle.to_tensor(np.arange(5000, dtype="int32").astype("uint8"))
            self.check(lambda: c[1:], 4)

    def test_device_string(self):
        for place in self.places():
            paddle.set_device(place)
            x = paddle.ones([2], dtype="float32")
            _, rec = self.record(lambda: paddle.assign(x))
            self.assertEqual(
                rec["device"], "cpu" if place == "cpu" else "cuda:0"
            )

    def test_text_format_unchanged(self):
        x = paddle.to_tensor(np.arange(10, dtype="int32"))
        out, lines = self.dump(lambda: paddle.assign(x), fmt="text")
        line = [ln for ln in lines if ln.startswith(out.name + ":")]
        self.assertEqual(len(line), 1, lines)
        expect = ref_signature(raw_bytes(out), 1)[0]
        self.assertEqual(line[0], f"{out.name}:{expect:08x}")

    def test_invalid_flags(self):
        x = paddle.ones([2])
        with self.assertRaises(ValueError):
            self.dump(lambda: paddle.assign(x), regions=0)
        with self.assertRaises(ValueError):
            self.dump(lambda: paddle.assign(x), regions=65)
        with self.assertRaises(ValueError):
            self.dump(lambda: paddle.assign(x), fmt="text", algo="sha1")
        with self.assertRaises(ValueError):
            self.dump(lambda: paddle.assign(x), fmt="jsonl", algo="md5")

    def test_json_name_escaping(self):
        # assign(x, output=y) is in-place, so the dumped record keeps y's name.
        src = paddle.ones([2], dtype="float32")
        weird = 'a"b\\c\n\b\f\r\t\x01\x1f'
        y = paddle.ones([2], dtype="float32")
        y.name = weird
        _, lines = self.dump(lambda: paddle.assign(src, output=y))
        recs = [json.loads(line) for line in lines]  # every line must parse
        self.assertEqual(len([r for r in recs if r["name"] == weird]), 1, lines)

    def test_api_rejects_undefined_and_sparse(self):
        from paddle.base import core

        # A default Tensor() is a valid empty tensor (holder present, like
        # zeros([0, n])) and is checksummed as zeros; the undefined state is
        # the one with no impl, which _clear() produces.
        undefined = paddle.ones([2], dtype="float32")
        undefined._clear()
        with self.assertRaises(ValueError):
            core.eager.tensor_xor_checksum(undefined, 4)
        sp = paddle.sparse.sparse_coo_tensor(
            paddle.to_tensor([[0, 1], [1, 0]], dtype="int64"),
            paddle.to_tensor([1.0, 2.0]),
            [2, 2],
        )
        with self.assertRaises(NotImplementedError):
            core.eager.tensor_xor_checksum(sp, 4)

    def test_eager_api(self):
        from paddle.base import core

        for place in self.places():
            paddle.set_device(place)
            x = paddle.to_tensor(np.arange(1, 38, dtype="uint8"))
            raw = raw_bytes(x)
            for regions in [1, 3, 4, 64]:
                with self.subTest(place=place, r=regions):
                    self.assertEqual(
                        core.eager.tensor_xor_checksum(x, regions),
                        ref_signature(raw, regions),
                    )
            # regions defaults to 1
            self.assertEqual(
                core.eager.tensor_xor_checksum(x),
                [ref_signature(raw, 1)[0]],
            )
            # a stride view is made contiguous before reducing
            m = paddle.arange(24, dtype="float32").reshape([4, 6])
            view = paddle.transpose(m, [1, 0])
            self.assertEqual(
                core.eager.tensor_xor_checksum(view, 4),
                ref_signature(raw_bytes(view), 4),
            )
            empty = paddle.zeros([0, 2], dtype="float32")
            self.assertEqual(
                core.eager.tensor_xor_checksum(empty, 4), [0, 0, 0, 0]
            )
            with self.assertRaises(ValueError):
                core.eager.tensor_xor_checksum(x, 0)


if __name__ == "__main__":
    unittest.main()
