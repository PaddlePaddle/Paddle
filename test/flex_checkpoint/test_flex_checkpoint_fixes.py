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

import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from safetensors.numpy import save_file

import paddle
from paddle.distributed.flex_checkpoint.aoa.aoa_engine import AOAEngine
from paddle.distributed.flex_checkpoint.dcp.key_validation import (
    ShapeMismatchInfo,
    raise_on_shape_mismatches,
)
from paddle.distributed.flex_checkpoint.dcp.load_state_dict import (
    _metadata_manager,
    load_merged_state_dict,
    load_state_dict,
    merge_sharded_state_dict,
)
from paddle.distributed.flex_checkpoint.dcp.resharder import (
    _check_same_global_shape,
    assign_sharded_weight,
)
from paddle.distributed.flex_checkpoint.dcp.save_state_dict import (
    save_state_dict,
)
from paddle.distributed.flex_checkpoint.dcp.sharded_weight import (
    ShardedWeight,
    ShardedWeightDesc,
)

paddle.set_device("cpu")
SENTINEL = -777.0


def shards(key, shape, n, axis=1, dtype="float32"):
    step = shape[axis] // n
    out = []
    for i in range(n):
        local = list(shape)
        local[axis] = step
        offset = [0] * len(shape)
        offset[axis] = i * step
        out.append(
            ShardedWeightDesc(
                key, tuple(local), tuple(shape), tuple(offset), dtype
            )
        )
    return out


def engine(statements, src, dst):
    return AOAEngine(
        {"aoa_statements": statements, "enable_traceback": False}, src, dst
    )


def sharded(key, shape, dtype="float32"):
    tensor = paddle.full(shape, SENTINEL, dtype=dtype)
    return ShardedWeight(
        key, tensor, tuple(shape), tuple(shape), (0,) * len(shape)
    )


class TestShardNumInference(unittest.TestCase):
    """Shard info only propagates through one-to-one statements."""

    REFUSED = "Reference chain resolution failed"

    def _refused(self, statements, src, dst):
        with self.assertRaisesRegex(AssertionError, self.REFUSED):
            engine(statements, src, dst)

    def test_split_on_source_side(self):
        for n in (1, 2):
            self._refused(
                ["big -> x, y, axis=1", "x -> dst, fused_ffn"],
                {"big": shards("big", (4, 16), n)},
                {"dst": shards("dst", (4, 8), 1)},
            )

    def test_concat_on_source_side(self):
        self._refused(
            ["a, b -> c, axis=1", "c -> dst, fused_ffn"],
            {"a": shards("a", (4, 8), 2), "b": shards("b", (4, 8), 2)},
            {"dst": shards("dst", (4, 16), 1)},
        )

    def test_concat_on_destination_side(self):
        self._refused(
            ["src -> tmp, fused_ffn", "tmp, other -> dst, axis=1"],
            {
                "src": shards("src", (4, 8), 1),
                "other": shards("other", (4, 8), 1),
            },
            {"dst": shards("dst", (4, 16), 2)},
        )

    def test_split_on_destination_side(self):
        self._refused(
            ["src -> tmp, fused_ffn", "tmp -> d1, d2, axis=1"],
            {"src": shards("src", (4, 8), 1)},
            {"d1": shards("d1", (4, 4), 2), "d2": shards("d2", (4, 4), 2)},
        )

    def test_variable_used_by_several_statements(self):
        for order in (["tmp -> d1", "tmp -> d2"], ["tmp -> d2", "tmp -> d1"]):
            self._refused(
                ["src -> tmp, fused_ffn", *order],
                {"src": shards("src", (4, 8), 1)},
                {"d1": shards("d1", (4, 8), 2), "d2": shards("d2", (4, 8), 4)},
            )

    def test_one_to_one_chain_propagates(self):
        eng = engine(
            ["src^T -> t1", "t1 -> t2", "t2 -> dst, fused_ffn"],
            {"src": shards("src", (8, 4), 2, axis=0)},
            {"dst": shards("dst", (4, 8), 4)},
        )
        self.assertEqual(eng.context.get_src_state_shard_num("t2"), 2)

    def test_macro_on_states_used_by_several_statements(self):
        # The states themselves are never resolved through the chain.
        engine(
            ["src -> d1, fused_ffn", "src -> d2"],
            {"src": shards("src", (4, 8), 2)},
            {"d1": shards("d1", (4, 8), 4), "d2": shards("d2", (4, 8), 2)},
        )


class _CkptCase(unittest.TestCase):
    def setUp(self):
        self.path = tempfile.mkdtemp()
        self.a = paddle.arange(32, dtype="float32").reshape([4, 8])
        _metadata_manager.clear()

    def tearDown(self):
        shutil.rmtree(self.path, ignore_errors=True)


class TestOneSourceManyTargets(_CkptCase):
    """One checkpoint tensor assigned to several targets."""

    def setUp(self):
        super().setUp()
        save_state_dict({"a": self.a}, self.path)
        # A receive buffer that is never filled must not look loaded.
        self._empty = paddle.empty
        paddle.empty = lambda shape, dtype=None, **kw: paddle.full(
            shape, -555.0, dtype=dtype or "float32"
        )

    def tearDown(self):
        paddle.empty = self._empty
        super().tearDown()

    def _check(self, statements, targets, expect):
        sd = {k: sharded(k, shape, dt) for k, (shape, dt) in targets.items()}
        load_state_dict(
            sd, self.path, aoa_config={"aoa_statements": statements}
        )
        a = self.a.numpy()
        for key, fn in expect.items():
            np.testing.assert_array_equal(
                sd[key].local_tensor.astype("float32").numpy(),
                fn(a),
                err_msg=f"{key} with {statements}",
            )

    def test_two_renames(self):
        self._check(
            ["a -> b", "a -> c"],
            {"b": ((4, 8), "float32"), "c": ((4, 8), "float32")},
            {"b": lambda a: a, "c": lambda a: a},
        )

    def test_rename_and_transpose_either_order(self):
        self._check(
            ["a -> b", "a^T -> c"],
            {"b": ((4, 8), "float32"), "c": ((8, 4), "float32")},
            {"b": lambda a: a, "c": lambda a: a.T},
        )
        self._check(
            ["a^T -> b", "a -> c"],
            {"b": ((8, 4), "float32"), "c": ((4, 8), "float32")},
            {"b": lambda a: a.T, "c": lambda a: a},
        )

    def test_regions_sharing_an_offset(self):
        self._check(
            ["a -> b", "a -> c, d, axis=0"],
            {
                "b": ((4, 8), "float32"),
                "c": ((2, 8), "float32"),
                "d": ((2, 8), "float32"),
            },
            {"b": lambda a: a, "c": lambda a: a[:2], "d": lambda a: a[2:]},
        )

    def test_regions_sharing_an_offset_smaller_first(self):
        self._check(
            ["a -> b, d, axis=0", "a -> z"],
            {
                "b": ((2, 8), "float32"),
                "d": ((2, 8), "float32"),
                "z": ((4, 8), "float32"),
            },
            {"b": lambda a: a[:2], "d": lambda a: a[2:], "z": lambda a: a},
        )

    def test_two_postprocess_lists(self):
        self._check(
            ['a -> b, dtype="float16"', "a^T -> c"],
            {"b": ((4, 8), "float16"), "c": ((8, 4), "float32")},
            {"b": lambda a: a, "c": lambda a: a.T},
        )


class TestHFMetadataInMemory(_CkptCase):
    """Nothing is written into a HuggingFace checkpoint."""

    def _save(self, tensors):
        save_file(tensors, os.path.join(self.path, "model.safetensors"))

    def _load(self, shapes):
        sd = {k: paddle.zeros(s, dtype="float32") for k, s in shapes.items()}
        load_state_dict(sd, self.path, safetensors=True)
        return {k: float(v.sum()) for k, v in sd.items()}

    def test_no_file_written_and_manager_released(self):
        self._save({"w": np.ones((4, 8), "float32")})
        self.assertEqual(self._load({"w": (4, 8)}), {"w": 32.0})
        self.assertEqual(os.listdir(self.path), ["model.safetensors"])
        self.assertTrue(_metadata_manager.is_metadata_list_empty())

    def test_checkpoint_replaced_in_place(self):
        self._save({"w": np.ones((4, 8), "float32")})
        self._load({"w": (4, 8)})
        self._save(
            {"w": np.ones((2, 8), "float32"), "w2": np.ones((4,), "float32")}
        )
        self.assertEqual(
            self._load({"w": (2, 8), "w2": (4,)}), {"w": 16.0, "w2": 4.0}
        )

    def test_merged_load_writes_no_file(self):
        self._save({"w": np.ones((4, 8), "float32")})
        merged = load_merged_state_dict(self.path, safetensors=True)
        self.assertEqual(float(merged["w"].sum()), 32.0)
        self.assertEqual(os.listdir(self.path), ["model.safetensors"])

    def test_merge_writes_no_file_into_the_source(self):
        self._save({"w": np.ones((4, 8), "float32")})
        save_path = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, save_path, ignore_errors=True)
        merge_sharded_state_dict(self.path, save_path, safetensors=True)
        self.assertEqual(os.listdir(self.path), ["model.safetensors"])
        self.assertTrue(os.listdir(save_path))

    def test_legacy_generated_files_are_ignored(self):
        self._save({"w": np.ones((4, 8), "float32")})
        legacy = os.path.join(self.path, "flex-ckpt.auto_generated.metadata")
        for name in (legacy, legacy + ".lock"):
            with open(name, "wb") as f:
                f.write(b"stale")
        self.assertEqual(self._load({"w": (4, 8)}), {"w": 32.0})


class TestShapeMismatchIsAnError(_CkptCase):
    """A shape mismatch is refused on every path."""

    def setUp(self):
        super().setUp()
        save_state_dict({"w": paddle.ones([4, 8], dtype="float32")}, self.path)

    def test_every_path_raises(self):
        for shape in ([4, 6], [4, 10], [2, 8]):
            with (
                self.subTest(shape=shape, path="tensor"),
                self.assertRaisesRegex(ValueError, "differ in shape"),
            ):
                load_state_dict(
                    {"w": paddle.zeros(shape, dtype="float32")}, self.path
                )
            with (
                self.subTest(shape=shape, path="sharded"),
                self.assertRaisesRegex(ValueError, "differ in shape"),
            ):
                load_state_dict({"w": sharded("w", shape)}, self.path)
            with (
                self.subTest(shape=shape, path="aoa"),
                self.assertRaisesRegex(ValueError, "differ in shape"),
            ):
                load_state_dict(
                    {"w": sharded("w", shape)},
                    self.path,
                    aoa_config={"aoa_statements": []},
                )
            with (
                self.subTest(shape=shape, path="assign_sharded_weight"),
                self.assertRaisesRegex(ValueError, "Shape mismatch"),
            ):
                assign_sharded_weight(sharded("w", [4, 8]), sharded("w", shape))

    def test_states_are_listed_once(self):
        mismatches = [
            ShapeMismatchInfo(f"w{i}", (4, 8), (4, 6)) for i in range(25)
        ]
        emit = "paddle.distributed.flex_checkpoint.dcp.key_validation._emit"
        # Not in the load report yet: listed there, truncated.
        with (
            patch(emit) as mock_emit,
            self.assertRaisesRegex(ValueError, "25 state") as raised,
        ):
            raise_on_shape_mismatches(mismatches, self.path)
        lines = mock_emit.call_args[0][0]
        self.assertTrue(
            any("w0: ckpt=[4, 8] vs model=[4, 6]" in l for l in lines)
        )
        self.assertTrue(any("and 5 more" in l for l in lines))
        self.assertNotIn("w0", str(raised.exception))
        # Already in the load report: nothing more is printed.
        with (
            patch(emit) as mock_emit,
            self.assertRaisesRegex(ValueError, "25 state"),
        ):
            raise_on_shape_mismatches(mismatches, self.path, reported=True)
        mock_emit.assert_not_called()
        raise_on_shape_mismatches([], self.path)

    def test_unrecorded_global_shape_is_not_checked(self):
        _check_same_global_shape("w", None, (4, 8))
        _check_same_global_shape("w", (4, 8), None)

    def test_manager_is_cleared_after_a_mismatch(self):
        for name, aoa_config in (
            ("standard", None),
            ("aoa", {"aoa_statements": []}),
        ):
            with self.subTest(path=name):
                target = (
                    {"w": sharded("w", [4, 6])}
                    if aoa_config is not None
                    else {"w": paddle.zeros([4, 6], dtype="float32")}
                )
                with self.assertRaisesRegex(ValueError, "differ in shape"):
                    load_state_dict(target, self.path, aoa_config=aoa_config)
                self.assertTrue(_metadata_manager.is_metadata_list_empty())
                # The next load reads the metadata again instead of reusing
                # the one cached by the failed call.
                target = {"w": paddle.zeros([4, 8], dtype="float32")}
                load_state_dict(target, self.path)
                self.assertEqual(float(target["w"].sum()), 32.0)

    def test_engine_reports_the_states_that_differ(self):
        src = {
            "w": shards("w", (4, 8), 1),
            "w.moment1_0": shards("w.moment1_0", (4, 8), 1),
        }
        dst = {
            "w": shards("w", (4, 6), 1),
            "w.moment1_0": shards("w.moment1_0", (4, 6), 1),
        }
        self.assertEqual(
            engine([], src, dst).destination_shape_mismatches(),
            [
                ("w", (4, 8), (4, 6)),
                ("w.moment1_0", (4, 8), (4, 6)),
            ],
        )

    def test_engine_skips_states_without_a_produced_shape(self):
        src = {"w": shards("w", (4, 8), 1)}
        dst = {
            "w": shards("w", (4, 8), 1),
            # Randomly initialized: nothing in the checkpoint to compare with.
            "extra": shards("extra", (3, 4), 1),
            # Scalar optimizer state: loaded whole, whatever its shape.
            "w.beta1_pow_acc_0": [
                ShardedWeightDesc(
                    "w.beta1_pow_acc_0", (1,), (1,), (0,), "float32"
                )
            ],
        }
        eng = engine(["_ -> extra"], src, dst)
        self.assertEqual(eng.destination_shape_mismatches(), [])
        # Without destination states there is nothing to compare.
        self.assertEqual(
            engine([], src, None).destination_shape_mismatches(), []
        )

    def test_intended_difference_stated_in_aoa(self):
        # Keep the first half of the checkpoint tensor, drop the second.
        target = sharded("w", [2, 8])
        load_state_dict(
            {"w": target},
            self.path,
            aoa_config={
                "aoa_statements": ["w -> w, w_rest, axis=0", "w_rest -> _"]
            },
        )
        self.assertEqual(float(target.local_tensor.sum()), 16.0)

    def test_matching_shapes_still_load(self):
        target = paddle.zeros([4, 8], dtype="float32")
        load_state_dict({"w": target}, self.path)
        self.assertEqual(float(target.sum()), 32.0)


if __name__ == "__main__":
    unittest.main()
