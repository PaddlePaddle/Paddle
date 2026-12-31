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

import numpy as np
from op_test import get_places

import paddle


class TestWeightedSampleNeighbors(unittest.TestCase):
    def setUp(self):
        num_nodes = 20
        edges = np.random.randint(num_nodes, size=(100, 2))
        edges = np.unique(edges, axis=0)
        self.edges_id = np.arange(0, len(edges)).astype("int64")
        sorted_edges = edges[np.argsort(edges[:, 1])]

        # Calculate dst index cumsum counts, also means colptr
        dst_count = np.zeros(num_nodes)
        dst_src_dict = {}
        for dst in range(0, num_nodes):
            true_index = sorted_edges[:, 1] == dst
            dst_count[dst] = np.sum(true_index)
            dst_src_dict[dst] = sorted_edges[:, 0][true_index]
        dst_count = dst_count.astype("int64")
        colptr = np.cumsum(dst_count)
        colptr = np.insert(colptr, 0, 0)

        self.row = sorted_edges[:, 0].astype("int64")
        self.colptr = colptr.astype("int64")
        self.nodes = np.unique(np.random.randint(num_nodes, size=5)).astype(
            "int64"
        )
        self.weight = np.ones(self.row.shape[0]).astype("float32")
        self.sample_size = 5
        self.dst_src_dict = dst_src_dict

    def test_sample_result(self):
        paddle.disable_static()
        row = paddle.to_tensor(self.row)
        colptr = paddle.to_tensor(self.colptr)
        nodes = paddle.to_tensor(self.nodes)
        weight = paddle.to_tensor(self.weight)

        out_neighbors, out_count = paddle.geometric.weighted_sample_neighbors(
            row, colptr, weight, nodes, sample_size=self.sample_size
        )
        out_count_cumsum = paddle.cumsum(out_count)
        for i in range(len(out_count)):
            if i == 0:
                neighbors = out_neighbors[0 : out_count_cumsum[i]]
            else:
                neighbors = out_neighbors[
                    out_count_cumsum[i - 1] : out_count_cumsum[i]
                ]
            # Ensure the correct sample size.
            self.assertTrue(
                out_count[i] == self.sample_size
                or out_count[i] == len(self.dst_src_dict[self.nodes[i]])
            )
            # Ensure no repetitive sample neighbors.
            self.assertTrue(
                neighbors.shape[0] == paddle.unique(neighbors).shape[0]
            )
            # Ensure the correct sample neighbors.
            in_neighbors = np.isin(
                neighbors.numpy(), self.dst_src_dict[self.nodes[i]]
            )
            self.assertTrue(np.sum(in_neighbors) == in_neighbors.shape[0])

    def test_sample_result_static(self):
        paddle.enable_static()
        with paddle.static.program_guard(paddle.static.Program()):
            row = paddle.static.data(
                name="row", shape=self.row.shape, dtype=self.row.dtype
            )
            colptr = paddle.static.data(
                name="colptr", shape=self.colptr.shape, dtype=self.colptr.dtype
            )
            weight = paddle.static.data(
                name="weight", shape=self.weight.shape, dtype=self.weight.dtype
            )
            nodes = paddle.static.data(
                name="nodes", shape=self.nodes.shape, dtype=self.nodes.dtype
            )

            (
                out_neighbors,
                out_count,
            ) = paddle.geometric.weighted_sample_neighbors(
                row, colptr, weight, nodes, sample_size=self.sample_size
            )
            exe = paddle.static.Executor(paddle.CPUPlace())
            ret = exe.run(
                feed={
                    'row': self.row,
                    'colptr': self.colptr,
                    'weight': self.weight,
                    'nodes': self.nodes,
                },
                fetch_list=[out_neighbors, out_count],
            )
            out_neighbors, out_count = ret
            out_count_cumsum = np.cumsum(out_count)
            out_neighbors = np.split(out_neighbors, out_count_cumsum)[:-1]
            for neighbors, node, count in zip(
                out_neighbors, self.nodes, out_count
            ):
                self.assertTrue(
                    count == self.sample_size
                    or count == len(self.dst_src_dict[node])
                )
                self.assertTrue(
                    neighbors.shape[0] == np.unique(neighbors).shape[0]
                )
                in_neighbors = np.isin(neighbors, self.dst_src_dict[node])
                self.assertTrue(np.sum(in_neighbors) == in_neighbors.shape[0])

    def test_raise_errors(self):
        paddle.disable_static()
        row = paddle.to_tensor(self.row)
        colptr = paddle.to_tensor(self.colptr)
        weight = paddle.to_tensor(self.weight)
        nodes = paddle.to_tensor(self.nodes)

        def check_eid_error():
            paddle.geometric.weighted_sample_neighbors(
                row,
                colptr,
                weight,
                nodes,
                sample_size=self.sample_size,
                return_eids=True,
            )

        self.assertRaises(ValueError, check_eid_error)

    def test_sample_result_with_eids(self):
        paddle.disable_static()
        row = paddle.to_tensor(self.row)
        colptr = paddle.to_tensor(self.colptr)
        weight = paddle.to_tensor(self.weight)
        nodes = paddle.to_tensor(self.nodes)
        eids = paddle.to_tensor(self.edges_id)

        (
            out_neighbors,
            out_count,
            out_eids,
        ) = paddle.geometric.weighted_sample_neighbors(
            row,
            colptr,
            weight,
            nodes,
            eids=eids,
            sample_size=self.sample_size,
            return_eids=True,
        )

        paddle.enable_static()
        with paddle.static.program_guard(paddle.static.Program()):
            row = paddle.static.data(
                name="row", shape=self.row.shape, dtype=self.row.dtype
            )
            colptr = paddle.static.data(
                name="colptr", shape=self.colptr.shape, dtype=self.colptr.dtype
            )
            weight = paddle.static.data(
                name="weight", shape=self.weight.shape, dtype=self.weight.dtype
            )
            nodes = paddle.static.data(
                name="nodes", shape=self.nodes.shape, dtype=self.nodes.dtype
            )
            eids = paddle.static.data(
                name="eids", shape=self.edges_id.shape, dtype=self.nodes.dtype
            )

            (
                out_neighbors,
                out_count,
                out_eids,
            ) = paddle.geometric.weighted_sample_neighbors(
                row,
                colptr,
                weight,
                nodes,
                sample_size=self.sample_size,
                eids=eids,
                return_eids=True,
            )
            exe = paddle.static.Executor(paddle.CPUPlace())
            ret = exe.run(
                feed={
                    'row': self.row,
                    'colptr': self.colptr,
                    'weight': self.weight,
                    'nodes': self.nodes,
                    'eids': self.edges_id,
                },
                fetch_list=[out_neighbors, out_count, out_eids],
            )


class TestWeightedSampleNeighborsInvalidInputs(unittest.TestCase):
    def test_invalid_nodes_and_csc_metadata(self):
        for place in get_places():
            with paddle.base.dygraph.guard(place):
                for dtype in ['int32', 'int64']:
                    row = paddle.to_tensor([0], dtype=dtype)
                    colptr = paddle.to_tensor([0, 1], dtype=dtype)
                    weight = paddle.to_tensor([1.0], dtype='float32')

                    for bad_nodes in [[3], [1], [-1]]:
                        nodes = paddle.to_tensor(bad_nodes, dtype=dtype)
                        with self.assertRaises(ValueError):
                            paddle.geometric.weighted_sample_neighbors(
                                row, colptr, weight, nodes, sample_size=1
                            )

                    valid_node = paddle.to_tensor([0], dtype=dtype)
                    for bad_colptr in [[0], [2, 1], [-1, 1], [0, 3]]:
                        colptr_bad = paddle.to_tensor(bad_colptr, dtype=dtype)
                        with self.assertRaises(ValueError):
                            paddle.geometric.weighted_sample_neighbors(
                                row,
                                colptr_bad,
                                weight,
                                valid_node,
                                sample_size=1,
                            )

                    row_two = paddle.to_tensor([0, 1], dtype=dtype)
                    colptr_two = paddle.to_tensor([0, 2], dtype=dtype)
                    with self.assertRaises(ValueError):
                        paddle.geometric.weighted_sample_neighbors(
                            row_two,
                            colptr_two,
                            weight,
                            valid_node,
                            sample_size=1,
                        )

                    short_eids = paddle.to_tensor([], dtype=dtype)
                    with self.assertRaises(ValueError):
                        paddle.geometric.weighted_sample_neighbors(
                            row,
                            colptr,
                            weight,
                            valid_node,
                            eids=short_eids,
                            sample_size=1,
                            return_eids=True,
                        )

    def test_valid_edge_cases_and_medium_sample_size(self):
        for place in get_places():
            with paddle.base.dygraph.guard(place):
                for dtype in ['int32', 'int64']:
                    row = paddle.to_tensor([10, 20, 30, 40, 50], dtype=dtype)
                    colptr = paddle.to_tensor([0, 5], dtype=dtype)
                    weight = paddle.to_tensor(
                        [1.0, 2.0, 3.0, 4.0, 5.0], dtype='float32'
                    )
                    node = paddle.to_tensor([0], dtype=dtype)

                    # 0 < k < degree without eids (guards optional eids vector)
                    out_sub, cnt_sub = (
                        paddle.geometric.weighted_sample_neighbors(
                            row,
                            colptr,
                            weight,
                            node,
                            sample_size=3,
                            return_eids=False,
                        )
                    )
                    self.assertEqual(cnt_sub.numpy().tolist(), [3])
                    sub_vals = out_sub.numpy().tolist()
                    self.assertEqual(len(sub_vals), 3)
                    self.assertEqual(len(set(sub_vals)), 3)
                    self.assertTrue(
                        set(sub_vals).issubset({10, 20, 30, 40, 50})
                    )

                    # sample_size == -1 samples all neighbors (guards inverted start/end)
                    out_all, cnt_all = (
                        paddle.geometric.weighted_sample_neighbors(
                            row, colptr, weight, node, sample_size=-1
                        )
                    )
                    self.assertEqual(cnt_all.numpy().tolist(), [5])
                    self.assertEqual(
                        sorted(out_all.numpy().tolist()), [10, 20, 30, 40, 50]
                    )

                    # sample_size == 0 returns empty output (separated from k == -1)
                    out_zero, cnt_zero = (
                        paddle.geometric.weighted_sample_neighbors(
                            row, colptr, weight, node, sample_size=0
                        )
                    )
                    self.assertEqual(cnt_zero.numpy().tolist(), [0])
                    self.assertEqual(out_zero.numpy().tolist(), [])

                    # Empty batch (bs == 0) avoids zero-grid kernel launches
                    empty_nodes = paddle.to_tensor([], dtype=dtype)
                    out_empty, cnt_empty = (
                        paddle.geometric.weighted_sample_neighbors(
                            row, colptr, weight, empty_nodes, sample_size=2
                        )
                    )
                    self.assertEqual(cnt_empty.numpy().tolist(), [])
                    self.assertEqual(out_empty.numpy().tolist(), [])

                    # sample_size in 321..384 exercises func_array index 4 (never OOB 7)
                    deg = 400
                    row_big = paddle.to_tensor(np.arange(deg), dtype=dtype)
                    colptr_big = paddle.to_tensor([0, deg], dtype=dtype)
                    weight_big = paddle.ones([deg], dtype='float32')
                    out_med, cnt_med = (
                        paddle.geometric.weighted_sample_neighbors(
                            row_big,
                            colptr_big,
                            weight_big,
                            node,
                            sample_size=350,
                        )
                    )
                    self.assertEqual(cnt_med.numpy().tolist(), [350])
                    med_vals = out_med.numpy().tolist()
                    self.assertEqual(len(med_vals), 350)
                    self.assertEqual(len(set(med_vals)), 350)
                    self.assertTrue(all(0 <= v < deg for v in med_vals))


if __name__ == "__main__":
    unittest.main()
