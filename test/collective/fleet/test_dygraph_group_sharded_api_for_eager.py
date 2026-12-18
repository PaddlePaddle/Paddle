# Copyright (c) 2022 PaddlePaddle Authors. All Rights Reserved.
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

from legacy_test.test_parallel_dygraph_dataparallel import (
    TestMultipleAccelerators,
)


class TestDygraphGroupSharded(TestMultipleAccelerators):
    # check group sharded logic as well as the accuracy with single mode
    def test_dygraph_group_sharded(self):
        self.run_mnist_2accelerators('dygraph_group_sharded_api_eager.py')

    # check stage3 for some functions.
    def test_dygraph_group_sharded_stage3(self):
        self.run_mnist_2accelerators('dygraph_group_sharded_stage3_eager.py')

    # check dygraph fsdp for some functions.
    def test_dygraph_group_fsdp(self):
        self.run_mnist_2accelerators('dygraph_group_fsdp.py')

    def test_stage1_with_fsdp_modules(self):
        self.run_mnist_2accelerators('dygraph_stage1_with_fsdp_modules.py')

    # check dygraph fsdp fp8 param gather with expert weights sharded.
    def test_dygraph_group_fsdp_fp8(self):
        self.run_mnist_2accelerators('dygraph_group_fsdp_fp8.py')

    # check dygraph fsdp sums sequence-parallel grads over tp=2.
    def test_dygraph_group_fsdp_sp(self):
        self.run_mnist_2accelerators('dygraph_group_fsdp_sp.py')


if __name__ == "__main__":
    unittest.main()
