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

import test_communication_api_base as test_base

import paddle
from paddle.base import core

_MIN_NCCL_VERSION = 21801


class TestCommunicationNcclSplit(test_base.CommunicationTestDistBase):
    def setUp(self):
        if not paddle.is_compiled_with_cuda() or paddle.is_compiled_with_rocm():
            self.skipTest("ncclCommSplit requires a CUDA/NCCL build")
        if core.nccl_version() < _MIN_NCCL_VERSION:
            self.skipTest("ncclCommSplit requires NCCL 2.18.1 or newer")
        super().setUp(num_of_devices=2)

    def test_nccl_split(self):
        self.run_test_case("communication_nccl_split_dygraph.py")

    def tearDown(self):
        super().tearDown()


if __name__ == "__main__":
    unittest.main()
