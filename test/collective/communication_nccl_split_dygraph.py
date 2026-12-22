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

import ctypes

import numpy as np

import paddle
import paddle.distributed as dist
from paddle.distributed.collective import _nccl_symmetric_empty
from paddle.distributed.communication.group import Group

GIN_UNAVAILABLE_MESSAGE = (
    "The GIN primitives of ProcessGroupNCCL are not available"
)


class NcclSplitTestCase:
    def __init__(self):
        dist.init_parallel_env()
        self._rank = dist.get_rank()
        self._world = dist.get_world_size()
        assert self._world == 2, self._world

    def test_lazy_parent_and_reorder(self):
        # Create a fresh group without running any collective first so Split()
        # exercises lazy initialization of the parent NCCL communicator.
        parent_group = dist.new_group([0, 1])
        parent_pg = parent_group.process_group

        child_pg = parent_pg.split(color=0, key=1 - self._rank)
        assert child_pg is not None
        assert child_pg.size() == 2, child_pg.size()
        assert child_pg.rank() == 1 - self._rank, child_pg.rank()
        assert child_pg.gid() <= -2, child_pg.gid()
        assert child_pg.gid() != parent_pg.gid()

        # Global ranks ordered by child_pg rank: [1, 0].
        child_group = Group(
            child_pg.rank(),
            child_pg.gid(),
            [1, 0],
            pg=child_pg,
            name="split_reorder",
        )
        t = paddle.to_tensor([float(self._rank + 1), float(self._rank + 10)])
        dist.all_reduce(t, op=dist.ReduceOp.SUM, group=child_group)
        np.testing.assert_allclose(t.numpy(), [3.0, 21.0])

        # Broadcast from global rank 1 (which is rank 0 in child_group).
        b = paddle.full([4], float(self._rank + 7), dtype="float32")
        dist.broadcast(b, src=1, group=child_group)
        np.testing.assert_allclose(b.numpy(), [8.0, 8.0, 8.0, 8.0])

        dist.barrier(group=child_group)
        child_pg.shutdown()

    def test_different_colors(self):
        parent_pg = dist.group.WORLD.process_group
        child_pg = parent_pg.split(color=self._rank, key=0)
        assert child_pg is not None
        assert child_pg.size() == 1, child_pg.size()
        assert child_pg.rank() == 0, child_pg.rank()
        assert child_pg.gid() <= -2, child_pg.gid()

        val = float(self._rank * 10 + 3)
        t = paddle.full([4], val, dtype="float32")
        task = child_pg.all_reduce(t, dist.ReduceOp.SUM, True)
        task.wait()
        np.testing.assert_allclose(t.numpy(), [val] * 4)
        child_pg.shutdown()

    def test_nocolor(self):
        parent_pg = dist.group.WORLD.process_group

        # Rank 0 participates (color=0), rank 1 opts out (color=-1).
        color = 0 if self._rank == 0 else -1
        child_pg = parent_pg.split(color=color, key=0)
        if self._rank == 1:
            assert child_pg is None, child_pg
        else:
            assert child_pg is not None
            assert child_pg.size() == 1
            assert child_pg.rank() == 0
            t = paddle.full([2], 5.0, dtype="float32")
            child_pg.all_reduce(t, dist.ReduceOp.SUM, True).wait()
            np.testing.assert_allclose(t.numpy(), [5.0, 5.0])
            child_pg.shutdown()

        # Any negative color maps to NCCL_SPLIT_NOCOLOR.
        color2 = -2 if self._rank == 0 else 0
        child_pg2 = parent_pg.split(color=color2, key=0)
        if self._rank == 0:
            assert child_pg2 is None, child_pg2
        else:
            assert child_pg2 is not None
            assert child_pg2.size() == 1
            assert child_pg2.rank() == 0
            child_pg2.shutdown()

    def test_nested_split_and_lifecycle(self):
        parent_pg = dist.group.WORLD.process_group
        child_pg = parent_pg.split(color=0, key=self._rank)
        assert child_pg is not None
        grandchild_pg = child_pg.split(color=0, key=self._rank)
        assert grandchild_pg is not None
        assert grandchild_pg.size() == 2
        assert grandchild_pg.rank() == self._rank
        assert grandchild_pg.gid() != child_pg.gid()

        t = paddle.full([2], float(self._rank + 1), dtype="float32")
        grandchild_pg.all_reduce(t, dist.ReduceOp.SUM, True).wait()
        np.testing.assert_allclose(t.numpy(), [3.0, 3.0])

        try:
            grandchild_pg.restart()
            raise AssertionError("restart() on split PG should fail")
        except NotImplementedError:
            pass

        # Shutdown must be idempotent.
        grandchild_pg.shutdown()
        grandchild_pg.shutdown()
        child_pg.shutdown()

    def test_gin_on_split_comm(self):
        parent_pg = dist.group.WORLD.process_group
        child_pg = parent_pg.split(color=0, key=self._rank)
        assert child_pg is not None
        try:
            dev_comm_info = child_pg.get_or_create_dev_comm(2)
        except RuntimeError as err:
            if GIN_UNAVAILABLE_MESSAGE in str(err):
                child_pg.shutdown()
                return
            raise

        assert dev_comm_info["rank"] == self._rank, dev_comm_info
        assert dev_comm_info["nranks"] == 2, dev_comm_info
        assert dev_comm_info["lsa_rank"] == self._rank, dev_comm_info
        assert dev_comm_info["lsa_size"] == 2, dev_comm_info
        assert dev_comm_info["gin_context_count"] >= 1, dev_comm_info

        buf = _nccl_symmetric_empty([1024], paddle.float32)
        buf.zero_()
        win = child_pg.register_comm_buffer(buf)
        assert win != 0, win

        host_win, cpu_ptr, host_bytes = child_pg.alloc_host_window(4096)
        assert host_win != 0 and cpu_ptr != 0 and host_bytes >= 4096
        ctypes.c_uint64.from_address(cpu_ptr).value = self._rank + 1

        child_group = Group(
            child_pg.rank(), child_pg.gid(), [0, 1], pg=child_pg
        )
        dist.barrier(group=child_group)
        child_pg.shutdown()

    def run(self):
        for name in (
            "test_lazy_parent_and_reorder",
            "test_different_colors",
            "test_nocolor",
            "test_nested_split_and_lifecycle",
            "test_gin_on_split_comm",
        ):
            getattr(self, name)()
            if self._rank == 0:
                print(f"[nccl_split] {name} passed", flush=True)


if __name__ == "__main__":
    NcclSplitTestCase().run()
