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
import os
import time

import numpy as np

import paddle
import paddle.distributed as dist
from paddle.distributed.collective import (
    _nccl_symmetric_empty,
    restart_process_group,
    shutdown_process_group,
)

# Start of the Unavailable error that ProcessGroupNCCL raises from every GIN
# primitive when Paddle was built without PADDLE_WITH_GIN_OVERLAP, the GPU is
# older than sm_90, or the loaded NCCL has no device API.
GIN_UNAVAILABLE_MESSAGE = (
    "The GIN primitives of ProcessGroupNCCL are not available"
)
# test_communication_gin_dev_comm_api.py passes the path of a file in which
# rank 0 writes that error when it gets it; the test then skips.
SKIP_FILE_ENV = "GIN_DEV_COMM_TEST_SKIP_FILE"

_GIN_CONTEXT_COUNT = 4
_WINDOW_ALIGNMENT = 4096


def _raises(error_type, message, fn, *args, **kwargs):
    """Assert that a call raises `error_type` with `message` in its text."""
    try:
        fn(*args, **kwargs)
    except error_type as error:
        assert message in str(error), (message, str(error))
        return
    raise AssertionError(f"the call should have raised {error_type.__name__}")


class GinDevCommTestCase:
    """Exercises the setup of the GIN primitives of ProcessGroupNCCL on a
    group of two GPUs of one node: the device communicator
    (get_or_create_dev_comm) and the host windows (alloc_host_window),
    including their teardown when the group is shut down and restarted, and
    a new group after destroy_process_group().

    Every rank asserts on its own, so a failure anywhere fails the launcher.
    """

    def __init__(self):
        dist.init_parallel_env()
        self._rank = dist.get_rank()
        self._world = dist.get_world_size()
        assert self._world == 2, self._world
        self._group = dist.new_group(list(range(self._world)))
        self._pg = self._group.process_group

    def unavailable_reason(self):
        """Creates the device communicator (the first, collective call) and
        returns None, or returns the error when the GIN primitives are not
        available in this build or on this GPU."""
        try:
            self._dev_comm_info = self._pg.get_or_create_dev_comm(
                _GIN_CONTEXT_COUNT
            )
        except RuntimeError as error:
            if GIN_UNAVAILABLE_MESSAGE not in str(error):
                raise
            return str(error)
        return None

    def _check_dev_comm_info(self, dev_comm_info):
        assert dev_comm_info["rank"] == self._rank, dev_comm_info
        assert dev_comm_info["nranks"] == self._world, dev_comm_info
        # Two GPUs of one node: one LSA team holding both ranks.
        assert dev_comm_info["lsa_size"] == self._world, dev_comm_info
        assert dev_comm_info["lsa_rank"] == self._rank, dev_comm_info
        assert dev_comm_info["gin_context_count"] >= 1, dev_comm_info

    def _check_host_window(self, pg, requested_bytes):
        window, cpu_ptr, window_bytes = pg.alloc_host_window(requested_bytes)
        assert window != 0 and cpu_ptr != 0, (window, cpu_ptr)
        # Rounded up to the window alignment and the allocation granularity.
        assert window_bytes >= max(requested_bytes, _WINDOW_ALIGNMENT), (
            requested_bytes,
            window_bytes,
        )
        assert window_bytes % _WINDOW_ALIGNMENT == 0, window_bytes
        assert ctypes.string_at(cpu_ptr, window_bytes) == bytes(window_bytes)
        # The CPU can write through the returned pointer.
        ctypes.c_uint64.from_address(cpu_ptr).value = 1 + self._rank
        return window, cpu_ptr, window_bytes

    def test_dev_comm_info(self):
        self._check_dev_comm_info(self._dev_comm_info)
        # Later calls return the cached device communicator.
        cached = self._pg.get_or_create_dev_comm(_GIN_CONTEXT_COUNT)
        assert cached == self._dev_comm_info, cached
        # The default hint is 4.
        assert self._pg.get_or_create_dev_comm() == self._dev_comm_info
        _raises(
            ValueError,
            "hint of 4, but got 2",
            self._pg.get_or_create_dev_comm,
            2,
        )

    def test_alloc_host_window(self):
        windows = set()
        for requested_bytes in (1, 4096, 100000, 3 * 2**20 + 1):
            window, _, window_bytes = self._check_host_window(
                self._pg, requested_bytes
            )
            windows.add(window)
            # Rounding a rounded size changes nothing.
            _, _, again_bytes = self._check_host_window(self._pg, window_bytes)
            assert again_bytes == window_bytes, (window_bytes, again_bytes)
        assert len(windows) == 4, windows
        _raises(ValueError, "must be positive", self._pg.alloc_host_window, 0)

    def test_host_window_before_dev_comm(self):
        # A host window can be allocated before the device communicator of
        # the group is created.
        group = dist.new_group(list(range(self._world)))
        pg = group.process_group
        self._check_host_window(pg, 8192)
        self._check_dev_comm_info(pg.get_or_create_dev_comm(_GIN_CONTEXT_COUNT))
        dist.barrier(group=group)

    def test_nccl_config_num_rma_ctx(self):
        # Per-communicator num_rma_ctx=0 disables Host RMA proxy setup for this
        # group without affecting default communicators or GIN dev_comm setup.
        _raises(
            ValueError,
            "num_rma_ctx",
            dist.create_nccl_config,
            {"num_rma_ctx": -2},
        )
        no_rma_cfg = dist.create_nccl_config({"num_rma_ctx": 0})
        assert no_rma_cfg is not None
        group = dist.new_group(list(range(self._world)), nccl_config=no_rma_cfg)
        pg = group.process_group
        self._check_dev_comm_info(pg.get_or_create_dev_comm(_GIN_CONTEXT_COUNT))
        buf = _nccl_symmetric_empty([1024], paddle.float32)
        win = pg.register_comm_buffer(buf)
        assert win != 0
        self._check_host_window(pg, 4096)
        x = paddle.full([4], float(self._rank + 1), dtype=paddle.float32)
        dist.all_reduce(x, group=group)
        paddle.device.synchronize()
        expected = float(self._world * (self._world + 1) // 2)
        assert float(x[0]) == expected, (float(x[0]), expected)
        pg.deregister_comm_buffer(buf)
        dist.barrier(group=group)

    def test_scheduler_tail_ready_event_and_full_sm_upgrade(self):
        # Exercises GinGradCommScheduler directly on 2 GPUs of one node:
        # 1. Verifies num_tail_marks was removed from the constructor.
        # 2. Verifies repeated release_async() calls while kRun are safe
        #    no-ops (no tail-mark overflow, block counts stay unchanged).
        # 3. Across 3 consecutive steps, verifies a bucket processed before
        #    FinishStep() keeps the release_async() block counts (32 / 32),
        #    while a bucket released after FinishStep() records bwd_end_event_
        #    on an idle compute stream upgrades to full-SM block counts
        #    (>= 2 * sm_count / >= 4 * sm_count), with bitwise-exact results
        #    and clean ResetStep() state across steps.
        # 4. Verifies FinishStep() direct handover upgrades all buckets to
        #    full-SM block counts on both ranks.
        gin_core = getattr(paddle.base.core, "gin_overlap", None)
        if gin_core is None:
            return

        group = dist.new_group(list(range(self._world)))
        pg = group.process_group
        pg.get_or_create_dev_comm(_GIN_CONTEXT_COUNT)

        shard_numel = 1024
        bucket_numel = self._world * shard_numel
        shard_bytes = shard_numel * 4
        bucket_bytes = bucket_numel * 4
        num_buckets = 2

        send_buf = _nccl_symmetric_empty(
            [num_buckets * bucket_numel], paddle.float32
        )
        send_buf.zero_()
        send_win = pg.register_comm_buffer(send_buf)
        recv_buf = _nccl_symmetric_empty(
            [num_buckets * shard_numel], paddle.float32
        )
        recv_buf.zero_()
        recv_win = pg.register_comm_buffer(recv_buf)
        paddle.device.synchronize()
        host_win, host_cpu_ptr, _ = pg.alloc_host_window(4096)

        credit_intra_offset = 256
        credit_inter_offset = 512
        arrive_offsets = (768, 1024)
        buckets = [
            (
                gin_core.DENSE_BUCKET,
                b * bucket_bytes,
                8 * b,
                shard_numel,
                arrive_offsets[b],
                b * shard_bytes,
                0,
                num_buckets,
                -1,
            )
            for b in range(num_buckets)
        ]
        common_kwargs = {
            "dense_group": pg,
            "expert_group": None,
            "dense_windows": (send_win, recv_win, host_win),
            "expert_windows": (0, 0, 0),
            "buckets": buckets,
            "dense_order": [0, 1],
            "expert_order": [],
            "credit_intra_offset": credit_intra_offset,
            "credit_inter_offset": credit_inter_offset,
            "credit_expert_offset": 0,
            "gather": [],
            "num_window_marks": 64,
        }
        _raises(
            TypeError,
            "num_tail_marks",
            gin_core.GinGradCommScheduler,
            **common_kwargs,
            num_tail_marks=16,
        )

        sched = gin_core.GinGradCommScheduler(**common_kwargs)
        sm_count = (
            paddle.device.cuda.get_device_properties().multi_processor_count
        )
        expected_full_intra = max(16, 2 * sm_count)
        expected_full_final = max(64, 4 * sm_count)
        expected_full_intra_from_32 = max(32, expected_full_intra)
        expected_full_final_from_32 = max(32, expected_full_final)
        peer = 1 - self._rank
        peer_credit_addr = host_cpu_ptr + credit_intra_offset + 8 * peer
        scale = 0.5
        shard_slice = slice(
            self._rank * shard_numel, (self._rank + 1) * shard_numel
        )

        def _make_step_data(step_idx):
            data = []
            for r in range(self._world):
                rng = np.random.RandomState(1000 + step_idx * 10 + r)
                data.append(
                    rng.normal(0.0, 1.0, (num_buckets, bucket_numel)).astype(
                        np.float32
                    )
                )
            return data

        def _assert_shards_exact(step_data, step_idx):
            paddle.device.synchronize()
            actual = send_buf.numpy().reshape(num_buckets, bucket_numel)
            zero = np.float32(0.0)
            for b in range(num_buckets):
                peer_part = step_data[peer][b, shard_slice]
                self_part = step_data[self._rank][b, shard_slice]
                expected = zero + ((zero + peer_part) + self_part) * np.float32(
                    scale
                )
                got = actual[b, shard_slice]
                assert got.tobytes() == expected.tobytes(), (
                    self._rank,
                    step_idx,
                    b,
                    np.max(np.abs(got - expected)),
                )

        # 3 consecutive steps: bucket 0 finishes in kRun before FinishStep()
        # (stays 32 / 32), bucket 1 finishes after FinishStep() records
        # bwd_end_event_ on fast_rank (upgrades to full SM).
        for step_idx in range(3):
            step_data = _make_step_data(step_idx)
            send_buf.copy_(
                paddle.to_tensor(step_data[self._rank].reshape(-1)), False
            )
            paddle.device.synchronize()
            dist.barrier(group=group)

            sched.set_profiling(True)
            sched.record_profile_anchor()
            sched.release_async(32, 32)
            # Repeated release_async() during kRun must be a safe no-op.
            for _ in range(1500):
                sched.release_async(8, 8)

            sched.bucket_ready(0, scale)
            target_credit = step_idx * num_buckets + 1
            deadline = time.monotonic() + 5.0
            while (
                ctypes.c_uint64.from_address(peer_credit_addr).value
                < target_credit
            ):
                if time.monotonic() > deadline:
                    raise TimeoutError(
                        f"rank {self._rank} step {step_idx}: timed out "
                        f"waiting for bucket 0 intra_sum credit {target_credit}"
                    )
                time.sleep(0.001)
            dist.barrier(group=group)
            # Allow proxy to submit bucket 0's FINAL_SUM before FinishStep().
            time.sleep(0.01)

            fast_rank = step_idx % self._world
            if self._rank != fast_rank:
                time.sleep(0.05)
            paddle.device.synchronize()
            sched.bucket_ready(1, scale)
            sched.finish_step(10.0)
            _assert_shards_exact(step_data, step_idx)

            prof = sched.get_step_profile()
            assert prof is not None and prof["step"] == step_idx + 1, prof
            b0_ops = prof["buckets"][0]["ops"]
            b1_ops = prof["buckets"][1]["ops"]
            assert b0_ops["intra_sum"][4] == 32, (step_idx, b0_ops)
            assert b0_ops["final_sum"][4] == 32, (step_idx, b0_ops)
            if self._rank == fast_rank:
                assert b1_ops["intra_sum"][4] == expected_full_intra_from_32, (
                    step_idx,
                    sm_count,
                    b1_ops,
                )
                assert b1_ops["final_sum"][4] == expected_full_final_from_32, (
                    step_idx,
                    sm_count,
                    b1_ops,
                )
                assert b1_ops["intra_sum"][4] >= 2 * sm_count, b1_ops
                assert b1_ops["final_sum"][4] >= 4 * sm_count, b1_ops
            else:
                assert b1_ops["intra_sum"][4] in (
                    32,
                    expected_full_intra_from_32,
                ), b1_ops
                assert b1_ops["final_sum"][4] in (
                    32,
                    expected_full_final_from_32,
                ), b1_ops

        # Step 4: direct FinishStep() handover with pre-synced compute stream
        # upgrades every bucket on both ranks to full-SM block counts.
        step_data = _make_step_data(3)
        send_buf.copy_(
            paddle.to_tensor(step_data[self._rank].reshape(-1)), False
        )
        paddle.device.synchronize()
        dist.barrier(group=group)

        sched.set_profiling(True)
        sched.record_profile_anchor()
        sched.bucket_ready(0, scale)
        sched.bucket_ready(1, scale)
        paddle.device.synchronize()
        sched.finish_step(10.0)
        _assert_shards_exact(step_data, 3)

        prof = sched.get_step_profile()
        assert prof is not None and prof["step"] == 4, prof
        for b in range(num_buckets):
            ops = prof["buckets"][b]["ops"]
            assert ops["intra_sum"][4] == expected_full_intra, (
                b,
                sm_count,
                ops,
            )
            assert ops["final_sum"][4] == expected_full_final, (
                b,
                sm_count,
                ops,
            )
            assert ops["intra_sum"][4] >= 2 * sm_count, ops
            assert ops["final_sum"][4] >= 4 * sm_count, ops

        if self._rank == 0:
            print(
                f"[gin_dev_comm] tail ready_event + full-SM upgrade verified: "
                f"sm_count={sm_count}, full_intra={expected_full_intra}, "
                f"full_final={expected_full_final}",
                flush=True,
            )

        del sched
        pg.deregister_comm_buffer(send_buf)
        pg.deregister_comm_buffer(recv_buf)
        paddle.device.synchronize()
        dist.barrier(group=group)

    def test_shutdown_and_restart(self):
        # Shutting the group down destroys the device communicator and frees
        # the host windows; after a restart another hint is accepted.
        shutdown_process_group(self._group)
        restart_process_group(self._group)
        self._check_dev_comm_info(self._pg.get_or_create_dev_comm(2))
        self._check_host_window(self._pg, 4096)
        dist.barrier(group=self._group)

    def test_new_group_after_destroy(self):
        # After destroy_process_group() a new group gets a device
        # communicator and host windows of its own.
        dist.destroy_process_group(self._group)
        group = dist.new_group(list(range(self._world)))
        pg = group.process_group
        self._check_dev_comm_info(pg.get_or_create_dev_comm(_GIN_CONTEXT_COUNT))
        self._check_host_window(pg, 4096)
        dist.barrier(group=group)

    def run_test_case(self):
        reason = self.unavailable_reason()
        if reason is not None:
            if self._rank == 0:
                with open(os.environ[SKIP_FILE_ENV], "w") as skip_file:
                    skip_file.write(reason)
            return
        # In this order: the last two cases tear down self._group.
        for name in (
            "test_dev_comm_info",
            "test_alloc_host_window",
            "test_host_window_before_dev_comm",
            "test_nccl_config_num_rma_ctx",
            "test_scheduler_tail_ready_event_and_full_sm_upgrade",
            "test_shutdown_and_restart",
            "test_new_group_after_destroy",
        ):
            getattr(self, name)()
            if self._rank == 0:
                print(f"[gin_dev_comm] {name} passed", flush=True)


if __name__ == "__main__":
    GinDevCommTestCase().run_test_case()
