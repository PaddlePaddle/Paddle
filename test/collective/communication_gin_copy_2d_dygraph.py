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

import numpy as np

import paddle
import paddle.distributed as dist
from paddle.base import core
from paddle.distributed.collective import _nccl_symmetric_empty

GIN_UNAVAILABLE_MESSAGE = (
    "The GIN primitives of ProcessGroupNCCL are not available"
)
SKIP_FILE_ENV = "GIN_DEV_COMM_TEST_SKIP_FILE"


def _raises(error_type, message, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except error_type as error:
        assert message in str(error), (message, str(error))
        return
    raise AssertionError(f"the call should have raised {error_type.__name__}")


def main():
    dist.init_parallel_env()
    rank = dist.get_rank()
    world = dist.get_world_size()
    assert world == 2, world
    peer = 1 - rank

    group = dist.new_group(list(range(world)))
    pg = group.process_group
    try:
        pg.get_or_create_dev_comm(2)
    except RuntimeError as error:
        if GIN_UNAVAILABLE_MESSAGE not in str(error):
            raise
        if rank == 0 and SKIP_FILE_ENV in os.environ:
            with open(os.environ[SKIP_FILE_ENV], "w") as skip_file:
                skip_file.write(str(error))
        return

    # Allocate symmetric send/recv windows (1024 floats = 4096 bytes each).
    buf_elems = 1024
    buf_bytes = buf_elems * 4
    send_buf = _nccl_symmetric_empty([buf_elems], paddle.float32)
    recv_buf = _nccl_symmetric_empty([buf_elems], paddle.float32)

    # Distinct per-rank, per-element pattern in send_buf.
    host_send = np.arange(buf_elems, dtype=np.float32) + float(
        (rank + 1) * 10000
    )
    peer_send = np.arange(buf_elems, dtype=np.float32) + float(
        (peer + 1) * 10000
    )
    send_buf.copy_(paddle.to_tensor(host_send), False)
    sentinel = -777.5
    recv_buf.fill_(sentinel)
    paddle.device.synchronize()

    send_win = pg.register_comm_buffer(send_buf)
    recv_win = pg.register_comm_buffer(recv_buf)
    paddle.device.synchronize()
    dist.barrier(group=group)

    try:
        # 1) Empty copy list is a no-op.
        core.gin_overlap._copy_2d_to_peers(pg, [])

        # 2) Strided 2D copy matching multi-node intra-copy geometry:
        #    height=4, width=16 floats (64 B), src_pitch=64 floats (256 B > width),
        #    dst_pitch=16 floats (64 B == width), with non-zero offsets.
        height = 4
        width_elems = 16
        width_bytes = width_elems * 4
        src_pitch_elems = 64
        src_pitch_bytes = src_pitch_elems * 4
        src_off_elems = 32
        dst_off_elems = 48

        # Also issue a second 2D copy in the same call with dst_pitch > width
        # (dst_pitch=32 floats = 128 B) to verify destination row stride and
        # confirm gaps between destination rows stay at the sentinel value.
        dst_pitch2_elems = 32
        dst_pitch2_bytes = dst_pitch2_elems * 4
        src_off2_elems = 48
        dst_off2_elems = 256

        core.gin_overlap._copy_2d_to_peers(
            pg,
            [
                (
                    send_win,
                    src_off_elems * 4,
                    src_pitch_bytes,
                    recv_win,
                    dst_off_elems * 4,
                    width_bytes,
                    width_bytes,
                    height,
                    peer,
                ),
                (
                    send_win,
                    src_off2_elems * 4,
                    src_pitch_bytes,
                    recv_win,
                    dst_off2_elems * 4,
                    dst_pitch2_bytes,
                    width_bytes,
                    height,
                    peer,
                ),
            ],
        )
        paddle.device.synchronize()
        dist.barrier(group=group)

        expected = np.full(buf_elems, sentinel, dtype=np.float32)
        for row in range(height):
            s1 = src_off_elems + row * src_pitch_elems
            d1 = dst_off_elems + row * width_elems
            expected[d1 : d1 + width_elems] = peer_send[s1 : s1 + width_elems]

            s2 = src_off2_elems + row * src_pitch_elems
            d2 = dst_off2_elems + row * dst_pitch2_elems
            expected[d2 : d2 + width_elems] = peer_send[s2 : s2 + width_elems]

        actual = recv_buf.numpy()
        np.testing.assert_array_equal(actual, expected)

        # 3) Argument validation and out-of-bounds checks.
        _raises(
            ValueError,
            "got width=0, height=4, src_pitch=64",
            core.gin_overlap._copy_2d_to_peers,
            pg,
            [(send_win, 0, 64, recv_win, 0, 64, 0, 4, peer)],
        )
        _raises(
            ValueError,
            "got width=64, height=0, src_pitch=64",
            core.gin_overlap._copy_2d_to_peers,
            pg,
            [(send_win, 0, 64, recv_win, 0, 64, 64, 0, peer)],
        )
        _raises(
            ValueError,
            "got width=64, height=4, src_pitch=32",
            core.gin_overlap._copy_2d_to_peers,
            pg,
            [(send_win, 0, 32, recv_win, 0, 64, 64, 4, peer)],
        )
        _raises(
            ValueError,
            "got width=64, height=4, dst_pitch=32",
            core.gin_overlap._copy_2d_to_peers,
            pg,
            [(send_win, 0, 64, recv_win, 0, 32, 64, 4, peer)],
        )
        max_u64 = (1 << 64) - 1
        _raises(
            ValueError,
            "non-overflowing source span",
            core.gin_overlap._copy_2d_to_peers,
            pg,
            [(send_win, 0, max_u64, recv_win, 0, 64, 64, 2, peer)],
        )
        _raises(
            ValueError,
            "non-overflowing destination span",
            core.gin_overlap._copy_2d_to_peers,
            pg,
            [(send_win, 0, 64, recv_win, 0, max_u64, 64, 2, peer)],
        )
        _raises(
            ValueError,
            "cannot target this rank",
            core.gin_overlap._copy_2d_to_peers,
            pg,
            [(send_win, 0, 64, recv_win, 0, 64, 64, 4, rank)],
        )
        # Source span = 3 * 256 + 64 = 832 B; placing at buf_bytes - 512 exceeds send_win.
        _raises(
            ValueError,
            "The source range",
            core.gin_overlap._copy_2d_to_peers,
            pg,
            [(send_win, buf_bytes - 512, 256, recv_win, 0, 64, 64, 4, peer)],
        )
        # Destination span = 3 * 256 + 64 = 832 B; placing at buf_bytes - 512 exceeds recv_win.
        _raises(
            ValueError,
            "The destination range",
            core.gin_overlap._copy_2d_to_peers,
            pg,
            [(send_win, 0, 64, recv_win, buf_bytes - 512, 256, 64, 4, peer)],
        )
        dist.barrier(group=group)
        if rank == 0:
            print("[gin_copy_2d] 2-GPU Copy2DToPeers test passed", flush=True)
    finally:
        pg.deregister_comm_buffer(recv_buf)
        pg.deregister_comm_buffer(send_buf)


if __name__ == "__main__":
    main()
