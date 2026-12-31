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

"""gin_overlap: the sharding-stage1 gradient reduce_scatter in stages on NCCL GIN one-sided puts, released inside
the overlap windows of the backward pass by a C++ scheduler (paddle.base.core.gin_overlap.GinGradCommScheduler).

Turned on by ``strategy.hybrid_configs["sharding_configs"].gin_overlap``; DygraphShardingOptimizerV2,
MuonShardingOptimizer and MixedShardingOptimizer then build the scheduler (build_grad_comm_scheduler). A bucket the
scheduler cannot take over keeps its own reduce_scatter / reduce. A framework that knows the overlap
windows (for example the DeepEP callbacks of a MoE layer) drives it through
``grad_comm_scheduler.scheduler`` (None when gin_overlap is off; read it on the grad_comm_scheduler module
each time, it is not re-exported here because an imported copy would stay None):

  - ``release(ops, intra_sum_blocks=0, final_sum_blocks=0, max_bucket_bytes=0)``: in a window, release what the ops in
    ``ops`` can release now; the two block counts are the grid sizes of the INTRA_SUM / FINAL_SUM kernels, and a
    positive ``max_bucket_bytes`` skips COMM releases for buckets larger than the byte threshold (0 = unlimited).
  - ``release_async(intra_sum_blocks, final_sum_blocks)``: after the last window of the step, hand the rest over to
    the proxy thread.
  - ``completed_steps()``: number of finished steps (read-only).

Without a driver every bucket is released at the end of reduce_gradients. Op constants: INTRA_COPY, INTRA_SUM, PUT,
FINAL_SUM, GATHER (bit flags, OR-ed together).
"""

from .grad_comm_scheduler import (  # noqa: F401
    FINAL_SUM,
    GATHER,
    INTRA_COPY,
    INTRA_SUM,
    PUT,
    GinGradCommScheduler,
    build_grad_comm_scheduler,
    get_scheduler_reported_count,
    notify_trigger,
    register_trigger_callback,
    set_scheduler_total_buckets,
    unregister_trigger_callback,
)

__all__ = []
