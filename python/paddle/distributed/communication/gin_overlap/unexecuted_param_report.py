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

"""Report parameters that a forward did not execute to their gradient buckets.

gin_overlap releases buckets in a fixed order and a bucket is only released
once every parameter in it has checked in through its backward hook. A
parameter a forward skips (an MTP depth >= the sampled K under
``mtp_depth_sampling``) gets no gradient node, so its hook never runs and every
later bucket waits until ``reduce_gradients``. The layer that skips calls
``report(params)`` instead, which runs the same hook the backward would have.
No gradient is touched: the skipped parameter's ``main_grad`` keeps its value
(zero after ``clear_grad``), which is what would be sent without the report.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import paddle
from paddle.distributed.fleet.utils.log_util import logger

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

# id(param) -> (param, its gin_overlap backward hook); the parameter is kept to
# pin the id for the lifetime of the entry
_hook_by_param_id: dict[int, tuple[paddle.Tensor, Callable[[], None]]] = {}

_warned_missing_hook = False


def reset() -> None:
    """Drop every registered hook. Called when gin_overlap (re)builds its hooks."""
    _hook_by_param_id.clear()


def register(param: paddle.Tensor, hook: Callable[[], None]) -> None:
    """Record ``hook``, the gin_overlap backward hook registered on ``param``."""
    _hook_by_param_id[id(param)] = (param, hook)


def report(params: Iterable[paddle.Tensor]) -> None:
    """Check ``params`` in to their buckets, as their backward hooks would have.

    Call once per forward that skips them. Parameters gin_overlap did not hook
    (a frozen one, or a shared-parameter bucket that keeps its own collective)
    are skipped: their bucket does not wait on a hook in the first place.
    """
    if not _hook_by_param_id:
        # gin_overlap is off in this process
        return
    # A forward without gradient has no backward: the executed parameters do
    # not check in either, so the skipped ones must not.
    if not paddle.is_grad_enabled():
        return
    for param in params:
        if param.stop_gradient:
            continue
        entry = _hook_by_param_id.get(id(param))
        if entry is None:
            global _warned_missing_hook
            if not _warned_missing_hook:
                _warned_missing_hook = True
                logger.warning(
                    f"[gin_overlap] unexecuted_param_report: parameter {param.name} "
                    "has no backward hook, not reporting it (further parameters "
                    "like it are skipped silently)."
                )
            continue
        entry[1]()
