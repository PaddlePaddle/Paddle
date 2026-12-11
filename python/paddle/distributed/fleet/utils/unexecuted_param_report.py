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
# [unused-param 1206] new file

"""Report parameters that a forward did not execute to their gradient buckets
(stage1 gradient-comm bookkeeping: comm_overlap / gin_overlap).

Why it exists
-------------
The overlap paths register one backward hook per parameter; the hook calls
``FusedCommBuffer.add_grad`` and a bucket is reported for communication once
every parameter in it has checked in ``acc_steps`` times.  A parameter that a
forward skips (for example an MTP depth >= the sampled K under
``mtp_depth_sampling``) gets no gradient node, so its hook never runs, its
bucket is not complete at the end of the backward, and gin_overlap, which
releases buckets in a fixed order, holds every later bucket back until
``reduce_gradients``.

The layer that skips calls ``report(params)`` once per micro-batch forward, at
the point it skips.  ``report`` runs the parameter's registered hook, i.e. the
same ``add_grad`` the backward would have run.  The gradient is not touched:
the skipped parameter's ``main_grad`` keeps its value (zero after
``clear_grad``), exactly what ``reduce_gradients`` would send without the
report.  The bucket now completes when its last executed parameter checks in
during the backward.

State: ``_backward_hook_by_name`` is filled where the optimizer registers its
overlap hooks.  Empty means no overlap hook is registered in this process
(overlap off), and ``report`` does nothing.  Non-empty means overlap is on, and
a reported parameter without a hook raises.
"""

import paddle

# parameter name -> the overlap backward hook the optimizer registered for it
_backward_hook_by_name = {}


def register(param, hook):
    """Record ``hook``, the overlap backward hook just registered on ``param``."""
    if param.name in _backward_hook_by_name:
        raise RuntimeError(
            f"unexecuted_param_report.register: parameter {param.name} already "
            "has an overlap backward hook; a second one would make its bucket "
            "count it twice per step."
        )
    _backward_hook_by_name[param.name] = hook


def report(params):
    """Check ``params`` in to their buckets for this micro-batch, as their
    backward hooks would have.  Call once per forward that skips them."""
    if not _backward_hook_by_name:
        return
    # A forward without gradient has no backward: the executed parameters do
    # not check in either, so the skipped ones must not.
    if not paddle.is_grad_enabled():
        return
    for param in params:
        if param.stop_gradient:
            continue
        hook = _backward_hook_by_name.get(param.name)
        if hook is None:
            raise RuntimeError(
                f"unexecuted_param_report.report: parameter {param.name} has no "
                "overlap backward hook although overlap hooks are registered "
                "in this process; its bucket would wait until reduce_gradients."
            )
        hook()
