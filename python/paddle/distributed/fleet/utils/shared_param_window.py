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

"""Gradient window for parameters shared by several backward graphs, for the
stage1 gradient-comm bookkeeping (gin_overlap / comm_overlap).

Why it exists
-------------
A parameter can be executed more than once per step, once per independent
gradient graph: the looped decoder replays a range of layers
(``LoopBlock._replay``), ``mtp_share`` runs a shared block again, and the two
can coexist.  With per-pass recompute PyLayers, fp8's manual
``_apply_backward_hook`` or the MoE shared-expert ``manual_backward``, each
graph re-executes ``GradNodeAccumulation`` for the same parameter, i.e. one
``FusedCommBuffer.add_grad`` per graph.  ``add_grad`` expects exactly
``acc_steps`` calls per step and pops the parameter from ``_params_step_dict``
at the last one, so a second call in the same step hits
``assert param.name in self._params_step_dict``.

The contributions of the graphs reach ``param.main_grad`` in backward order
graph N -> ... -> graph 1 (the forward dependency chain is chained through the
fusion), so the *last* call of a step is the one that sees all of them.  The
window therefore drops every call made during a hooked graph's backward region
and lets the last (unhooked) call do the accounting: the buffer is filled with
the complete gradient, it just reports (uploads) it after the last graph
instead of before.

Tagged regions
--------------
Every producer owns a tag (``"loop"`` for the looped decoder, one per
``mtp_share`` user, ...) and publishes the names of the parameters it executes
once per graph under that tag.  ``active_for`` answers from the tags of a name
and each tag's ``hook_pass`` flag, so independent producers open and close
their regions independently: a tag closing does not affect a parameter that
another still-open tag also owns.

Precondition: hooked backward regions under the same tag must execute serially
and must not nest or overlap (a single boolean flag per tag tracks whether the
region is open).  If two regions can be open concurrently, assign them distinct
tags.

How the window opens and closes
-------------------------------
Hooks are tensor gradient hooks (``Tensor._register_grad_hook``), which run in
step 1 of the ``GradNode`` that produced the tensor, i.e. when the tensor's
gradient arrives, before that node computes any input gradient:

  * ``watch_open(out_p, tag)``  on the output of a hooked pass p: fires when the
    gradient of pass p's output arrives, i.e. at the very start of pass p's
    backward region;
  * ``watch_close(in_p, tag)``  on the input of pass p (the fusion's output):
    fires when the gradient of that tensor arrives at the fusion, i.e. after the
    last layer of pass p has backpropagated.

The last pass is not hooked at all (it runs in the trunk), so nothing reopens
the window for it.  ``reset(tag)`` at the start of the next forward raises if
a region of the tag is still open, i.e. the previous backward did not finish.

Driven by the producer when stage1 gradient communication is enabled: the
producer calls ``publish(tag, names)`` (the names it executes per graph),
``reset(tag)`` (entry of every forward) and the ``watch_*`` hooks.  Calling
``watch_open`` or ``watch_close`` for a tag that has not been published raises
``RuntimeError``.  Nothing in this module changes a gradient; ``add_grad``
skips its bookkeeping only.
"""

# tag -> names of the parameters that execute once per graph under that tag
_param_names_by_tag = {}
# name -> tags that execute the parameter; the reverse index of the above
_tags_by_name = {}
# tag -> whether a hooked backward region of that tag is currently open
_hook_pass_by_tag = {}


def publish(tag, names):
    """Register the names that execute once per graph under ``tag``."""
    names = frozenset(names)
    dropped = _param_names_by_tag.get(tag, frozenset()) - names
    for name in dropped:
        tags = _tags_by_name.get(name)
        if tags is not None:
            tags.discard(tag)
            if not tags:
                del _tags_by_name[name]
    _param_names_by_tag[tag] = names
    for name in names:
        _tags_by_name.setdefault(name, set()).add(tag)


def reset(tag):
    """Start of a forward: a region of ``tag`` must not be left open.

    A still-open region means the previous backward did not finish (it raised
    between ``watch_open`` and ``watch_close``), so that step's gradient
    accounting is already inconsistent. Clear the state so a caller that
    catches this error does not carry it into later steps, then raise.
    """
    if _hook_pass_by_tag.pop(tag, False):
        raise RuntimeError(
            f"shared_param_window: tag {tag!r} was still open at the start of "
            "a forward; the previous backward did not finish (it raised "
            "between watch_open and watch_close)."
        )


def active_for(name):
    """Whether ``add_grad`` must skip this parameter's call right now."""
    for tag in _tags_by_name.get(name, ()):
        if _hook_pass_by_tag.get(tag, False):
            return True
    return False


def watch_open(tensor, tag):
    """Open ``tag``'s window when ``tensor``'s gradient arrives (a pass output).

    Runs as a gradient hook, so it must not build ops.
    """
    if tag not in _param_names_by_tag:
        raise RuntimeError(
            f"shared_param_window.watch_open: tag {tag!r} has not been "
            "published; call publish(tag, names) before watching tensors for "
            "it."
        )
    if tensor.stop_gradient:
        raise RuntimeError(
            "shared_param_window.watch_open: the pass output has "
            "stop_gradient=True; the window would never open and the shared "
            "parameters would be counted once per graph."
        )
    tensor._register_grad_hook(lambda _g: _enter(tag))


def watch_close(tensor, tag):
    """Close ``tag``'s window when ``tensor``'s gradient arrives (a pass input).

    Runs as a gradient hook, so it must not build ops.
    """
    if tag not in _param_names_by_tag:
        raise RuntimeError(
            f"shared_param_window.watch_close: tag {tag!r} has not been "
            "published; call publish(tag, names) before watching tensors for "
            "it."
        )
    if tensor.stop_gradient:
        raise RuntimeError(
            "shared_param_window.watch_close: the pass input has "
            "stop_gradient=True; the window would never close and the last "
            "pass of the shared range would not be counted."
        )
    tensor._register_grad_hook(lambda _g: _exit(tag))


def _enter(tag):
    """Mark ``tag``'s hooked backward region open (run by a watch hook)."""
    _hook_pass_by_tag[tag] = True


def _exit(tag):
    """Mark ``tag``'s hooked backward region closed (run by a watch hook)."""
    _hook_pass_by_tag[tag] = False
