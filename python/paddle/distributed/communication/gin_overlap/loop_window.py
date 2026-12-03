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

"""The loop window of the looped decoder (PaddleFleet ``LoopBlock``) for stage1
gradient-comm bookkeeping (gin_overlap / comm_overlap).

Why it exists
-------------
``LoopBlock._replay`` runs the same decoder layers a second (third, ...) time.
Per-pass recompute PyLayers, fp8's manual ``_apply_backward_hook`` and the MoE
shared-expert ``manual_backward`` each build (or re-execute) a graph per pass,
so every parameter of the loop range executes ``GradNodeAccumulation`` once per
pass, i.e. once per independent graph.  ``FusedCommBuffer.add_grad`` is a reduce
hook of that node; it expects exactly ``acc_steps`` calls per step and pops the
parameter from ``_params_step_dict`` at the last one, so a second call in the
same step hits ``assert param.name in self._params_step_dict``.

The contributions of the passes reach ``param.main_grad`` in backward order
pass N -> ... -> pass 1 (the forward dependency chain is chained through the
fusion), so the *last* call of a step is the one that sees all of them.  The
window therefore drops every call made during a replayed pass (pass >= 2) and
lets the pass-1 call do the accounting: the buffer is filled with the complete
gradient, it just reports (uploads) it after pass 1 instead of at pass 2.

How the window opens and closes
-------------------------------
Hooks are tensor gradient hooks (``Tensor._register_grad_hook``), which run in
step 1 of the ``GradNode`` that produced the tensor, i.e. when the tensor's
gradient arrives, before that node computes any input gradient:

  * ``watch_open(out_p)``  on the output of a replayed pass p: fires when the
    gradient of pass p's output arrives, i.e. at the very start of pass p's
    backward region;
  * ``watch_close(in_p)``  on the input of pass p (the fusion's output): fires
    when the gradient of that tensor arrives at the fusion, i.e. after the last
    layer of pass p has backpropagated.

Pass 1 is not hooked at all (it runs in the trunk), so nothing reopens the
window for it.  A depth counter rather than a bool keeps the state consistent
if open and close ever land on the same node, and lets ``reset`` recover from a
step whose backward raised.

Turned on by the model: ``LoopBlock`` calls ``enable``, ``publish`` (the names
of the loop range's parameters), ``reset`` (entry of every forward) and the
``watch_*`` hooks.  Nothing in this module changes a gradient; ``add_grad``
skips its bookkeeping only.
"""

_enabled = False
_depth = 0
_loop_param_names = frozenset()


def enable(flag):
    """Turn the window on (the model decides; off means zero overhead)."""
    global _enabled
    _enabled = bool(flag)
    if not _enabled:
        reset()
        publish(())


def enabled():
    return _enabled


def publish(names):
    """Names of the parameters of the replayed layers (once, at bind)."""
    global _loop_param_names
    _loop_param_names = frozenset(names)


def loop_param_names():
    return _loop_param_names


def reset():
    """Start of a forward: close any window left open by a raised backward."""
    global _depth
    _depth = 0


def enter():
    _enter("")


def exit():
    _exit("")


def depth():
    return _depth


def active():
    return _enabled and _depth > 0


def active_for(name):
    """Whether add_grad must skip this parameter's call right now."""
    return _enabled and _depth > 0 and name in _loop_param_names


def _enter(tag):
    global _depth
    _depth += 1


def _exit(tag):
    global _depth
    _depth = max(0, _depth - 1)


def _tag(t):
    try:
        return str(t.name)[:28]
    except Exception:
        return "?"


def watch_open(t):
    """Open the window when ``t``'s gradient arrives (a replayed pass' output)."""
    if not _enabled:
        return
    if t.stop_gradient:
        raise RuntimeError(
            "loop_window.watch_open: the pass output has stop_gradient=True; the "
            "window would never open and the looped parameters would never be "
            "counted."
        )
    name = _tag(t)
    t._register_grad_hook(lambda g: _enter(name))


def watch_close(t):
    """Close the window when ``t``'s gradient arrives (a replayed pass' input)."""
    if not _enabled:
        return
    if t.stop_gradient:
        raise RuntimeError(
            "loop_window.watch_close: the pass input has stop_gradient=True; the "
            "window would never close and pass 1 of the loop range would not be "
            "counted."
        )
    name = _tag(t)
    t._register_grad_hook(lambda g: _exit(name))
