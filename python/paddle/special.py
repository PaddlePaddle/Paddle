# Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.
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

from __future__ import annotations

from typing import TYPE_CHECKING

from .tensor import math as _math
from .tensor.compat_softmax import log_softmax, softmax
from .tensor.math import (
    erf,
    expm1,
    i0,
    i0e,
    i1,
    i1e,
    log1p,
    logit,
    logsumexp,
    round,
    sinc,
)

if TYPE_CHECKING:
    from paddle import Tensor

__all__ = [
    "erf",
    "i0",
    "i0e",
    "i1",
    "i1e",
    "log1p",
    "log_softmax",
    "logit",
    "logsumexp",
    "round",
    "sinc",
    "softmax",
    "expm1",
    "polygamma",
]


def polygamma(n: int, input: Tensor, *, out: Tensor | None = None) -> Tensor:
    r"""
    Calculates the polygamma of the input tensor elementwise.

    This API is equivalent to :ref:`api_paddle_polygamma` with the order
    argument first.

    Args:
        n (int): Nonnegative order of the derivative.
        input (Tensor): Input tensor.

    Keyword Args:
        out (Tensor|None, optional): The output tensor. Default: None.

    Returns:
        Tensor: The polygamma of the input tensor.

    Examples:
        .. code-block:: pycon

            >>> import paddle
            >>> x = paddle.to_tensor([2.0, 3.0])
            >>> paddle.special.polygamma(1, x)
            Tensor(shape=[2], dtype=float32, place=Place(cpu), stop_gradient=True,
            [0.64493412, 0.39493406])
    """
    return _math.polygamma(input, n, out=out)
