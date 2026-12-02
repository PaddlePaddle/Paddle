#   Copyright (c) 2022 PaddlePaddle Authors. All Rights Reserved.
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

from paddle.utils.decorator_utils import param_one_alias, param_two_alias

from .. import functional as F
from .layers import Layer

if TYPE_CHECKING:
    import paddle

__all__ = []


class PairwiseDistance(Layer):
    r"""

    Computes the p-norm of ``x - y + epsilon`` along the last dimension.
    Like ``paddle.nn.functional.pairwise_distance``, this layer broadcasts its
    inputs before reducing the last dimension.

    .. math::

        \operatorname{distance}(x, y) = \lVert x - y + \epsilon \rVert_p.

    Parameters:
        p (float, optional): The order of norm. Default: :math:`2.0`.
        epsilon (float, optional): Value added to each element of the difference
            before computing the norm. Default: :math:`1e-6`.
        keepdim (bool, optional): Whether to keep the reduced last dimension
            in the output tensor. Default: False.
        name (str, optional): For details, please refer to :ref:`api_guide_Name`.
            Generally, no setting is required. Default: None.

    Shape:
        - x: A vector of shape :math:`[D]` or a batch of vectors, for example
          :math:`[B_1, \ldots, B_k, D]`. Supported dtypes are float16, float32 and float64.
        - y: A tensor with a shape broadcastable with ``x``. Supported dtypes
          are float16, float32 and float64.
        - output: A tensor containing the distances. If both inputs have the
          same dtype, the output has that dtype. If the broadcasted difference
          has shape :math:`[B_1, \ldots, B_k, D]`, the output shape is
          :math:`[B_1, \ldots, B_k]` when :attr:`keepdim` is False or
          :math:`[B_1, \ldots, B_k, 1]` when it is True. Two vectors of shape
          :math:`[D]` produce a scalar or a tensor of shape :math:`[1]`.

    Examples:
        .. code-block:: pycon

            >>> import paddle
            >>> x = paddle.to_tensor([[1.0, 3.0], [3.0, 5.0]], dtype=paddle.float64)
            >>> y = paddle.to_tensor([[5.0, 6.0], [7.0, 8.0]], dtype=paddle.float64)
            >>> dist = paddle.nn.PairwiseDistance()
            >>> distance = dist(x, y)
            >>> print(distance)
            Tensor(shape=[2], dtype=float64, place=Place(cpu), stop_gradient=True,
            [4.99999860, 4.99999860])
    """

    @param_one_alias(["epsilon", "eps"])
    def __init__(
        self,
        p: float = 2.0,
        epsilon: float = 1e-6,
        keepdim: bool = False,
        name: str | None = None,
    ):
        super().__init__()
        self.p = p
        self.epsilon = epsilon
        self.keepdim = keepdim
        self.name = name

    @param_two_alias(["x", "x1"], ["y", "x2"])
    def forward(self, x: paddle.Tensor, y: paddle.Tensor) -> paddle.Tensor:
        return F.pairwise_distance(
            x, y, self.p, self.epsilon, self.keepdim, self.name
        )

    def extra_repr(self) -> str:
        main_str = 'p={p}'
        if self.epsilon != 1e-6:
            main_str += ', epsilon={epsilon}'
        if self.keepdim is not False:
            main_str += ', keepdim={keepdim}'
        if self.name is not None:
            main_str += ', name={name}'
        return main_str.format(**self.__dict__)

    @property
    def eps(self) -> float:
        return self.epsilon

    @eps.setter
    def eps(self, value: float) -> None:
        self.epsilon = value

    @property
    def norm(self) -> float:
        return self.p

    @norm.setter
    def norm(self, value: float) -> None:
        self.p = value
