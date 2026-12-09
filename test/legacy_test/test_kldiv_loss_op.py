#   Copyright (c) 2018 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software # distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import unittest

import numpy as np
from op_test import OpTest, paddle_static_guard

import paddle
from paddle.nn.functional import kl_div


def kldiv_loss(x, target, reduction, log_target=False):
    if log_target:
        loss = np.exp(target) * (target - x)
    else:
        output = target * (np.log(target) - x)
        loss = np.where(target >= 0, output, np.zeros_like(x))

    if reduction == "batchmean":
        if len(x.shape) > 0:
            return loss.sum() / x.shape[0]
        else:
            return loss.sum()
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()

    return loss


class TestKLDivLossOp(OpTest):
    def setUp(self):
        self.initTestCase()
        self.op_type = 'kldiv_loss'
        self.python_api = kl_div
        self.prim_op_type = "comp"
        self.public_python_api = paddle.nn.functional.kl_div
        x = np.random.uniform(-10, 10, self.x_shape).astype('float64')
        target = np.random.uniform(-10, 10, self.x_shape).astype('float64')

        self.attrs = {
            "reduction": self.reduction,
            "log_target": self.log_target,
        }

        self.inputs = {
            'X': x,
            'Target': target,
        }
        loss = kldiv_loss(x, target, self.reduction, self.log_target)
        self.outputs = {'Loss': loss.astype('float64')}

    def test_check_output(self):
        self.check_output(check_pir=True, check_prim_pir=True)

    def test_check_grad(self):
        self.check_grad(
            ['X'],
            'Loss',
            no_grad_set={"Target"},
            check_pir=True,
            check_prim_pir=True,
        )

    def initTestCase(self):
        self.x_shape = (4, 5, 5)
        self.reduction = 'batchmean'
        self.log_target = False


class TestKLDivLossOp2(TestKLDivLossOp):
    def initTestCase(self):
        self.x_shape = (3, 2, 7, 7)
        self.reduction = 'none'
        self.log_target = False


class TestKLDivLossOp3(TestKLDivLossOp):
    def initTestCase(self):
        self.x_shape = (2, 3, 5, 7, 9)
        self.reduction = 'mean'
        self.log_target = False


class TestKLDivLossOp4(TestKLDivLossOp):
    def initTestCase(self):
        self.x_shape = (5, 20)
        self.reduction = 'sum'
        self.log_target = False


class TestKLDivLossOp5(TestKLDivLossOp):
    def initTestCase(self):
        self.x_shape = (5, 20)
        self.reduction = 'sum'
        self.log_target = True


class TestKLDivLossOp6(TestKLDivLossOp):
    def initTestCase(self):
        self.x_shape = (3, 2, 7, 7)
        self.reduction = 'none'
        self.log_target = True


class TestKLDivLossOp_ZeroSize1(TestKLDivLossOp):
    def setUp(self):
        self.initTestCase()
        self.op_type = 'kldiv_loss'
        self.python_api = kl_div
        self.public_python_api = paddle.nn.functional.kl_div
        x = np.random.uniform(-10, 10, self.x_shape).astype('float64')
        target = np.random.uniform(-10, 10, self.x_shape).astype('float64')

        self.attrs = {
            "reduction": self.reduction,
            "log_target": self.log_target,
        }

        self.inputs = {
            'X': x,
            'Target': target,
        }
        loss = kldiv_loss(x, target, self.reduction, self.log_target)
        self.outputs = {'Loss': loss.astype('float64')}

    def initTestCase(self):
        # return NAN
        self.x_shape = (0, 2, 7, 7)
        self.reduction = 'mean'
        self.log_target = False

    def test_check_output(self):
        self.check_output(check_pir=True, equal_nan=True)

    def test_check_grad(self):
        self.check_grad(
            ['X'],
            'Loss',
            no_grad_set={"Target"},
            check_pir=True,
        )


class TestKLDivLossOp_ZeroSize2(TestKLDivLossOp_ZeroSize1):
    def initTestCase(self):
        self.x_shape = (0, 2, 7, 7)
        self.reduction = 'none'
        self.log_target = False


class TestKLDivLossDygraph(unittest.TestCase):
    def run_kl_loss(self, reduction, shape=(5, 20), log_target=False):
        x = np.random.uniform(-10, 10, shape).astype('float64')
        target = np.random.uniform(-10, 10, shape).astype('float64')
        gt_loss = kldiv_loss(x, target, reduction, log_target)

        with paddle.base.dygraph.guard():
            kldiv_criterion = paddle.nn.KLDivLoss(reduction, log_target)
            pred_loss = kldiv_criterion(
                paddle.to_tensor(x), paddle.to_tensor(target)
            )
            np.testing.assert_allclose(pred_loss.numpy(), gt_loss, rtol=1e-05)

    def test_kl_loss_batchmean(self):
        self.run_kl_loss('batchmean')

    def test_kl_loss_batchmean_shape(self):
        self.run_kl_loss('batchmean', ())

    def test_kl_loss_mean(self):
        self.run_kl_loss('mean')

    def test_kl_loss_sum(self):
        self.run_kl_loss('sum')

    def test_kl_loss_none(self):
        self.run_kl_loss('none')

    def test_kl_loss_mean_logtarget(self):
        self.run_kl_loss('mean', log_target=True)

    def test_invalid_reduction_dygraph(self):
        with paddle.base.dygraph.guard():
            x = paddle.zeros([2, 3])
            label = paddle.full([2, 3], 0.5)
            for reduction in ('unsupported', 1):
                with (
                    self.subTest(reduction=reduction),
                    self.assertRaisesRegex(ValueError, "reduction"),
                ):
                    kl_div(x, label, reduction=reduction)

    def test_invalid_reduction_static(self):
        with paddle_static_guard():
            x = paddle.static.data(name='x', shape=[2, 3])
            label = paddle.static.data(name='label', shape=[2, 3])
            for reduction in ('unsupported', 1):
                with (
                    self.subTest(reduction=reduction),
                    self.assertRaisesRegex(ValueError, "reduction"),
                ):
                    kl_div(x, label, reduction=reduction)

    def test_kl_loss_static_api(self):
        with paddle_static_guard():
            input = paddle.static.data(name='input', shape=[5, 20])
            label = paddle.static.data(name='label', shape=[5, 20])

            paddle.nn.functional.kl_div(input, label)
            paddle.nn.functional.kl_div(input, label, 'sum')
            paddle.nn.functional.kl_div(input, label, 'batchmean')
            paddle.nn.functional.kl_div(input, label, 'batchmean', True)


class TestKLDivLossTypePromotion(unittest.TestCase):
    def test_kl_div_promotion(self):
        with paddle.base.dygraph.guard():
            x1 = paddle.rand([5, 20], dtype='float32')
            target1 = paddle.rand([5, 20], dtype='float64')

            kldiv_criterion = paddle.nn.KLDivLoss()
            pred_loss1 = kldiv_criterion(x1, target1)

            x2 = paddle.rand([5, 20], dtype='float64')
            target2 = paddle.rand([5, 20], dtype='float32')
            pred_loss2 = paddle.nn.functional.kl_div(x2, target2)


if __name__ == "__main__":
    unittest.main()
