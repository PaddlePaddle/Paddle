# Copyright (c) 2021 PaddlePaddle Authors. All Rights Reserved.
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

import unittest

import numpy as np

import paddle
from paddle.autograd.py_layer import PyLayer


class TestPyLayer(unittest.TestCase):
    def test_simple_pylayer_multiple_output(self):
        class tanh(PyLayer):
            @staticmethod
            def forward(ctx, x1, x2, func1, func2=paddle.square):
                ctx.func = func2
                y1 = func1(x1)
                y2 = func1(x2)
                ctx.save_for_backward(y1, y2)
                return y1, 1, y2, None

            @staticmethod
            def backward(ctx, dy1, dy2):
                y1, y2 = ctx.saved_tensor()
                re1 = dy1 * (1 - ctx.func(y1))
                re2 = dy2 * (1 - paddle.square(y2))
                return re1, re2

        input1 = paddle.randn([2, 3]).astype("float64")
        input2 = input1.detach().clone()
        input1.stop_gradient = False
        input2.stop_gradient = False
        z = tanh.apply(input1, input1, paddle.tanh, paddle.square)
        z = z[0] + z[2]
        z.mean().backward()

        z2 = paddle.tanh(input2) + paddle.tanh(input2)
        z2.mean().backward()

        self.assertTrue(
            np.max(np.abs(input1.grad.numpy() - input2.grad.numpy())) < 1e-10
        )

    def test_simple_pylayer_return_none_with_no_grad(self):
        class tanh(PyLayer):
            @staticmethod
            def forward(ctx, x1, x2, func1, func2=paddle.square):
                ctx.func = func2
                y1 = func1(x1)
                y2 = func1(x2)
                ctx.save_for_backward(y1, y2)
                return 1, None, y1, y2, ''

            @staticmethod
            def backward(ctx, dy1, dy2):
                y1, y2 = ctx.saved_tensor()
                re1 = dy1 * (1 - ctx.func(y1))
                re2 = dy2 * (1 - paddle.square(y2))
                return re1, None

        input1 = paddle.randn([2, 3]).astype("float64")
        input2 = input1.detach().clone()
        input3 = input1.detach().clone()
        input4 = input1.detach().clone()
        input1.stop_gradient = False
        input2.stop_gradient = False
        input3.stop_gradient = True
        input4.stop_gradient = True
        z = tanh.apply(input1, input3, paddle.tanh, paddle.square)
        z = z[2] + z[3]
        z.mean().backward()

        z2 = paddle.tanh(input2) + paddle.tanh(input4)
        z2.mean().backward()

        self.assertTrue(
            np.max(np.abs(input1.grad.numpy() - input2.grad.numpy())) < 1e-10
        )

    def test_simple_pylayer_single_output(self):
        class tanh(PyLayer):
            @staticmethod
            def forward(ctx, x1, func1, func2=paddle.square):
                ctx.func = func2
                y1 = func1(x1)
                ctx.save_for_backward(y1)
                return y1

            @staticmethod
            def backward(ctx, dy1):
                (y1,) = ctx.saved_tensor()
                re1 = dy1 * (1 - ctx.func(y1))
                return re1

        input1 = paddle.randn([2, 3]).astype("float64")
        input2 = input1.detach().clone()
        input1.stop_gradient = False
        input2.stop_gradient = False
        z = tanh.apply(x1=input1, func1=paddle.tanh)
        z.mean().backward()
        z2 = paddle.tanh(input2)
        z2.mean().backward()

        self.assertTrue(
            np.max(np.abs(input1.grad.numpy() - input2.grad.numpy())) < 1e-10
        )

    def test_simple_pylayer_multi_output(self):
        class tanh(PyLayer):
            @staticmethod
            def forward(ctx, x1, func1, func2=paddle.split):
                ctx.func = func2
                y1 = func1(x1)
                ctx.save_for_backward(y1)
                return y1

            @staticmethod
            def backward(ctx, dy1):
                (y1,) = ctx.saved_tensor()
                re1 = ctx.func(dy1, 3)
                return re1

        input1 = paddle.randn([2, 3]).astype("float64")
        input2 = paddle.randn([2, 3]).astype("float64")
        input3 = paddle.randn([2, 3]).astype("float64")
        input1.stop_gradient = False
        input2.stop_gradient = False
        input3.stop_gradient = False
        z = tanh.apply(x1=[input1, input2, input3], func1=paddle.concat)
        z.mean().backward()
        z2 = paddle.concat([input1, input2, input3])
        z2.mean().backward()

        self.assertTrue(
            np.max(np.abs(input1.grad.numpy() - input2.grad.numpy())) < 1e-10
        )

    def test_pylayer_num_output_match(self):
        class tanh(PyLayer):
            @staticmethod
            def forward(
                ctx,
                x1,
                x2,
            ):
                return x1 + x2

            @staticmethod
            def backward(ctx, dy1):
                return dy1 + 1

        input1 = paddle.randn([2, 3]).astype("float64")
        input2 = input1.detach().clone()
        input1.stop_gradient = False
        input2.stop_gradient = False
        z = tanh.apply(input1, input2)
        with self.assertRaises(ValueError):
            z.mean().backward()

    def test_pylayer_dtype(self):
        class tanh(PyLayer):
            @staticmethod
            def forward(ctx, x, dtype):
                y = paddle.cast(x, dtype)
                return y

            @staticmethod
            def backward(ctx, dy1):
                return dy1

        dtypes = [
            'bool',
            'float16',
            'float32',
            'float64',
            'uint8',
            'int32',
            'int64',
        ]
        for dtype in dtypes:
            input1 = paddle.randn([2, 3])
            input1.stop_gradient = False
            self.assertIsNone(input1.grad)

            z = tanh.apply(input1, dtype)
            z = paddle.cast(z, "float32")
            z.sum().backward()
            self.assertIsNotNone(input1.grad)

    def test_pylayer_Exception_forward(self):
        class Layer_None1(PyLayer):
            @staticmethod
            def forward(ctx, *args):
                return None

            @staticmethod
            def backward(ctx, *args):
                return args

        input1 = paddle.randn([2, 3]).astype("float64")
        with self.assertRaises(ValueError):
            z = Layer_None1.apply(input1)

        class Layer_None2(PyLayer):
            @staticmethod
            def forward(ctx, *args):
                return [None, args[0]]

            @staticmethod
            def backward(ctx, *args):
                return args

        input1 = paddle.randn([2, 3]).astype("float64")
        # return None
        z = Layer_None2.apply(input1)

        class Layer_one1(PyLayer):
            @staticmethod
            def forward(ctx, *args):
                return 1

            @staticmethod
            def backward(ctx, *args):
                return args

        input1 = paddle.randn([2, 3]).astype("float64")
        # At least one output of `PyLayer.backward` is a `Tensor`
        with self.assertRaises(ValueError):
            z = Layer_one1.apply(input1)

        class Layer_one2(PyLayer):
            @staticmethod
            def forward(ctx, *args):
                return [1, 2, args[0]]

            @staticmethod
            def backward(ctx, *args):
                return args

        input1 = paddle.randn([2, 3]).astype("float64")
        # return int
        z = Layer_one2.apply(input1)

        class Layer_no_fw(PyLayer):
            @staticmethod
            def backward(ctx, *args):
                return args

        input1 = paddle.randn([2, 3]).astype("float64")
        with self.assertRaises(NotImplementedError):
            z = Layer_no_fw.apply(input1)

    def test_pylayer_nograd(self):
        class tanh(PyLayer):
            @staticmethod
            def forward(ctx, x1, func1, func2=paddle.square, xx=None):
                ctx.func = func2
                y1 = func1(x1)
                return y1

            @staticmethod
            def backward(ctx, x1, y1, dy1):
                re1 = dy1 * (1 - ctx.func(y1))
                return re1

        input1 = paddle.randn([2, 3]).astype("float64")
        z = tanh.apply(input1, paddle.tanh, paddle.square)
        z.mean().backward()
        self.assertIsNone(z.grad)

    def test_pylayer_Exception_bk(self):
        class Layer_bk_none1(PyLayer):
            @staticmethod
            def forward(ctx, x):
                return x * 2

            @staticmethod
            def backward(ctx, dy1):
                return None

        input2 = paddle.randn([2, 3]).astype("float64")
        input2.stop_gradient = False
        z = Layer_bk_none1.apply(input2)

        z.sum().backward()
        self.assertEqual(input2.grad, None)

        class Layer_bk_none2(PyLayer):
            @staticmethod
            def forward(ctx, x1, x2):
                return x1 + x2

            @staticmethod
            def backward(ctx, dy1):
                return None, dy1

        input1 = paddle.randn([2, 3]).astype("float64")
        input1.stop_gradient = False
        z = Layer_bk_none2.apply(input1, input1)

        z.mean().backward()
        self.assertIsNone(z.grad)

        class Layer_bk_one1(PyLayer):
            @staticmethod
            def forward(ctx, x):
                return x + x

            @staticmethod
            def backward(ctx, dy):
                return 1

        input1 = paddle.randn([2, 3]).astype("float64")
        input1.stop_gradient = False
        z = Layer_bk_one1.apply(input1)

        with self.assertRaises(ValueError):
            z.mean().backward()

        class Layer_bk_one2(PyLayer):
            @staticmethod
            def forward(ctx, x1, x2):
                return x1 * 2, x2 * 5

            @staticmethod
            def backward(ctx, *args):
                return 1, 1

        input1 = paddle.randn([2, 3]).astype("float64")
        input1.stop_gradient = False

        y = Layer_bk_one2.apply(input1, input1)
        z = y[0] + y[1]
        with self.assertRaises(ValueError):
            z.mean().backward()

        class Layer_no_bk(PyLayer):
            @staticmethod
            def forward(ctx, x):
                return x * 2, x * 5

        input1 = paddle.randn([2, 3]).astype("float64")
        input1.stop_gradient = False
        z = Layer_no_bk.apply(input1)

        with self.assertRaises(OSError):
            z = z[0] + z[1]
            z.mean().backward()

        class Layer_bk_match(PyLayer):
            @staticmethod
            def forward(ctx, x):
                return x * 2, x * 5

            @staticmethod
            def backward(ctx, dy1, dy2):
                return dy2 * 2, dy1 * 2

        input1 = paddle.randn([2, 3]).astype("float64")
        input1.stop_gradient = False
        z = Layer_bk_match.apply(input1)
        with self.assertRaises(ValueError):
            z = z[0] + z[1]
            z.mean().backward()

    def test_pylayer_bk_return_none(self):
        class Layer_bk_none1(PyLayer):
            @staticmethod
            def forward(ctx, x1, x2):
                return x1 + x2

            @staticmethod
            def backward(ctx, dy):
                return 1

        input1 = paddle.randn([2, 3]).astype("float64")
        input2 = paddle.randn([2, 3]).astype("float64")
        input1.stop_gradient = True
        input2.stop_gradient = False
        z = Layer_bk_none1.apply(input1, input2)

        with self.assertRaises(ValueError):
            z.mean().backward()

        class Layer_bk_none2(PyLayer):
            @staticmethod
            def forward(ctx, x1, x2):
                return x1 * 2, x2 * 5

            @staticmethod
            def backward(ctx, *args):
                return 1, 1

        input1 = paddle.randn([2, 3]).astype("float64")
        input2 = paddle.randn([2, 3]).astype("float64")
        input1.stop_gradient = True
        input2.stop_gradient = False
        z = Layer_bk_none2.apply(input1, input2)
        z = z[0] + z[1]
        with self.assertRaises(ValueError):
            z.mean().backward()

    def test_pylayer_inplace(self):
        class cus_tanh(PyLayer):
            @staticmethod
            def forward(ctx, x):
                return x

            @staticmethod
            def backward(ctx, dy):
                return dy

        class Layer(paddle.nn.Layer):
            def __init__(self):
                super().__init__()

            def forward(self, data):
                data = data**2
                z = paddle.tanh(data)
                z = cus_tanh.apply(data)
                return z.mean()

        for i in range(2):
            data = paddle.ones([2, 3], dtype="float64") / (i + 1)
            data.stop_gradient = False
            layer = Layer()
            z = layer(data)
            z.backward()
            self.assertIsNotNone(data.grad)

    def test_pylayer_inplace_backward_error(self):
        class cus_tanh(PyLayer):
            @staticmethod
            def forward(ctx, x):
                return x

            @staticmethod
            def backward(ctx, dy):
                return dy

        class Layer(paddle.nn.Layer):
            def __init__(self):
                super().__init__()

            def forward(self, data):
                var_b = data**2
                var_c = var_b**2
                z = cus_tanh.apply(var_b)
                loss = paddle.nn.functional.relu(var_c)
                return loss

        data = paddle.ones([2, 3], dtype="float64")
        data.stop_gradient = False
        layer = Layer()
        z = layer(data)
        with self.assertRaisesRegex(
            RuntimeError,
            f"received tensor_version:{1} != wrapper_version_snapshot:{0}",
        ):
            z.backward()

    def test_pylayer_inplace_backward_success_1(self):
        class cus_tanh(PyLayer):
            @staticmethod
            def forward(ctx, x):
                return x

            @staticmethod
            def backward(ctx, dy):
                return dy

        class Layer(paddle.nn.Layer):
            def __init__(self):
                super().__init__()

            def forward(self, data):
                var_b = data**2
                var_c = cus_tanh.apply(var_b)
                var_d = var_c**2
                loss = var_d.sum()
                return loss

        for i in range(2):
            data = paddle.ones([2, 3], dtype="float64") / (i + 1)
            data.stop_gradient = False
            layer = Layer()
            z = layer(data)
            z.backward()
            self.assertIsNotNone(data.grad)

    def test_pylayer_inplace_backward_success_2(self):
        class cus_tanh(PyLayer):
            @staticmethod
            def forward(ctx, x):
                return x

            @staticmethod
            def backward(ctx, dy):
                return dy

        class Layer(paddle.nn.Layer):
            def __init__(self):
                super().__init__()

            def forward(self, data):
                var_b = data**2
                var_c = cus_tanh.apply(var_b)
                var_d = var_c + var_c
                loss = var_d.sum()
                return loss

        for i in range(2):
            data = paddle.ones([2, 3], dtype="float64") / (i + 1)
            data.stop_gradient = False
            layer = Layer()
            z = layer(data)
            z.backward()
            self.assertIsNotNone(data.grad)

    def test_pylayer_inplace_and_leaf_exception(self):
        class cus_pylayer_op(PyLayer):
            @staticmethod
            def forward(ctx, x):
                return x

            @staticmethod
            def backward(ctx, dy):
                return dy

        class Layer(paddle.nn.Layer):
            def __init__(self):
                super().__init__()

            def forward(self, data):
                z = cus_pylayer_op.apply(data)
                return z.mean()

        for i in range(2):
            data = paddle.ones([2, 3], dtype="float64") / (i + 1)
            data.stop_gradient = False
            layer = Layer()

            with self.assertRaises(ValueError):
                z = layer(data)

    def test_backward_in_backward(self):
        class cus_tanh(PyLayer):
            @staticmethod
            def forward(ctx, x):
                temp = x.detach()
                ctx.inputs = temp
                return x.mean()

            @staticmethod
            def backward(ctx, dy):
                with paddle.set_grad_enabled(True):
                    temp = ctx.inputs
                    temp.stop_gradient = False
                    z = paddle.tanh(temp)
                    z.backward()
                    self.assertIsNotNone(temp.grad)
                    return paddle.to_tensor(temp.grad)

        for i in range(2):
            data = paddle.ones([2, 3], dtype="float32") / (i + 1)
            data.stop_gradient = False
            data = paddle.nn.functional.relu(data)
            z = paddle.tanh(data)
            z = cus_tanh.apply(data)

    def test_return_to_tensor(self):
        class Tanh(PyLayer):
            @staticmethod
            def forward(ctx, x1):
                y1 = paddle.tanh(x1)
                ctx.save_for_backward(y1)
                tensor_1 = paddle.to_tensor([1, 2], dtype='float32')
                return y1, 5, None, "helloworld", tensor_1

            @staticmethod
            def backward(ctx, dy1, dy2):
                (y1,) = ctx.saved_tensor()
                re1 = dy1 * (1 - paddle.square(y1))
                return dy1

        input1 = paddle.randn([2, 3]).astype("float32")
        input2 = input1.detach().clone()
        input1.stop_gradient = False
        input2.stop_gradient = False
        z, number, none_item, string_item, tensor1 = Tanh.apply(x1=input1)
        z.mean().backward()

    def test_materialize_grads(self):
        class Tanh(PyLayer):
            @staticmethod
            def forward(ctx, x):
                ctx.mark_not_inplace(x)
                return x, x + x

            @staticmethod
            def backward(ctx, grad, grad2):
                self.assertEqual(grad2, paddle.zeros([1]))
                return grad

        x = paddle.ones([1], dtype="float64")
        x.stop_gradient = False
        Tanh.apply(x)[0].backward()

    def test_dont_materialize_grads(self):
        class Tanh(PyLayer):
            @staticmethod
            def forward(ctx, x):
                ctx.mark_not_inplace(x)
                ctx.set_materialize_grads(False)
                return x, x + x

            @staticmethod
            def backward(ctx, grad, grad2):
                self.assertIsNone(grad2)
                return grad

        x = paddle.ones([1], dtype="float64")
        x.stop_gradient = False
        Tanh.apply(x)[0].backward()

    def test_mark_non_differentiable(self):
        class Tanh(PyLayer):
            @staticmethod
            def forward(ctx, x):
                a = x + x
                ctx.mark_non_differentiable(a)
                return a

            @staticmethod
            def backward(ctx, grad):
                self.assertTrue(False)  # should not be call
                return paddle.ones([1], dtype="float64")

        x = paddle.ones([1], dtype="float64")
        x.stop_gradient = False
        y = Tanh.apply(x)
        y.sum().backward()

    def test_mark_non_differentiable2(self):
        class Tanh(PyLayer):
            @staticmethod
            def forward(ctx, x):
                a = x + x
                b = x + x + x
                ctx.mark_non_differentiable(a)
                return a, b

            @staticmethod
            def backward(ctx, grad_a, grad_b):
                self.assertEqual(grad_a, paddle.zeros([1]))
                self.assertEqual(grad_b, paddle.ones([1], dtype="float64"))
                return grad_b

        x = paddle.ones([1], dtype="float64")
        x.stop_gradient = False
        a, b = Tanh.apply(x)
        b.sum().backward()
        self.assertEqual(x.grad, paddle.ones([1], dtype="float64"))

    def _test_nest_backward_error(self):
        # This test just test the nest backward error mesg,
        # the forward and backward func is meaning less
        class cus_pylayer_0(PyLayer):
            @staticmethod
            def forward(ctx, x):
                y = paddle.tanh(x)
                # Pass tensors to backward.
                ctx.save_for_backward(y)
                return y

            @staticmethod
            def backward(ctx, dy):
                # Get the tensors passed by forward.
                (y,) = ctx.saved_tensor()

                # Raise Error
                x = paddle.flatten(y)
                z = x + y

                grad = dy * (1 - paddle.square(y))
                return grad

        class cus_pylayer_1(PyLayer):
            @staticmethod
            def forward(ctx, x):
                y = paddle.tanh(x)
                ctx.save_for_backward(y)
                return y

            @staticmethod
            def backward(ctx, dy):
                (y,) = ctx.saved_tensor()
                # enable has grad
                tracer = paddle.base.framework._dygraph_tracer()
                tracer._has_grad = True
                z = cus_pylayer_0.apply(y)
                # Maybe raise error
                z.mean().backward()
                return dy

        paddle.seed(2025)
        data = paddle.randn([2, 3], dtype="float32")
        paddle.framework.set_flags({"FLAGS_call_stack_level": 3})
        data.stop_gradient = False
        z = cus_pylayer_1.apply(data)
        z.mean().backward()

    def test_nest_backward_error(self):
        try:
            self._test_nest_backward_error()
        except Exception as e:
            err_msg = str(e)
            expect_msg = "Error message in backward of"
            self.assertIn(
                expect_msg, err_msg, expect_msg + " should in error message "
            )

    def test_set_grad_in_dtype_consistent(self):
        paddle.seed(2025)
        cus_tanh_backward_input = paddle.empty([])

        class cus_tanh(PyLayer):
            @staticmethod
            def forward(ctx, x):
                y = paddle.tanh(x)
                # Pass tensors to backward.
                ctx.save_for_backward(y)
                # The gradient input in the backward process
                # will not be automatically cast to the dtype of the forward output.
                ctx.set_grad_in_dtype_consistent(False)
                return y

            @staticmethod
            def backward(ctx, dy):
                nonlocal cus_tanh_backward_input
                cus_tanh_backward_input = dy
                # Get the tensors passed by forward.
                (y,) = ctx.saved_tensor()
                grad = dy * (1 - paddle.square(y))
                return grad

        class cus_tanh_cast_grad(PyLayer):
            @staticmethod
            def forward(ctx, x):
                y = paddle.tanh(x)
                # Pass tensors to backward.
                ctx.save_for_backward(y)
                return y

            @staticmethod
            def backward(ctx, dy):
                # Get the tensors passed by forward.
                (y,) = ctx.saved_tensor()
                grad = dy * (1 - paddle.square(y))
                grad = paddle.cast(grad, paddle.float16)
                return grad

        x = paddle.randn([3, 3]).astype("float32")
        x.stop_gradient = False
        y = cus_tanh.apply(x)
        z = cus_tanh_cast_grad.apply(y)
        z.backward()
        self.assertEqual(cus_tanh_backward_input.dtype, paddle.float16)

    def test_pylayer_with_partial_grad(self):
        class tanh(PyLayer):
            @staticmethod
            def forward(ctx, x1, x2, func1, func2=paddle.square):
                ctx.func = func2
                y1 = func1(x1)
                y2 = func1(x2)
                ctx.save_for_backward(y1, y2)
                ctx.mark_non_differentiable(y2)
                return y1, 1, y2, None

            @staticmethod
            def backward(ctx, dy1, dy2):
                y1, y2 = ctx.saved_tensor()
                re1 = dy1 * (1 - ctx.func(y1))
                re2 = dy2 * (1 - paddle.square(y2))
                return re1, re2

        input1 = paddle.randn([2, 3]).astype("float64")
        input2 = input1.detach().clone()
        input1.stop_gradient = False
        input2.stop_gradient = False
        z = tanh.apply(input1, input1, paddle.tanh, paddle.square)
        z = z[0] + z[2]
        out = z.mean()
        (input1_grad,) = paddle.grad(out, [input1], retain_graph=True)

        y2_0 = paddle.tanh(input2)
        y2_1 = paddle.tanh(input2)
        y2_1.stop_gradient = True
        z2 = y2_0 + y2_1
        out2 = z2.mean()
        (input2_grad,) = paddle.grad(out2, [input2], retain_graph=True)

        np.testing.assert_allclose(input1_grad, input2_grad)


class TestPyLayerOutputHook(unittest.TestCase):
    """A tensor hook on a PyLayer output changes the grad its backward gets."""

    def _identity(self, received):
        class Identity(PyLayer):
            @staticmethod
            def forward(ctx, x):
                return x * 1.0

            @staticmethod
            def backward(ctx, dy):
                received.append(dy.numpy())
                return dy

        return Identity

    def test_hook_return_reaches_backward(self):
        received = []
        x = paddle.ones([4], dtype="float32")
        x.stop_gradient = False
        y = self._identity(received).apply(x)
        y.register_hook(lambda g: g * 0.25)
        (y * 8.0).sum().backward()
        np.testing.assert_allclose(received[0], np.full([4], 2.0))
        np.testing.assert_allclose(x.grad.numpy(), np.full([4], 2.0))

    def test_chained_hooks(self):
        received = []
        x = paddle.ones([4], dtype="float32")
        x.stop_gradient = False
        y = self._identity(received).apply(x)
        y.register_hook(lambda g: g * 0.5)
        y.register_hook(lambda g: g - 1.0)
        (y * 8.0).sum().backward()
        np.testing.assert_allclose(received[0], np.full([4], 3.0))
        np.testing.assert_allclose(x.grad.numpy(), np.full([4], 3.0))

    def test_hook_returning_none_keeps_grad(self):
        received = []
        seen = []
        x = paddle.ones([4], dtype="float32")
        x.stop_gradient = False
        y = self._identity(received).apply(x)
        y.register_hook(lambda g: seen.append(g.numpy()))
        (y * 8.0).sum().backward()
        np.testing.assert_allclose(seen[0], np.full([4], 8.0))
        np.testing.assert_allclose(received[0], np.full([4], 8.0))
        np.testing.assert_allclose(x.grad.numpy(), np.full([4], 8.0))

    def test_hook_on_one_of_multiple_outputs(self):
        received = []

        class Two(PyLayer):
            @staticmethod
            def forward(ctx, x):
                return x * 1.0, x * 1.0

            @staticmethod
            def backward(ctx, dy1, dy2):
                received.extend([dy1.numpy(), dy2.numpy()])
                return dy1 + dy2

        x = paddle.ones([3], dtype="float32")
        x.stop_gradient = False
        y1, y2 = Two.apply(x)
        y2.register_hook(lambda g: g * 0.5)
        (y1 * 2.0 + y2 * 4.0).sum().backward()
        np.testing.assert_allclose(received[0], np.full([3], 2.0))
        np.testing.assert_allclose(received[1], np.full([3], 2.0))
        np.testing.assert_allclose(x.grad.numpy(), np.full([3], 4.0))


class TestPyLayerListOutput(unittest.TestCase):
    """An output slot holding a list of tensors reaches backward as a list."""

    def _list_layer(self, received, materialize=True):
        class ListOut(PyLayer):
            @staticmethod
            def forward(ctx, x, y):
                ctx.set_materialize_grads(materialize)
                return ([x * 1.0, y * 1.0],)

            @staticmethod
            def backward(ctx, dys):
                received.append([None if g is None else g.numpy() for g in dys])
                return dys[0], dys[1]

        return ListOut

    def _inputs(self):
        x = paddle.ones([2], dtype="float32")
        y = paddle.ones([2], dtype="float32")
        x.stop_gradient = False
        y.stop_gradient = False
        return x, y

    def test_list_output_grads(self):
        received = []
        x, y = self._inputs()
        ((a, b),) = self._list_layer(received).apply(x, y)
        (a * 3.0 + b * 5.0).sum().backward()
        np.testing.assert_allclose(received[0][0], np.full([2], 3.0))
        np.testing.assert_allclose(received[0][1], np.full([2], 5.0))
        np.testing.assert_allclose(x.grad.numpy(), np.full([2], 3.0))
        np.testing.assert_allclose(y.grad.numpy(), np.full([2], 5.0))

    def test_list_output_hook(self):
        received = []
        x, y = self._inputs()
        ((a, b),) = self._list_layer(received).apply(x, y)
        b.register_hook(lambda g: g * 0.2)
        (a * 3.0 + b * 5.0).sum().backward()
        np.testing.assert_allclose(received[0][1], np.full([2], 1.0))
        np.testing.assert_allclose(y.grad.numpy(), np.full([2], 1.0))

    def test_list_output_materialized_zero_grad(self):
        received = []
        x, y = self._inputs()
        ((a, _),) = self._list_layer(received).apply(x, y)
        (a * 3.0).sum().backward()
        np.testing.assert_allclose(received[0][0], np.full([2], 3.0))
        np.testing.assert_allclose(received[0][1], np.zeros([2]))

    def test_list_output_unmaterialized_grad(self):
        received = []
        x, y = self._inputs()
        ((a, _),) = self._list_layer(received, materialize=False).apply(x, y)
        (a * 3.0).sum().backward()
        np.testing.assert_allclose(received[0][0], np.full([2], 3.0))
        self.assertIsNone(received[0][1])


if __name__ == '__main__':
    unittest.main()
