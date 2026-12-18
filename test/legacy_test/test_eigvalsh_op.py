#   Copyright (c) 2021 PaddlePaddle Authors. All Rights Reserved.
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
import subprocess
import sys
import textwrap
import unittest

import numpy as np
from op_test import OpTest, get_device_place, is_custom_device
from utils import dygraph_guard, static_guard

import paddle


def compare_result(actual, expected):
    assert actual.ndim == 1 or actual.ndim == 2

    if actual.ndim == 1:
        valid_eigenvalues(actual, expected)
        return

    for batch_actual, batch_expected in zip(actual, expected):
        valid_eigenvalues(batch_actual, batch_expected)


def valid_eigenvalues(actual, expected):
    FP32_MAX_RELATIVE_ERR = 5e-5
    FP64_MAX_RELATIVE_ERR = 1e-14

    rtol = (
        FP32_MAX_RELATIVE_ERR
        if actual.dtype == np.single
        else FP64_MAX_RELATIVE_ERR
    )

    diff = np.abs(expected - actual)
    max_diff = np.max(diff)
    max_ref = np.max(np.abs(expected))
    relative_error = max_diff / max_ref
    np.testing.assert_array_less(relative_error, rtol)


def run_check_in_subprocess(body):
    # The batched cuSOLVER backend can only be observed on the first eigvalsh
    # call of a process, so these checks need a fresh interpreter rather than
    # sharing one with the rest of the file.
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(body)],
        capture_output=True,
        text=True,
        env=env,
        timeout=900,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"subprocess check failed:\n{proc.stdout}\n{proc.stderr}"
        )


def compare_shape_result(actual, expected):
    assert actual.ndim == 1 or actual.ndim == 2

    if actual.ndim == 1:
        valid_shape_eigenvalues(actual, expected)
        return

    for batch_actual, batch_expected in zip(actual, expected):
        valid_shape_eigenvalues(batch_actual, batch_expected)


def valid_shape_eigenvalues(actual, expected):
    if actual.shape != expected.shape:
        raise ValueError(
            f"Shape mismatch: actual shape {actual.shape} does not match expected shape {expected.shape}."
        )


class TestEigvalshOp(OpTest):
    def setUp(self):
        paddle.enable_static()
        self.op_type = "eigvalsh"
        self.python_api = paddle.linalg.eigvalsh
        self.python_out_sig = ['Eigenvalues']
        self.init_input()
        self.init_config()
        np.random.seed(123)
        out_w, out_v = np.linalg.eigh(self.x_np, self.UPLO)
        self.inputs = {"X": self.x_np}
        self.attrs = {"UPLO": self.UPLO, "is_test": False}
        self.outputs = {'Eigenvalues': out_w, 'Eigenvectors': out_v}

    def init_config(self):
        self.UPLO = 'L'

    def init_input(self):
        self.x_shape = (10, 10)
        self.x_type = np.float64
        self.x_np = np.random.random(self.x_shape).astype(self.x_type)

    def test_check_output(self):
        # Vectors in posetive or negative is equivalent
        self.check_output(
            no_check_set=['Eigenvectors'],
            check_pir=True,
            check_symbol_infer=True,
        )

    def test_grad(self):
        self.check_grad(["X"], ["Eigenvalues"], check_pir=True)


class TestEigvalshUPLOCase(TestEigvalshOp):
    def init_config(self):
        self.UPLO = 'U'


class TestEigvalshGPUCase(unittest.TestCase):
    def setUp(self):
        self.init_input_shape()
        self.dtype = "float32"
        np.random.seed(123)
        self.x_np = np.random.random(self.x_shape).astype(self.dtype)

    def test_check_output_gpu(self):
        if paddle.is_compiled_with_cuda() or is_custom_device():
            paddle.disable_static(place=get_device_place())
            input_real_data = paddle.to_tensor(self.x_np)
            expected_w = np.linalg.eigvalsh(self.x_np)
            actual_w = paddle.linalg.eigvalsh(input_real_data)
            compare_result(actual_w.numpy(), expected_w)

    def init_input_shape(self):
        self.x_shape = [32, 32]


class TestEigvalshGPUMidSizeCase(TestEigvalshGPUCase):
    # 32 < n <= 512 used to be routed to the non-batched Jacobi solver, which
    # misses the tolerance above by two orders of magnitude.
    def init_input_shape(self):
        self.x_shape = [4, 512, 512]


class TestEigvalshGPUBatchedLargeCase(unittest.TestCase):
    def test_check_output_gpu(self):
        run_check_in_subprocess(
            """
            import numpy as np
            import paddle
            from op_test import get_device_place, is_custom_device
            from test_eigvalsh_op import compare_result

            if not (paddle.is_compiled_with_cuda() or is_custom_device()):
                raise SystemExit(0)
            paddle.disable_static(place=get_device_place())
            np.random.seed(123)
            x_np = np.random.random([4, 1024, 1024]).astype("float32")
            actual_w = paddle.linalg.eigvalsh(paddle.to_tensor(x_np))
            compare_result(actual_w.numpy(), np.linalg.eigvalsh(x_np))
            """
        )


class TestEigvalshGPUBackendStateCase(unittest.TestCase):
    def test_result_does_not_depend_on_call_history(self):
        # The batched backend used to be latched in a mutable static, so a
        # single-matrix call switched the backend for every later call.
        run_check_in_subprocess(
            """
            import numpy as np
            import paddle
            from op_test import get_device_place, is_custom_device

            if not (paddle.is_compiled_with_cuda() or is_custom_device()):
                raise SystemExit(0)
            paddle.disable_static(place=get_device_place())
            np.random.seed(123)
            x_np = np.random.random([4, 64, 64]).astype("float32")
            x = paddle.to_tensor(x_np)
            first = paddle.linalg.eigvalsh(x).numpy()
            paddle.linalg.eigvalsh(paddle.to_tensor(x_np[0]))
            np.testing.assert_array_equal(
                first, paddle.linalg.eigvalsh(x).numpy()
            )
            """
        )


class TestEigvalshAPI(unittest.TestCase):
    def setUp(self):
        self.dtype = "float32"
        self.UPLO = 'L'
        self.rtol = 1e-5  # test_eigvalsh_grad
        self.atol = 1e-5  # test_eigvalsh_grad
        self.place = get_device_place()
        np.random.seed(123)
        self.init_input_shape()
        self.init_input_data()

    def init_input_shape(self):
        self.x_shape = [5, 5]

    def init_input_data(self):
        self.real_data = np.random.random(self.x_shape).astype(self.dtype)
        complex_data = np.random.random(self.x_shape).astype(
            self.dtype
        ) + 1j * np.random.random(self.x_shape).astype(self.dtype)
        self.trans_dims = [
            *range(len(self.x_shape) - 2),
            len(self.x_shape) - 1,
            len(self.x_shape) - 2,
        ]
        self.complex_symm = np.divide(
            complex_data + np.conj(complex_data.transpose(self.trans_dims)), 2
        )

    def check_static_float_result(self):
        main_prog = paddle.static.Program()
        startup_prog = paddle.static.Program()
        with paddle.static.program_guard(main_prog, startup_prog):
            input_x = paddle.static.data(
                'input_x', shape=self.x_shape, dtype=self.dtype
            )
            output_w = paddle.linalg.eigvalsh(input_x)
            exe = paddle.static.Executor(self.place)
            actual_w = exe.run(
                main_prog,
                feed={"input_x": self.real_data},
                fetch_list=[output_w],
            )

            expected_w = np.linalg.eigvalsh(self.real_data)
            compare_result(actual_w[0], expected_w)

    def check_static_complex_result(self):
        main_prog = paddle.static.Program()
        startup_prog = paddle.static.Program()
        with paddle.static.program_guard(main_prog, startup_prog):
            x_dtype = np.complex64 if self.dtype == "float32" else np.complex128
            input_x = paddle.static.data(
                'input_x', shape=self.x_shape, dtype=x_dtype
            )
            output_w = paddle.linalg.eigvalsh(input_x)
            exe = paddle.static.Executor(self.place)
            actual_w = exe.run(
                main_prog,
                feed={"input_x": self.complex_symm},
                fetch_list=[output_w],
            )
            expected_w = np.linalg.eigvalsh(self.complex_symm)
            compare_result(actual_w[0], expected_w)

    def test_in_static_mode(self):
        paddle.enable_static()
        self.check_static_float_result()
        self.check_static_complex_result()

    def test_in_dynamic_mode(self):
        paddle.disable_static(self.place)
        input_real_data = paddle.to_tensor(self.real_data)
        expected_w = np.linalg.eigvalsh(self.real_data)
        actual_w = paddle.linalg.eigvalsh(input_real_data)
        compare_result(actual_w.numpy(), expected_w)

        input_complex_symm = paddle.to_tensor(self.complex_symm)
        expected_w = np.linalg.eigvalsh(self.complex_symm)
        actual_w = paddle.linalg.eigvalsh(input_complex_symm)
        compare_result(actual_w.numpy(), expected_w)

    def test_eigvalsh_grad(self):
        paddle.disable_static(self.place)
        x = paddle.to_tensor(self.complex_symm, stop_gradient=False)
        w = paddle.linalg.eigvalsh(x)
        (w.sum()).backward()
        np.testing.assert_allclose(
            abs(x.grad.numpy()),
            abs(x.grad.numpy().conj().transpose(self.trans_dims)),
            rtol=self.rtol,
            atol=self.atol,
        )


class TestEigvalshBatchAPI(TestEigvalshAPI):
    def init_input_shape(self):
        self.x_shape = [2, 5, 5]


class TestEigvalshAPIError(unittest.TestCase):
    def test_invalid_uplo_in_dynamic_mode(self):
        with dygraph_guard():
            x = paddle.to_tensor([[2.0, 1.0], [1.0, 2.0]])
            with self.assertRaisesRegex(ValueError, "UPLO"):
                paddle.linalg.eigvalsh(x, UPLO="__invalid__")
            with self.assertRaisesRegex(ValueError, "UPLO"):
                paddle._C_ops.eigvalsh(x, "__invalid__", True)

    def test_error(self):
        for guard in (paddle.pir_utils.IrGuard, paddle.pir_utils.OldIrGuard):
            with self.subTest(mode=guard.__name__), guard():
                self._check_static_errors()

    def _check_static_errors(self):
        main_prog = paddle.static.Program()
        startup_prog = paddle.static.Program()
        with paddle.static.program_guard(main_prog, startup_prog):
            # input maxtrix must greater than 2 dimensions
            input_x = paddle.static.data(
                name='x_1', shape=[12], dtype='float32'
            )
            self.assertRaises(ValueError, paddle.linalg.eigvalsh, input_x)

            # input matrix must be square matrix
            input_x = paddle.static.data(
                name='x_2', shape=[12, 32], dtype='float32'
            )
            self.assertRaises(ValueError, paddle.linalg.eigvalsh, input_x)

            # uplo must be in 'L' or 'U'
            input_x = paddle.static.data(
                name='x_3', shape=[4, 4], dtype="float32"
            )
            with self.assertRaisesRegex(ValueError, "UPLO"):
                paddle.linalg.eigvalsh(input_x, UPLO="R")
            if paddle.framework.in_pir_mode():
                with self.assertRaisesRegex(ValueError, "UPLO"):
                    paddle._C_ops.eigvalsh(input_x, "R", True)

            # x_data cannot be integer
            input_x = paddle.static.data(
                name='x_4', shape=[4, 4], dtype="int32"
            )
            self.assertRaises(TypeError, paddle.linalg.eigvalsh, input_x)


class TestEigvalshAPIZeroSize(unittest.TestCase):
    def setUp(self):
        self.dtype = "float32"
        self.place = get_device_place()
        np.random.seed(123)
        self.init_input_shape()
        self.init_input_data()
        self.rtol = 1e-5  # for test_eigh_grad
        self.atol = 1e-5  # for test_eigh_grad

    def init_input_shape(self):
        self.x_shape = [0, 0]

    def init_input_data(self):
        self.real_data = np.random.random(self.x_shape).astype(self.dtype)

    def test_in_static_mode(self):
        with static_guard():
            main_prog = paddle.static.Program()
            startup_prog = paddle.static.Program()
            with paddle.static.program_guard(main_prog, startup_prog):
                input_x = paddle.static.data(
                    'input_x', shape=self.x_shape, dtype=self.dtype
                )
                output_w = paddle.linalg.eigvalsh(input_x)
                exe = paddle.static.Executor(self.place)
                actual_w = exe.run(
                    main_prog,
                    feed={"input_x": self.real_data},
                    fetch_list=[output_w],
                )

                expected_w = np.linalg.eigvalsh(self.real_data)
                compare_shape_result(actual_w[0], expected_w)

            main_prog = paddle.static.Program()
            startup_prog = paddle.static.Program()
            with paddle.static.program_guard(main_prog, startup_prog):
                input_x = paddle.static.data(
                    'input_x', shape=self.x_shape, dtype=self.dtype
                )
                output_w = paddle.linalg.eigvalsh(input_x)
                exe = paddle.static.Executor(paddle.CPUPlace())
                actual_w = exe.run(
                    main_prog,
                    feed={"input_x": self.real_data},
                    fetch_list=[output_w],
                )

                expected_w = np.linalg.eigvalsh(self.real_data)
                compare_shape_result(actual_w[0], expected_w)

    def test_in_dynamic_mode(self):
        with dygraph_guard():
            input_real_data = paddle.to_tensor(self.real_data)
            expected_w = np.linalg.eigvalsh(self.real_data)
            actual_w = paddle.linalg.eigvalsh(input_real_data)
            compare_shape_result(actual_w.numpy(), expected_w)

    def test_eigvalsh_grad(self):
        paddle.disable_static(self.place)
        self.trans_dims = [
            *range(len(self.x_shape) - 2),
            len(self.x_shape) - 1,
            len(self.x_shape) - 2,
        ]
        x = paddle.to_tensor(self.real_data, stop_gradient=False)
        w = paddle.linalg.eigvalsh(x)
        (w.sum()).backward()

        # compare with eigh
        y = paddle.to_tensor(self.real_data, stop_gradient=False)
        y_v, y_w = paddle.linalg.eigh(y)
        (y_v.sum()).backward()

        np.testing.assert_allclose(
            abs(x.grad.numpy()),
            abs(y.grad.numpy()),
            rtol=self.rtol,
            atol=self.atol,
        )


class TestEigvalshBatchAPIZeroSize1(TestEigvalshAPIZeroSize):
    def init_input_shape(self):
        self.x_shape = [0, 5, 5]


class TestEigvalshBatchAPIZeroSize2(TestEigvalshAPIZeroSize):
    def init_input_shape(self):
        self.x_shape = [5, 0, 0]


if __name__ == "__main__":
    unittest.main()
