// Copyright (c) 2022 PaddlePaddle Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <vector>

#include "paddle/common/enforce.h"
#include "paddle/phi/backends/dynload/warprnnt.h"
#include "paddle/phi/common/place.h"
#include "paddle/phi/core/dense_tensor.h"
#include "paddle/phi/core/tensor_utils.h"
#include "paddle/phi/kernels/empty_kernel.h"
#include "paddle/phi/kernels/full_kernel.h"
#include "paddle/phi/kernels/funcs/math_function.h"

namespace phi {

template <typename Context, typename T>
class ComputeRnntLossFunctor {
 public:
  rnntStatus_t operator()(const T* const activations,
                          T* gradients,
                          const int* const label,
                          const int* const label_lengths,
                          const int* const input_lengths,
                          int alphabet_size,
                          int minibatch,
                          T* costs,
                          void* workspace,
                          rnntOptions options) {
    return RNNT_STATUS_EXECUTION_FAILED;
  }
};

template <typename Context>
class ComputeRnntLossFunctor<Context, float> {
 public:
  rnntStatus_t operator()(const float* const activations,
                          float* gradients,
                          const int* const label,
                          const int* const label_lengths,
                          const int* const input_lengths,
                          int alphabet_size,
                          int minibatch,
                          float* costs,
                          void* workspace,
                          rnntOptions options) {
    return dynload::compute_rnnt_loss(activations,
                                      gradients,
                                      label,
                                      label_lengths,
                                      input_lengths,
                                      static_cast<int>(alphabet_size),
                                      static_cast<int>(minibatch),
                                      costs,
                                      workspace,
                                      options);
  }
};

template <typename Context>
class ComputeRnntLossFunctor<Context, double> {
 public:
  rnntStatus_t operator()(const double* const activations,
                          double* gradients,
                          const int* const label,
                          const int* const label_lengths,
                          const int* const input_lengths,
                          int alphabet_size,
                          int minibatch,
                          double* costs,
                          void* workspace,
                          rnntOptions options) {
    return dynload::compute_rnnt_loss_fp64(activations,
                                           gradients,
                                           label,
                                           label_lengths,
                                           input_lengths,
                                           static_cast<int>(alphabet_size),
                                           static_cast<int>(minibatch),
                                           costs,
                                           workspace,
                                           options);
  }
};

template <typename Context, typename T>
class WarpRNNTFunctor {
 public:
  /*
   * \brief Compute the RNN-T loss, and optionally compute the gradient
   *        with respect to the inputs.
   *
   * If gradient is nullptr, it only computes the rnnt loss,
   * or computes both rnnt loss and gradient.
   *
   * \param dev_ctx           execution context of this functor
   * \param input             batch matrix of input probabilities, in
   *                          (B, Tmax, Umax, D), (row-major) format
   * \param gradient          batch matrix of gradient, with the same shape as
   *                          input,  (B, Tmax, Umax, D)
   * \param label            label, (B, Umax)
   * \param label_lengths     length of all label, (B,).
   * \param input_lengths     length of all sequences, (B,).
   * \param D                 number of vocab symbols, w/ blank.
   * \param B                 number of example.
   * \param blank             blank label used in rnnt loss function.
   * \param cpu_loss         loss of each example in CPU memory.
   */
  void operator()(const Context& dev_ctx,
                  const T* input,
                  T* gradient,
                  const int* label,
                  const int* label_lengths,
                  const int* input_lengths,
                  const size_t D,
                  const size_t B,
                  const size_t maxT,
                  const size_t maxU,
                  const int blank,
                  const float fastemit_lambda,
                  const int num_threads,
                  T* cpu_loss) {
    // Init warp-rnnt options
    init(dev_ctx, maxT, maxU, blank, fastemit_lambda, num_threads);
    PADDLE_ENFORCE_LE_INT_MAX(D, "warprnnt D");
    PADDLE_ENFORCE_LE_INT_MAX(B, "warprnnt B");
    const int D_int = static_cast<int>(D);
    const int B_int = static_cast<int>(B);

    // Compute the required workspace size.
    // There is no memory allocated operations within warp-rnnt.
    rnntStatus_t status = RNNT_STATUS_UNKNOWN_ERROR;
    bool gpu = false;
    if (dev_ctx.GetPlace().GetType() == AllocationType::GPU) {
#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
      gpu = true;
#else
      PADDLE_THROW(errors::PreconditionNotMet(
          "[WarpRNNTFunctor Operator] GPU is not enabled."));
#endif
    }

    size_t workspace_bytes = 0;
    status = dynload::get_rnnt_workspace_size(
        maxT, maxU, B, gpu, &workspace_bytes, sizeof(T));

    PADDLE_ENFORCE_EQ(
        RNNT_STATUS_SUCCESS,
        status,
        errors::PreconditionNotMet(
            "warp-rnnt [version %d] Error in get_rnnt_workspace_size: %s",
            warprnnt_version_,
            dynload::rnntGetStatusString(status)));
    PADDLE_ENFORCE_GT(
        workspace_bytes,
        0UL,
        errors::InvalidArgument("Bytes of workspace got by warp-rnnt function, "
                                "get_rnnt_workspace_size() should be larger "
                                "than 0, but received %d",
                                workspace_bytes));

    size_t workspace_elements = workspace_bytes / sizeof(T) + 1UL;
    DenseTensor workspace = Full<T, Context>(
        dev_ctx, {static_cast<int64_t>(workspace_elements)}, static_cast<T>(0));
    T* workspace_data = workspace.data<T>();

    // compute loss and gradient
    status = ComputeRnntLossFunctor<Context, T>()(input,
                                                  gradient,
                                                  label,
                                                  label_lengths,
                                                  input_lengths,
                                                  D_int,
                                                  B_int,
                                                  cpu_loss,
                                                  workspace_data,
                                                  options_);

    PADDLE_ENFORCE_EQ(
        RNNT_STATUS_SUCCESS,
        status,
        errors::PreconditionNotMet(
            "warp-rnnt [version %d] Error in get_workspace_size: %s",
            warprnnt_version_,
            dynload::rnntGetStatusString(status)));
  }

 protected:
  void init(const Context& dev_ctx,
            const size_t maxT,
            const size_t maxU,
            const size_t blank,
            const float fastemit_lambda,
            const int num_threads) {
    warprnnt_version_ = dynload::get_warprnnt_version();
    PADDLE_ENFORCE_LE_INT_MAX(maxT, "warprnnt maxT");
    PADDLE_ENFORCE_LE_INT_MAX(maxU, "warprnnt maxU");
    PADDLE_ENFORCE_LE_INT_MAX(blank, "warprnnt blank_label");

    options_.maxT = static_cast<int>(maxT);
    options_.maxU = static_cast<int>(maxU);
    options_.blank_label = static_cast<int>(blank);
    options_.fastemit_lambda = fastemit_lambda;
    options_.batch_first = true;

    if (dev_ctx.GetPlace().GetType() == AllocationType::GPU) {
#if defined(PADDLE_WITH_CUDA) || defined(PADDLE_WITH_HIP)
      options_.loc = RNNT_GPU;
      options_.stream = reinterpret_cast<const GPUContext&>(dev_ctx).stream();
#else
      PADDLE_THROW(
          errors::PreconditionNotMet("[warprnnt init] GPU is not enabled."));
#endif
    } else {
      options_.loc = RNNT_CPU;
      options_.num_threads = num_threads;
#ifdef PADDLE_WITH_MKLML
      // have to use at least one
      options_.num_threads = std::max(options_.num_threads, (unsigned int)1);
#endif
    }
  }

 private:
  int warprnnt_version_;
  rnntOptions options_;
};

template <typename T, typename Context>
void WarprnntKernel(const Context& dev_ctx,
                    const DenseTensor& input,
                    const DenseTensor& label,
                    const DenseTensor& input_lengths,
                    const DenseTensor& label_lengths,
                    int blank,
                    float fastemit_lambda,
                    DenseTensor* loss,
                    DenseTensor* warprnntgrad) {
  PADDLE_ENFORCE_EQ(
      input.dims().size(),
      4,
      common::errors::InvalidArgument("The rank of Input(Logits) should be 4 "
                                      "but received %d. ",
                                      input.dims().size()));

  PADDLE_ENFORCE_EQ(
      label.dims().size(),
      2,
      common::errors::InvalidArgument("The rank of Input(Label) should be 2 "
                                      "but received %d. ",
                                      label.dims().size()));

  PADDLE_ENFORCE_EQ(input_lengths.dims().size(),
                    1,
                    common::errors::InvalidArgument(
                        "The rank of Input(LogitsLength) should be 1 "
                        "but received %d. ",
                        input_lengths.dims().size()));

  PADDLE_ENFORCE_EQ(label_lengths.dims().size(),
                    1,
                    common::errors::InvalidArgument(
                        "The rank of Input(LabelLength) should be 1 "
                        "but received %d. ",
                        label_lengths.dims().size()));

  size_t B, Tmax, Umax, D;
  B = input.dims()[0];
  Tmax = input.dims()[1];
  Umax = input.dims()[2];
  D = input.dims()[3];

  PADDLE_ENFORCE_GT(B,
                    0,
                    common::errors::InvalidArgument(
                        "The first dimension of Input(Logits) is B should be "
                        "greater than zero "
                        "but received %d. ",
                        B));

  PADDLE_ENFORCE_GT(Tmax,
                    0,
                    common::errors::InvalidArgument(
                        "The second dimension of Input(Logits) is T should be "
                        "greater than zero "
                        "but received %d. ",
                        Tmax));

  PADDLE_ENFORCE_GT(Umax,
                    0,
                    common::errors::InvalidArgument(
                        "The third dimension of Input(Logits) is U should be "
                        "greater than zero "
                        "but received %d. ",
                        Umax));

  PADDLE_ENFORCE_GT(D,
                    0,
                    common::errors::InvalidArgument(
                        "The forth dimension of Input(Logits) is D should be "
                        "greater than zero "
                        "but received %d. ",
                        D));

  const int64_t B_i64 = input.dims()[0];
  const int64_t Tmax_i64 = input.dims()[1];
  const int64_t Umax_i64 = input.dims()[2];
  const int64_t Lmax_i64 = label.dims()[1];

  PADDLE_ENFORCE_EQ(
      label.dims()[0],
      B_i64,
      common::errors::InvalidArgument(
          "The first dimension of Input(Label) should be equal to batch size "
          "%d, but received %d.",
          B_i64,
          label.dims()[0]));
  PADDLE_ENFORCE_EQ(
      input_lengths.dims()[0],
      B_i64,
      common::errors::InvalidArgument(
          "The first dimension of Input(LogitsLength) should be equal to "
          "batch size %d, but received %d.",
          B_i64,
          input_lengths.dims()[0]));
  PADDLE_ENFORCE_EQ(
      label_lengths.dims()[0],
      B_i64,
      common::errors::InvalidArgument(
          "The first dimension of Input(LabelLength) should be equal to "
          "batch size %d, but received %d.",
          B_i64,
          label_lengths.dims()[0]));

  const int* input_lengths_cpu_data = nullptr;
  DenseTensor input_lengths_cpu;
  if (input_lengths.place().GetType() != AllocationType::CPU) {
    Copy(dev_ctx, input_lengths, CPUPlace(), true, &input_lengths_cpu);
    input_lengths_cpu_data = input_lengths_cpu.data<int>();
  } else {
    input_lengths_cpu_data = input_lengths.data<int>();
  }

  const int* label_lengths_cpu_data = nullptr;
  DenseTensor label_lengths_cpu;
  if (label_lengths.place().GetType() != AllocationType::CPU) {
    Copy(dev_ctx, label_lengths, CPUPlace(), true, &label_lengths_cpu);
    label_lengths_cpu_data = label_lengths_cpu.data<int>();
  } else {
    label_lengths_cpu_data = label_lengths.data<int>();
  }

  for (int64_t i = 0; i < B_i64; ++i) {
    const int64_t input_len = static_cast<int64_t>(input_lengths_cpu_data[i]);
    PADDLE_ENFORCE_GT(
        input_len,
        0,
        common::errors::InvalidArgument(
            "Each element of Input(LogitsLength) must be greater than 0, "
            "but received %d at index %d.",
            input_len,
            i));
    PADDLE_ENFORCE_LE(
        input_len,
        Tmax_i64,
        common::errors::InvalidArgument(
            "Each element of Input(LogitsLength) must be less than or equal "
            "to Tmax (%d), but received %d at index %d.",
            Tmax_i64,
            input_len,
            i));

    const int64_t label_len = static_cast<int64_t>(label_lengths_cpu_data[i]);
    PADDLE_ENFORCE_GE(
        label_len,
        0,
        common::errors::InvalidArgument(
            "Each element of Input(LabelLength) must be greater than or equal "
            "to 0, but received %d at index %d.",
            label_len,
            i));
    PADDLE_ENFORCE_LE(
        label_len,
        Lmax_i64,
        common::errors::InvalidArgument(
            "Each element of Input(LabelLength) must be less than or equal to "
            "the second dimension of Input(Label) (%d), but received %d at "
            "index %d.",
            Lmax_i64,
            label_len,
            i));
    PADDLE_ENFORCE_LT(
        label_len,
        Umax_i64,
        common::errors::InvalidArgument(
            "Each element of Input(LabelLength) must be less than Umax (%d), "
            "but received %d at index %d.",
            Umax_i64,
            label_len,
            i));
  }

  warprnntgrad->Resize(input.dims());
  T* warprnntgrad_data = dev_ctx.template Alloc<T>(warprnntgrad);
  funcs::SetConstant<Context, T>()(dev_ctx, warprnntgrad, static_cast<T>(0));

  // loss on cpu (B,)
  auto loss_dims = make_ddim({static_cast<int64_t>(B)});
  DenseTensor warprnnt_loss;
  warprnnt_loss.Resize(loss_dims);
  T* warprnnt_loss_data = dev_ctx.template HostAlloc<T>(&warprnnt_loss);

  WarpRNNTFunctor<Context, T>()(dev_ctx,
                                input.data<T>(),
                                warprnntgrad_data,
                                label.data<int>(),
                                label_lengths.data<int>(),
                                input_lengths.data<int>(),
                                D,
                                B,
                                Tmax,
                                Umax,
                                blank,
                                fastemit_lambda,
                                1 /*num_threads*/,
                                warprnnt_loss_data);

  Copy(dev_ctx, warprnnt_loss, dev_ctx.GetPlace(), true, loss);
}

}  // namespace phi
