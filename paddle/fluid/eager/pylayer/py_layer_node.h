// Copyright (c) 2021 PaddlePaddle Authors. All Rights Reserved.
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

#include <Python.h>

#include "paddle/fluid/eager/autograd_meta.h"
#include "paddle/fluid/eager/grad_node_info.h"
#include "paddle/fluid/eager/hooks.h"
#include "paddle/fluid/eager/utils.h"
#include "paddle/phi/core/compat/convert_utils.h"
#include "paddle/phi/core/distributed/auto_parallel/dist_tensor.h"
#include "paddle/phi/core/tensor_meta.h"

namespace egr {

class GradNodePyLayer : public GradNodeBase {
 public:
  GradNodePyLayer(PyObject* ctx,
                  size_t bwd_in_slot_num,
                  size_t bwd_out_slot_num)
      : GradNodeBase(bwd_in_slot_num, bwd_out_slot_num) {
    ctx_ = ctx;
    std::string str = std::string(Py_TYPE(ctx_)->tp_name);
    std::string suffix = "_backward";
    if (str.size() >= suffix.size() &&
        str.compare(str.size() - suffix.size(), suffix.size(), suffix) == 0) {
      str.erase(str.size() - suffix.size(), suffix.size());
    }
    name_ = "GradNodePyLayer_" + str;
    Py_INCREF(ctx_);
  }

  GradNodePyLayer(const GradNodePyLayer& other) : GradNodeBase(other) {
    this->ctx_ = other.ctx_;
    Py_INCREF(this->ctx_);
    this->name_ = other.name_;
    this->forward_outputs_meta_ = other.forward_outputs_meta_;
    this->forward_outputs_place_ = other.forward_outputs_place_;
    this->forward_inputs_meta_ = other.forward_inputs_meta_;
    this->forward_inputs_place_ = other.forward_inputs_place_;
    this->forward_inputs_is_leaf_ = other.forward_inputs_is_leaf_;
    this->forward_outputs_dist_attr_ = other.forward_outputs_dist_attr_;
    this->forward_outputs_global_dims_ = other.forward_outputs_global_dims_;
    this->forward_outputs_is_dist_meta_ = other.forward_outputs_is_dist_meta_;
    this->grad_in_dtype_consistent_ = other.grad_in_dtype_consistent_;
  }

  ~GradNodePyLayer() override;

  virtual paddle::small_vector<std::vector<paddle::Tensor>,
                               kSlotSmallVectorSize>
  operator()(paddle::small_vector<std::vector<paddle::Tensor>,
                                  kSlotSmallVectorSize>& grads,  // NOLINT
             bool create_graph = false,
             bool is_new_grad = false) override;

  void ClearTensorWrappers() override { VLOG(6) << "Do nothing here now"; }

  std::string name() override { return name_; }

  void SaveForwardOutputsMeta(
      const paddle::small_vector<std::vector<paddle::Tensor*>>&
          outputs_tensor) {
    forward_outputs_meta_.resize(outputs_tensor.size());
    forward_outputs_place_.resize(outputs_tensor.size());
    forward_outputs_dist_attr_.resize(outputs_tensor.size());
    forward_outputs_global_dims_.resize(outputs_tensor.size());
    forward_outputs_is_dist_meta_.resize(outputs_tensor.size());
    for (size_t i = 0; i < outputs_tensor.size(); i++) {
      forward_outputs_meta_[i].reserve(outputs_tensor[i].size());
      forward_outputs_place_[i].reserve(outputs_tensor[i].size());
      forward_outputs_dist_attr_[i].reserve(outputs_tensor[i].size());
      forward_outputs_global_dims_[i].reserve(outputs_tensor[i].size());
      forward_outputs_is_dist_meta_[i].reserve(outputs_tensor[i].size());
      for (auto tensor : outputs_tensor[i]) {
        if (tensor->is_dense_tensor()) {
          forward_outputs_meta_[i].push_back(
              static_cast<phi::DenseTensor*>(tensor->impl().get())->meta());
          forward_outputs_is_dist_meta_[i].push_back(false);
        } else if (tensor->is_dist_tensor()) {
          forward_outputs_meta_[i].push_back(
              static_cast<phi::distributed::DistTensor*>(tensor->impl().get())
                  ->value()
                  .meta());
          forward_outputs_dist_attr_[i].push_back(
              static_cast<phi::distributed::DistTensor*>(tensor->impl().get())
                  ->dist_attr());
          forward_outputs_global_dims_[i].push_back(
              static_cast<phi::distributed::DistTensor*>(tensor->impl().get())
                  ->dims());
          forward_outputs_is_dist_meta_[i].push_back(true);
        } else {
          forward_outputs_meta_[i].emplace_back();
          forward_outputs_is_dist_meta_[i].push_back(false);
        }
        forward_outputs_place_[i].emplace_back(tensor->place());
      }
    }
  }

  void SaveForwardInputsMeta(
      const paddle::small_vector<std::vector<paddle::Tensor*>>& inputs_tensor) {
    // Record forward-input meta so a backward that returns None for a
    // non-stop_gradient input can materialize a zero gradient instead of an
    // empty tensor (which the outer backward would dereference and crash).
    forward_inputs_meta_.resize(inputs_tensor.size());
    forward_inputs_place_.resize(inputs_tensor.size());
    forward_inputs_is_leaf_.resize(inputs_tensor.size());
    for (size_t i = 0; i < inputs_tensor.size(); i++) {
      forward_inputs_meta_[i].reserve(inputs_tensor[i].size());
      forward_inputs_place_[i].reserve(inputs_tensor[i].size());
      forward_inputs_is_leaf_[i].reserve(inputs_tensor[i].size());
      for (auto tensor : inputs_tensor[i]) {
        if (tensor->is_dense_tensor()) {
          forward_inputs_meta_[i].push_back(
              static_cast<phi::DenseTensor*>(tensor->impl().get())->meta());
        } else {
          forward_inputs_meta_[i].emplace_back();
        }
        forward_inputs_place_[i].emplace_back(tensor->place());
        forward_inputs_is_leaf_[i].push_back(
            egr::EagerUtils::IsLeafTensor(*tensor));
      }
    }
  }

  std::shared_ptr<GradNodeBase> Copy() const override {
    auto copied_node =
        std::shared_ptr<GradNodePyLayer>(new GradNodePyLayer(*this));
    return copied_node;
  }
  bool GradInDtypeConsistent() override { return grad_in_dtype_consistent_; }
  void SetGradInDtypeConsistent(bool value) {
    grad_in_dtype_consistent_ = value;
  }

 private:
  PyObject* ctx_{nullptr};
  std::string name_{""};
  std::vector<std::vector<phi::DenseTensorMeta>> forward_outputs_meta_;
  std::vector<std::vector<phi::Place>> forward_outputs_place_;
  std::vector<std::vector<phi::DenseTensorMeta>> forward_inputs_meta_;
  std::vector<std::vector<phi::Place>> forward_inputs_place_;
  std::vector<std::vector<bool>> forward_inputs_is_leaf_;
  std::vector<std::vector<phi::distributed::TensorDistAttr>>
      forward_outputs_dist_attr_;
  std::vector<std::vector<phi::DDim>> forward_outputs_global_dims_;
  std::vector<std::vector<bool>> forward_outputs_is_dist_meta_;
  bool grad_in_dtype_consistent_;
};

}  // namespace egr
