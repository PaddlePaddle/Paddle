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

#include "paddle/fluid/eager/autograd_meta.h"
#include "paddle/fluid/eager/eager_tensor.h"
#include "paddle/fluid/eager/grad_node_info.h"
#include "paddle/fluid/inference/analysis/dot.h"
#include "paddle/phi/api/all.h"
#include "paddle/phi/api/lib/kernel_dispatch.h"
#include "paddle/phi/core/distributed/auto_parallel/dist_tensor.h"
#include "paddle/utils/test_macros.h"
namespace egr {

class TensorWrapper;

/**
 * EagerUtils is utils used to do some static conversion or autograd
 * members access, this class is designed to be a full static functional
 * utils class
 **/

template <typename ElementType>
class IterHelper {
  virtual void visit(ElementType element) = 0;

  virtual void visit(std::vector<ElementType>* elements) {
    for (auto element : *elements) visit(element);
  }

  virtual void visit(const std::vector<ElementType>& elements) {
    for (auto element : elements) visit(element);
  }

  template <typename... Args>
  void apply() {}

 public:
  template <typename T, typename... Args>
  void apply(T&& arg, Args&&... args) {
    visit(std::forward<T>(arg));
    return apply(std::forward<Args>(args)...);
  }
  virtual ~IterHelper() = default;
};

class ComputeRequireGradIter : public IterHelper<AutogradMeta*> {
 public:
  bool RequireGrad() { return require_grad_; }

 private:
  void visit(AutogradMeta* element) override {
    // Dispensable Tensors feeds in nullptr autograd_meta
    if (!element) return;

    bool stop_gradient = element->StopGradient();
    if (!stop_gradient) require_grad_ = true;
  }

  bool require_grad_ = false;
};

class PassStopGradientIter : public IterHelper<AutogradMeta*> {
 public:
  void SetStopGradient(bool stop_gradient) { stop_gradient_ = stop_gradient; }

 private:
  void visit(AutogradMeta* element) override {
    if (!element) {
      // TODO(jiabin): Add Tensor name here when we supported.
      VLOG(2) << "Tensor is NULL";
      return;
    }
    element->SetStopGradient(stop_gradient_);
  }

  bool stop_gradient_ = true;
};

class SetGradOutputDistAttrIter : public IterHelper<paddle::Tensor*> {
 public:
  explicit SetGradOutputDistAttrIter(
      const paddle::small_vector<std::vector<GradSlotMeta>,
                                 kSlotSmallVectorSize>& out_meta,
      const paddle::small_vector<size_t, kSlotSmallVectorSize>& out_indexes,
      const phi::distributed::ProcessMesh& mesh)
      : out_meta_(out_meta), out_indexes_{out_indexes}, mesh_(mesh) {}

 private:
  void visit_element(paddle::Tensor* element, const GradSlotMeta& meta);
  void visit(paddle::Tensor* element) override;
  void visit(const std::vector<paddle::Tensor*>& elements) override;

  const paddle::small_vector<std::vector<GradSlotMeta>, kSlotSmallVectorSize>&
      out_meta_;
  const paddle::small_vector<size_t, kSlotSmallVectorSize>& out_indexes_;
  const phi::distributed::ProcessMesh& mesh_;

  int cur_pos_{0};
};

class TEST_API EagerUtils {
 public:
  /**
   * We have to use autograd_meta and multi_autograd_meta to initialize
   * autograd_meta for tensor, since we can't init it in
   * egr::EagerVariable's
   * constructor (it's abstract class there)
   *
   * **/
  static AutogradMeta* autograd_meta(paddle::Tensor* target);

  static std::vector<AutogradMeta*> autograd_meta(
      std::vector<paddle::Tensor>* targets);

  static std::vector<AutogradMeta*> autograd_meta(
      std::vector<paddle::Tensor*>* targets);

  static std::pair<size_t, size_t> OutRankInfo(const paddle::Tensor& target);

  static std::shared_ptr<GradNodeBase> grad_node(const paddle::Tensor& target);
  static paddle::Tensor* mutable_grad(const paddle::Tensor& target);

  // Set history is used to set backward info during forward process, it will
  // set forward var's autograd meta's grad node as current backward node.
  static void SetHistory(std::vector<AutogradMeta*>* autograd_metas,
                         const std::shared_ptr<GradNodeBase>& grad_node);
  static void SetHistory(AutogradMeta* autograd_meta,
                         const std::shared_ptr<GradNodeBase>& grad_node);

  // This is used for Set vector of tensors' rank
  static void SetOutRankWithSlot(std::vector<AutogradMeta*>* targets,
                                 size_t slot_id);
  static void SetOutRankWithSlot(AutogradMeta* target, size_t slot_id);

  // This method will return an AutogradMeta pointer unsafely.
  static AutogradMeta* nullable_autograd_meta(const paddle::Tensor& target);
  static AutogradMeta* nullable_autograd_meta(
      const paddle::optional<paddle::Tensor>& target);
  static std::vector<AutogradMeta*> nullable_autograd_meta(
      const std::vector<paddle::Tensor>& targets);
  static std::vector<AutogradMeta*> nullable_autograd_meta(
      const paddle::optional<std::vector<paddle::Tensor>>& targets);
  static std::vector<AutogradMeta*> nullable_autograd_meta(
      const std::vector<paddle::Tensor*>& targets);
  static AutogradMeta* unsafe_autograd_meta(const paddle::Tensor& target);
  static std::vector<AutogradMeta*> unsafe_autograd_meta(
      const std::vector<paddle::Tensor>& targets);

  template <typename T, typename... Args>
  static bool ComputeRequireGrad(T trace_backward, Args&&... args) {
    if (!trace_backward) {
      VLOG(6) << "Do not require grad because trace_backward = false";
      return false;
    }

    auto iter = ComputeRequireGradIter();
    iter.apply(std::forward<Args>(args)...);

    return iter.RequireGrad();
  }

  template <typename T, typename... Args>
  static void PassStopGradient(T stop_gradient, Args&&... args) {
    auto iter = PassStopGradientIter();
    iter.SetStopGradient(stop_gradient);
    iter.apply(std::forward<Args>(args)...);
  }

  // If and only if the tensor holds an AccumulationNode
  // Then it's treated as a leaf tensor
  static bool IsLeafTensor(const paddle::Tensor& target);

  static void CheckInplace(const paddle::Tensor& target,
                           const AutogradMeta* autograd_meta,
                           bool require_any_grad);

  // View Strategy
  static void HandleViewBetweenInputAndOutput(
      const std::shared_ptr<EagerVariable>& input_var,
      const std::shared_ptr<EagerVariable>& view_output_var);
  static void HandleViewBetweenInputAndOutput(
      const paddle::Tensor& input_tensor, paddle::Tensor* view_output_tensor);

  // TensorWrapper Utils
  static paddle::Tensor RecoverTensorWrapper(TensorWrapper* tw);
  static std::vector<paddle::Tensor> RecoverTensorWrapper(
      std::vector<TensorWrapper>* tw);

  // Intermediate needed remove this once we don't need legacy
  // Inner Method
  static std::shared_ptr<egr::EagerVariable> TrySyncToVar(
      const paddle::Tensor& tensor);
  // Basic Input
  static std::vector<std::shared_ptr<egr::EagerVariable>> TrySyncToVars(
      const paddle::Tensor& tensor);
  // Basic Output
  static std::vector<std::shared_ptr<egr::EagerVariable>> TrySyncToVars(
      paddle::Tensor* tensor);
  // Multi Output
  static std::vector<std::shared_ptr<egr::EagerVariable>> TrySyncToVars(
      const std::vector<paddle::Tensor*>& tensors);
  // Multi Input
  static std::vector<std::shared_ptr<egr::EagerVariable>> TrySyncToVars(
      const std::vector<paddle::Tensor>& tensors);
  // Construct empty output
  static std::vector<std::shared_ptr<EagerVariable>> CreateVars(
      const size_t num);
  // Construct Tensor From var
  static std::vector<paddle::Tensor> GetOutputs(
      const std::vector<std::shared_ptr<EagerVariable>>& outs);
  static paddle::Tensor GetOutput(const std::shared_ptr<EagerVariable>& out);
  static void GetOutput(const std::shared_ptr<EagerVariable>& out,
                        paddle::Tensor* out_var);
  static void GetOutputs(
      const std::vector<std::shared_ptr<EagerVariable>>& outs,
      std::vector<paddle::Tensor>* result);
  static void GetOutputs(
      const std::vector<std::shared_ptr<EagerVariable>>& outs,
      const std::vector<paddle::Tensor*>& out_var);
  static void GetOutputs(const std::shared_ptr<EagerVariable>& out,
                         std::vector<paddle::Tensor>* result);
  static void GetOutputs(const std::shared_ptr<EagerVariable>& out,
                         const std::vector<paddle::Tensor*>& out_var);

  static void Output2Result(const std::vector<paddle::Tensor*>& out_var,
                            std::vector<paddle::Tensor>* result);

  static std::shared_ptr<egr::GradNodeBase> GetGradAccumulationNode(
      const paddle::Tensor& tensor);

  /**
   * Fill Zero
   * **/
  static void FillZeroForEmptyOptionalGradInput(
      std::vector<paddle::Tensor>* in_grads,
      const std::vector<GradSlotMeta>& grad_in_metas);
  static void FillZeroForEmptyOptionalGradOutput(
      std::vector<paddle::Tensor>* out_grads,
      const std::vector<GradSlotMeta>& grad_out_metas);
  static void FillZeroForEmptyGradInput(paddle::Tensor* in_grad,
                                        const GradSlotMeta& grad_in_meta);
  static void FillZeroForEmptyOptionalGradInput(
      paddle::Tensor* in_grad, const GradSlotMeta& grad_in_meta);
  static void FillZeroForEmptyGradInput(
      std::vector<paddle::Tensor>* in_grads,
      const std::vector<GradSlotMeta>& grad_in_metas);

  /**
   * Set DistAttr
   */
  template <typename... Args>
  static void SetGradOutputDistAttr(
      const paddle::small_vector<std::vector<GradSlotMeta>,
                                 kSlotSmallVectorSize>& out_metas,
      const paddle::small_vector<size_t, kSlotSmallVectorSize>& out_indexes,
      const phi::distributed::ProcessMesh& mesh,
      Args&&... args) {
    SetGradOutputDistAttrIter(out_metas, out_indexes, mesh)
        .apply(std::forward<Args>(args)...);
  }

  /**
   * Print Input Output (level 0 means least info, level 2 means most info)
   * **/
  static std::string TensorStr(const paddle::Tensor& t);
  static std::string GradNodeStr(const egr::GradNodeBase& node);

  static std::string GradNodeStr(const paddle::Tensor& t);

  static std::string TensorStr(const std::vector<paddle::Tensor>& tensors);

  static std::string TensorStr(const paddle::optional<paddle::Tensor>& t);

  static std::string TensorStr(
      const paddle::optional<std::vector<paddle::Tensor>>& tensors);
  static std::string TensorStr(const std::vector<paddle::Tensor*>& tensors);
};

using paddle::experimental::detail::ArgsIterator;

struct DistTensorTypeParser : ArgsIterator<DistTensorTypeParser> {
  bool result = false;
  const phi::distributed::ProcessMesh** mesh = nullptr;

  explicit DistTensorTypeParser(const phi::distributed::ProcessMesh** m)
      : mesh(m) {}

  bool short_circuit() { return result; }

  void operator()(const paddle::Tensor& x);
  void operator()(const paddle::optional<paddle::Tensor>& x);
  void operator()(const std::vector<paddle::Tensor>& x);
  void operator()(const paddle::optional<std::vector<paddle::Tensor>>& x);

  // skip other type args, these args don't used in kernel selection
  template <typename T>
  void operator()(const T& x) {
    // do nothing
  }
};

struct CheckInputsNeedConvertDistTensor
    : ArgsIterator<CheckInputsNeedConvertDistTensor> {
  bool have_dense = false;
  bool have_dist = false;
  const phi::distributed::ProcessMesh** mesh = nullptr;

  explicit CheckInputsNeedConvertDistTensor(
      const phi::distributed::ProcessMesh** m)
      : mesh(m) {}

  bool need_convert() {
    if (have_dense && have_dist) {
      return true;
    }
    return false;
  }
  void operator()(const paddle::Tensor& x);
  void operator()(const paddle::optional<paddle::Tensor>& x);
  void operator()(const std::vector<paddle::Tensor>& x);
  void operator()(const paddle::optional<std::vector<paddle::Tensor>>& x);

  // skip other type args, these args don't used in kernel selection
  template <typename T>
  void operator()(const T& x) {
    // do nothing
  }
};

struct DistTensorConverter : ArgsIterator<DistTensorConverter> {
  const phi::distributed::ProcessMesh* mesh = nullptr;

  explicit DistTensorConverter(const phi::distributed::ProcessMesh* m) {
    PADDLE_ENFORCE_NE(
        m,
        nullptr,
        common::errors::InvalidArgument(
            "Input mesh of DistTensorConverter() shouldn't be nullptr."));
    mesh = m;
  }

  void convert(paddle::Tensor* x);
  void operator()(paddle::Tensor* x);
  void operator()(paddle::optional<paddle::Tensor>* x);
  void operator()(std::vector<paddle::Tensor>* x);
  void operator()(paddle::optional<std::vector<paddle::Tensor>>* x);

  // skip other type args, these args don't used in kernel selection
  template <typename T>
  void operator()(const T& x) {
    // do nothing
  }
};

template <typename... Args>
bool InputsContainDistTensor(const phi::distributed::ProcessMesh** mesh,
                             const Args&... args) {
  return DistTensorTypeParser(mesh).apply(args...).result;
}

template <typename... Args>
bool InputsNeedConvertDistTensor(const phi::distributed::ProcessMesh** mesh,
                                 const Args&... args) {
  return CheckInputsNeedConvertDistTensor(mesh).apply(args...).need_convert();
}

template <typename... Args>
void ConvertAllInputsToDistTensor(const phi::distributed::ProcessMesh* mesh,
                                  Args&... args) {
  PADDLE_ENFORCE_NE(
      mesh,
      nullptr,
      common::errors::InvalidArgument("Input mesh should not be nullptr."));
  DistTensorConverter(mesh).apply(&args...);
}

void ConvertToDistTensor(paddle::Tensor* x,
                         const phi::distributed::ProcessMesh* mesh);

struct DistTensorPtrConverter : ArgsIterator<DistTensorPtrConverter> {
  const phi::distributed::ProcessMesh* mesh = nullptr;

  explicit DistTensorPtrConverter(const phi::distributed::ProcessMesh* m)
      : mesh(m) {
    PADDLE_ENFORCE_NE(
        m,
        nullptr,
        common::errors::InvalidArgument(
            "Input mesh of DistTensorPtrConverter() shouldn't be nullptr."));
  }

  std::shared_ptr<paddle::Tensor> builder(const paddle::Tensor& x);
  std::shared_ptr<paddle::Tensor> operator()(const paddle::Tensor& x);

  // skip other type args, eg, `vector<paddle::Tensor>` and
  // `optional<std::vector<paddle::Tensor>>`, these args don't used in
  // dense2dist transpose in op_ad_func.
  template <typename T>
  std::shared_ptr<T> operator()(const T& x) {
    // do nothing
    return std::make_shared<T>(x);
  }
};

void inline CUDAErrorCheck(const std::string& check_tag) {
#ifdef PADDLE_WITH_CUDA
  std::cout << check_tag << " checking..." << std::endl;
  PADDLE_ENFORCE_GPU_SUCCESS(cudaDeviceSynchronize());
  PADDLE_ENFORCE_GPU_SUCCESS(cudaGetLastError());
  std::cout << check_tag << " check done." << std::endl;
#endif
}
std::string CreateNodeLabelInDot(GradNodeBase* node);
std::string CreateEdgeLabelInDot(const paddle::Tensor& tensor);
std::string CreateEdgeLabelInDot(const phi::DenseTensorMeta& tensor);
std::string CreateForwardNodeLabelInDot(GradNodeBase* node);
void SaveDebugInfo(std::string dir_path,
                   const std::string& serialized_forward_graph,
                   const std::string& call_stack,
                   const std::string& serialized_backward_graph,
                   const std::string& debug_grad_tensors);

void SaveStringToFile(const std::string& file_path,
                      const std::string& str,
                      const std::string& mode = "trunc");
void SaveStringToFileWithPID(const std::string& filename,
                             const std::string& content,
                             const std::string& mode = "trunc");
TEST_API void SaveTensorMD5CheckSumToFile(const std::string& file_path,
                                          const paddle::Tensor& t);
TEST_API void SaveTensorMD5CheckSumToFile(
    const std::string& file_path, const paddle::optional<paddle::Tensor>& t);
TEST_API void SaveTensorMD5CheckSumToFile(
    const std::string& file_path, const std::vector<paddle::Tensor>& tensors);
TEST_API void SaveTensorMD5CheckSumToFile(
    const std::string& file_path,
    const paddle::optional<std::vector<paddle::Tensor>>& tensors);
// XOR checksum of a dense/dist tensor split into `regions` [1, 64] contiguous
// word ranges (OpGuard "flat-u32-le-v1" layout). Non-contiguous inputs are
// made contiguous first; GPU results are reduced on device when the tensor
// is at least 4 KB and 4-byte aligned, otherwise copied to the host. Throws if
// the tensor is undefined or has no allocation. Exposed to Python as
// core.eager.tensor_xor_checksum.
TEST_API std::vector<uint32_t> GetTensorXorChecksumRegional(
    const paddle::Tensor& t, int regions);
static inline const std::string GenerateUniqueApiName(
    const std::string& api_name, const int64_t& call_count) {
  return api_name + std::to_string(call_count);
}

TEST_API void SetTensorName(const std::string& unique_api_name,
                            const std::string& var_name,
                            paddle::Tensor* tensor);
TEST_API void SetTensorName(const std::string& unique_api_name,
                            const std::string& var_name,
                            paddle::optional<paddle::Tensor>* tensor);
TEST_API void SetTensorName(const std::string& unique_api_name,
                            const std::string& var_name,
                            std::vector<paddle::Tensor>* tensors);
TEST_API void SetTensorName(const std::string& unique_api_name,
                            const std::string& var_name,
                            std::vector<paddle::Tensor*>* tensors);
TEST_API void SetTensorName(
    const std::string& unique_api_name,
    const std::string& var_name,
    paddle::optional<std::vector<paddle::Tensor>>* tensors);
TEST_API void SetGradTensorName(
    std::vector<paddle::Tensor>* tensors,
    const int slot,
    const paddle::small_vector<std::vector<GradSlotMeta>, kSlotSmallVectorSize>
        bwd_out_meta);
TEST_API void SetGradTensorName(
    paddle::Tensor* tensor,
    const int slot,
    const paddle::small_vector<std::vector<GradSlotMeta>, kSlotSmallVectorSize>&
        bwd_out_meta);
std::string AddNodeToDebugBackwardGraph(paddle::inference::analysis::Dot* dot,
                                        GradNodeBase* node,
                                        bool need_dump_backward_subgraph);
void AddEdgeToDebugBackwardGraph(paddle::inference::analysis::Dot* dot,
                                 GradNodeBase* node,
                                 GradNodeBase* next_node,
                                 const paddle::Tensor& t,
                                 const std::string& node_label,
                                 bool need_dump_backward_subgraph);

const std::string FormatTensor(const paddle::Tensor& t);
static inline std::string GetGradNodeHexAddress(GradNodeBase* ptr) {
  std::ostringstream oss;
  // Use std::hex to output in hexadecimal format
  // std::showbase to include the 0x prefix
  oss << std::showbase << std::hex << reinterpret_cast<std::uintptr_t>(ptr);
  return oss.str();
}
void SavePythonCallStackToFile(const std::string& file_name,
                               const std::string& api_name);
std::string FormatPyLayerBackwardErrorMsg(GradNodeBase* node,
                                          std::string error_mesg);
void CheckGradNodeAccumulation(const paddle::Tensor& tensor);
void CheckGradNodeAccumulation(const paddle::optional<paddle::Tensor>& tensor);
void CheckGradNodeAccumulation(
    const paddle::optional<std::vector<paddle::Tensor>>& tensors);
void CheckGradNodeAccumulation(const std::vector<paddle::Tensor>& tensors);
void CheckGradNodeAccumulation(
    const std::vector<std::vector<paddle::Tensor*>>& tensors);
void CheckGradNodeAccumulation(
    const paddle::small_vector<std::vector<paddle::Tensor*>>& tensors);

class LogLevelGuardBackward {
 public:
  explicit LogLevelGuardBackward(bool need_backward_vlog_guard,
                                 GradNodeBase* node);
  LogLevelGuardBackward() = delete;
  ~LogLevelGuardBackward();

 private:
  void SetVLOGLevel(int level);
  bool initialized_ = false;
  int saved_level_ = 0;
};
}  // namespace egr
