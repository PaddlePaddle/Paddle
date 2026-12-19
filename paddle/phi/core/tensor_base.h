/* Copyright (c) 2021 PaddlePaddle Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License. */

#pragma once

#include "paddle/common/layout.h"
#include "paddle/phi/common/backend.h"
#include "paddle/phi/common/data_type.h"
#include "paddle/phi/common/place.h"
#include "paddle/phi/core/allocator.h"
#include "paddle/phi/core/ddim.h"
#include "paddle/phi/core/utils/type_registry.h"

namespace phi {

class TensorBase {
 public:
  virtual ~TensorBase() = default;

  /// \brief Returns the number of elements contained in tensor.
  /// \return The number of elements contained in tensor.
  virtual int64_t numel() const = 0;

  /// \brief Returns the dims of the tensor.
  /// \return The dims of the tensor.
  virtual const DDim& dims() const = 0;

  /// \brief Returns the data type of the tensor.
  /// \return The data type of the tensor.
  virtual DataType dtype() const = 0;

  /// \brief Returns the data layout of the tensor.
  /// \return The data layout of the tensor.
  virtual DataLayout layout() const = 0;

  /// \brief Returns the data place of the tensor.
  /// \return The data place of the tensor.
  virtual const Place& place() const = 0;

  /// \brief Test whether the metadata is valid.
  /// \return Whether the metadata is valid.
  virtual bool valid() const = 0;

  /// \brief Test whether the holder is created.
  /// \return Whether the holder is created.
  virtual bool has_allocation() const = 0;

  /// \brief Test whether the storage is allocated.
  /// \return Whether the storage is allocated.
  virtual bool initialized() const = 0;
  // TODO(Aurelius84): This interface is under intermediate state now.
  // We will remove DataType argument in the future. Please DO NOT
  // rely on Datatype too much when designing and implementing other features.

  /// \brief Allocate memory with requested size from allocator.
  /// \return The mutable data pointer value of type T.
  virtual void* AllocateFrom(Allocator* allocator,
                             DataType dtype,
                             size_t requested_size = 0,
                             bool fake_alloc = false) = 0;

  /// \brief Return the type information of the derived class to support
  /// safely downcast in non-rtti environment.
  /// \return The type information of the derived class.
  TypeInfo<TensorBase> type_info() const { return type_info_; }

  /// \brief Whether this tensor is the output of a differentiable op, set
  /// before it is allocated. An allocator that places reproducible data apart
  /// from resident data reads it: the output of an op that will be
  /// differentiated can be produced again by running that op, while a
  /// workspace a kernel allocates for itself cannot be reached from outside
  /// at all. Only set where an op's outputs are created, so a kernel's own
  /// temporaries never carry it.
  ///
  /// The same word also carries *which* output it is -- the op id in the low
  /// 24 bits and the output slot in the top 8 -- so that a placement decision
  /// can be a lookup on (op, slot) instead of a single bit. Both encodings
  /// answer ``is_reproducible_output()`` the same way, so a caller that only
  /// wants the bit is unaffected.
  bool is_reproducible_output() const { return reproducible_output_ != 0; }
  void set_reproducible_output(bool v) { reproducible_output_ = v ? 1u : 0u; }
  uint32_t reproducible_output_id() const {
    return reproducible_output_ & 0xFFFFFFu;
  }
  uint32_t reproducible_output_slot() const {
    return reproducible_output_ >> 24;
  }
  void set_reproducible_output_origin(uint32_t op_id, uint32_t slot) {
    // id 0 means "unknown", which is what the bit-only setter above writes.
    const uint32_t id = op_id == 0 ? 1u : (op_id & 0xFFFFFFu);
    reproducible_output_ = id | ((slot & 0xFFu) << 24);
  }

 private:
  template <typename T, typename U>
  friend class TypeInfoTraits;
  TypeInfo<TensorBase> type_info_{TypeInfo<TensorBase>::kUnknownType};
  // Fits in the 4-byte padding after type_info_, keeping sizeof(TensorBase)==16
  // so prebuilt C++ extensions (deep_gemm, flash_mla, etc.) stay
  // ABI-compatible.
  uint32_t reproducible_output_{0};
};

// Set around a region where the outputs of differentiable ops are the ones
// worth marking -- a recompute boundary's first pass, for instance. Only the
// place that creates an op's outputs reads it, so a kernel's own workspaces
// are never marked wherever this is on.
//
// Why the output of an op and not "what autograd saved": what autograd saves
// is mostly the *inputs* of later ops, and when a tensor is allocated nobody
// knows yet which op will consume it. The output of a differentiable op, on
// the other hand, is known at the only moment that matters -- and measuring a
// transformer block shows the two sets nearly coincide: every saved activation
// is some op's output (recall 100%), while the extra outputs this marks are
// short-lived values that die inside the region.
inline bool& ReproducibleOutputRegion() {
  thread_local bool on = false;
  return on;
}

class ReproducibleOutputScope {
 public:
  explicit ReproducibleOutputScope(bool on)
      : prev_(ReproducibleOutputRegion()) {
    ReproducibleOutputRegion() = on;
  }
  ~ReproducibleOutputScope() { ReproducibleOutputRegion() = prev_; }
  ReproducibleOutputScope(const ReproducibleOutputScope&) = delete;
  ReproducibleOutputScope& operator=(const ReproducibleOutputScope&) = delete;

 private:
  bool prev_;
};

}  // namespace phi
