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

#include <cerrno>
#include <clocale>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <locale>
#include <sstream>
#include <string>
#include <vector>

#include "paddle/common/exception.h"
#include "paddle/common/macros.h"
#include "paddle/phi/common/data_type.h"

namespace paddle {
class Tensor;
namespace experimental {

template <typename T>
class ScalarBase {
 public:
  // Constructor support implicit
  ScalarBase() : ScalarBase(0) {}
  ScalarBase(double val) : dtype_(DataType::FLOAT64) {  // NOLINT
    data_.f64 = val;
  }

  ScalarBase(float val) : dtype_(DataType::FLOAT32) {  // NOLINT
    data_.f32 = val;
  }

  ScalarBase(float16 val) : dtype_(DataType::FLOAT16) {  // NOLINT
    data_.f16 = val;
  }

  ScalarBase(bfloat16 val) : dtype_(DataType::BFLOAT16) {  // NOLINT
    data_.bf16 = val;
  }

  ScalarBase(int64_t val) : dtype_(DataType::INT64) {  // NOLINT
    data_.i64 = val;
  }

  ScalarBase(int32_t val) : dtype_(DataType::INT32) {  // NOLINT
    data_.i32 = val;
  }

  ScalarBase(int16_t val) : dtype_(DataType::INT16) {  // NOLINT
    data_.i16 = val;
  }

  ScalarBase(int8_t val) : dtype_(DataType::INT8) {  // NOLINT
    data_.i8 = val;
  }

  ScalarBase(uint64_t val) : dtype_(DataType::UINT64) {  // NOLINT
    data_.ui64 = val;
  }

  ScalarBase(uint32_t val) : dtype_(DataType::UINT32) {  // NOLINT
    data_.ui32 = val;
  }

  ScalarBase(uint16_t val) : dtype_(DataType::UINT16) {  // NOLINT
    data_.ui16 = val;
  }

  ScalarBase(uint8_t val) : dtype_(DataType::UINT8) {  // NOLINT
    data_.ui8 = val;
  }

  ScalarBase(bool val) : dtype_(DataType::BOOL) {  // NOLINT
    data_.b = val;
  }

  ScalarBase(complex64 val) : dtype_(DataType::COMPLEX64) {  // NOLINT
    data_.c64 = val;
  }

  ScalarBase(std::complex<float> val) : dtype_(DataType::COMPLEX64) {  // NOLINT
    data_.c64 = val;
  }

  ScalarBase(complex128 val) : dtype_(DataType::COMPLEX128) {  // NOLINT
    data_.c128 = val;
  }

  ScalarBase(std::complex<double> val)  // NOLINT
      : dtype_(DataType::COMPLEX128) {
    data_.c128 = val;
  }

  // The compatible method for fluid operators,
  // and it will be removed in the future.
  explicit ScalarBase(const std::string& str_value)
      : dtype_(DataType::FLOAT64) {
    if (str_value.find('\0') != std::string::npos) {
      PD_THROW("Invalid string value for Scalar: contains NUL character.");
    }
    if (str_value == "True") {
      dtype_ = DataType::BOOL;
      data_.b = true;
      return;
    }
    if (str_value == "False") {
      dtype_ = DataType::BOOL;
      data_.b = false;
      return;
    }

    auto is_ascii_space = [](char c) {
      return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' ||
             c == '\v';
    };
    auto is_ascii_digit = [](char c) { return c >= '0' && c <= '9'; };
    auto ascii_tolower = [](char c) {
      return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
    };

    size_t begin = 0;
    size_t end = str_value.size();
    while (begin < end && is_ascii_space(str_value[begin])) {
      ++begin;
    }
    while (end > begin && is_ascii_space(str_value[end - 1])) {
      --end;
    }
    if (begin == end) {
      PD_THROW("Invalid string value for Scalar: `", str_value, "`.");
    }

    const std::string trimmed = str_value.substr(begin, end - begin);
    std::string lower;
    lower.reserve(trimmed.size());
    for (char ch : trimmed) {
      lower.push_back(ascii_tolower(ch));
    }

    if (lower == "inf" || lower == "+inf" || lower == "infinity" ||
        lower == "+infinity") {
      data_.f64 = std::numeric_limits<double>::infinity();
      return;
    }
    if (lower == "-inf" || lower == "-infinity") {
      data_.f64 = -std::numeric_limits<double>::infinity();
      return;
    }
    if (lower == "nan" || lower == "+nan" || lower == "-nan") {
      data_.f64 = std::numeric_limits<double>::quiet_NaN();
      return;
    }

    // Validate strict ASCII decimal floating-point syntax:
    // [+-]? (digits ('.' digits?)? | '.' digits) ([eE] [+-]? digits)?
    size_t pos = 0;
    if (trimmed[pos] == '+' || trimmed[pos] == '-') {
      ++pos;
    }
    size_t int_digits = 0;
    while (pos < trimmed.size() && is_ascii_digit(trimmed[pos])) {
      ++int_digits;
      ++pos;
    }
    size_t frac_digits = 0;
    if (pos < trimmed.size() && trimmed[pos] == '.') {
      ++pos;
      while (pos < trimmed.size() && is_ascii_digit(trimmed[pos])) {
        ++frac_digits;
        ++pos;
      }
    }
    if (int_digits == 0 && frac_digits == 0) {
      PD_THROW("Invalid string value for Scalar: `", str_value, "`.");
    }
    if (pos < trimmed.size() && (trimmed[pos] == 'e' || trimmed[pos] == 'E')) {
      ++pos;
      if (pos < trimmed.size() &&
          (trimmed[pos] == '+' || trimmed[pos] == '-')) {
        ++pos;
      }
      size_t exp_digits = 0;
      while (pos < trimmed.size() && is_ascii_digit(trimmed[pos])) {
        ++exp_digits;
        ++pos;
      }
      if (exp_digits == 0) {
        PD_THROW("Invalid string value for Scalar: `", str_value, "`.");
      }
    }
    if (pos != trimmed.size()) {
      PD_THROW("Invalid string value for Scalar: `", str_value, "`.");
    }

    // NOTE(chenfeiyu): to support subnormal floating point number
    // std::stod cannot handle subnormal values
    const int saved_errno = errno;
    errno = 0;
    char* parse_end = nullptr;
    double parsed = std::strtod(trimmed.c_str(), &parse_end);
    if (parse_end == trimmed.c_str() + trimmed.size()) {
      errno = saved_errno;
      data_.f64 = parsed;
      return;
    }

    // Fallback for non-C LC_NUMERIC locales where '.' is not the decimal
    // separator: substitute locale decimal_point so strtod preserves exact
    // subnormal, signed-zero, underflow, and overflow semantics.
    const std::lconv* lc = std::localeconv();
    const size_t dot_pos = trimmed.find('.');
    if (dot_pos != std::string::npos && lc != nullptr &&
        lc->decimal_point != nullptr && lc->decimal_point[0] != '\0') {
      std::string localized;
      localized.reserve(trimmed.size() + 4);
      localized.append(trimmed, 0, dot_pos);
      localized.append(lc->decimal_point);
      localized.append(trimmed, dot_pos + 1, std::string::npos);
      errno = 0;
      parse_end = nullptr;
      parsed = std::strtod(localized.c_str(), &parse_end);
      if (parse_end == localized.c_str() + localized.size()) {
        errno = saved_errno;
        data_.f64 = parsed;
        return;
      }
    }

    errno = saved_errno;
    data_.f64 = 0.0;
    std::istringstream ss(trimmed);
    ss.imbue(std::locale::classic());
    ss >> data_.f64;
  }

  // The Tensor must have one dim
  ScalarBase(const T& tensor_in);  // NOLINT

  template <typename OtherT>
  ScalarBase(const ScalarBase<OtherT>& other) {
    CopyScalar(other, this);
  }

  // NOTE(xiongkun): some op need to judge the dtype of the Scalar, we expose an
  // interface.
  bool FromTensor() const { return is_from_tensor_; }

  void SetFromTensor(bool from_tensor) { is_from_tensor_ = from_tensor; }

  template <typename RT>
  inline RT to() const {
    // TODO(chenfeiyu): warn on non-lossless cast.
    switch (dtype_) {
      case DataType::FLOAT32:
        return static_cast<RT>(data_.f32);
      case DataType::FLOAT64:
        return static_cast<RT>(data_.f64);
      case DataType::FLOAT16:
        if constexpr (std::is_same<RT, complex64>::value) {
          return complex64(static_cast<float>(data_.f16));
        } else if constexpr (std::is_same<RT, complex128>::value) {
          return complex128(static_cast<double>(data_.f16));
        } else {
          return static_cast<RT>(data_.f16);
        }
      case DataType::BFLOAT16:
        if constexpr (std::is_same<RT, complex64>::value) {
          return complex64(static_cast<float>(data_.bf16));
        } else if constexpr (std::is_same<RT, complex128>::value) {
          return complex128(static_cast<double>(data_.bf16));
        } else {
          return static_cast<RT>(data_.bf16);
        }
      case DataType::INT32:
        return static_cast<RT>(data_.i32);
      case DataType::INT64:
        return static_cast<RT>(data_.i64);
      case DataType::INT16:
        return static_cast<RT>(data_.i16);
      case DataType::INT8:
        return static_cast<RT>(data_.i8);
      case DataType::UINT64:
        return static_cast<RT>(data_.ui64);
      case DataType::UINT32:
        return static_cast<RT>(data_.ui32);
      case DataType::UINT16:
        return static_cast<RT>(data_.ui16);
      case DataType::UINT8:
        return static_cast<RT>(data_.ui8);
      case DataType::BOOL:
        return static_cast<RT>(data_.b);
      case DataType::COMPLEX64:
        return static_cast<RT>(data_.c64);
      case DataType::COMPLEX128:
        return static_cast<RT>(data_.c128);
      default:
        PD_THROW("Invalid enum scalar data type `", dtype_, "`.");
    }
  }

  DataType dtype() const { return dtype_; }

  template <typename T2>
  bool operator==(const ScalarBase<T2>& other) const {
    DataType data_type = this->dtype();
    if (data_type != other.dtype()) {
      return false;
    }
    switch (data_type) {
      case DataType::BOOL:
        return this->data_.b == other.data_.b;
      case DataType::INT8:
        return this->data_.i8 == other.data_.i8;
      case DataType::UINT8:
        return this->data_.ui8 == other.data_.ui8;
      case DataType::INT16:
        return this->data_.i16 == other.data_.i16;
      case DataType::UINT16:
        return this->data_.ui16 == other.data_.ui16;
      case DataType::INT32:
        return this->data_.i32 == other.data_.i32;
      case DataType::UINT32:
        return this->data_.ui32 == other.data_.ui32;
      case DataType::INT64:
        return this->data_.i64 == other.data_.i64;
      case DataType::UINT64:
        return this->data_.ui64 == other.data_.ui64;
      case DataType::FLOAT16:
        return this->data_.f16 == other.data_.f16;
      case DataType::BFLOAT16:
        return this->data_.bf16 == other.data_.bf16;
      case DataType::FLOAT32:
        return this->data_.f32 == other.data_.f32;
      case DataType::FLOAT64:
        return this->data_.f64 == other.data_.f64;
      case DataType::COMPLEX64:
        return this->data_.c64 == other.data_.c64;
      case DataType::COMPLEX128:
        return this->data_.c128 == other.data_.c128;
      default:
        PD_THROW("Invalid tensor data type `", dtype_, "`.");
    }
  }

  template <typename T2>
  bool operator!=(const ScalarBase<T2>& other) const {
    return !operator==(other);
  }

  ScalarBase operator-() const {
    DataType data_type = this->dtype();
    switch (data_type) {
      case DataType::BOOL:
        return ScalarBase(-(this->data_.b));
      case DataType::INT8:
        return ScalarBase(-(this->data_.i8));
      case DataType::UINT8:
        return ScalarBase(-(this->data_.ui8));
      case DataType::INT16:
        return ScalarBase(-(this->data_.i16));
      case DataType::UINT16:
        return ScalarBase(-(this->data_.ui16));
      case DataType::INT32:
        return ScalarBase(-(this->data_.i32));
      case DataType::UINT32:
        return ScalarBase(-(this->data_.ui32));
      case DataType::INT64:
        return ScalarBase(-(this->data_.i64));
      case DataType::UINT64:
        return ScalarBase(-(this->data_.ui64));
      case DataType::FLOAT16:
        return ScalarBase(-(this->data_.f16));
      case DataType::BFLOAT16:
        return ScalarBase(-(this->data_.bf16));
      case DataType::FLOAT32:
        return ScalarBase(-(this->data_.f32));
      case DataType::FLOAT64:
        return ScalarBase(-(this->data_.f64));
      case DataType::COMPLEX64:
        return ScalarBase(-(this->data_.c64));
      case DataType::COMPLEX128:
        return ScalarBase(-(this->data_.c128));
      default:
        PD_THROW("Invalid tensor data type `", dtype_, "`.");
    }
  }

  std::string ToRawString() const {
    std::stringstream ss;
    switch (dtype_) {
      case DataType::FLOAT32:
        ss << data_.f32;
        break;
      case DataType::FLOAT64:
        ss << data_.f64;
        break;
      case DataType::FLOAT16:
        ss << data_.f16;
        break;
      case DataType::BFLOAT16:
        ss << data_.bf16;
        break;
      case DataType::FLOAT8_E4M3FN:
        ss << data_.f8e4m3;
        break;
      case DataType::INT32:
        ss << data_.i32;
        break;
      case DataType::INT64:
        ss << data_.i64;
        break;
      case DataType::INT16:
        ss << data_.i16;
        break;
      case DataType::INT8:
        ss << data_.i8;
        break;
      case DataType::UINT16:
        ss << data_.ui16;
        break;
      case DataType::UINT8:
        ss << data_.ui8;
        break;
      case DataType::BOOL:
        ss << data_.b;
        break;
      case DataType::COMPLEX64:
        ss << data_.c64;
        break;
      case DataType::COMPLEX128:
        ss << data_.c128;
        break;
      default:
        break;
    }
    return ss.str();
  }

  std::string ToString() const {
    std::stringstream ss;
    ss << "Scalar(" << dtype_ << '(' << ToRawString() << "))";
    return ss.str();
  }

 private:
  template <typename T1, typename T2>
  friend void CopyScalar(const ScalarBase<T1>& src, ScalarBase<T2>* dst);
  void GetDataFromTensor(const T& tensor) {
    is_from_tensor_ = true;
    switch (dtype_) {
      case DataType::FLOAT32:
        data_.f32 = tensor.template data<float>()[0];
        break;
      case DataType::FLOAT64:
        data_.f64 = tensor.template data<double>()[0];
        break;
      case DataType::FLOAT16:
        data_.f16 = tensor.template data<float16>()[0];
        break;
      case DataType::BFLOAT16:
        data_.bf16 = tensor.template data<bfloat16>()[0];
        break;
      case DataType::INT32:
        data_.i32 = tensor.template data<int32_t>()[0];
        break;
      case DataType::INT64:
        data_.i64 = tensor.template data<int64_t>()[0];
        break;
      case DataType::INT16:
        data_.i16 = tensor.template data<int16_t>()[0];
        break;
      case DataType::INT8:
        data_.i8 = tensor.template data<int8_t>()[0];
        break;
      case DataType::UINT8:
        data_.ui8 = tensor.template data<uint8_t>()[0];
        break;
      case DataType::BOOL:
        data_.b = tensor.template data<bool>()[0];
        break;
      case DataType::COMPLEX64:
        data_.c64 = tensor.template data<complex64>()[0];
        break;
      case DataType::COMPLEX128:
        data_.c128 = tensor.template data<complex128>()[0];
        break;
      default:
        PD_THROW("Invalid tensor data type `", dtype_, "`.");
    }
  }

 private:
  bool is_from_tensor_{false};
  DataType dtype_;
  union data {
    bool b;
    int8_t i8;
    int16_t i16;
    int32_t i32;
    int64_t i64;
    uint8_t ui8;
    uint16_t ui16;
    uint32_t ui32;
    uint64_t ui64;
    bfloat16 bf16;
    float16 f16;
    float f32;
    double f64;
    float8_e4m3fn f8e4m3;
    complex64 c64;
    complex128 c128;
  } data_;
};

template <typename T1, typename T2>
void CopyScalar(const ScalarBase<T1>& src, ScalarBase<T2>* dst) {
  dst->dtype_ = src.dtype_;
  dst->data_.c128 = src.data_.c128;
}

using Scalar = paddle::experimental::ScalarBase<Tensor>;
PADDLE_API bool operator==(const Scalar& lhs, const Scalar& rhs);

PADDLE_API std::ostream& operator<<(std::ostream& os, const Scalar& s);

template <typename T>
std::vector<T> ExtractPlainVector(
    const std::vector<paddle::experimental::Scalar>& values) {
  std::vector<T> results;
  results.reserve(values.size());
  for (const auto& item : values) {
    results.push_back(item.to<T>());
  }
  return results;
}

template <typename T>
std::vector<paddle::experimental::Scalar> WrapAsScalars(
    const std::vector<T>& values) {
  std::vector<paddle::experimental::Scalar> results;
  results.reserve(values.size());
  for (const auto& item : values) {
    results.push_back(paddle::experimental::Scalar(item));
  }
  return results;
}
}  // namespace experimental
}  // namespace paddle

namespace phi {
class DenseTensor;
using Scalar = paddle::experimental::ScalarBase<DenseTensor>;
}  // namespace phi
