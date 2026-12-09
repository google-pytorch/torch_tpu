/*
 * Copyright 2025 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef TORCH_TPU_CSRC_COMMON_ATEN_UTILS_H_
#define TORCH_TPU_CSRC_COMMON_ATEN_UTILS_H_

#include <cstdint>
#include <optional>
#include <string_view>
#include <utility>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/TensorBody.h"
#include "absl/base/casts.h"
#include "absl/log/absl_check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "c10/core/ScalarType.h"
#include "c10/core/SymIntArrayRef.h"
#include "csrc/common/device_type.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/macro_utils.h"
#include "csrc/common/to_string.h"
#include "csrc/common/utils.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "torch/headeronly/core/DeviceType.h"
#include "torch/headeronly/core/ScalarType.h"
#include "torch/headeronly/util/complex.h"

namespace torch_tpu {

// Returns the scalar type of the given tensor.
inline at::ScalarType GetScalarType(const at::Tensor& tensor) {
  return tensor.scalar_type();
}

// Returns the scalar type of the given scalar.
inline at::ScalarType GetScalarType(const at::Scalar& scalar) {
  return scalar.type();
}

inline at::ScalarType GetScalarType(at::ScalarType scalar_type) {
  return scalar_type;
}

// Returns the input dtype if it is a floating-point type or complex type.
// Otherwise, returns the current default scalar dtype.
[[nodiscard]] c10::ScalarType InferOutputDtype(const at::Tensor& self);

// Returns the TorchTPU computation (opmath) dtype for `input_dtype`.
//
// Always use `InferComputationDtype` instead of calling `at::toOpMathType`
// directly:
// 1. Upstream `at::toOpMathType` switches over
//    `AT_ALL_SCALAR_TYPES_WITH_COMPLEX`, which omits unsigned integer types
//    (`UInt16`, `UInt32`, `UInt64`) and sub-byte integer types (`Int2`, `Int4`,
//    `UInt2`, `UInt4`) and crashes with `TORCH_INTERNAL_ASSERT(false,
//    "Unrecognized ScalarType: ...")` on those dtypes.
// 2. Upstream `at::toOpMathType` leaves `Float4_e2m1fn_x2` unchanged, whereas
//    XLA HLO arithmetic requires promoting it to `Float` (`f32`).
// 3. Routing both `at::ScalarType` and `mlir::ElementType` through
//    `InferComputationDtype` provides a single source of truth across ATen
//    scalar/tensor preparation and StableHLO lowering.
[[nodiscard]] at::ScalarType InferComputationDtype(at::ScalarType input_dtype);

absl::StatusOr<mlir::ElementType> InferComputationDtype(
    mlir::ElementType input_dtype);

inline absl::Status ValidateIsMatrix(const at::Tensor& tensor,
                                     std::string_view arg_name) {
  TT_RET_CHECK(tensor.dim() == 2, error::kInvalidArgument)
      << "expected the " << arg_name
      << " argument to be a 2D tensor (matrix), got " << tensor.dim()
      << "D of shape " << ToString(tensor.sizes());
  return absl::OkStatus();
}

// Converts sizes that are expected to be concrete, such as the sizes of a real
// (non-fake) tensor, to `Dimensions`. Returns an error if any size is symbolic,
// as in the FakeTensors that torch.compile traces with.
inline absl::StatusOr<Dimensions> ConcreteSizeToDimensions(
    c10::SymIntArrayRef sym_dims) {
  const std::optional<at::IntArrayRef> dims =
      c10::asIntArrayRefSlowOpt(sym_dims);
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=callers only pass real tensors' sizes
      dims.has_value(), error::kInternal)
      << "expected concrete sizes, got symbolic sizes " << ToString(sym_dims);
  return CopyIntVector(*dims);
}

// Returns whether `dtype` is a shell dtype with no defined value conversions
// (`float4_e2m1fn_x2`, `bits*`, or sub-byte integers), delegating to PyTorch's
// `c10::isShellType` on PyTorch >= 2.16.
[[nodiscard]] inline bool IsShellDtype(const at::ScalarType dtype) {
#if TT_TORCH_VERSION_GE(2, 16)
  return c10::isShellType(dtype);
#else
  // PyTorch < 2.16 (OSS multi-ABI wheel glues 2.11-2.15) does not define
  // `c10::isShellType` or `c10::isSubByteIntType`.
  if (dtype == at::ScalarType::Float4_e2m1fn_x2 || c10::isBitsType(dtype)) {
    return true;
  }
  switch (dtype) {
    case at::ScalarType::UInt1:
    case at::ScalarType::UInt2:
    case at::ScalarType::UInt3:
    case at::ScalarType::UInt4:
    case at::ScalarType::UInt5:
    case at::ScalarType::UInt6:
    case at::ScalarType::UInt7:
    case at::ScalarType::Int1:
    case at::ScalarType::Int2:
    case at::ScalarType::Int3:
    case at::ScalarType::Int4:
    case at::ScalarType::Int5:
    case at::ScalarType::Int6:
    case at::ScalarType::Int7:
      return true;
    default:
      return false;
  }
#endif
}

// Verifies that result_dtype matches or can be safely cast to the out tensor's
// dtype according to PyTorch type casting rules.
//
// If allow_out_dtype_cast is false, requires out.scalar_type() == result_dtype
// (matching PyTorch TensorIterator's check_all_same_dtype(true)).
// Otherwise, verifies that result_dtype can be safely cast to out.scalar_type()
// via c10::canCast, and then rejects casts involving shell dtypes (matching
// PyTorch TensorIterator's check_shell_dtype_cast).
inline absl::Status ValidateOutDtype(const at::Tensor& out,
                                     const at::ScalarType result_dtype,
                                     const bool allow_out_dtype_cast = true) {
  if (!allow_out_dtype_cast) {
    TT_RET_CHECK(out.scalar_type() == result_dtype, error::kInvalidArgument)
        << "expected the output dtype to be " << ToString(result_dtype)
        << ", got " << ToString(out.scalar_type());
    return absl::OkStatus();
  }
  TT_RET_CHECK(c10::canCast(result_dtype, out.scalar_type()),
               error::kInvalidArgument)
      << "result type " << ToString(result_dtype)
      << " can't be cast to the desired output type "
      << ToString(out.scalar_type());
  TT_RET_CHECK(
      out.scalar_type() == result_dtype ||
          (!IsShellDtype(result_dtype) && !IsShellDtype(out.scalar_type())),
      error::kPythonNotImplementedError)
      << "casting from " << ToString(result_dtype) << " to "
      << ToString(out.scalar_type()) << " is not supported";
  return absl::OkStatus();
}

// Verifies that `out` has no internal memory overlap and does not alias any of
// `inputs`, matching PyTorch's `at::assert_no_internal_overlap` and
// `at::assert_no_overlap` while returning an `absl::Status` instead of
// throwing `c10::Error`.
absl::Status ValidateNoOutOverlap(const at::Tensor& out,
                                  absl::Span<const at::Tensor> inputs);

// Returns whether `thing` holds boolean data.
//
// The template parameter `T` should be one of:
//
//   - const at::Tensor&
//   - const at::Scalar&
//   - at::ScalarType
template <typename T>
bool IsBool(const T& thing) {
  return GetScalarType(thing) == at::ScalarType::Bool;
}

// Returns whether `thing` holds complex data.
//
// The template parameter `T` should be one of:
//
//   - const at::Tensor&
//   - const at::Scalar&
//   - at::ScalarType
template <typename T>
bool IsComplex(const T& thing) {
  return c10::isComplexType(GetScalarType(thing));
}

// Returns whether `tensor` holds floating-point data.
inline bool IsFloatingPoint(const at::Tensor& tensor) {
  return tensor.is_floating_point();
}

// Returns whether `tensor` holds `float32` (float) or `float64` (double) data.
inline bool IsFloatOrDouble(const at::Tensor& tensor) {
  return tensor.scalar_type() == at::ScalarType::Float ||
         tensor.scalar_type() == at::ScalarType::Double;
}

// Returns whether `tensor` holds `float16` (half) data.
inline bool IsHalf(const at::Tensor& tensor) {
  return tensor.scalar_type() == at::ScalarType::Half;
}

// Returns whether `thing` holds a low-precision floating-point dtype
// (`float8_*` or `float4_e2m1fn_x2`) that is restricted to storage, movement,
// casting, and scaled matmul operations.
//
// The template parameter `T` should be one of:
//
//   - const at::Tensor&
//   - const at::Scalar&
//   - at::ScalarType
template <typename T>
bool IsLowPrecisionFloat(const T& thing) {
  const at::ScalarType dtype = GetScalarType(thing);
  return c10::isFloat8Type(dtype) || dtype == at::ScalarType::Float4_e2m1fn_x2;
}

// Verifies that `thing` does not have a low-precision floating-point dtype.
template <typename T>
absl::Status ValidateNotLowPrecisionFloat(const T& thing) {
  const at::ScalarType dtype = GetScalarType(thing);
  TT_RET_CHECK(!IsLowPrecisionFloat(dtype), error::kPythonNotImplementedError)
      << "not implemented for " << ToString(dtype);
  return absl::OkStatus();
}

// Returns whether `tensor` holds integer data.
inline bool IsInteger(const at::Tensor& tensor) {
  return c10::isIntegralType(tensor.scalar_type(), /* includeBool= */ false);
}

// Returns whether `thing` holds integral data.
//
// The template parameter `T` should be one of:
//
//   - const at::Tensor&
//   - const at::Scalar&
//   - at::ScalarType
template <typename T>
bool IsIntegral(const T& thing) {
  return c10::isIntegralType(GetScalarType(thing), /* includeBool= */ true);
}

// Returns whether `tensor` holds Long typed data.
inline bool IsLong(const at::Tensor& tensor) {
  return tensor.scalar_type() == at::ScalarType::Long;
}

// Returns whether `tensor` device is PrivateUse1.
inline bool IsPrivateUse1Device(const at::Tensor& tensor) {
  return tensor.device().type() == GetPrivateUse1DeviceType();
}

// Returns whether `tensor` device is CPU.
inline bool IsCpuDevice(const at::Tensor& tensor) {
  return tensor.device().type() == c10::DeviceType::CPU;
}

// Unfortunately, the PyTorch dispatcher can call us by passing an optional
// tensor containing a tensor that is not defined. This helper function can be
// used to properly handle those scenarios.
inline std::optional<at::Tensor> SanitizeOptionalTensor(
    std::optional<at::Tensor> t) {
  return t && t->defined() ? t : std::nullopt;
}

// A wrapper struct to make an at::Scalar hashable by absl::Hash.
struct HashableScalar {
  // The actual value of the scalar on host. Note that scalar.type() always
  // returns a 64-bit type (or complex double).
  at::Scalar scalar;
  // The desired type of the scalar.
  at::ScalarType scalar_type;
};

// at::Scalars also lack an == operator by default, so we need to define one
// ourselves as well to support absl containers.
bool operator==(const HashableScalar& lhs, const HashableScalar& rhs);

// Returns true if `scalar` can be cast to `scalar_type` without overflow,
// or false if overflow would occur.
//
// This function crashes if the given `scalar_type` is a type not supported by
// `Scalar` conversion, i.e. template function `scalar.to<TYPE>()` is deleted.
//
// Returns an error if casting `scalar` to the given `scalar_type` is not
// supported, i.e. there's no implementation for `scalar.to<type>()`.
absl::StatusOr<bool> CanCastScalarWithoutOverflow(const at::Scalar& scalar,
                                                  at::ScalarType scalar_type);

// Validates that `scalar` can be cast to `scalar_type` without overflow,
// returning `error::kInvalidArgument` if overflow would occur or if casting to
// `scalar_type` is unsupported.
absl::Status ValidateScalarCanCast(const at::Scalar& scalar,
                                   at::ScalarType scalar_type);

// Casts `scalar` to `target_dtype` using PyTorch tensor-cast semantics
// (overflowing out-of-range floats to ±inf and wrapping out-of-range integers)
// so that `PromoteScalar` / `MakeConstant` do not throw checked-conversion
// overflow errors when matching upstream
// `scalar_to_tensor(s).to(target_dtype)`.
//
// Floating-point and complex scalars cast to `ComplexFloat` become complex
// scalars with per-component `float` saturation (real floating-point inputs
// change to complex; integral inputs are left unchanged to avoid double
// rounding). Complex scalars cast to any other dtype (including real dtypes),
// symbolic, boolean, and same-dtype scalars, floating-point scalars cast to an
// integral dtype, and unsupported target dtypes are returned unchanged.
[[nodiscard]] at::Scalar CastScalarToDtype(const at::Scalar& scalar,
                                           at::ScalarType target_dtype);

// Make c10::Scalar hashable for absl containers. This encodes both the target
// type and host value of the scalar.
template <typename H>
H AbslHashValue(H h, const HashableScalar& hashable_scalar) {
  const c10::Scalar& scalar = hashable_scalar.scalar;

  // Use the actual scalar_type to know which ".toX()" method to call to get
  // the value of the scalar on host.
  const c10::ScalarType host_scalar_type = scalar.type();
  // But use the desired scalar_type in the hash so that scalar with the same
  // host value but different desired types are hashed differently,
  // e.g. 1.0f64 != 1.0bf16.
  const c10::ScalarType desired_scalar_type = hashable_scalar.scalar_type;

  switch (host_scalar_type) {
    // Hash raw IEEE-754 bits to match operator== (identical NaNs hash equal,
    // ±0 and NaN signs stay distinct, matching compiled EncodeParamCacheKey).
    case c10::ScalarType::ComplexDouble: {
      const c10::complex<double> complex_value = scalar.toComplexDouble();
      return H::combine(std::move(h), desired_scalar_type,
                        absl::bit_cast<uint64_t>(complex_value.real()),
                        absl::bit_cast<uint64_t>(complex_value.imag()));
    }
    case c10::ScalarType::Double:
      return H::combine(std::move(h), desired_scalar_type,
                        absl::bit_cast<uint64_t>(scalar.toDouble()));
    case c10::ScalarType::UInt64:
      return H::combine(std::move(h), desired_scalar_type, scalar.toUInt64());
    case c10::ScalarType::Long:
      return H::combine(std::move(h), desired_scalar_type, scalar.toLong());
    case c10::ScalarType::Bool:
      return H::combine(std::move(h), desired_scalar_type, scalar.toBool());
    default:
      // This should never happen;  scalar.type() should already have thrown an
      // error in this case. See definition in torch/c10/core/Scalar.h
      // at::Scalars are only ever actually stored as uint64_t, int64_t, double,
      // c10::complex<double>, bool, or symbolic versions of these that get
      // converted to concrete values by the .toX() methods.
      ABSL_CHECK(false) << "at::Scalar has an unexpected type: "  // CRASH_OK
                        << scalar.type();
  }
}

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_COMMON_ATEN_UTILS_H_
