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

#include "csrc/common/aten_utils.h"

#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <type_traits>

#include "ATen/MemoryOverlap.h"
#include "ATen/OpMathType.h"
#include "ATen/core/ATen_fwd.h"
#include "absl/base/casts.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "c10/core/DefaultDtype.h"
#include "c10/core/ScalarType.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/to_string.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "torch/headeronly/core/ScalarType.h"
#include "torch/headeronly/util/complex.h"

namespace torch_tpu {
namespace {

// Rounds a finite `value` beyond the `float` range the way IEEE 754
// round-to-nearest-even does, as converting it with a cast is undefined:
// magnitudes below `FLT_MAX` plus half a unit in the last place become
// `FLT_MAX`, larger ones become infinity. Other values are returned unchanged.
double SaturateToFloatRange(const double value) {
  constexpr double kFloatMax = std::numeric_limits<float>::max();
  constexpr double kRoundsToInfinity = 0x1.ffffffp+127;
  if (!std::isfinite(value) || std::abs(value) <= kFloatMax) {
    return value;
  }
  return std::copysign(std::abs(value) < kRoundsToInfinity
                           ? kFloatMax
                           : std::numeric_limits<double>::infinity(),
                       value);
}

template <typename To>
at::Scalar ConvertScalarTo(const at::Scalar& scalar) {
  if (scalar.isFloatingPoint()) {
    if constexpr (std::is_integral_v<To>) {
      // Converting an out-of-range floating-point value to an integer is
      // undefined, so leave the scalar to the checked conversions of its users.
      return scalar;
    } else {
      // `c10::Half` and `c10::BFloat16` are converted through `float`.
      const double value = scalar.toDouble();
      return at::Scalar(c10::convert<To>(
          std::is_same_v<To, double> ? value : SaturateToFloatRange(value)));
    }
  }
  if (scalar.type() == at::ScalarType::UInt64) {
    return at::Scalar(c10::convert<To>(scalar.toUInt64()));
  }
  if (scalar.isIntegral(/*includeBool=*/false)) {
    return at::Scalar(c10::convert<To>(scalar.toLong()));
  }
  return scalar;
}

}  // namespace

absl::Status ValidateNoOutOverlap(const at::Tensor& out,
                                  const absl::Span<const at::Tensor> inputs) {
  TT_RET_CHECK(at::has_internal_overlap(out) != at::MemOverlap::Yes,
               error::kInvalidArgument)
      << "unsupported operation: more than one element of the written-to "
         "tensor refers to a single memory location";
  for (const at::Tensor& input : inputs) {
    const at::MemOverlapStatus overlap = at::get_overlap_status(out, input);
    TT_RET_CHECK(overlap != at::MemOverlapStatus::Partial &&
                     overlap != at::MemOverlapStatus::Full,
                 error::kInvalidArgument)
        << "unsupported operation: some elements of the input tensor and the "
           "written-to tensor refer to a single memory location";
  }
  return absl::OkStatus();
}

bool operator==(const HashableScalar& lhs, const HashableScalar& rhs) {
  // If the target types are different, they are not equal.
  if (lhs.scalar_type != rhs.scalar_type) return false;

  // If the host types are different, they are not equal.
  if (lhs.scalar.type() != rhs.scalar.type()) return false;

  // If the target types are the same, then we check that the host types and
  // values are the same as well.
  switch (lhs.scalar.type()) {
    // Compare raw IEEE-754 bits so identical NaNs match, ±0 and NaN signs stay
    // distinct, and eager caching matches compiled EncodeParamCacheKey.
    case c10::ScalarType::ComplexDouble: {
      const c10::complex<double> lhs_complex = lhs.scalar.toComplexDouble();
      const c10::complex<double> rhs_complex = rhs.scalar.toComplexDouble();
      return absl::bit_cast<uint64_t>(lhs_complex.real()) ==
                 absl::bit_cast<uint64_t>(rhs_complex.real()) &&
             absl::bit_cast<uint64_t>(lhs_complex.imag()) ==
                 absl::bit_cast<uint64_t>(rhs_complex.imag());
    }
    case c10::ScalarType::Double:
      return absl::bit_cast<uint64_t>(lhs.scalar.toDouble()) ==
             absl::bit_cast<uint64_t>(rhs.scalar.toDouble());
    case c10::ScalarType::UInt64:
      return lhs.scalar.toUInt64() == rhs.scalar.toUInt64();
    case c10::ScalarType::Long:
      return lhs.scalar.toLong() == rhs.scalar.toLong();
    case c10::ScalarType::Bool:
      return lhs.scalar.toBool() == rhs.scalar.toBool();
    default:
      return false;
  }
}

c10::ScalarType InferOutputDtype(const at::Tensor& self) {
  const c10::ScalarType input_dtype = self.scalar_type();
  if (c10::isFloatingType(input_dtype) || c10::isComplexType(input_dtype)) {
    return input_dtype;
  }
  return c10::get_default_dtype_as_scalartype();
}

// TorchTPU kernels must call InferComputationDtype rather than at::toOpMathType
// directly so that all TorchTPU-supported dtypes map to a valid XLA HLO
// computation dtype without crashing on types omitted by upstream ATen.
at::ScalarType InferComputationDtype(at::ScalarType input_dtype) {
  switch (input_dtype) {
    // Upstream at::toOpMathType only promotes BFloat16, Half, and FP8 variants
    // to Float, leaving Float4_e2m1fn_x2 unchanged, whereas XLA HLO arithmetic
    // requires promoting Float4_e2m1fn_x2 to Float (f32).
    case at::ScalarType::Float4_e2m1fn_x2:
      return at::ScalarType::Float;
    // Upstream at::toOpMathType switches over AT_ALL_SCALAR_TYPES_WITH_COMPLEX,
    // which omits barebones unsigned types (UInt16, UInt32, UInt64) and
    // sub-byte integer types (Int2, Int4, UInt2, UInt4) and crashes with
    // TORCH_INTERNAL_ASSERT(false, "Unrecognized ScalarType: ...") on them,
    // even though at::OpMathType<T> is the identity type for all integral
    // types.
    case at::ScalarType::Int2:
    case at::ScalarType::Int4:
    case at::ScalarType::UInt2:
    case at::ScalarType::UInt4:
    case at::ScalarType::UInt16:
    case at::ScalarType::UInt32:
    case at::ScalarType::UInt64:
      return input_dtype;
    default:
      break;
  }
  return at::toOpMathType(  // AT_TO_OP_MATH_TYPE_OK=implementing
                            // InferComputationDtype.
      input_dtype);
}

absl::StatusOr<mlir::ElementType> InferComputationDtype(
    mlir::ElementType input_dtype) {
  const at::ScalarType input_type = ConvertTo<at::ScalarType>(input_dtype);
  const at::ScalarType computation_type = InferComputationDtype(input_type);
  if (computation_type == input_type) {
    return input_dtype;
  }
  return ConvertTo<mlir::ElementType>(computation_type);
}

absl::StatusOr<bool> CanCastScalarWithoutOverflow(const at::Scalar& scalar,
                                                  at::ScalarType scalar_type) {
  try {
    switch (scalar_type) {
#define TT_DEFINE_CASE(_, name) \
  case at::ScalarType::name:    \
    scalar.to##name();          \
    break;

      AT_FORALL_SCALAR_TYPES_WITH_COMPLEX(TT_DEFINE_CASE)
      TT_DEFINE_CASE(uint16_t, UInt16)
      TT_DEFINE_CASE(uint32_t, UInt32)
      TT_DEFINE_CASE(uint64_t, UInt64)

#undef TT_DEFINE_CASE

      default:
        return TT_ERROR(error::kInvalidArgument)
               << "unsupported cast of " << ToString(scalar.type())
               << " scalar (" << ToString(scalar) << ") to type "
               << ToString(scalar_type);
    }
  } catch (const std::exception& /*e*/) {
    return false;
  }

  return true;
}

absl::Status ValidateScalarCanCast(const at::Scalar& scalar,
                                   const at::ScalarType scalar_type) {
  TT_ASSIGN_OR_RETURN(const bool can_cast,
                      CanCastScalarWithoutOverflow(scalar, scalar_type));
  TT_RET_CHECK(can_cast, error::kInvalidArgument)
      << "value cannot be converted to type " << ToString(scalar_type)
      << " without overflow";
  return absl::OkStatus();
}

at::Scalar CastScalarToDtype(const at::Scalar& scalar,
                             const at::ScalarType target_dtype) {
  if (scalar.isSymbolic() || scalar.isBoolean() ||
      scalar.type() == target_dtype) {
    return scalar;
  }
  if (target_dtype == at::ScalarType::ComplexFloat &&
      (scalar.isComplex() || scalar.isFloatingPoint())) {
    const c10::complex<double> val = scalar.toComplexDouble();
    return at::Scalar(c10::complex<float>(
        static_cast<float>(SaturateToFloatRange(val.real())),
        static_cast<float>(SaturateToFloatRange(val.imag()))));
  }
  if (scalar.isComplex()) {
    return scalar;
  }
  switch (target_dtype) {
#define TT_CAST_SCALAR_CASE(ctype, name) \
  case at::ScalarType::name:             \
    return ConvertScalarTo<ctype>(scalar);

    AT_FORALL_SCALAR_TYPES_AND2(Half, BFloat16, TT_CAST_SCALAR_CASE)
    TT_CAST_SCALAR_CASE(uint16_t, UInt16)
    TT_CAST_SCALAR_CASE(uint32_t, UInt32)
    TT_CAST_SCALAR_CASE(uint64_t, UInt64)

#undef TT_CAST_SCALAR_CASE
    default:
      return scalar;
  }
}

}  // namespace torch_tpu
