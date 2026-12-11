/*
 * Copyright 2026 Google LLC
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

#include "csrc/ops/linspace/linspace_aten_kernels.h"

#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "ATen/core/ATen_fwd.h"
#include "absl/log/absl_check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "c10/core/ScalarType.h"
#include "csrc/common/aten_utils.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/to_string.h"
#include "csrc/common/utils.h"
#include "csrc/eager/op_dispatcher.h"
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Types.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "torch/headeronly/core/ScalarType.h"
#include "torch/headeronly/util/complex.h"

namespace torch_tpu {
namespace {

mlir::MlirOp PrepareScalar(mlir::MlirOp scalar,
                           const mlir::RankedTensorType output_type) {
  mlir::MlirOp result_scalar = scalar;
  if (GetTensorTypeOrDie(scalar).getElementType() !=
      output_type.getElementType()) {
    result_scalar = mlir::stablehlo::ConvertElementType(
        result_scalar, output_type.getElementType());
  }
  return mlir::stablehlo::BroadcastInDim(output_type, result_scalar, {});
}

mlir::Type GetComputeType(mlir::MlirBuilder& builder, mlir::Type mlir_type) {
  mlir::Type compute_type = builder.getOpBuilder().getF32Type();
  if (mlir::isa<mlir::Float64Type>(mlir_type)) {
    compute_type = builder.getOpBuilder().getF64Type();
  } else if (auto complex_type = mlir::dyn_cast<mlir::ComplexType>(mlir_type)) {
    if (mlir::isa<mlir::Float64Type>(complex_type.getElementType())) {
      compute_type = complex_type;
    } else {
      compute_type =
          mlir::ComplexType::get(builder.getOpBuilder().getF32Type());
    }
  }
  return compute_type;
}

absl::StatusOr<mlir::MlirOp> BuildLinspaceInterpolation(
    mlir::MlirBuilder& builder, const int64_t steps, mlir::MlirOp start_scalar,
    mlir::MlirOp end_scalar, const mlir::RankedTensorType compute_tensor_type,
    const mlir::Type truncate_type) {
  const mlir::Type compute_type = compute_tensor_type.getElementType();
  mlir::Type iota_type = compute_type;
  if (auto complex_type = mlir::dyn_cast<mlir::ComplexType>(compute_type)) {
    iota_type = complex_type.getElementType();
  }
  TT_ASSIGN_OR_RETURN(const mlir::ElementType iota_element_type,
                      ConvertTo<mlir::ElementType>(iota_type));

  // Use exact integer indices for halfway / last-element masks and reverse
  // index differences so large `steps` (> 2^24) avoid float32 index rounding.
  const mlir::Type int_iota_type =
      steps <= std::numeric_limits<int32_t>::max()
          ? static_cast<mlir::Type>(builder.getOpBuilder().getI32Type())
          : static_cast<mlir::Type>(builder.getOpBuilder().getI64Type());
  TT_ASSIGN_OR_RETURN(const mlir::ElementType int_iota_elem_type,
                      ConvertTo<mlir::ElementType>(int_iota_type));
  const mlir::RankedTensorType int_iota_tensor_type =
      mlir::RankedTensorType::get({steps}, int_iota_type);
  mlir::MlirOp iota_int =
      mlir::stablehlo::Iota(builder, int_iota_tensor_type, 0);

  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp steps_minus_one_int_scalar,
      MakeConstant(builder, at::Scalar(steps - 1), int_iota_elem_type));
  mlir::MlirOp steps_minus_one_int_tensor =
      PrepareScalar(steps_minus_one_int_scalar, int_iota_tensor_type);
  mlir::MlirOp reverse_iota_int =
      mlir::stablehlo::Subtract(steps_minus_one_int_tensor, iota_int);

  mlir::MlirOp iota = mlir::stablehlo::ConvertElementType(iota_int, iota_type);
  mlir::MlirOp reverse_iota =
      mlir::stablehlo::ConvertElementType(reverse_iota_int, iota_type);
  if (compute_type != iota_type) {
    mlir::MlirOp zero_tensor = MakeConstantLike(iota, 0.0, iota_element_type);
    iota = mlir::stablehlo::Complex(iota, zero_tensor);
    reverse_iota = mlir::stablehlo::Complex(reverse_iota, zero_tensor);
  }

  // Compute (end - start) / (steps - 1).
  mlir::MlirOp diff = mlir::stablehlo::Subtract(end_scalar, start_scalar);
  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp steps_minus_one_scalar_real,
      MakeConstant(builder, at::Scalar(steps - 1), iota_element_type));
  mlir::MlirOp steps_minus_one_scalar = steps_minus_one_scalar_real;
  if (compute_type != iota_type) {
    TT_ASSIGN_OR_RETURN(
        mlir::MlirOp zero_scalar,
        MakeConstant(builder, at::Scalar(0.0), iota_element_type));
    steps_minus_one_scalar =
        mlir::stablehlo::Complex(steps_minus_one_scalar_real, zero_scalar);
  }
  mlir::MlirOp steps_minus_one =
      PrepareScalar(steps_minus_one_scalar, compute_tensor_type);
  mlir::MlirOp step_size = mlir::stablehlo::Div(diff, steps_minus_one);

  // PyTorch casts step to the target dtype immediately for floats in linspace.
  const bool should_truncate = mlir::isa<mlir::FloatType>(truncate_type) ||
                               mlir::isa<mlir::ComplexType>(truncate_type);
  if (should_truncate && compute_type != truncate_type) {
    step_size = mlir::stablehlo::ConvertElementType(step_size, truncate_type);
    step_size = mlir::stablehlo::ConvertElementType(step_size, compute_type);
  }

  // PyTorch uses a halfway point strategy (`steps / 2`) to preserve symmetry.
  const int64_t halfway = steps / 2;

  mlir::MlirOp iota_for_mul = iota;
  if (should_truncate && compute_type != truncate_type) {
    iota_for_mul =
        mlir::stablehlo::ConvertElementType(iota_for_mul, truncate_type);
    iota_for_mul =
        mlir::stablehlo::ConvertElementType(iota_for_mul, compute_type);
  }

  mlir::MlirOp offset = mlir::stablehlo::Mul(iota_for_mul, step_size);
  if (should_truncate && compute_type != truncate_type) {
    offset = mlir::stablehlo::ConvertElementType(offset, truncate_type);
    offset = mlir::stablehlo::ConvertElementType(offset, compute_type);
  }
  mlir::MlirOp interpolated_from_start =
      mlir::stablehlo::Add(start_scalar, offset);

  // Backward from end: end - step_size * (steps - 1 - iota).
  mlir::MlirOp reverse_iota_for_mul = reverse_iota;
  if (should_truncate && compute_type != truncate_type) {
    reverse_iota_for_mul = mlir::stablehlo::ConvertElementType(
        reverse_iota_for_mul, truncate_type);
    reverse_iota_for_mul =
        mlir::stablehlo::ConvertElementType(reverse_iota_for_mul, compute_type);
  }

  mlir::MlirOp reverse_offset =
      mlir::stablehlo::Mul(reverse_iota_for_mul, step_size);
  if (should_truncate && compute_type != truncate_type) {
    reverse_offset =
        mlir::stablehlo::ConvertElementType(reverse_offset, truncate_type);
    reverse_offset =
        mlir::stablehlo::ConvertElementType(reverse_offset, compute_type);
  }
  mlir::MlirOp interpolated_from_end =
      mlir::stablehlo::Subtract(end_scalar, reverse_offset);

  // Select between forward and backward halves using exact integer indices.
  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp halfway_int_scalar,
      MakeConstant(builder, at::Scalar(halfway), int_iota_elem_type));
  mlir::MlirOp halfway_int_tensor =
      PrepareScalar(halfway_int_scalar, int_iota_tensor_type);
  mlir::MlirOp is_first_half = mlir::stablehlo::Compare(
      iota_int, halfway_int_tensor, mlir::stablehlo::ComparisonDirection::LT);

  mlir::MlirOp interpolated = mlir::stablehlo::Select(
      is_first_half, interpolated_from_start, interpolated_from_end);

  // Guarantee the last element is exactly `end_scalar`.
  mlir::MlirOp is_last =
      mlir::stablehlo::Compare(iota_int, steps_minus_one_int_tensor,
                               mlir::stablehlo::ComparisonDirection::EQ);
  return mlir::stablehlo::Select(is_last, end_scalar, interpolated);
}

// XLA:TPU decomposes f64 Pow via exp(exp * log(abs(base))) and misses several
// IEEE-754 edge cases (negative finite bases with integer exponents, -0.0
// signbit preservation, +/-inf base/exponent combinations, NaN vs 1^y / x^0).
// Model IEC 60559 special values explicitly on top of Pow(abs(base), exp).
mlir::MlirOp BuildF64PowShlo(mlir::MlirOp base_op, mlir::MlirOp exp_op) {
  const mlir::IntegerType i64_type =
      base_op.getBuilder().getOpBuilder().getI64Type();

  // Detect sign bit directly via i64 bitcast so -0.0 is distinguished from
  // +0.0.
  mlir::MlirOp base_bits = mlir::stablehlo::BitcastConvert(
      GetTensorTypeOrDie(base_op).clone(i64_type), base_op);
  mlir::MlirOp zero_i64 = MakeConstantLike(base_bits, 0);
  mlir::MlirOp x_is_neg = mlir::stablehlo::Compare(
      base_bits, zero_i64, mlir::stablehlo::ComparisonDirection::LT);

  mlir::MlirOp pos_zero_op = MakeConstantLike(base_op, 0.0);
  mlir::MlirOp one_op = MakeConstantLike(base_op, 1.0);
  mlir::MlirOp neg_one_op = MakeConstantLike(base_op, -1.0);
  mlir::MlirOp half_op = MakeConstantLike(base_op, 0.5);
  mlir::MlirOp pos_inf_op =
      MakeConstantLike(base_op, std::numeric_limits<double>::infinity());
  mlir::MlirOp nan_op =
      MakeConstantLike(base_op, std::numeric_limits<double>::quiet_NaN());

  // Determine exact integer and odd-integer exponents in f64 without int64
  // conversion overflow (values >= 2^53 have floor(y * 0.5) == y * 0.5).
  mlir::MlirOp y_is_finite = mlir::stablehlo::IsFinite(exp_op);
  mlir::MlirOp floor_y = mlir::stablehlo::Floor(exp_op);
  mlir::MlirOp y_eq_floor = mlir::stablehlo::Compare(
      floor_y, exp_op, mlir::stablehlo::ComparisonDirection::EQ);
  mlir::MlirOp is_int_y = mlir::stablehlo::And(y_is_finite, y_eq_floor);
  mlir::MlirOp half_y = mlir::stablehlo::Mul(exp_op, half_op);
  mlir::MlirOp floor_half_y = mlir::stablehlo::Floor(half_y);
  mlir::MlirOp half_y_ne_floor = mlir::stablehlo::Compare(
      floor_half_y, half_y, mlir::stablehlo::ComparisonDirection::NE);
  mlir::MlirOp is_odd_int_y = mlir::stablehlo::And(is_int_y, half_y_ne_floor);
  mlir::MlirOp x_neg_and_odd = mlir::stablehlo::And(x_is_neg, is_odd_int_y);

  mlir::MlirOp abs_x = mlir::stablehlo::Abs(base_op);
  mlir::MlirOp mag_pow = mlir::stablehlo::Pow(abs_x, exp_op);

  mlir::MlirOp y_lt_zero = mlir::stablehlo::Compare(
      exp_op, pos_zero_op, mlir::stablehlo::ComparisonDirection::LT);
  mlir::MlirOp y_gt_zero = mlir::stablehlo::Compare(
      exp_op, pos_zero_op, mlir::stablehlo::ComparisonDirection::GT);

  // Compute unsigned/magnitude result across Tiers 1..4 using non-negative
  // constants (`pos_zero_op`, `pos_inf_op`), then apply runtime `Neg` for
  // negative odd-integer exponents so XLA's DF64 rewriter sets both hi and lo
  // components to `-0.0f` instead of folding `-0.0` via `SplitF64ToF32(-0.0) =
  // (-0.0f, +0.0f)` (whose host sum `(-0.0) + (+0.0)` loses the sign bit).
  //
  // Tier 1 (lowest priority): finite x < 0.
  mlir::MlirOp neg_base_pow =
      mlir::stablehlo::Select(is_int_y, mag_pow, nan_op);
  mlir::MlirOp res = mlir::stablehlo::Select(x_is_neg, neg_base_pow, mag_pow);

  // Tier 2: |x| == inf.
  mlir::MlirOp is_inf_x = mlir::stablehlo::Compare(
      abs_x, pos_inf_op, mlir::stablehlo::ComparisonDirection::EQ);
  mlir::MlirOp inf_x_res =
      mlir::stablehlo::Select(y_lt_zero, pos_zero_op, pos_inf_op);
  res = mlir::stablehlo::Select(is_inf_x, inf_x_res, res);

  // Tier 3: |y| == inf.
  mlir::MlirOp abs_y = mlir::stablehlo::Abs(exp_op);
  mlir::MlirOp is_inf_y = mlir::stablehlo::Compare(
      abs_y, pos_inf_op, mlir::stablehlo::ComparisonDirection::EQ);
  mlir::MlirOp abs_x_lt_one = mlir::stablehlo::Compare(
      abs_x, one_op, mlir::stablehlo::ComparisonDirection::LT);
  mlir::MlirOp inf_y_zero_cond = mlir::stablehlo::Compare(
      abs_x_lt_one, y_gt_zero, mlir::stablehlo::ComparisonDirection::EQ);
  mlir::MlirOp inf_y_zero_or_inf =
      mlir::stablehlo::Select(inf_y_zero_cond, pos_zero_op, pos_inf_op);
  mlir::MlirOp x_eq_neg_one = mlir::stablehlo::Compare(
      base_op, neg_one_op, mlir::stablehlo::ComparisonDirection::EQ);
  mlir::MlirOp inf_y_res =
      mlir::stablehlo::Select(x_eq_neg_one, one_op, inf_y_zero_or_inf);
  res = mlir::stablehlo::Select(is_inf_y, inf_y_res, res);

  // Tier 4: x == +/-0.0.
  mlir::MlirOp x_eq_zero = mlir::stablehlo::Compare(
      base_op, pos_zero_op, mlir::stablehlo::ComparisonDirection::EQ);
  mlir::MlirOp zero_x_res =
      mlir::stablehlo::Select(y_lt_zero, pos_inf_op, pos_zero_op);
  res = mlir::stablehlo::Select(x_eq_zero, zero_x_res, res);

  // Negate Tiers 1..4 when signbit(x) == 1 and exponent is a finite odd
  // integer (Tier 3 has `is_odd_int_y == false`).
  mlir::MlirOp neg_res = mlir::stablehlo::Neg(res);
  res = mlir::stablehlo::Select(x_neg_and_odd, neg_res, res);

  // Tier 5: either operand is NaN.
  mlir::MlirOp x_is_nan = mlir::stablehlo::Compare(
      base_op, base_op, mlir::stablehlo::ComparisonDirection::NE);
  mlir::MlirOp y_is_nan = mlir::stablehlo::Compare(
      exp_op, exp_op, mlir::stablehlo::ComparisonDirection::NE);
  mlir::MlirOp either_nan = mlir::stablehlo::Or(x_is_nan, y_is_nan);
  res = mlir::stablehlo::Select(either_nan, nan_op, res);

  // Tier 6 (highest priority): y == +/-0.0 or x == 1.0 -> 1.0.
  mlir::MlirOp y_eq_zero = mlir::stablehlo::Compare(
      exp_op, pos_zero_op, mlir::stablehlo::ComparisonDirection::EQ);
  mlir::MlirOp x_eq_one = mlir::stablehlo::Compare(
      base_op, one_op, mlir::stablehlo::ComparisonDirection::EQ);
  mlir::MlirOp is_one_result = mlir::stablehlo::Or(y_eq_zero, x_eq_one);
  res = mlir::stablehlo::Select(is_one_result, one_op, res);

  // Preserve exact `base_op` for `exp == 1` on non-zero bases (avoids ~1e-15
  // X64 Exp(Log(base)) drift on `10**1` and preserves NaN payload, while
  // keeping Tier 4's `Neg(pos_zero_op)` so `(-0.0)**1` does not lose its sign
  // bit on D2H transfer via H2D DF64 `(-0.0f, +0.0f)` split).
  mlir::MlirOp y_eq_one = mlir::stablehlo::Compare(
      exp_op, one_op, mlir::stablehlo::ComparisonDirection::EQ);
  mlir::MlirOp x_ne_zero = mlir::stablehlo::Not(x_eq_zero);
  mlir::MlirOp preserve_base = mlir::stablehlo::And(y_eq_one, x_ne_zero);
  return mlir::stablehlo::Select(preserve_base, base_op, res);
}

absl::StatusOr<mlir::MlirOp> BuildRangePoints(mlir::MlirBuilder& builder,
                                              const int64_t steps,
                                              mlir::MlirOp start_op,
                                              mlir::MlirOp end_op,
                                              const mlir::Type compute_type,
                                              const mlir::Type truncate_type) {
  ABSL_CHECK_GE(steps, 2)  // CRASH_OK
      << "Expected steps >= 2 in BuildRangePoints. This is a TorchTPU bug.";
  const mlir::RankedTensorType compute_tensor_type =
      mlir::RankedTensorType::get({steps}, compute_type);
  TT_ASSIGN_OR_RETURN(const mlir::ElementType compute_elem_type,
                      ConvertTo<mlir::ElementType>(compute_type));

  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp start_scalar,
      ComplexSafeConvertElementType(start_op, compute_elem_type));
  start_scalar = PrepareScalar(start_scalar, compute_tensor_type);
  TT_ASSIGN_OR_RETURN(mlir::MlirOp end_scalar,
                      ComplexSafeConvertElementType(end_op, compute_elem_type));
  end_scalar = PrepareScalar(end_scalar, compute_tensor_type);
  return BuildLinspaceInterpolation(builder, steps, start_scalar, end_scalar,
                                    compute_tensor_type, truncate_type);
}

absl::StatusOr<mlir::MlirOp> BuildLinspaceOp(
    mlir::MlirBuilder& builder, const int64_t steps, mlir::MlirOp start_op,
    std::optional<mlir::MlirOp> end_op,
    const mlir::ElementType output_mlir_type,
    const Dimensions& device_out_dims) {
  TT_ASSIGN_OR_RETURN(const mlir::Type mlir_type,
                      GetMlirType(builder.getContext(), output_mlir_type));
  if (steps == 1) {
    mlir::MlirOp result =
        PrepareScalar(start_op, mlir::RankedTensorType::get({1}, mlir_type));
    return ReshapeToStaticDimensions(result, device_out_dims);
  }

  ABSL_CHECK(end_op.has_value())  // CRASH_OK
      << "Expected end_op to be provided when steps >= 2. This is a TorchTPU "
         "bug.";
  const mlir::Type compute_type = GetComputeType(builder, mlir_type);
  TT_ASSIGN_OR_RETURN(mlir::MlirOp compute_result,
                      BuildRangePoints(builder, steps, start_op, *end_op,
                                       compute_type, mlir_type));

  if (compute_type != mlir_type) {
    TT_ASSIGN_OR_RETURN(compute_result, ComplexSafeConvertElementType(
                                            compute_result, output_mlir_type));
  }
  return ReshapeToStaticDimensions(compute_result, device_out_dims);
}

absl::StatusOr<mlir::MlirOp> BuildLogspaceOp(
    mlir::MlirBuilder& builder, const int64_t steps, mlir::MlirOp start_op,
    mlir::MlirOp end_op, mlir::MlirOp base_op,
    const mlir::ElementType output_mlir_type,
    const Dimensions& device_out_dims) {
  ABSL_CHECK_GE(steps, 2)  // CRASH_OK
      << "Expected steps >= 2 in BuildLogspaceOp. This is a TorchTPU bug.";
  TT_ASSIGN_OR_RETURN(const mlir::Type mlir_type,
                      GetMlirType(builder.getContext(), output_mlir_type));
  const at::ScalarType output_dtype =
      ConvertTo<at::ScalarType>(output_mlir_type);
  const mlir::Type compute_type = GetComputeType(builder, mlir_type);
  // Promote F32 compute_type to F64 for Pow on float32 and integral outputs
  // to avoid TPU native F32 Pow inaccuracy (e.g., 10**2 -> 99.9997 -> 99).
  // float64 and complex128 already use 64-bit GetComputeType().
  const bool promote_pow_to_f64 =
      output_dtype == at::ScalarType::Float ||
      c10::isIntegralType(output_dtype, /*includeBool=*/false);
  const mlir::Type pow_type =
      promote_pow_to_f64
          ? static_cast<mlir::Type>(builder.getOpBuilder().getF64Type())
          : compute_type;
  // Keep intermediate exponents in compute_type rather than output precision
  // to match PyTorch's logspace evaluation before exponentiation.
  TT_ASSIGN_OR_RETURN(mlir::MlirOp exp_op,
                      BuildRangePoints(builder, steps, start_op, end_op,
                                       compute_type, compute_type));

  TT_ASSIGN_OR_RETURN(const mlir::ElementType pow_elem_type,
                      ConvertTo<mlir::ElementType>(pow_type));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp base_scalar,
                      ComplexSafeConvertElementType(base_op, pow_elem_type));
  if (compute_type != pow_type) {
    TT_ASSIGN_OR_RETURN(exp_op,
                        ComplexSafeConvertElementType(exp_op, pow_elem_type));
  }
  const mlir::RankedTensorType pow_tensor_type =
      mlir::RankedTensorType::get({steps}, pow_type);
  mlir::MlirOp base_bcast = PrepareScalar(base_scalar, pow_tensor_type);
  mlir::MlirOp result = pow_type.isF64()
                            ? BuildF64PowShlo(base_bcast, exp_op)
                            : mlir::stablehlo::Pow(base_bcast, exp_op);

  if (pow_type != mlir_type) {
    if (auto int_type = mlir::dyn_cast<mlir::IntegerType>(mlir_type);
        int_type && int_type.getWidth() > 1) {
      // XLA:TPU's f64 Pow can land a hair below an exact power (10**3 gives
      // 1000 - 2.3e-13), which a plain truncating F64 -> I64 conversion turns
      // into 999. Convert as trunc(hi) + trunc(lo) instead, where hi is the
      // result rounded to f32 and lo the remainder, so results within f32
      // rounding of an integer keep that integer. Narrower non-bool integer
      // dtypes are then narrowed from i64 (note: out-of-range integer values
      // wrap on I64 -> narrow int, matching CPU x86; CUDA saturates).
      const mlir::Type i64_type = builder.getOpBuilder().getI64Type();
      mlir::MlirOp hi = mlir::stablehlo::ConvertElementType(
          result, builder.getOpBuilder().getF32Type());
      mlir::MlirOp hi_f64 = mlir::stablehlo::ConvertElementType(hi, pow_type);
      mlir::MlirOp lo = mlir::stablehlo::Subtract(result, hi_f64);
      mlir::MlirOp hi_i64 = mlir::stablehlo::ConvertElementType(hi, i64_type);
      mlir::MlirOp lo_i64 = mlir::stablehlo::ConvertElementType(lo, i64_type);
      result = mlir::stablehlo::Add(hi_i64, lo_i64);
    }
    TT_ASSIGN_OR_RETURN(
        result, ComplexSafeConvertElementType(result, output_mlir_type));
  }
  return ReshapeToStaticDimensions(result, device_out_dims);
}

absl::Status ValidateRangeStepsAndDtype(const int64_t steps,
                                        const at::ScalarType output_dtype) {
  TT_RET_CHECK(steps >= 0, error::kInvalidArgument)
      << "expected steps to be >= 0, got " << ToString(steps);
  // Match CUDA: steps == 0 skips compute; steps == 1 uses fill_ (which
  // supports float8, bool, and barebones unsigned types, but not float4);
  // steps >= 2 only supports standard signed/uint8 integer, floating, and
  // complex dtypes.
  const bool unsupported_dtype =
      (steps == 1 && output_dtype == at::ScalarType::Float4_e2m1fn_x2) ||
      (steps >= 2 && (IsLowPrecisionFloat(output_dtype) ||
                      output_dtype == at::ScalarType::Bool ||
                      c10::isBarebonesUnsignedType(output_dtype)));
  TT_RET_CHECK(!unsupported_dtype, error::kPythonNotImplementedError)
      << "not implemented for " << ToString(output_dtype);
  return absl::OkStatus();
}

absl::StatusOr<Dimensions> GetDeviceOutDims(
    const at::Tensor& out, const int64_t steps,
    const mlir::ElementType output_mlir_type) {
  // Match PyTorch: keep `out`'s existing shape whenever `out.numel() == steps`
  // so view/multi-D `out` tensors are written in logical row-major order
  // without resizing.
  Dimensions device_out_dims =
      (out.numel() == steps) ? CopyIntVector(out.sizes()) : Dimensions{steps};
  const int64_t packing_factor = TorchPackingFactor(output_mlir_type);
  if (packing_factor > 1 && !device_out_dims.empty()) {
    TT_ASSIGN_OR_RETURN(device_out_dims.back(),
                        SafeMultiply(device_out_dims.back(), packing_factor));
  }
  return device_out_dims;
}

// Thin wrappers taking `std::optional<at::Scalar>` so `TT_KERNEL`'s debug
// `CheckKernelArgType` accepts `std::optional<PromotedScalar>` when `steps < 2`
// leaves `start`, `end`, or `base` unused (avoiding `CheckTensorsUsed` crashes
// and unnecessary device transfers for unused/overflowing bounds).
at::Tensor& LinspaceOutImpl(const std::optional<at::Scalar> start,
                            const std::optional<at::Scalar> end,
                            const int64_t steps, at::Tensor& out) {
  std::optional<PromotedScalar> start_promoted = PromoteScalar(start);
  std::optional<PromotedScalar> end_promoted = PromoteScalar(end);
  TT_KERNEL(
      OpName::kLinspaceOut, param_keys,
      (start_promoted, end_promoted, steps, out), {
        const at::ScalarType output_dtype = out.scalar_type();
        TT_THROW_IF_ERROR(ValidateRangeStepsAndDtype(steps, output_dtype));
        if (steps >= 1) {
          TT_THROW_IF_ERROR(ValidateScalarCanCast(*start, output_dtype));
        }
        if (steps >= 2) {
          TT_THROW_IF_ERROR(ValidateScalarCanCast(*end, output_dtype));
        }

        std::vector<at::Tensor> inputs;
        if (steps >= 1) {
          // MakeConstantAttr does not support FP8; promote `start` as float32
          // for steps == 1 low-precision float outputs (after range validation
          // above) and let BuildLinspaceOp cast in MLIR.
          const at::ScalarType bound_dtype = IsLowPrecisionFloat(output_dtype)
                                                 ? at::ScalarType::Float
                                                 : output_dtype;
          inputs.reserve(steps >= 2 ? 2 : 1);
          TT_ASSIGN_OR_THROW(at::Tensor start_tensor,
                             start_promoted->GetTensor(bound_dtype));
          inputs.push_back(std::move(start_tensor));
          if (steps >= 2) {
            TT_ASSIGN_OR_THROW(at::Tensor end_tensor,
                               end_promoted->GetTensor(bound_dtype));
            inputs.push_back(std::move(end_tensor));
          }
        }

        TT_ASSIGN_OR_THROW(const mlir::ElementType output_mlir_type,
                           ConvertTo<mlir::ElementType>(output_dtype));
        TT_ASSIGN_OR_THROW(const Dimensions device_out_dims,
                           GetDeviceOutDims(out, steps, output_mlir_type));

        auto op_builder =
            [steps, output_mlir_type, device_out_dims](
                absl::Span<mlir::MlirOp> mlir_inputs,
                mlir::MlirBuilder& builder) -> absl::StatusOr<mlir::MlirOp> {
          if (steps == 0) {
            return MakeZeroSizedTensor(builder, output_mlir_type,
                                       AsArrayRef<int64_t>(device_out_dims));
          }
          std::optional<mlir::MlirOp> end_op =
              (steps >= 2) ? std::optional<mlir::MlirOp>(mlir_inputs[1])
                           : std::nullopt;
          return BuildLinspaceOp(builder, steps, mlir_inputs[0], end_op,
                                 output_mlir_type, device_out_dims);
        };

        TT_THROW_IF_ERROR(DispatchOpOut<kDynamicSize>(
            std::move(op_builder), inputs, out,
            {.out_dtype = output_mlir_type,
             .out_dims = device_out_dims,
             .op_param_cache_keys = std::move(param_keys)}));
      });
  return out;
}

at::Tensor& LogspaceOutImpl(const std::optional<at::Scalar> start,
                            const std::optional<at::Scalar> end,
                            const int64_t steps,
                            const std::optional<at::Scalar> base,
                            at::Tensor& out) {
  const bool is_complex_out = IsComplex(out.scalar_type());
  std::optional<at::Scalar> single_step_pow;
  if (steps == 1) {
    const double base_val = base->toDouble();
    if (is_complex_out) {
      const c10::complex<double> start_complex = start->toComplexDouble();
      const std::complex<double> pow_val = std::pow(
          base_val,
          std::complex<double>(start_complex.real(), start_complex.imag()));
      single_step_pow =
          at::Scalar(c10::complex<double>(pow_val.real(), pow_val.imag()));
    } else if (CanCastScalarWithoutOverflow(*start, at::ScalarType::Double)
                   .value_or(false)) {
      single_step_pow = at::Scalar(std::pow(base_val, start->toDouble()));
    }
  }

  std::optional<PromotedScalar> start_or_pow_promoted =
      (steps == 1) ? PromoteScalar(single_step_pow) : PromoteScalar(start);
  std::optional<PromotedScalar> end_promoted = PromoteScalar(end);
  std::optional<PromotedScalar> base_promoted =
      (steps >= 2) ? PromoteScalar(base) : std::nullopt;
  TT_KERNEL(
      OpName::kLogspaceOut, param_keys,
      (start_or_pow_promoted, end_promoted, steps, base_promoted, out), {
        const at::ScalarType output_dtype = out.scalar_type();
        TT_THROW_IF_ERROR(ValidateRangeStepsAndDtype(steps, output_dtype));
        if (steps == 1) {
          if (!is_complex_out) {
            TT_THROW_IF_ERROR(
                ValidateScalarCanCast(*start, at::ScalarType::Double));
          }
          ABSL_CHECK(single_step_pow.has_value())  // CRASH_OK
              << "Expected single_step_pow to be computed when steps == 1. "
                 "This is a TorchTPU bug.";
          TT_THROW_IF_ERROR(
              ValidateScalarCanCast(*single_step_pow, output_dtype));
        } else if (steps >= 2) {
          TT_THROW_IF_ERROR(ValidateScalarCanCast(*start, output_dtype));
          TT_THROW_IF_ERROR(ValidateScalarCanCast(*end, output_dtype));
        }

        std::vector<at::Tensor> inputs;
        if (steps == 1) {
          // MakeConstantAttr does not support FP8; promote `single_step_pow` as
          // float32 for low-precision float outputs (after range validation
          // above) and let op_builder cast in MLIR.
          const at::ScalarType bound_dtype = IsLowPrecisionFloat(output_dtype)
                                                 ? at::ScalarType::Float
                                                 : output_dtype;
          inputs.reserve(1);
          TT_ASSIGN_OR_THROW(at::Tensor fill_tensor,
                             start_or_pow_promoted->GetTensor(bound_dtype));
          inputs.push_back(std::move(fill_tensor));
        } else if (steps >= 2) {
          inputs.reserve(3);
          TT_ASSIGN_OR_THROW(at::Tensor start_tensor,
                             start_or_pow_promoted->GetTensor(output_dtype));
          TT_ASSIGN_OR_THROW(at::Tensor end_tensor,
                             end_promoted->GetTensor(output_dtype));
          // Mirror CUDA opmath for float32/float16/bfloat16/complex64
          // steps >= 2 by rounding `base` to float32 on host while keeping
          // float64 for float64/complex128 and integral outputs.
          const at::ScalarType base_dtype =
              (output_dtype == at::ScalarType::Double ||
               output_dtype == at::ScalarType::ComplexDouble ||
               c10::isIntegralType(output_dtype, /*includeBool=*/false))
                  ? at::ScalarType::Double
                  : at::ScalarType::Float;
          TT_ASSIGN_OR_THROW(at::Tensor base_tensor,
                             base_promoted->GetTensor(base_dtype));
          inputs.push_back(std::move(start_tensor));
          inputs.push_back(std::move(end_tensor));
          inputs.push_back(std::move(base_tensor));
        }

        TT_ASSIGN_OR_THROW(const mlir::ElementType output_mlir_type,
                           ConvertTo<mlir::ElementType>(output_dtype));
        TT_ASSIGN_OR_THROW(const Dimensions device_out_dims,
                           GetDeviceOutDims(out, steps, output_mlir_type));

        auto op_builder =
            [steps, output_mlir_type, device_out_dims](
                absl::Span<mlir::MlirOp> mlir_inputs,
                mlir::MlirBuilder& builder) -> absl::StatusOr<mlir::MlirOp> {
          if (steps == 0) {
            return MakeZeroSizedTensor(builder, output_mlir_type,
                                       AsArrayRef<int64_t>(device_out_dims));
          }
          if (steps == 1) {
            TT_ASSIGN_OR_RETURN(
                const mlir::Type mlir_type,
                GetMlirType(builder.getContext(), output_mlir_type));
            mlir::MlirOp result = PrepareScalar(
                mlir_inputs[0], mlir::RankedTensorType::get({1}, mlir_type));
            return ReshapeToStaticDimensions(result, device_out_dims);
          }
          return BuildLogspaceOp(builder, steps, mlir_inputs[0], mlir_inputs[1],
                                 mlir_inputs[2], output_mlir_type,
                                 device_out_dims);
        };

        TT_THROW_IF_ERROR(DispatchOpOut<kDynamicSize>(
            std::move(op_builder), inputs, out,
            {.out_dtype = output_mlir_type,
             .out_dims = device_out_dims,
             .op_param_cache_keys = std::move(param_keys)}));
      });
  return out;
}

}  // namespace

at::Tensor& AtenLinspaceOut(const at::Scalar& start, const at::Scalar& end,
                            const int64_t steps, at::Tensor& out) {
  return LinspaceOutImpl(
      steps >= 1 ? std::optional<at::Scalar>(start) : std::nullopt,
      steps >= 2 ? std::optional<at::Scalar>(end) : std::nullopt, steps, out);
}

at::Tensor& AtenLogspaceOut(const at::Scalar& start, const at::Scalar& end,
                            const int64_t steps, const double base,
                            at::Tensor& out) {
  return LogspaceOutImpl(
      steps >= 1 ? std::optional<at::Scalar>(start) : std::nullopt,
      steps >= 2 ? std::optional<at::Scalar>(end) : std::nullopt, steps,
      steps >= 1 ? std::optional<at::Scalar>(base) : std::nullopt, out);
}

}  // namespace torch_tpu
