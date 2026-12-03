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

#include "csrc/ops/binary.h"

#include <limits>

#include "absl/status/statusor.h"
#include "csrc/common/aten_utils.h"
#include "csrc/common/error_utils.h"
#include "csrc/ops/op_builder_utils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Support/DebugStringHelper.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/ChloBuilder.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"

namespace torch_tpu {

namespace stablehlo = mlir::stablehlo;

namespace {

// XLA:TPU's DF64 `Power` lowering handles finite negative bases with positive
// integer exponents, but misses negative odd-integer exponent sign handling
// (`Rem(Floor(exp), 2)` is `-1` for negative odd `exp`, so the odd test fails),
// ignores `-0.0` (`IsNeg` checks `hi < 0.0f`), and omits IEC 60559
// special-value rules (`±0`, `±inf`, `1^exp`, `base^0`, `NaN`). Model those
// special cases explicitly on top of `Pow(abs(base), exp)`.
//
// Known XLA:TPU DF64 limitation: when both operands are finite and
// `|exp * log(|base|)| > FLT_MAX` (e.g., `pow(1e30, 1e37)`), DF64 `Mul`
// overflows its `f32` `hi` limb and produces `NaN` instead of `±inf` or `0`.
//
// TODO(cbasile): File an XLA:TPU bug and remove once XLA:TPU DF64 `Power` is
// IEEE-correct.
[[nodiscard]] mlir::MlirOp BuildF64PowShlo(mlir::MlirOp base_op,
                                           mlir::MlirOp exp_op) {
  const mlir::IntegerType i64_type =
      base_op.getBuilder().getOpBuilder().getI64Type();

  // Detect sign bit directly via i64 bitcast so -0.0 is distinguished from
  // +0.0.
  mlir::MlirOp base_bits = stablehlo::BitcastConvert(
      GetTensorTypeOrDie(base_op).clone(i64_type), base_op);
  mlir::MlirOp zero_i64 = MakeConstantLike(base_bits, 0);
  mlir::MlirOp base_is_neg = stablehlo::Compare(
      base_bits, zero_i64, stablehlo::ComparisonDirection::LT);

  mlir::MlirOp pos_zero_op = MakeConstantLike(base_op, 0.0);
  mlir::MlirOp one_op = MakeConstantLike(base_op, 1.0);
  mlir::MlirOp neg_one_op = MakeConstantLike(base_op, -1.0);
  mlir::MlirOp half_op = MakeConstantLike(base_op, 0.5);
  mlir::MlirOp pos_inf_op =
      MakeConstantLike(base_op, std::numeric_limits<double>::infinity());
  mlir::MlirOp nan_op =
      MakeConstantLike(base_op, std::numeric_limits<double>::quiet_NaN());

  // Determine exact integer and odd-integer exponents in f64 without int64
  // conversion overflow (values >= 2^53 have floor(exp * 0.5) == exp * 0.5).
  mlir::MlirOp exp_is_finite = stablehlo::IsFinite(exp_op);
  mlir::MlirOp floor_exp = stablehlo::Floor(exp_op);
  mlir::MlirOp exp_eq_floor =
      stablehlo::Compare(floor_exp, exp_op, stablehlo::ComparisonDirection::EQ);
  mlir::MlirOp is_int_exp = stablehlo::And(exp_is_finite, exp_eq_floor);
  mlir::MlirOp half_exp = stablehlo::Mul(exp_op, half_op);
  mlir::MlirOp floor_half_exp = stablehlo::Floor(half_exp);
  mlir::MlirOp half_exp_ne_floor = stablehlo::Compare(
      floor_half_exp, half_exp, stablehlo::ComparisonDirection::NE);
  mlir::MlirOp is_odd_int_exp = stablehlo::And(is_int_exp, half_exp_ne_floor);
  mlir::MlirOp base_neg_and_odd = stablehlo::And(base_is_neg, is_odd_int_exp);

  mlir::MlirOp abs_base = stablehlo::Abs(base_op);
  mlir::MlirOp mag_pow = stablehlo::Pow(abs_base, exp_op);

  mlir::MlirOp exp_lt_zero = stablehlo::Compare(
      exp_op, pos_zero_op, stablehlo::ComparisonDirection::LT);
  mlir::MlirOp exp_gt_zero = stablehlo::Compare(
      exp_op, pos_zero_op, stablehlo::ComparisonDirection::GT);

  // Compute unsigned/magnitude result across Tiers 1..4 using non-negative
  // constants (`pos_zero_op`, `pos_inf_op`), then apply runtime `Neg` for
  // negative odd-integer exponents so XLA's DF64 rewriter sets both hi and lo
  // components to `-0.0f` instead of folding `-0.0` via `SplitF64ToF32(-0.0) =
  // (-0.0f, +0.0f)` (whose host sum `(-0.0) + (+0.0)` loses the sign bit).
  //
  // Tier 1 (lowest priority): finite base < 0.
  mlir::MlirOp neg_base_pow = stablehlo::Select(is_int_exp, mag_pow, nan_op);
  mlir::MlirOp res = stablehlo::Select(base_is_neg, neg_base_pow, mag_pow);

  // Tier 2: |base| == inf.
  mlir::MlirOp is_inf_base = mlir::chlo::IsInf(base_op);
  mlir::MlirOp inf_base_res =
      stablehlo::Select(exp_lt_zero, pos_zero_op, pos_inf_op);
  res = stablehlo::Select(is_inf_base, inf_base_res, res);

  // Tier 3: |exp| == inf.
  mlir::MlirOp is_inf_exp = mlir::chlo::IsInf(exp_op);
  mlir::MlirOp abs_base_lt_one =
      stablehlo::Compare(abs_base, one_op, stablehlo::ComparisonDirection::LT);
  mlir::MlirOp inf_exp_zero_cond = stablehlo::Compare(
      abs_base_lt_one, exp_gt_zero, stablehlo::ComparisonDirection::EQ);
  mlir::MlirOp inf_exp_zero_or_inf =
      stablehlo::Select(inf_exp_zero_cond, pos_zero_op, pos_inf_op);
  mlir::MlirOp base_eq_neg_one = stablehlo::Compare(
      base_op, neg_one_op, stablehlo::ComparisonDirection::EQ);
  mlir::MlirOp inf_exp_res =
      stablehlo::Select(base_eq_neg_one, one_op, inf_exp_zero_or_inf);
  res = stablehlo::Select(is_inf_exp, inf_exp_res, res);

  // Tier 4: base == +/-0.0.
  mlir::MlirOp base_eq_zero = stablehlo::Compare(
      base_op, pos_zero_op, stablehlo::ComparisonDirection::EQ);
  mlir::MlirOp zero_base_res =
      stablehlo::Select(exp_lt_zero, pos_inf_op, pos_zero_op);
  res = stablehlo::Select(base_eq_zero, zero_base_res, res);

  // Negate Tiers 1..4 when signbit(base) == 1 and exponent is a finite odd
  // integer (Tier 3 has `is_odd_int_exp == false`).
  mlir::MlirOp neg_res = stablehlo::Neg(res);
  res = stablehlo::Select(base_neg_and_odd, neg_res, res);

  // Tier 5: either operand is NaN.
  mlir::MlirOp base_is_nan =
      stablehlo::Compare(base_op, base_op, stablehlo::ComparisonDirection::NE);
  mlir::MlirOp exp_is_nan =
      stablehlo::Compare(exp_op, exp_op, stablehlo::ComparisonDirection::NE);
  mlir::MlirOp either_nan = stablehlo::Or(base_is_nan, exp_is_nan);
  res = stablehlo::Select(either_nan, nan_op, res);

  // Tier 6 (highest priority): exp == +/-0.0 or base == 1.0 -> 1.0.
  mlir::MlirOp exp_eq_zero = stablehlo::Compare(
      exp_op, pos_zero_op, stablehlo::ComparisonDirection::EQ);
  mlir::MlirOp base_eq_one =
      stablehlo::Compare(base_op, one_op, stablehlo::ComparisonDirection::EQ);
  mlir::MlirOp is_one_result = stablehlo::Or(exp_eq_zero, base_eq_one);
  return stablehlo::Select(is_one_result, one_op, res);
}

}  // namespace

absl::StatusOr<mlir::MlirOp> BuildAddShlo(mlir::MlirOp lhs_op,
                                          mlir::MlirOp rhs_op) {
  TT_ASSIGN_OR_RETURN((auto [lhs, rhs]),
                      ApplyBroadcastIfNeeded(lhs_op, rhs_op));
  const mlir::RankedTensorType lhs_type = GetTensorTypeOrDie(lhs);
  if (IsBooleanType(lhs_type)) {
    // TODO(gleasonk): This shouldn't be needed, there is legacy code in XLA
    // that converts i1 add to xor which only applied to a now-deleted
    // compilation pipeline.
    // Attempting to remove, if this can't be removed we should push this logic
    // into the `stablehlo::Add` API.
    return stablehlo::Or(lhs, rhs);
  }
  return stablehlo::Add(lhs, rhs);
}

absl::StatusOr<mlir::MlirOp> BuildComplexShlo(mlir::MlirOp real_op,
                                              mlir::MlirOp imag_op) {
  const mlir::RankedTensorType real_type = GetTensorTypeOrDie(real_op);
  const mlir::RankedTensorType imag_type = GetTensorTypeOrDie(imag_op);
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Input dtypes are checked before Mlir
                 // lowering.
      real_type.getElementType().isFloat(32) ||
          real_type.getElementType().isFloat(64),
      error::kInvalidArgument)
      << "real must be a float32 or float64 tensor, "
      << "got value type " << debugString(real_type);
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Input dtypes are checked before Mlir
                 // lowering.
      imag_type.getElementType().isFloat(32) ||
          imag_type.getElementType().isFloat(64),
      error::kInvalidArgument)
      << "imag must be a float32 or float64 tensor, "
      << "got value type " << debugString(imag_type);
  TT_ASSIGN_OR_RETURN((auto [broadcasted_real_op, broadcasted_imag_op]),
                      ApplyBroadcastIfNeeded(real_op, imag_op),
                      _.SetPrepend() << "failed to broadcast real and imag: ");
  return stablehlo::Complex(broadcasted_real_op, broadcasted_imag_op);
}

absl::StatusOr<mlir::MlirOp> BuildPolarShlo(mlir::MlirOp abs_op,
                                            mlir::MlirOp angle_op) {
  const mlir::RankedTensorType abs_type = GetTensorTypeOrDie(abs_op);
  const mlir::RankedTensorType angle_type = GetTensorTypeOrDie(angle_op);
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Input dtypes are checked before Mlir
                 // lowering.
      IsFloatType(abs_type), error::kInvalidArgument)
      << "abs must be a float32 or float64 tensor, "
      << "got value type " << debugString(abs_type);
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Input dtypes are checked before Mlir
                 // lowering.
      IsFloatType(angle_type), error::kInvalidArgument)
      << "angle must be a float32 or float64 tensor, "
      << "got value type " << debugString(angle_type);
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Inputs are promoted to a common dtype
                 // before reaching this function.
      abs_type.getElementType() == angle_type.getElementType(),
      error::kInvalidArgument)
      << "abs and angle must have the same element type, "
      << "got abs type " << debugString(abs_type) << " and angle type "
      << debugString(angle_type);
  TT_ASSIGN_OR_RETURN((auto [broadcasted_abs_op, broadcasted_angle_op]),
                      ApplyBroadcastIfNeeded(abs_op, angle_op),
                      _.SetPrepend() << "failed to broadcast abs and angle: ");

  mlir::MlirOp cos_op = stablehlo::Cosine(broadcasted_angle_op);
  mlir::MlirOp sin_op = stablehlo::Sine(broadcasted_angle_op);
  TT_ASSIGN_OR_RETURN(auto x_op, BuildMulShlo(broadcasted_abs_op, cos_op),
                      _ << " - could not build pointwise abs * cos(angle)");
  TT_ASSIGN_OR_RETURN(auto y_op, BuildMulShlo(broadcasted_abs_op, sin_op),
                      _ << " - could not build pointwise abs *sin(angle)");

  return stablehlo::Complex(x_op, y_op);
}

absl::StatusOr<mlir::MlirOp> BuildPowShlo(mlir::MlirOp base_op,
                                          mlir::MlirOp exp_op) {
  const mlir::RankedTensorType base_type = GetTensorTypeOrDie(base_op);
  const mlir::RankedTensorType exp_type = GetTensorTypeOrDie(exp_op);
  TT_ASSIGN_OR_RETURN((auto [broadcasted_base_op, broadcasted_exp_op]),
                      ApplyBroadcastIfNeeded(base_op, exp_op),
                      _.SetPrepend() << "failed to broadcast base and exp: ");

  // Treat true as 1 and false as 0 for boolean inputs.
  // Equivalent to base_op or not(exp_op).
  if (IsBooleanType(base_type) && IsBooleanType(exp_type)) {
    broadcasted_exp_op = stablehlo::Not(broadcasted_exp_op);
    return stablehlo::Or(broadcasted_base_op, broadcasted_exp_op);
  }

  // Implements PyTorch powi reference semantics for integer exponentiation with
  // negative exponents: 1 when base == 1, ±1 when base == -1 (depending on
  // whether the exponent is odd or even), and 0 otherwise.
  // The exponent is clamped to 0 via stablehlo::Max(broadcasted_exp_op,
  // zero_op) before calling stablehlo::Pow to bypass the XLA TPU scalar
  // lowering omission (SpowI32) that would otherwise return 0 for base == -1.
  if (base_type.getElementType().isSignlessInteger() &&
      !IsBooleanType(base_type)) {
    mlir::MlirOp zero_op = MakeConstantLike(broadcasted_base_op, 0);
    mlir::MlirOp one_op = MakeConstantLike(broadcasted_base_op, 1);
    mlir::MlirOp neg_one_op = MakeConstantLike(broadcasted_base_op, -1);
    mlir::MlirOp safe_exp_op = stablehlo::Max(broadcasted_exp_op, zero_op);
    mlir::MlirOp pow_op = stablehlo::Pow(broadcasted_base_op, safe_exp_op);
    mlir::MlirOp exp_lt_zero = stablehlo::Compare(
        broadcasted_exp_op, zero_op, stablehlo::ComparisonDirection::LT);
    mlir::MlirOp base_eq_one = stablehlo::Compare(
        broadcasted_base_op, one_op, stablehlo::ComparisonDirection::EQ);
    mlir::MlirOp base_eq_neg_one = stablehlo::Compare(
        broadcasted_base_op, neg_one_op, stablehlo::ComparisonDirection::EQ);
    mlir::MlirOp exp_low_bit_op = stablehlo::And(broadcasted_exp_op, one_op);
    mlir::MlirOp exp_is_odd = stablehlo::Compare(
        exp_low_bit_op, one_op, stablehlo::ComparisonDirection::EQ);
    mlir::MlirOp neg_one_pow_op =
        stablehlo::Select(exp_is_odd, neg_one_op, one_op);
    mlir::MlirOp non_unit_or_neg_one_op =
        stablehlo::Select(base_eq_neg_one, neg_one_pow_op, zero_op);
    mlir::MlirOp neg_exp_result_op =
        stablehlo::Select(base_eq_one, one_op, non_unit_or_neg_one_op);
    return stablehlo::Select(exp_lt_zero, neg_exp_result_op, pow_op);
  }

  if (base_type.getElementType().isF64()) {
    return BuildF64PowShlo(broadcasted_base_op, broadcasted_exp_op);
  }

  return stablehlo::Pow(broadcasted_base_op, broadcasted_exp_op);
}

absl::StatusOr<mlir::MlirOp> BuildBitwiseRightShiftShlo(mlir::MlirOp lhs_op,
                                                        mlir::MlirOp rhs_op) {
  TT_ASSIGN_OR_RETURN((auto [lhs, rhs]),
                      ApplyBroadcastIfNeeded(lhs_op, rhs_op));
  const mlir::RankedTensorType lhs_type = GetTensorTypeOrDie(lhs);
  if (lhs_type.getElementType().isUnsignedInteger()) {
    return stablehlo::ShiftRightLogical(lhs, rhs);
  }
  return stablehlo::ShiftRightArithmetic(lhs, rhs);
}

absl::StatusOr<mlir::MlirOp> BuildRemainderShlo(mlir::MlirOp lhs_op,
                                                mlir::MlirOp rhs_op) {
  TT_ASSIGN_OR_RETURN((auto [lhs, rhs]),
                      ApplyBroadcastIfNeeded(lhs_op, rhs_op));
  const mlir::ElementType orig_dtype = GetElementTypeOrDie(lhs);
  TT_ASSIGN_OR_RETURN(const mlir::ElementType comp_dtype,
                      InferComputationDtype(orig_dtype));
  TT_ASSIGN_OR_RETURN(lhs, CastIfNeeded(lhs, comp_dtype));
  TT_ASSIGN_OR_RETURN(rhs, CastIfNeeded(rhs, comp_dtype));

  mlir::MlirOp rem_op = stablehlo::Rem(lhs, rhs);
  if (mlir::IsFloat(comp_dtype)) {
    mlir::MlirOp is_inf_rhs = mlir::chlo::IsInf(rhs);
    mlir::MlirOp is_finite_lhs = stablehlo::IsFinite(lhs);
    mlir::MlirOp is_inf_rhs_and_finite_lhs =
        stablehlo::And(is_inf_rhs, is_finite_lhs);
    rem_op = stablehlo::Select(is_inf_rhs_and_finite_lhs, lhs, rem_op);
  }
  mlir::MlirOp zero_op = MakeConstantLike(rem_op, 0);
  mlir::MlirOp rem_ne_zero =
      stablehlo::Compare(rem_op, zero_op, stablehlo::ComparisonDirection::NE);
  mlir::MlirOp rem_lt_zero =
      stablehlo::Compare(rem_op, zero_op, stablehlo::ComparisonDirection::LT);
  mlir::MlirOp rhs_lt_zero =
      stablehlo::Compare(rhs, zero_op, stablehlo::ComparisonDirection::LT);
  mlir::MlirOp signs_differ = stablehlo::Compare(
      rem_lt_zero, rhs_lt_zero, stablehlo::ComparisonDirection::NE);
  mlir::MlirOp should_adjust = stablehlo::And(rem_ne_zero, signs_differ);
  mlir::MlirOp adjusted_op = stablehlo::Add(rem_op, rhs);
  mlir::MlirOp result_op =
      stablehlo::Select(should_adjust, adjusted_op, rem_op);
  return CastIfNeeded(result_op, orig_dtype);
}

}  // namespace torch_tpu
