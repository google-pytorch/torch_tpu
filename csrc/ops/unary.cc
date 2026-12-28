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

#include "csrc/ops/unary.h"

#include <array>
#include <limits>
#include <numbers>

#include "absl/functional/function_ref.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "c10/core/ScalarType.h"
#include "csrc/common/aten_utils.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/ops/op_builder_utils.h"
#include "llvm/Support/Casting.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Types.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/ChloBuilder.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {

namespace stablehlo = mlir::stablehlo;

namespace {

// Computes an exact power-of-2 scale (`2^-32` when `denom > 2^64`, else `1.0`)
// so `denom * scale` stays well below `2^126`. Without scaling, `Div(a, b)`
// on TPUs that lower division via `a * reciprocal(b)` flushes `1 / b` to zero
// for `b > 2^126` (affecting both float32 and DF64-emulated float64).
[[nodiscard]] mlir::MlirOp LargeDenomReciprocalScale(mlir::MlirOp denom) {
  constexpr double kLargeDenomThreshold = 0x1p64;
  constexpr double kLargeDenomScale = 0x1p-32;
  mlir::MlirOp threshold = MakeConstantLike(denom, kLargeDenomThreshold);
  mlir::MlirOp scale_down = MakeConstantLike(denom, kLargeDenomScale);
  mlir::MlirOp one = MakeConstantLike(denom, 1.0);
  mlir::MlirOp is_large = mlir::stablehlo::Compare(
      denom, threshold, mlir::stablehlo::ComparisonDirection::GT);
  return mlir::stablehlo::Select(is_large, scale_down, one);
}

absl::StatusOr<mlir::MlirOp> LogN(mlir::MlirOp input_op,
                                  const double inv_ln_base,
                                  const mlir::ElementType default_dtype) {
  // Similarly to CUDA, Half and BFloat16 inputs are promoted to Float for
  // the actual mathematical computation.
  TT_ASSIGN_OR_RETURN(const mlir::ElementType computation_type,
                      InferComputationDtype(default_dtype));

  TT_ASSIGN_OR_RETURN(mlir::MlirOp computation_input_op,
                      ConvertIfInteger(input_op, computation_type));
  computation_input_op = mlir::stablehlo::ConvertElementType(
      computation_input_op, computation_type);

  mlir::MlirBuilder& builder = input_op.getBuilder();

  // Defined as log_N(x) = log(x) * (1 / ln(N)).
  mlir::MlirOp log_op = stablehlo::Log(computation_input_op);
  const mlir::ElementType real_type = RealComponentOf(computation_type);
  mlir::MlirOp scale = MakeScalarConstant(builder, inv_ln_base, real_type);
  mlir::MlirOp result_op;
  if (IsComplexType(GetTensorTypeOrDie(log_op))) {
    // Scale real and imaginary components independently by the real scalar
    // 1 / ln(N). Complex division (a + bi) / (ln(N) + 0i) evaluates
    // (±inf * 0) = NaN when Re(log(z)) = ±inf (e.g., at ±0+0j and ±inf+0j).
    mlir::MlirOp log_real = stablehlo::Real(log_op);
    mlir::MlirOp log_imag = stablehlo::Imag(log_op);
    mlir::MlirOp real_part = mlir::chlo::BroadcastMul(log_real, scale);
    mlir::MlirOp imag_part = mlir::chlo::BroadcastMul(log_imag, scale);
    result_op = stablehlo::Complex(real_part, imag_part);
  } else {
    result_op = mlir::chlo::BroadcastMul(log_op, scale);
  }

  return mlir::stablehlo::ConvertElementType(result_op, default_dtype);
}

// Applies `fct` in the computation (OpMath) dtype of `out_mlir_type` and casts
// the result back. Similarly to CUDA, Half and BFloat16 inputs are promoted to
// Float. This matters for CHLO ops that decompose into several ops, where
// rounding each intermediate result to low precision compounds the error.
absl::StatusOr<mlir::MlirOp> BuildUnaryInComputationDtype(
    mlir::MlirOp input_op, mlir::ElementType out_mlir_type,
    absl::FunctionRef<mlir::MlirOp(mlir::MlirOp&)> fct) {
  TT_ASSIGN_OR_RETURN(const mlir::ElementType computation_type,
                      InferComputationDtype(out_mlir_type));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp computation_input_op,
                      CastIfNeeded(input_op, computation_type));
  mlir::MlirOp result_op = fct(computation_input_op);
  return CastIfNeeded(result_op, out_mlir_type);
}

// Single-branch Mobius-transformed minimax approximation (matching JAX's
// `_erfc_bf16` / `_erfc_f16`):
//   erfc(|x|) = exp(-|x|^2) * u * P(u),  u = 1 / (|x| + 2)
//   erfc(x)   = select(x < 0, 2 - erfc(|x|), erfc(|x|))
// Evaluating in f32 without range-splitting branches avoids StableHLO's
// 3-branch Cephes `chlo.erfc` expansion (which inhibits TPU matmul/conv fusion)
// while keeping <= 0.5 ULP (bf16) / <= 1.0 ULP (f16) across all inputs.
absl::StatusOr<mlir::MlirOp> BuildErfcMinimaxF32(
    mlir::MlirOp input_f32, const absl::Span<const float> coeffs) {
  // clang-format off
  TT_RET_CHECK(!coeffs.empty(), error::kInvalidArgument)  // ERROR_COV_INFEASIBLE=internal helper called with hardcoded non-empty coeffs
      << "erfc minimax coefficients must be non-empty";
  const mlir::RankedTensorType input_type = GetTensorTypeOrDie(input_f32);
  TT_RET_CHECK(input_type.getElementType().isF32(), error::kInvalidArgument)  // ERROR_COV_INFEASIBLE=internal helper called with f32-cast input
      << "expected f32 input for minimax erfc";
  // clang-format on

  mlir::MlirOp ax = stablehlo::Abs(input_f32);
  mlir::MlirOp ax_sq = stablehlo::Mul(ax, ax);
  mlir::MlirOp neg_ax_sq = stablehlo::Neg(ax_sq);
  mlir::MlirOp exp_neg_sq = stablehlo::Exp(neg_ax_sq);

  mlir::MlirOp k_0_0 = MakeConstantLike(input_f32, 0.0);
  mlir::MlirOp k_1_0 = MakeConstantLike(input_f32, 1.0);
  mlir::MlirOp k_2_0 = MakeConstantLike(input_f32, 2.0);
  mlir::MlirOp ax_plus_2 = stablehlo::Add(ax, k_2_0);
  mlir::MlirOp u = stablehlo::Div(k_1_0, ax_plus_2);

  // Coefficients are ordered from lowest degree (c_0) to highest (c_N).
  mlir::MlirOp poly =
      MakeConstantLike(input_f32, static_cast<double>(coeffs.back()));
  for (auto it = coeffs.rbegin() + 1; it != coeffs.rend(); ++it) {
    mlir::MlirOp prod = stablehlo::Mul(poly, u);
    mlir::MlirOp coeff = MakeConstantLike(input_f32, static_cast<double>(*it));
    poly = stablehlo::Add(prod, coeff);
  }

  mlir::MlirOp u_poly = stablehlo::Mul(u, poly);
  mlir::MlirOp res_pos = stablehlo::Mul(exp_neg_sq, u_poly);
  mlir::MlirOp is_neg =
      stablehlo::Compare(input_f32, k_0_0, stablehlo::ComparisonDirection::LT);
  mlir::MlirOp reflected = stablehlo::Subtract(k_2_0, res_pos);
  return stablehlo::Select(is_neg, reflected, res_pos);
}

}  // namespace

absl::StatusOr<mlir::MlirOp> BuildAbsShlo(mlir::MlirOp input) {
  // Unfortunately shlo.abs() works only on signed ints and floats; hence, this
  // shortcut for unsigned ints and booleans.
  const mlir::RankedTensorType input_type = GetTensorTypeOrDie(input);
  mlir::Type element_type = input_type.getElementType();
  if (element_type.isUnsignedInteger() || element_type.isInteger(/*width=*/1)) {
    return input;
  }

  if (llvm::isa<mlir::ComplexType>(element_type)) {
    // For complex numbers, abs(z) = sqrt(real(z)^2 + imag(z)^2).
    // To avoid overflow and underflow, we use:
    //   abs(z) = max(|x|, |y|) * sqrt(1 + (min(|x|, |y|) / max(|x|, |y|))^2)
    mlir::Type base_type =
        llvm::cast<mlir::ComplexType>(element_type).getElementType();
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=complex dtypes with < 32-bit base
                   // (like complex32) are rejected at tensor creation.
        base_type.getIntOrFloatBitWidth() >= 32, error::kInvalidArgument)
        << "expected complex base type bit width to be at least 32, got "
        << base_type.getIntOrFloatBitWidth();
    TT_ASSIGN_OR_RETURN(mlir::ElementType compute_type,
                        ConvertTo<mlir::ElementType>(base_type));

    auto x = mlir::stablehlo::Real(input);
    auto y = mlir::stablehlo::Imag(input);

    x = mlir::stablehlo::ConvertElementType(x, compute_type);
    y = mlir::stablehlo::ConvertElementType(y, compute_type);

    auto abs_x = mlir::stablehlo::Abs(x);
    auto abs_y = mlir::stablehlo::Abs(y);

    auto max_abs = mlir::stablehlo::Max(abs_x, abs_y);
    auto min_abs = mlir::stablehlo::Min(abs_x, abs_y);

    // We avoid division by zero by replacing the divisor with 1.0 if max_abs is
    // 0.0.
    auto zero = MakeScalarConstant(input.getBuilder(), 0.0, compute_type);
    auto one = MakeScalarConstant(input.getBuilder(), 1.0, compute_type);
    TT_ASSIGN_OR_RETURN((auto [max_abs_b, zero_b]),
                        ApplyBroadcastIfNeeded(max_abs, zero));
    auto is_zero = mlir::stablehlo::Compare(
        max_abs_b, zero_b, mlir::stablehlo::ComparisonDirection::EQ);
    TT_ASSIGN_OR_RETURN((auto [one_b, max_abs_b2]),
                        ApplyBroadcastIfNeeded(one, max_abs));
    auto safe_max = mlir::stablehlo::Select(is_zero, one_b, max_abs_b2);

    mlir::MlirOp scale = LargeDenomReciprocalScale(safe_max);
    mlir::MlirOp scaled_min = mlir::stablehlo::Mul(min_abs, scale);
    mlir::MlirOp scaled_max = mlir::stablehlo::Mul(safe_max, scale);
    auto ratio = mlir::stablehlo::Div(scaled_min, scaled_max);
    auto ratio_sq = mlir::stablehlo::Mul(ratio, ratio);
    TT_ASSIGN_OR_RETURN((auto [one_b_ratio, ratio_sq_b]),
                        ApplyBroadcastIfNeeded(one, ratio_sq));
    auto sum_sq = mlir::stablehlo::Add(one_b_ratio, ratio_sq_b);
    auto sqrt_sum_sq = mlir::stablehlo::Sqrt(sum_sq);
    auto res = mlir::stablehlo::Mul(max_abs, sqrt_sum_sq);

    // Match IEEE-754 hypot(±inf, y) == +inf even when y is ±inf or NaN.
    mlir::MlirOp pos_inf =
        MakeConstantLike(res, std::numeric_limits<double>::infinity());
    mlir::MlirOp is_inf_x = mlir::stablehlo::Compare(
        abs_x, pos_inf, mlir::stablehlo::ComparisonDirection::EQ);
    mlir::MlirOp is_inf_y = mlir::stablehlo::Compare(
        abs_y, pos_inf, mlir::stablehlo::ComparisonDirection::EQ);
    mlir::MlirOp any_inf = mlir::stablehlo::Or(is_inf_x, is_inf_y);
    res = mlir::stablehlo::Select(any_inf, pos_inf, res);

    // PyTorch returns real result for abs(complex).
    // The output type should be the base float type.
    return mlir::stablehlo::ConvertElementType(res, base_type);
  }

  if (element_type.isF64()) {
    // XLA:TPU's DF64 rewriter lowers `abs` as `select(hi < 0.0f, neg(x), x)`,
    // which leaves `-0.0` with a negative `hi` limb (`-0.0f`). Normalize zero
    // to `+0.0` explicitly so downstream sign-sensitive f64 ops (such as `pow`)
    // see `+0.0`.
    mlir::MlirOp pos_zero = MakeConstantLike(input, 0.0);
    mlir::MlirOp is_zero =
        stablehlo::Compare(input, pos_zero, stablehlo::ComparisonDirection::EQ);
    mlir::MlirOp abs_input = stablehlo::Abs(input);
    return stablehlo::Select(is_zero, pos_zero, abs_input);
  }

  auto res = mlir::stablehlo::Abs(input);

  return res;
}

absl::StatusOr<mlir::MlirOp> BuildCeilShlo(mlir::MlirOp input_op) {
  const mlir::RankedTensorType input_type = GetTensorTypeOrDie(input_op);
  if (input_type.getElementType().isInteger()) {
    return input_op;
  }
  return mlir::stablehlo::Ceil(input_op);
}

absl::StatusOr<mlir::MlirOp> BuildFloorShlo(mlir::MlirOp input_op) {
  const mlir::RankedTensorType input_type = GetTensorTypeOrDie(input_op);
  if (input_type.getElementType().isInteger()) {
    return input_op;
  }
  return mlir::stablehlo::Floor(input_op);
}

absl::StatusOr<mlir::MlirOp> BuildConjPhysicalShlo(mlir::MlirOp input_op) {
  const mlir::RankedTensorType input_type = GetTensorTypeOrDie(input_op);
  TT_ASSIGN_OR_RETURN(c10::ScalarType dtype,
                      ConvertTo<c10::ScalarType>(input_type.getElementType()));
  if (!c10::isComplexType(dtype)) {
    return input_op;
  }
  auto real = mlir::stablehlo::Real(input_op);
  auto imag = mlir::stablehlo::Imag(input_op);
  auto neg_imag = mlir::stablehlo::Neg(imag);
  return mlir::stablehlo::Complex(real, neg_imag);
}

absl::StatusOr<mlir::MlirOp> BuildReciprocalShlo(
    mlir::MlirOp input_op, mlir::ElementType default_mlir_type) {
  TT_ASSIGN_OR_RETURN(mlir::MlirOp converted_input_op,
                      ConvertIfInteger(input_op, default_mlir_type));
  mlir::MlirOp one_scalar = MakeConstantLike(converted_input_op, 1.0);
  mlir::MlirOp result_op = stablehlo::Div(one_scalar, converted_input_op);
  return result_op;
}

absl::StatusOr<mlir::MlirOp> BuildReluShlo(mlir::MlirOp input_op) {
  mlir::MlirOp zero_scalar = MakeConstantLike(input_op, 0.0);
  mlir::MlirOp result_op = stablehlo::Max(input_op, zero_scalar);
  return result_op;
}

absl::StatusOr<mlir::MlirOp> BuildTruncShlo(mlir::MlirOp input_op) {
  const mlir::RankedTensorType input_type = GetTensorTypeOrDie(input_op);

  // For integer inputs, follows the array-api convention of
  // returning a copy of the input tensor.
  if (input_type.getElementType().isInteger()) {
    return input_op;
  }

  // For floating-point division, we floor the absolute value of the result
  // and multiply by the sign of the original result to achieve truncation
  // towards zero.
  auto abs = stablehlo::Abs(input_op);
  auto floor = stablehlo::Floor(abs);
  auto sign = stablehlo::Sign(input_op);
  mlir::MlirOp result_op = stablehlo::Mul(floor, sign);
  return result_op;
}

// TODO(b/442665129): Test the lift_fresh op when torch.compile is ready.
absl::StatusOr<mlir::MlirOp> BuildLiftFreshShlo(mlir::MlirOp input_op) {
  return input_op;
}

absl::StatusOr<mlir::MlirOp> BuildAcosShlo(mlir::MlirOp input_op,
                                           mlir::ElementType out_mlir_type) {
  return BuildUnaryInComputationDtype(input_op, out_mlir_type,
                                      mlir::chlo::Acos);
}

absl::StatusOr<mlir::MlirOp> BuildAcoshShlo(mlir::MlirOp input_op,
                                            mlir::ElementType out_mlir_type) {
  return BuildUnaryInComputationDtype(input_op, out_mlir_type,
                                      mlir::chlo::Acosh);
}

absl::StatusOr<mlir::MlirOp> BuildAsinShlo(mlir::MlirOp input_op,
                                           mlir::ElementType out_mlir_type) {
  return BuildUnaryInComputationDtype(input_op, out_mlir_type,
                                      mlir::chlo::Asin);
}

absl::StatusOr<mlir::MlirOp> BuildAsinhShlo(mlir::MlirOp input_op,
                                            mlir::ElementType out_mlir_type) {
  return BuildUnaryInComputationDtype(input_op, out_mlir_type,
                                      mlir::chlo::Asinh);
}

absl::StatusOr<mlir::MlirOp> BuildAtanhShlo(mlir::MlirOp input_op,
                                            mlir::ElementType out_mlir_type) {
  return BuildUnaryInComputationDtype(input_op, out_mlir_type,
                                      mlir::chlo::Atanh);
}

absl::StatusOr<mlir::MlirOp> BuildLogShlo(mlir::MlirOp input_op,
                                          mlir::ElementType default_dtype) {
  return BuildUnaryInComputationDtype(
      input_op, default_dtype,
      [](mlir::MlirOp& op) { return mlir::stablehlo::Log(op); });
}

absl::StatusOr<mlir::MlirOp> BuildLog1pShlo(mlir::MlirOp input_op,
                                            mlir::ElementType default_dtype) {
  return BuildUnaryInComputationDtype(
      input_op, default_dtype,
      [](mlir::MlirOp& op) { return mlir::stablehlo::Log1p(op); });
}

absl::StatusOr<mlir::MlirOp> BuildTanhShlo(mlir::MlirOp input_op,
                                           mlir::ElementType default_dtype) {
  at::ScalarType default_scalar_type = ConvertTo<at::ScalarType>(default_dtype);
  // Half and BFloat16 inputs are promoted to Float for the actual
  // mathematical computation.
  at::ScalarType computation_scalar_type =
      InferComputationDtype(default_scalar_type);

  TT_ASSIGN_OR_RETURN(mlir::ElementType computation_type,
                      ConvertTo<mlir::ElementType>(computation_scalar_type));

  TT_ASSIGN_OR_RETURN(mlir::MlirOp computation_input_op,
                      ConvertIfInteger(input_op, computation_type));
  TT_ASSIGN_OR_RETURN(computation_input_op,
                      CastIfNeeded(computation_input_op, computation_type));

  mlir::MlirOp result_op;
  if (c10::isComplexType(computation_scalar_type)) {
    result_op = mlir::stablehlo::Tanh(computation_input_op);
  } else {
    mlir::MlirOp two = MakeConstantLike(computation_input_op, 2.0);
    mlir::MlirOp neg_two = MakeConstantLike(computation_input_op, -2.0);
    mlir::MlirOp abs_x = mlir::stablehlo::Abs(computation_input_op);
    mlir::MlirOp neg_two_abs_x = mlir::stablehlo::Mul(neg_two, abs_x);
    mlir::MlirOp expm1_val = mlir::stablehlo::Expm1(neg_two_abs_x);
    mlir::MlirOp num = mlir::stablehlo::Neg(expm1_val);
    mlir::MlirOp denom = mlir::stablehlo::Add(two, expm1_val);
    mlir::MlirOp abs_tanh = mlir::stablehlo::Div(num, denom);
    mlir::MlirOp sign_x = mlir::stablehlo::Sign(computation_input_op);
    result_op = mlir::stablehlo::Mul(sign_x, abs_tanh);
  }

  return CastIfNeeded(result_op, default_dtype);
}

absl::StatusOr<mlir::MlirOp> BuildExp2Shlo(
    mlir::MlirOp input_op, mlir::ElementType default_mlir_type) {
  // Half and BFloat16 inputs are promoted to Float for the actual
  // mathematical computation.
  TT_ASSIGN_OR_RETURN(const mlir::ElementType computation_type,
                      InferComputationDtype(default_mlir_type));

  TT_ASSIGN_OR_RETURN(mlir::MlirOp computation_input_op,
                      ConvertIfInteger(input_op, computation_type));
  TT_ASSIGN_OR_RETURN(computation_input_op,
                      CastIfNeeded(computation_input_op, computation_type));

  mlir::MlirOp ln2 = MakeConstantLike(computation_input_op, std::numbers::ln2);
  mlir::MlirOp mul_op = mlir::stablehlo::Mul(ln2, computation_input_op);
  mlir::MlirOp result_op = mlir::stablehlo::Exp(mul_op);
  return CastIfNeeded(result_op, default_mlir_type);
}

absl::StatusOr<mlir::MlirOp> BuildLog2Shlo(
    mlir::MlirOp input_op, mlir::ElementType default_mlir_type) {
  return LogN(input_op, std::numbers::log2e, default_mlir_type);
}

absl::StatusOr<mlir::MlirOp> BuildLog10Shlo(
    mlir::MlirOp input_op, mlir::ElementType default_mlir_type) {
  return LogN(input_op, std::numbers::log10e, default_mlir_type);
}

absl::StatusOr<mlir::MlirOp> BuildSignShlo(mlir::MlirOp input) {
  // torch.sign on complex tensors is defined as z / |z|, identical to
  // torch.sgn.
  return BuildSgnShlo(input);
}

absl::StatusOr<mlir::MlirOp> BuildSgnShlo(mlir::MlirOp input) {
  const mlir::RankedTensorType input_type = GetTensorTypeOrDie(input);
  mlir::Type element_type = input_type.getElementType();
  TT_ASSIGN_OR_RETURN(c10::ScalarType dtype,
                      ConvertTo<c10::ScalarType>(element_type));

  if (c10::isComplexType(dtype)) {
    // For complex numbers, sgn(z) = z / |z| if z != 0, else 0.
    // stablehlo::Sign can be numerically unstable for small values.
    TT_ASSIGN_OR_RETURN(mlir::MlirOp abs_op, BuildAbsShlo(input));
    // Handle division by zero: if abs_op is 0, we want result to be 0.
    // We can use a small epsilon or just rely on stablehlo::Div behavior if
    // it's defined. Actually, PyTorch's sgn(0) is 0. stablehlo::Div(0, 0) is
    // usually 0 or NaN depending on implementation. To be safe and match Sign
    // behavior, we can use a mask.
    mlir::MlirOp zero_complex = MakeConstantLike(input, 0.0);
    mlir::MlirOp zero_real = MakeConstantLike(abs_op, 0.0);
    mlir::MlirOp is_zero = mlir::stablehlo::Compare(
        abs_op, zero_real, mlir::stablehlo::ComparisonDirection::EQ);

    // We use a safe divisor to avoid NaN.
    mlir::MlirOp one_real = MakeConstantLike(abs_op, 1.0);
    mlir::MlirOp safe_abs = mlir::stablehlo::Select(is_zero, one_real, abs_op);

    // Divide real and imaginary components directly by real `safe_abs` so
    // complex division does not overflow `|z|^2` for large finite magnitudes.
    // Scale numerator and denominator by an exact power of 2 when `safe_abs`
    // is large so TPU reciprocal-based division does not flush `1 / safe_abs`
    // to zero.
    mlir::MlirOp real_in = mlir::stablehlo::Real(input);
    mlir::MlirOp imag_in = mlir::stablehlo::Imag(input);
    mlir::MlirOp scale = LargeDenomReciprocalScale(safe_abs);
    mlir::MlirOp scaled_real = mlir::stablehlo::Mul(real_in, scale);
    mlir::MlirOp scaled_imag = mlir::stablehlo::Mul(imag_in, scale);
    mlir::MlirOp scaled_abs = mlir::stablehlo::Mul(safe_abs, scale);
    mlir::MlirOp real_part = mlir::stablehlo::Div(scaled_real, scaled_abs);
    mlir::MlirOp imag_part = mlir::stablehlo::Div(scaled_imag, scaled_abs);
    mlir::MlirOp div_res = mlir::stablehlo::Complex(real_part, imag_part);

    return mlir::stablehlo::Select(is_zero, zero_complex, div_res);
  }

  // mlir::stablehlo::Sign requires non-boolean signless integer type.
  auto compute_type = element_type;

  if (element_type.isUnsignedInteger()) {
    // Convert to signless if unsigned.
    compute_type = mlir::IntegerType::get(&input.getContext(),
                                          element_type.getIntOrFloatBitWidth(),
                                          mlir::IntegerType::Signless);
  } else if (element_type.isInteger(1)) {
    // Convert to i8 if boolean.
    compute_type = mlir::IntegerType::get(&input.getContext(), 8,
                                          mlir::IntegerType::Signless);
  }
  if (compute_type != element_type) {
    input = mlir::stablehlo::ConvertElementType(input, compute_type);
    auto output = mlir::stablehlo::Sign(input);
    return mlir::stablehlo::ConvertElementType(output, element_type);
  }
  return mlir::stablehlo::Sign(input);
}

absl::StatusOr<mlir::MlirOp> BuildErfcForTargetDtypeShlo(
    mlir::MlirOp input_op, const mlir::ElementType target_dtype) {
  static constexpr std::array<float, 7> kErfcBf16Coeffs = {
      0x1.20f88ap-1f, 0x1.1e4d82p0f,  0x1.1470f4p1f, 0x1.208a6p0f,
      0x1.5d5cccp3f,  -0x1.48ea3ep4f, 0x1.3ecb4cp3f,
  };
  static constexpr std::array<float, 5> kErfcF16Coeffs = {
      0x1.1bd04p-1f, 0x1.53a09ep0f,  0x1.b86166p-2f,
      0x1.107e72p3f, -0x1.8eef68p2f,
  };

  if (target_dtype == mlir::ElementType::BF16) {
    return BuildErfcMinimaxF32(input_op, kErfcBf16Coeffs);
  }
  if (target_dtype == mlir::ElementType::F16) {
    return BuildErfcMinimaxF32(input_op, kErfcF16Coeffs);
  }
  return mlir::chlo::Erfc(input_op);
}

absl::StatusOr<mlir::MlirOp> BuildErfcShlo(mlir::MlirOp input,
                                           mlir::ElementType out_mlir_type) {
  // ForeachUnaryOp passes computation dtype (f32) as `out_mlir_type` when
  // `cast_inputs=false`, so preserve the original bf16/f16 target dtype from
  // `input`.
  mlir::ElementType target_dtype = out_mlir_type;
  if (target_dtype != mlir::ElementType::BF16 &&
      target_dtype != mlir::ElementType::F16) {
    TT_ASSIGN_OR_RETURN(target_dtype,
                        ConvertTo<mlir::ElementType>(
                            GetTensorTypeOrDie(input).getElementType()));
  }
  TT_ASSIGN_OR_RETURN(mlir::MlirOp op, ConvertIfInteger(input, out_mlir_type));
  if (target_dtype != mlir::ElementType::BF16 &&
      target_dtype != mlir::ElementType::F16) {
    return mlir::chlo::Erfc(op);
  }
  TT_ASSIGN_OR_RETURN(const mlir::ElementType computation_type,
                      InferComputationDtype(target_dtype));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp computation_op,
                      CastIfNeeded(op, computation_type));
  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp result_op,
      BuildErfcForTargetDtypeShlo(computation_op, target_dtype));
  return CastIfNeeded(result_op, out_mlir_type);
}

absl::StatusOr<mlir::MlirOp> BuildFracShlo(mlir::MlirOp input) {
  // PyTorch defines frac(x) = x - trunc(x)
  TT_ASSIGN_OR_RETURN(mlir::MlirOp trunc_val, BuildTruncShlo(input));
  return mlir::stablehlo::Subtract(input, trunc_val);
}

}  // namespace torch_tpu
