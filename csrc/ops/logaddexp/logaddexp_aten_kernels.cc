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

#include "csrc/ops/logaddexp/logaddexp_aten_kernels.h"

#include <limits>
#include <numbers>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/TensorBody.h"
#include "ATen/ops/result_type.h"
#include "absl/status/statusor.h"
#include "c10/core/ScalarType.h"
#include "csrc/common/aten_utils.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/to_string.h"
#include "csrc/ops/binary_aten_kernels.h"
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {
namespace {

// Complex exp(+inf + i * imag), matching ATen CUDA's _fast_build_exp_inf.
mlir::MlirOp BuildComplexExpInfShlo(mlir::MlirOp imag) {
  mlir::MlirOp zero = MakeConstantLike(imag, 0.0);
  mlir::MlirOp inf =
      MakeConstantLike(imag, std::numeric_limits<double>::infinity());
  mlir::MlirOp nan =
      MakeConstantLike(imag, std::numeric_limits<double>::quiet_NaN());

  mlir::MlirOp imag_finite = mlir::stablehlo::IsFinite(imag);
  mlir::MlirOp safe_imag = mlir::stablehlo::Select(imag_finite, imag, zero);
  mlir::MlirOp cos_im = mlir::stablehlo::Cosine(safe_imag);
  mlir::MlirOp sin_im = mlir::stablehlo::Sine(safe_imag);
  mlir::MlirOp cos_is_zero = mlir::stablehlo::Compare(
      cos_im, zero, mlir::stablehlo::ComparisonDirection::EQ);
  mlir::MlirOp sin_is_zero = mlir::stablehlo::Compare(
      sin_im, zero, mlir::stablehlo::ComparisonDirection::EQ);
  mlir::MlirOp inf_cos = mlir::stablehlo::Mul(inf, cos_im);
  mlir::MlirOp inf_sin = mlir::stablehlo::Mul(inf, sin_im);
  mlir::MlirOp exp_re_fin = mlir::stablehlo::Select(cos_is_zero, zero, inf_cos);
  mlir::MlirOp exp_im_fin = mlir::stablehlo::Select(sin_is_zero, zero, inf_sin);
  mlir::MlirOp exp_re = mlir::stablehlo::Select(imag_finite, exp_re_fin, inf);
  mlir::MlirOp exp_im = mlir::stablehlo::Select(imag_finite, exp_im_fin, nan);
  return mlir::stablehlo::Complex(exp_re, exp_im);
}

// Complex logaddexp matching ATen CUDA/CPU: order operands by real part,
// propagate any NaN component to (NaN, NaN), and handle same-sign real
// infinities explicitly to avoid inf - inf = NaN.
mlir::MlirOp BuildComplexLogaddexpShlo(mlir::MlirOp self, mlir::MlirOp other) {
  mlir::MlirOp xr = mlir::stablehlo::Real(self);
  mlir::MlirOp xi = mlir::stablehlo::Imag(self);
  mlir::MlirOp yr = mlir::stablehlo::Real(other);
  mlir::MlirOp yi = mlir::stablehlo::Imag(other);

  mlir::MlirOp xr_nan = mlir::stablehlo::Compare(
      xr, xr, mlir::stablehlo::ComparisonDirection::NE);
  mlir::MlirOp xi_nan = mlir::stablehlo::Compare(
      xi, xi, mlir::stablehlo::ComparisonDirection::NE);
  mlir::MlirOp yr_nan = mlir::stablehlo::Compare(
      yr, yr, mlir::stablehlo::ComparisonDirection::NE);
  mlir::MlirOp yi_nan = mlir::stablehlo::Compare(
      yi, yi, mlir::stablehlo::ComparisonDirection::NE);
  mlir::MlirOp x_nan = mlir::stablehlo::Or(xr_nan, xi_nan);
  mlir::MlirOp y_nan = mlir::stablehlo::Or(yr_nan, yi_nan);
  mlir::MlirOp any_nan = mlir::stablehlo::Or(x_nan, y_nan);

  mlir::MlirOp xr_lt_yr = mlir::stablehlo::Compare(
      xr, yr, mlir::stablehlo::ComparisonDirection::LT);
  mlir::MlirOp min_r = mlir::stablehlo::Select(xr_lt_yr, xr, yr);
  mlir::MlirOp min_i = mlir::stablehlo::Select(xr_lt_yr, xi, yi);
  mlir::MlirOp max_r = mlir::stablehlo::Select(xr_lt_yr, yr, xr);
  mlir::MlirOp max_i = mlir::stablehlo::Select(xr_lt_yr, yi, xi);
  mlir::MlirOp min_val = mlir::stablehlo::Complex(min_r, min_i);
  mlir::MlirOp max_val = mlir::stablehlo::Complex(max_r, max_i);

  mlir::MlirOp zero = MakeConstantLike(xr, 0.0);
  mlir::MlirOp inf =
      MakeConstantLike(xr, std::numeric_limits<double>::infinity());
  mlir::MlirOp nan =
      MakeConstantLike(xr, std::numeric_limits<double>::quiet_NaN());
  mlir::MlirOp complex_zero = mlir::stablehlo::Complex(zero, zero);
  mlir::MlirOp complex_nan = mlir::stablehlo::Complex(nan, nan);

  // General case: log1p(exp(min - max)) + max. When diff_r is non-finite (and
  // not the same-sign infinity case below), diff_r == -inf so exp -> (0, 0).
  mlir::MlirOp diff_r = mlir::stablehlo::Subtract(min_r, max_r);
  mlir::MlirOp diff_i = mlir::stablehlo::Subtract(min_i, max_i);
  mlir::MlirOp diff_r_finite = mlir::stablehlo::IsFinite(diff_r);
  mlir::MlirOp safe_diff_r =
      mlir::stablehlo::Select(diff_r_finite, diff_r, zero);
  mlir::MlirOp exp_abs = mlir::stablehlo::Exp(safe_diff_r);
  mlir::MlirOp cos_di = mlir::stablehlo::Cosine(diff_i);
  mlir::MlirOp sin_di = mlir::stablehlo::Sine(diff_i);
  mlir::MlirOp exp_re = mlir::stablehlo::Mul(exp_abs, cos_di);
  mlir::MlirOp exp_im = mlir::stablehlo::Mul(exp_abs, sin_di);
  mlir::MlirOp exp_fin = mlir::stablehlo::Complex(exp_re, exp_im);
  mlir::MlirOp exp_minmax =
      mlir::stablehlo::Select(diff_r_finite, exp_fin, complex_zero);
  mlir::MlirOp log1p_exp = mlir::stablehlo::Log1p(exp_minmax);
  mlir::MlirOp general_res = mlir::stablehlo::Add(log1p_exp, max_val);

  // Same-sign real infinity: both -inf -> min_val; both +inf ->
  // log(exp_inf(min) + exp_inf(max)), matching ATen CPU/CUDA. Compute real and
  // imag directly from exp_inf_sum (whose components are in {0, +-inf, NaN}
  // and not both 0) instead of complex Log1p, avoiding NaN-propagating
  // maximum(inf, NaN) and f64 DF64 threshold overflow in complex Log1p.
  mlir::MlirOp min_r_finite = mlir::stablehlo::IsFinite(min_r);
  mlir::MlirOp min_r_nonfinite = mlir::stablehlo::Not(min_r_finite);
  mlir::MlirOp min_eq_max_r = mlir::stablehlo::Compare(
      min_r, max_r, mlir::stablehlo::ComparisonDirection::EQ);
  mlir::MlirOp same_inf_r = mlir::stablehlo::And(min_r_nonfinite, min_eq_max_r);
  mlir::MlirOp min_r_neg = mlir::stablehlo::Compare(
      min_r, zero, mlir::stablehlo::ComparisonDirection::LT);

  mlir::MlirOp exp_min_inf = BuildComplexExpInfShlo(min_i);
  mlir::MlirOp exp_max_inf = BuildComplexExpInfShlo(max_i);
  mlir::MlirOp exp_inf_sum = mlir::stablehlo::Add(exp_min_inf, exp_max_inf);
  mlir::MlirOp sum_re = mlir::stablehlo::Real(exp_inf_sum);
  mlir::MlirOp sum_im = mlir::stablehlo::Imag(exp_inf_sum);
  mlir::MlirOp abs_sum_re = mlir::stablehlo::Abs(sum_re);
  mlir::MlirOp abs_sum_im = mlir::stablehlo::Abs(sum_im);
  mlir::MlirOp sum_re_inf = mlir::stablehlo::Compare(
      abs_sum_re, inf, mlir::stablehlo::ComparisonDirection::EQ);
  mlir::MlirOp sum_im_inf = mlir::stablehlo::Compare(
      abs_sum_im, inf, mlir::stablehlo::ComparisonDirection::EQ);
  mlir::MlirOp any_sum_inf = mlir::stablehlo::Or(sum_re_inf, sum_im_inf);
  mlir::MlirOp pos_inf_re = mlir::stablehlo::Select(any_sum_inf, inf, nan);
  mlir::MlirOp pos_inf_im = mlir::stablehlo::Atan2(sum_im, sum_re);
  mlir::MlirOp pos_inf_res = mlir::stablehlo::Complex(pos_inf_re, pos_inf_im);
  mlir::MlirOp same_inf_res =
      mlir::stablehlo::Select(min_r_neg, min_val, pos_inf_res);

  mlir::MlirOp non_nan_res =
      mlir::stablehlo::Select(same_inf_r, same_inf_res, general_res);
  return mlir::stablehlo::Select(any_nan, complex_nan, non_nan_res);
}

enum class LogBase { kE, kTwo };

// log(exp(a) + exp(b)) = max(a, b) + log1p(exp(-|a - b|)), and in base 2
// log2(2^a + 2^b) = max(a, b) + log1p(2^-|a - b|) / ln(2). This matches the
// ATen CPU and CUDA kernels, which also special-case a == b == +-inf: the
// formula would give inf - inf = NaN there, and ATen returns that infinity.
absl::StatusOr<mlir::MlirOp> BuildLogaddexpShlo(mlir::MlirOp self,
                                                mlir::MlirOp other,
                                                const LogBase base) {
  const mlir::ElementType input_dtype = GetElementTypeOrDie(self);
  TT_ASSIGN_OR_RETURN(const mlir::ElementType computation_dtype,
                      InferComputationDtype(input_dtype));
  TT_ASSIGN_OR_RETURN((auto [self_bcst, other_bcst]),
                      ApplyBroadcastIfNeeded(self, other));
  // Compute in the op-math dtype, as ATen does with `opmath_t`, so that
  // bfloat16 and float16 inputs are not rounded between steps.
  mlir::MlirOp self_ =
      mlir::stablehlo::ConvertElementType(self_bcst, computation_dtype);
  mlir::MlirOp other_ =
      mlir::stablehlo::ConvertElementType(other_bcst, computation_dtype);

  // Only base e reaches here with complex inputs: AtenLogaddexp2Out rejects
  // them, as ATen does.
  if (IsComplexType(GetTensorTypeOrDie(self_))) {
    mlir::MlirOp complex_res = BuildComplexLogaddexpShlo(self_, other_);
    return mlir::stablehlo::ConvertElementType(complex_res, input_dtype);
  }

  // The stablehlo builders take MlirOp& and reject temporaries.
  mlir::MlirOp max = mlir::stablehlo::Max(self_, other_);
  mlir::MlirOp diff = mlir::stablehlo::Subtract(self_, other_);
  mlir::MlirOp abs_diff = mlir::stablehlo::Abs(diff);
  mlir::MlirOp neg_abs_diff = mlir::stablehlo::Neg(abs_diff);
  if (base == LogBase::kTwo) {
    // 2^x = exp(x * ln(2)).
    mlir::MlirOp ln2 = MakeConstantLike(self_, std::numbers::ln2);
    neg_abs_diff = mlir::stablehlo::Mul(neg_abs_diff, ln2);
  }
  mlir::MlirOp exp_neg_abs_diff = mlir::stablehlo::Exp(neg_abs_diff);
  mlir::MlirOp log1p = mlir::stablehlo::Log1p(exp_neg_abs_diff);
  if (base == LogBase::kTwo) {
    mlir::MlirOp inv_ln2 = MakeConstantLike(self_, 1.0 / std::numbers::ln2);
    log1p = mlir::stablehlo::Mul(log1p, inv_ln2);
  }
  mlir::MlirOp result = mlir::stablehlo::Add(max, log1p);

  mlir::MlirOp diff_is_nan = mlir::stablehlo::Compare(
      diff, diff, mlir::stablehlo::ComparisonDirection::NE);
  mlir::MlirOp sum = mlir::stablehlo::Add(self_, other_);
  mlir::MlirOp selected = mlir::stablehlo::Select(diff_is_nan, sum, result);
  return mlir::stablehlo::ConvertElementType(selected, input_dtype);
}

}  // namespace

at::Tensor& AtenLogaddexpOut(const at::Tensor& self, const at::Tensor& other,
                             at::Tensor& out) {
  TT_KERNEL(OpName::kLogaddexpOut, _, (self, other, out), {
    const at::ScalarType result_type = at::result_type(self, other);
    TT_CHECK_THROW(
        c10::isFloatingType(result_type) || c10::isComplexType(result_type),
        error::kPythonNotImplementedError)
        << "not implemented for " << ToString(result_type);
    TT_THROW_IF_ERROR(
        BinaryOpOut(self, other, out,
                    [](mlir::MlirOp self_op, mlir::MlirOp other_op) {
                      return BuildLogaddexpShlo(self_op, other_op, LogBase::kE);
                    },
                    {.op_param_cache_keys = OpParamCacheKeys::Empty()}));
    return out;
  });
}

at::Tensor& AtenLogaddexp2Out(const at::Tensor& self, const at::Tensor& other,
                              at::Tensor& out) {
  TT_KERNEL(OpName::kLogaddexp2Out, _, (self, other, out), {
    // ATen implements logaddexp2 only for floating-point dtypes, and a
    // complex `out` makes it compute in that complex dtype.
    const at::ScalarType compute_type = c10::isComplexType(out.scalar_type())
                                            ? out.scalar_type()
                                            : at::result_type(self, other);
    TT_CHECK_THROW(c10::isFloatingType(compute_type),
                   error::kPythonNotImplementedError)
        << "not implemented for " << ToString(compute_type);
    TT_THROW_IF_ERROR(BinaryOpOut(
        self, other, out,
        [](mlir::MlirOp self_op, mlir::MlirOp other_op) {
          return BuildLogaddexpShlo(self_op, other_op, LogBase::kTwo);
        },
        {.op_param_cache_keys = OpParamCacheKeys::Empty()}));
    return out;
  });
}

}  // namespace torch_tpu
