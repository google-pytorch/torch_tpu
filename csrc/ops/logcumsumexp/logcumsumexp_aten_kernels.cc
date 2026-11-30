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

#include "csrc/ops/logcumsumexp/logcumsumexp_aten_kernels.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <utility>

#include "ATen/core/TensorBody.h"
#include "absl/functional/bind_front.h"
#include "absl/status/statusor.h"
#include "csrc/common/aten_utils.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/to_string.h"
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/scan_builder.h"
#include "csrc/ops/unary_aten_kernels.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Casting.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "stablehlo/dialect/ChloOps.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"

namespace torch_tpu {
namespace {

// Associative scan combiner for logcumsumexp: a numerically stable logaddexp.
// logaddexp(a, b) = m + log(exp(a - m) + exp(b - m)) with m = max(a, b). When m
// is non-finite (both operands are -inf, or an input is +/-inf) the closed form
// degenerates to m, matching torch.logaddexp.
absl::StatusOr<ScanBodyResults> LogaddexpScanBody(mlir::OpBuilder& op_builder,
                                                  mlir::Location loc,
                                                  mlir::ValueRange input_slices,
                                                  mlir::Value /*index*/,
                                                  mlir::ValueRange carries) {
  const mlir::Value a = input_slices[0];
  const mlir::Value b = carries[0];
  const mlir::Value m =
      mlir::stablehlo::MaxOp::create(op_builder, loc, a, b).getResult();
  const mlir::Value exp_a =
      mlir::stablehlo::ExpOp::create(
          op_builder, loc,
          mlir::stablehlo::SubtractOp::create(op_builder, loc, a, m)
              .getResult())
          .getResult();
  const mlir::Value exp_b =
      mlir::stablehlo::ExpOp::create(
          op_builder, loc,
          mlir::stablehlo::SubtractOp::create(op_builder, loc, b, m)
              .getResult())
          .getResult();
  const mlir::Value log_sum =
      mlir::stablehlo::LogOp::create(
          op_builder, loc,
          mlir::stablehlo::AddOp::create(op_builder, loc, exp_a, exp_b)
              .getResult())
          .getResult();
  const mlir::Value safe =
      mlir::stablehlo::AddOp::create(op_builder, loc, m, log_sum).getResult();
  const mlir::Value finite =
      mlir::stablehlo::IsFiniteOp::create(op_builder, loc, m).getResult();
  llvm::SmallVector<mlir::Value> out = {
      mlir::stablehlo::SelectOp::create(op_builder, loc, finite, safe, m)
          .getResult()};
  // The per-position output is the running logsumexp carry.
  return ScanBodyResults{out, out};
}

[[nodiscard]] mlir::Value MakeRealConstantLike(mlir::OpBuilder& op_builder,
                                               mlir::Location loc,
                                               mlir::Value real_val,
                                               const llvm::APFloat& value) {
  const auto real_type = llvm::cast<mlir::RankedTensorType>(real_val.getType());
  const mlir::FloatAttr attr =
      mlir::FloatAttr::get(real_type.getElementType(), value);
  if (real_type.hasStaticShape()) {
    return mlir::stablehlo::ConstantOp::create(
               op_builder, loc, mlir::DenseElementsAttr::get(real_type, attr))
        .getResult();
  }
  return mlir::chlo::ConstantLikeOp::create(op_builder, loc, attr, real_val)
      .getResult();
}

// Associative scan combiner for complex logcumsumexp, matching PyTorch's CUDA
// _log_add_exp_helper (LogcumsumexpKernel.cu):
//   - Infectious NaNs: if any real or imaginary component is NaN, returns
//     (NaN, NaN).
//   - Orders operands by real part (matching _logcumsumexp_minmax(a, b):
//     min = (real(a) < real(b)) ? a : b, max = (real(a) >= real(b)) ? a : b).
//   - When both real parts are equal and non-finite:
//       * both -inf: returns 'min_val' (avoids (-inf) - (-inf) = NaN, matching
//         CPU/CUDA).
//       * both +inf: returns log(exp(min_val) + exp(max_val)).
//   - Otherwise: returns log1p(exp(min_val - max_val)) + max_val.
absl::StatusOr<ScanBodyResults> ComplexLogaddexpScanBody(
    mlir::OpBuilder& op_builder, mlir::Location loc,
    mlir::ValueRange input_slices, mlir::Value /*index*/,
    mlir::ValueRange carries) {
  const mlir::Value a = input_slices[0];
  const mlir::Value b = carries[0];

  const mlir::Value a_real =
      mlir::stablehlo::RealOp::create(op_builder, loc, a).getResult();
  const mlir::Value a_imag =
      mlir::stablehlo::ImagOp::create(op_builder, loc, a).getResult();
  const mlir::Value b_real =
      mlir::stablehlo::RealOp::create(op_builder, loc, b).getResult();
  const mlir::Value b_imag =
      mlir::stablehlo::ImagOp::create(op_builder, loc, b).getResult();

  const auto real_elem_type = llvm::cast<mlir::FloatType>(
      llvm::cast<mlir::RankedTensorType>(a_real.getType()).getElementType());
  const llvm::fltSemantics& semantics = real_elem_type.getFloatSemantics();

  const auto is_nan = [&op_builder, loc](mlir::Value v) {
    return mlir::stablehlo::CompareOp::create(
               op_builder, loc, v, v, mlir::stablehlo::ComparisonDirection::NE)
        .getResult();
  };
  const mlir::Value a_nan = mlir::stablehlo::OrOp::create(
                                op_builder, loc, is_nan(a_real), is_nan(a_imag))
                                .getResult();
  const mlir::Value b_nan = mlir::stablehlo::OrOp::create(
                                op_builder, loc, is_nan(b_real), is_nan(b_imag))
                                .getResult();
  const mlir::Value any_nan =
      mlir::stablehlo::OrOp::create(op_builder, loc, a_nan, b_nan).getResult();

  const mlir::Value b_gt_a = mlir::stablehlo::CompareOp::create(
                                 op_builder, loc, b_real, a_real,
                                 mlir::stablehlo::ComparisonDirection::GT)
                                 .getResult();
  const mlir::Value max_val =
      mlir::stablehlo::SelectOp::create(op_builder, loc, b_gt_a, b, a)
          .getResult();
  const mlir::Value min_val =
      mlir::stablehlo::SelectOp::create(op_builder, loc, b_gt_a, a, b)
          .getResult();
  const mlir::Value max_real =
      mlir::stablehlo::SelectOp::create(op_builder, loc, b_gt_a, b_real, a_real)
          .getResult();
  const mlir::Value min_real =
      mlir::stablehlo::SelectOp::create(op_builder, loc, b_gt_a, a_real, b_real)
          .getResult();

  const mlir::Value diff =
      mlir::stablehlo::SubtractOp::create(op_builder, loc, min_val, max_val)
          .getResult();
  const mlir::Value exp_diff =
      mlir::stablehlo::ExpOp::create(op_builder, loc, diff).getResult();
  const mlir::Value log1p_exp =
      mlir::stablehlo::Log1pOp::create(op_builder, loc, exp_diff).getResult();
  const mlir::Value normal_result =
      mlir::stablehlo::AddOp::create(op_builder, loc, log1p_exp, max_val)
          .getResult();

  const mlir::Value min_real_finite =
      mlir::stablehlo::IsFiniteOp::create(op_builder, loc, min_real)
          .getResult();
  const mlir::Value min_real_not_finite =
      mlir::stablehlo::NotOp::create(op_builder, loc, min_real_finite)
          .getResult();
  const mlir::Value same_real = mlir::stablehlo::CompareOp::create(
                                    op_builder, loc, min_real, max_real,
                                    mlir::stablehlo::ComparisonDirection::EQ)
                                    .getResult();
  const mlir::Value both_nonfinite_eq =
      mlir::stablehlo::AndOp::create(op_builder, loc, min_real_not_finite,
                                     same_real)
          .getResult();

  const mlir::Value zero_real = MakeRealConstantLike(
      op_builder, loc, a_real, llvm::APFloat::getZero(semantics));
  const mlir::Value is_neg_inf = mlir::stablehlo::CompareOp::create(
                                     op_builder, loc, min_real, zero_real,
                                     mlir::stablehlo::ComparisonDirection::LT)
                                     .getResult();

  const mlir::Value exp_min =
      mlir::stablehlo::ExpOp::create(op_builder, loc, min_val).getResult();
  const mlir::Value exp_max =
      mlir::stablehlo::ExpOp::create(op_builder, loc, max_val).getResult();
  const mlir::Value pos_inf_result =
      mlir::stablehlo::LogOp::create(
          op_builder, loc,
          mlir::stablehlo::AddOp::create(op_builder, loc, exp_min, exp_max)
              .getResult())
          .getResult();

  const mlir::Value both_inf_result =
      mlir::stablehlo::SelectOp::create(op_builder, loc, is_neg_inf, min_val,
                                        pos_inf_result)
          .getResult();
  const mlir::Value non_nan_result =
      mlir::stablehlo::SelectOp::create(op_builder, loc, both_nonfinite_eq,
                                        both_inf_result, normal_result)
          .getResult();

  const mlir::Value nan_real = MakeRealConstantLike(
      op_builder, loc, a_real, llvm::APFloat::getQNaN(semantics));
  const mlir::Value nan_complex =
      mlir::stablehlo::ComplexOp::create(op_builder, loc, nan_real, nan_real)
          .getResult();
  llvm::SmallVector<mlir::Value> out = {
      mlir::stablehlo::SelectOp::create(op_builder, loc, any_nan, nan_complex,
                                        non_nan_result)
          .getResult()};
  // The per-position output is the running logsumexp carry.
  return ScanBodyResults{out, out};
}

// Lowers logcumsumexp along 'normalized_dim' using an associative chlo.ScanOp
// (native scan emitter) for real types and a StableHLO while-loop scan for
// complex types. The combiner is a numerically stable logaddexp and the scan
// identity is -inf (or (-inf, 0.0) for complex types).
absl::StatusOr<mlir::MlirOp> BuildLogcumsumexpShlo(
    const int64_t normalized_dim,
    const std::optional<mlir::ElementType> out_dtype, mlir::MlirOp input) {
  const mlir::RankedTensorType input_type = GetTensorTypeOrDie(input);
  const mlir::ElementType input_elem_type = GetElementTypeOrDie(input);
  const mlir::ElementType target_element_type =
      out_dtype.value_or(input_elem_type);

  // logcumsumexp of a 0-dim (scalar) tensor or a 0-element empty tensor is the
  // tensor itself. Return the input directly so the lowering stays pure SHLO;
  // routing the scalar case through an aten clone/copy would trip the
  // composite-op check for this non-whitelisted op.
  if (input_type.getRank() == 0 ||
      llvm::is_contained(input_type.getShape(), 0)) {
    return ComplexSafeConvertElementType(input, target_element_type);
  }

  TT_ASSIGN_OR_RETURN(const mlir::ElementType compute_dtype,
                      InferComputationDtype(target_element_type));
  TT_ASSIGN_OR_RETURN(input,
                      ComplexSafeConvertElementType(input, compute_dtype));

  mlir::MlirBuilder& builder = input.getBuilder();
  const bool is_complex =
      llvm::isa<mlir::ComplexType>(GetTensorTypeOrDie(input).getElementType());

  // The identity of logaddexp is -inf (or (-inf, 0.0) for complex types).
  TT_ASSIGN_OR_RETURN(
      const mlir::MlirOp carry_init,
      CreateRankReducedConstantLike(input, normalized_dim,
                                    -std::numeric_limits<double>::infinity()));

  // Associative scan -> chlo.ScanOp (native scan emitter) for real types.
  // Complex types use the WhileOp scan path so StablehloComplexMathExpanderPass
  // can expand complex exp/log1p/log cleanly before
  // SinkConstantsToControlFlowPass (mhlo.ScanOp is IsolatedFromAbove and hits a
  // region-isolation error when ComplexMathExpander inserts constants).
  MultiInputScanBodyBuilder scan_body =
      is_complex ? MultiInputScanBodyBuilder(ComplexLogaddexpScanBody)
                 : MultiInputScanBodyBuilder(LogaddexpScanBody);
  TT_ASSIGN_OR_RETURN(
      const DynamicMlirOpResults results,
      BuildScanShlo(
          builder, {input}, normalized_dim, /*num_scan_inputs=*/1,
          /*carry_inits=*/{carry_init}, /*output_inits=*/{input},
          std::move(scan_body),
          ScanOptions{.should_squeeze = true, .is_associative = !is_complex}));
  return CastIfNeeded(results[/*num_carries=*/1], target_element_type);
}

}  // namespace

at::Tensor AtenLogcumsumexp(const at::Tensor& self, const int64_t dim) {
  TT_KERNEL(OpName::kLogcumsumexp, param_keys, (self, dim), {
    if (self.dim() > 0 && self.numel() > 0) {
      TT_CHECK_THROW(self.is_floating_point() || self.is_complex(),
                     error::kInvalidArgument)
          << "expected the input dtype to be floating point or complex, got "
          << ToString(self.scalar_type());
    }

    TT_ASSIGN_OR_THROW(const int64_t normalized_dim,
                       SafeWrapDim(dim, self.dim()));

    TT_ASSIGN_OR_THROW(
        at::Tensor result,
        UnaryOp(self,
                absl::bind_front(BuildLogcumsumexpShlo, normalized_dim,
                                 /*out_dtype=*/std::nullopt),
                {.op_param_cache_keys = std::move(param_keys)}));
    return result;
  });
}

at::Tensor& AtenLogcumsumexpOut(const at::Tensor& self, const int64_t dim,
                                at::Tensor& out) {
  TT_KERNEL(OpName::kLogcumsumexpOut, param_keys, (self, dim, out), {
    if (self.dim() > 0 && self.numel() > 0) {
      TT_CHECK_THROW(self.is_floating_point() || self.is_complex(),
                     error::kInvalidArgument)
          << "expected the input dtype to be floating point or complex, got "
          << ToString(self.scalar_type());
    }

    TT_ASSIGN_OR_THROW(const int64_t normalized_dim,
                       SafeWrapDim(dim, self.dim()));
    TT_ASSIGN_OR_THROW(const mlir::ElementType out_mlir_type,
                       ConvertTo<mlir::ElementType>(out.scalar_type()));

    TT_THROW_IF_ERROR(UnaryOpOut(
        self, out,
        absl::bind_front(BuildLogcumsumexpShlo, normalized_dim, out_mlir_type),
        {.op_param_cache_keys = std::move(param_keys)}));
    return out;
  });
}

}  // namespace torch_tpu
