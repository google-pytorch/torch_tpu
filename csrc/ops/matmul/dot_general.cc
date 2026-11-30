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

// ANY_OP_IMPL_FILENAME_OK=Shared matmul StableHLO builder library.

#include "csrc/ops/matmul/dot_general.h"

#include <cstdint>
#include <optional>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/common/error_utils.h"
#include "csrc/ops/matmul/dot_bounds.h"
#include "csrc/ops/matmul/dot_precision.h"
#include "csrc/ops/op_builder_utils.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"

namespace torch_tpu {
namespace {

namespace stablehlo = mlir::stablehlo;

// Emits a single `stablehlo.dot_general` op without re-running dimension
// validation or type-specific decomposition, applying the rank-0
// bounded-dynamic workaround and optional `DotAlgorithmAttr`.
absl::StatusOr<mlir::MlirOp> EmitRawDotGeneral(
    mlir::MlirOp lhs, mlir::MlirOp rhs, absl::Span<const int64_t> lhs_batching,
    absl::Span<const int64_t> rhs_batching,
    absl::Span<const int64_t> lhs_contracting,
    absl::Span<const int64_t> rhs_contracting,
    const MatmulPrecisionPair precision,
    const std::optional<mlir::ElementType> preferred_element_type,
    const std::optional<stablehlo::DotAlgorithmAttr> algorithm) {
  const mlir::RankedTensorType lhs_type = GetTensorTypeOrDie(lhs);
  const mlir::RankedTensorType rhs_type = GetTensorTypeOrDie(rhs);
  const int64_t out_rank = lhs_type.getRank() + rhs_type.getRank() -
                           static_cast<int64_t>(lhs_batching.size()) -
                           2 * static_cast<int64_t>(lhs_contracting.size());
  const bool squeeze_scalar_out =
      out_rank == 0 &&
      (lhs_type.getNumDynamicDims() > 0 || rhs_type.getNumDynamicDims() > 0);
  if (squeeze_scalar_out) {
    // Work around StableHLO `inferDotGeneralOp` bug where a 0-D output from
    // bounded-dynamic inputs retains non-empty `TypeExtensionsAttr` bounds.
    TT_ASSIGN_OR_RETURN(lhs, Unsqueeze(lhs, -1));
  }
  mlir::MLIRContext& ctx = lhs.getContext();
  const auto dot_dimension_numbers = stablehlo::DotDimensionNumbersAttr::get(
      &ctx, AsArrayRef(lhs_batching), AsArrayRef(rhs_batching),
      AsArrayRef(lhs_contracting), AsArrayRef(rhs_contracting));
  const mlir::ArrayAttr precision_config =
      MakeDotPrecisionConfig(ctx, precision);
  mlir::MlirOp result =
      stablehlo::DotGeneral(lhs, rhs, dot_dimension_numbers, precision_config,
                            preferred_element_type);
  if (algorithm.has_value()) {
    auto dot_op = result.getValue().getDefiningOp<stablehlo::DotGeneralOp>();
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=DotGeneral always emits DotGeneralOp.
        dot_op != nullptr, error::kInternal)
        << "stablehlo.dot_general builder returned an unexpected defining op";
    dot_op.setAlgorithmAttr(*algorithm);
  }
  if (squeeze_scalar_out) {
    result = stablehlo::Reshape(result, {});
  }
  return result;
}

// Decomposes an already-validated `complex<f64>` `dot_general` into four real
// `f64` `dot_general` ops:
//   `(a + bi) @ (c + di) = (a @ c - b @ d) + (a @ d + b @ c)i`
// This avoids XLA:TPU `C128` `ComplexRewriter` / `TpuBroadcastRewriter`
// failures on rank-1 and multi-axis contractions.
absl::StatusOr<mlir::MlirOp> EmitComplexF64DotGeneral(
    mlir::MlirOp lhs, mlir::MlirOp rhs, absl::Span<const int64_t> lhs_batching,
    absl::Span<const int64_t> rhs_batching,
    absl::Span<const int64_t> lhs_contracting,
    absl::Span<const int64_t> rhs_contracting,
    const MatmulPrecisionPair precision,
    const std::optional<mlir::ElementType> preferred_element_type,
    const std::optional<stablehlo::DotAlgorithmAttr> algorithm) {
  if (!IsComplexF64(GetElementTypeOrSelf(lhs))) {
    TT_ASSIGN_OR_RETURN(
        lhs, ComplexSafeConvertElementType(lhs, mlir::ElementType::COMPLEXF64));
  }
  if (!IsComplexF64(GetElementTypeOrSelf(rhs))) {
    TT_ASSIGN_OR_RETURN(
        rhs, ComplexSafeConvertElementType(rhs, mlir::ElementType::COMPLEXF64));
  }
  mlir::MlirOp lhs_real = stablehlo::Real(lhs);
  mlir::MlirOp lhs_imag = stablehlo::Imag(lhs);
  mlir::MlirOp rhs_real = stablehlo::Real(rhs);
  mlir::MlirOp rhs_imag = stablehlo::Imag(rhs);
  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp ac,
      EmitRawDotGeneral(lhs_real, rhs_real, lhs_batching, rhs_batching,
                        lhs_contracting, rhs_contracting, precision,
                        /*preferred_element_type=*/std::nullopt, algorithm));
  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp bd,
      EmitRawDotGeneral(lhs_imag, rhs_imag, lhs_batching, rhs_batching,
                        lhs_contracting, rhs_contracting, precision,
                        /*preferred_element_type=*/std::nullopt, algorithm));
  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp ad,
      EmitRawDotGeneral(lhs_real, rhs_imag, lhs_batching, rhs_batching,
                        lhs_contracting, rhs_contracting, precision,
                        /*preferred_element_type=*/std::nullopt, algorithm));
  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp bc,
      EmitRawDotGeneral(lhs_imag, rhs_real, lhs_batching, rhs_batching,
                        lhs_contracting, rhs_contracting, precision,
                        /*preferred_element_type=*/std::nullopt, algorithm));
  mlir::MlirOp real_part = stablehlo::Subtract(ac, bd);
  mlir::MlirOp imag_part = stablehlo::Add(ad, bc);
  const std::optional<mlir::ElementType> resolved_preferred =
      ResolvePreferredDotElementType(GetElementTypeOrSelf(lhs),
                                     GetElementTypeOrSelf(rhs),
                                     preferred_element_type);
  if (resolved_preferred == mlir::ElementType::COMPLEXF32) {
    real_part =
        stablehlo::ConvertElementType(real_part, mlir::ElementType::F32);
    imag_part =
        stablehlo::ConvertElementType(imag_part, mlir::ElementType::F32);
  }
  mlir::MlirOp result = stablehlo::Complex(real_part, imag_part);
  if (resolved_preferred.has_value() &&
      *resolved_preferred != mlir::ElementType::COMPLEXF64 &&
      *resolved_preferred != mlir::ElementType::COMPLEXF32) {
    TT_ASSIGN_OR_RETURN(
        result, ComplexSafeConvertElementType(result, *resolved_preferred));
  }
  return result;
}

// Emulates 64-bit integer (`i64` / `ui64`) contractions via `f64` with
// `Precision::HIGHEST` (full IEEE-754 53-bit mantissa accuracy instead of
// BF16-pass truncation) since XLA/TPU MXU `dot_general` does not natively
// support 64-bit integer contractions. Preserves the original `lhs` integer
// type (including `ui64` unsignedness) when `preferred_element_type` is unset.
absl::StatusOr<mlir::MlirOp> EmitInt64DotGeneral(
    mlir::MlirOp lhs, mlir::MlirOp rhs, absl::Span<const int64_t> lhs_batching,
    absl::Span<const int64_t> rhs_batching,
    absl::Span<const int64_t> lhs_contracting,
    absl::Span<const int64_t> rhs_contracting,
    const std::optional<mlir::ElementType> preferred_element_type) {
  const mlir::Type orig_lhs_elem = GetElementTypeOrSelf(lhs);
  lhs = stablehlo::ConvertElementType(lhs, mlir::ElementType::F64);
  rhs = stablehlo::ConvertElementType(rhs, mlir::ElementType::F64);
  constexpr stablehlo::Precision kHighest =
      stablehlo::Precision::HIGHEST;  // EXPLICIT_PRECISION_OK=i64_emulation
  TT_ASSIGN_OR_RETURN(mlir::MlirOp result,
                      EmitRawDotGeneral(lhs, rhs, lhs_batching, rhs_batching,
                                        lhs_contracting, rhs_contracting,
                                        MatmulPrecisionPair{kHighest, kHighest},
                                        /*preferred_element_type=*/std::nullopt,
                                        /*algorithm=*/std::nullopt));
  if (!preferred_element_type.has_value()) {
    return stablehlo::ConvertElementType(result, orig_lhs_elem);
  }
  return ComplexSafeConvertElementType(result, *preferred_element_type);
}

}  // namespace

bool IsComplexF64(const mlir::Type element_type) {
  if (const auto complex_type =
          mlir::dyn_cast<mlir::ComplexType>(element_type)) {
    return complex_type.getElementType().isF64();
  }
  return false;
}

std::optional<mlir::ElementType> ResolvePreferredDotElementType(
    const mlir::Type lhs_elem_type, const mlir::Type rhs_elem_type,
    const std::optional<mlir::ElementType> preferred_element_type) {
  if (!preferred_element_type.has_value()) {
    return std::nullopt;
  }
  const bool has_complex = mlir::isa<mlir::ComplexType>(lhs_elem_type) ||
                           mlir::isa<mlir::ComplexType>(rhs_elem_type);
  if (!has_complex) {
    return preferred_element_type;
  }
  if (*preferred_element_type == mlir::ElementType::F32) {
    return mlir::ElementType::COMPLEXF32;
  }
  if (*preferred_element_type == mlir::ElementType::F64) {
    return mlir::ElementType::COMPLEXF64;
  }
  return preferred_element_type;
}

absl::Status ValidateDotTypesAndAlgorithm(
    const mlir::Type lhs_elem, const mlir::Type rhs_elem,
    const MatmulPrecisionPair precision,
    const std::optional<mlir::ElementType> preferred_element_type,
    const std::optional<stablehlo::DotAlgorithmAttr> algorithm) {
  if (lhs_elem != rhs_elem) {
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Covered by dot_general_test.
        preferred_element_type.has_value(), error::kInvalidArgument)
        << "mixed-dtype dot_general requires an explicit "
           "preferred_element_type";
  }
  const bool is_c128 = IsComplexF64(lhs_elem) || IsComplexF64(rhs_elem);
  const bool is_i64 = lhs_elem.isInteger(64) || rhs_elem.isInteger(64);
  if (!is_c128 && is_i64) {
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Covered by dot_general_test.
        !mlir::isa<mlir::ComplexType>(lhs_elem) &&
            !mlir::isa<mlir::ComplexType>(rhs_elem),
        error::kInvalidArgument)
        << "cannot mix 64-bit integer and complex operands in dot_general";
  }
  if (!algorithm.has_value()) {
    return absl::OkStatus();
  }
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Covered by dot_general_test.
      *algorithm != nullptr, error::kInvalidArgument)
      << "dot algorithm attribute must be non-null when specified";
  constexpr MatmulPrecisionPair kDefaultPrecision{};
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Covered by dot_general_test.
      precision == kDefaultPrecision, error::kInvalidArgument)
      << "dot_general algorithm requires DEFAULT precision config";
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Covered by dot_general_test.
      is_c128 || !is_i64, error::kInvalidArgument)
      << "dot_general algorithm is not supported for emulated 64-bit integer "
         "contractions";
  return absl::OkStatus();
}

absl::StatusOr<mlir::MlirOp> BuildTypedDotGeneral(
    mlir::MlirOp lhs, mlir::MlirOp rhs, absl::Span<const int64_t> lhs_batching,
    absl::Span<const int64_t> rhs_batching,
    absl::Span<const int64_t> lhs_contracting,
    absl::Span<const int64_t> rhs_contracting,
    const MatmulPrecisionPair precision,
    const std::optional<mlir::ElementType> preferred_element_type,
    const std::optional<stablehlo::DotAlgorithmAttr> algorithm) {
  const mlir::Type lhs_elem = GetElementTypeOrSelf(lhs);
  const mlir::Type rhs_elem = GetElementTypeOrSelf(rhs);
  TT_RETURN_IF_ERROR(ValidateDotTypesAndAlgorithm(
      lhs_elem, rhs_elem, precision, preferred_element_type, algorithm));
  TT_RETURN_IF_ERROR(ValidateAndReconcileDotDimensions(
      lhs, rhs, lhs_batching, rhs_batching, lhs_contracting, rhs_contracting));
  if (IsComplexF64(lhs_elem) || IsComplexF64(rhs_elem)) {
    return EmitComplexF64DotGeneral(lhs, rhs, lhs_batching, rhs_batching,
                                    lhs_contracting, rhs_contracting, precision,
                                    preferred_element_type, algorithm);
  }
  if (lhs_elem.isInteger(64) || rhs_elem.isInteger(64)) {
    return EmitInt64DotGeneral(lhs, rhs, lhs_batching, rhs_batching,
                               lhs_contracting, rhs_contracting,
                               preferred_element_type);
  }
  const std::optional<mlir::ElementType> resolved_preferred =
      ResolvePreferredDotElementType(lhs_elem, rhs_elem,
                                     preferred_element_type);
  return EmitRawDotGeneral(lhs, rhs, lhs_batching, rhs_batching,
                           lhs_contracting, rhs_contracting, precision,
                           resolved_preferred, algorithm);
}

}  // namespace torch_tpu
