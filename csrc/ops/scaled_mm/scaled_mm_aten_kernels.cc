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

#include "csrc/ops/scaled_mm/scaled_mm_aten_kernels.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include "ATen/BlasBackend.h"
#include "ATen/ceil_div.h"
#include "ATen/core/ATen_fwd.h"
#include "ATen/core/TensorBody.h"
#include "absl/log/absl_check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "c10/core/ScalarType.h"
#include "csrc/common/aten_utils.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/layout_utils.h"
#include "csrc/common/macro_utils.h"
#include "csrc/common/to_string.h"
#include "csrc/common/utils.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/op_dispatcher.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/precision_context.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Types.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {
namespace {

enum class Operand { kLhs, kRhs };

struct ScaledOperandSpec {
  at::blas::ScalingType primary_recipe;
  std::optional<at::blas::ScalingType> secondary_recipe;
  at::blas::SwizzleType primary_swizzle;
};

template <typename ScaleList>
[[nodiscard]] std::vector<at::Tensor> ToTensorVector(const ScaleList& scales) {
  std::vector<at::Tensor> result;
  result.reserve(scales.size());
  for (const at::Tensor& t : scales) {
    result.push_back(t);
  }
  return result;
}

[[nodiscard]] int64_t BlockSizeForRecipe(const at::blas::ScalingType recipe) {
  if (recipe == at::blas::ScalingType::BlockWise1x32) {
    return 32;
  }
  if (recipe == at::blas::ScalingType::BlockWise1x16) {
    return 16;
  }
  return 0;
}

[[nodiscard]] std::optional<at::blas::ScalingType> ParseSupportedScalingType(
    const int64_t raw) {
  switch (raw) {
    case static_cast<int64_t>(at::blas::ScalingType::TensorWise):
      return at::blas::ScalingType::TensorWise;
    case static_cast<int64_t>(at::blas::ScalingType::RowWise):
      return at::blas::ScalingType::RowWise;
    case static_cast<int64_t>(at::blas::ScalingType::BlockWise1x32):
      return at::blas::ScalingType::BlockWise1x32;
    case static_cast<int64_t>(at::blas::ScalingType::BlockWise1x16):
      return at::blas::ScalingType::BlockWise1x16;
    default:
      return std::nullopt;
  }
}

[[nodiscard]] std::optional<at::blas::SwizzleType> ParseSupportedSwizzleType(
    const int64_t raw) {
  switch (raw) {
    case static_cast<int64_t>(at::blas::SwizzleType::NO_SWIZZLE):
      return at::blas::SwizzleType::NO_SWIZZLE;
    case static_cast<int64_t>(at::blas::SwizzleType::SWIZZLE_32_4_4):
      return at::blas::SwizzleType::SWIZZLE_32_4_4;
    default:
      return std::nullopt;
  }
}

absl::StatusOr<mlir::MlirOp> BuildStablehloDotGeneral(
    mlir::MlirOp lhs, mlir::MlirOp rhs,
    const mlir::stablehlo::Precision precision) {
  mlir::MlirBuilder& builder = lhs.getBuilder();
  mlir::MLIRContext& ctx = builder.getContext();
  auto dot_dimension_numbers = mlir::stablehlo::DotDimensionNumbersAttr::get(
      &ctx, /*lhs_batching_dimensions=*/{}, /*rhs_batching_dimensions=*/{},
      /*lhs_contracting_dimensions=*/{1}, /*rhs_contracting_dimensions=*/{0});

  auto precision_config_attr =
      mlir::stablehlo::PrecisionConfigAttr::get(&ctx, {precision, precision});

  auto lhs_type = GetTensorTypeOrDie(lhs);
  auto rhs_type = GetTensorTypeOrDie(rhs);
  Dimensions result_shape = {lhs_type.getShape()[0], rhs_type.getShape()[1]};

  TT_ASSIGN_OR_RETURN(mlir::ElementType lhs_elem_type,
                      ConvertTo<mlir::ElementType>(lhs_type.getElementType()));
  TT_ASSIGN_OR_RETURN(auto comp_dtype, InferComputationDtype(lhs_elem_type));

  auto result_type = mlir::RankedTensorType::get(
      result_shape, mlir::getElementType(ctx, comp_dtype));

  return mlir::stablehlo::DotGeneral(
      result_type, lhs, rhs, dot_dimension_numbers, precision_config_attr);
}

absl::StatusOr<mlir::MlirOp> BuildDotGeneralF32(
    mlir::MlirOp lhs, mlir::MlirOp rhs,
    const mlir::stablehlo::Precision precision) {
  mlir::MLIRContext& ctx = lhs.getContext();
  const auto dot_dims = mlir::stablehlo::DotDimensionNumbersAttr::get(
      &ctx, /*lhs_batching_dimensions=*/{}, /*rhs_batching_dimensions=*/{},
      /*lhs_contracting_dimensions=*/{1}, /*rhs_contracting_dimensions=*/{0});
  const auto precision_config =
      mlir::stablehlo::PrecisionConfigAttr::get(&ctx, {precision, precision});
  return mlir::stablehlo::DotGeneral(lhs, rhs, dot_dims, precision_config,
                                     mlir::ElementType::F32);
}

absl::StatusOr<mlir::MlirOp> ReshapeScaleIfNeeded(mlir::MlirOp scale,
                                                  const Dimensions& target) {
  auto type = GetTensorTypeOrDie(scale);
  if (type.getNumElements() == 1) {
    // Scalar (tensorwise) scale: broadcasts as-is, no reshape needed.
    return scale;
  }
  Dimensions before = CopyIntVector(type.getShape());
  if (before == target) {
    return scale;
  }
  return ReshapeFromStaticDimensions(scale, before, target);
}

// Builds the StableHLO operations for scaled matrix multiplication.
// It performs matrix multiplication, applies scales, adds bias, and applies
// result scale.
//
// The high-level mathematical formula is:
//   result = (lhs @ rhs) * (scale_a * scale_b) + bias
// If scale_result is present and not folded:
//   result = ((lhs @ rhs) * (scale_a * scale_b) + bias) * scale_result
//
absl::StatusOr<mlir::MlirOp> BuildScaledMmShlo(
    mlir::MlirOp lhs, mlir::MlirOp rhs, mlir::MlirOp scale_a,
    mlir::MlirOp scale_b, std::optional<mlir::MlirOp> bias,
    std::optional<mlir::MlirOp> scale_result,
    std::optional<mlir::Type> out_dtype, mlir::stablehlo::Precision precision) {
  // 1. Perform matrix multiplication with inferred computation dtype.
  TT_ASSIGN_OR_RETURN(mlir::MlirOp mm_result,
                      BuildStablehloDotGeneral(lhs, rhs, precision));

  // Cast mm_result to F32 to avoid type mismatch with scales (which are F32).
  TT_ASSIGN_OR_RETURN(mm_result,
                      CastIfNeeded(mm_result, mlir::ElementType::F32));

  // Normalize row-wise / per-channel scales to [M, 1] / [1, N] so they
  // broadcast along the correct axis of the [M, N] result. Scalar (tensorwise)
  // scales are left unchanged. See
  // https://github.com/google-pytorch/torch_tpu/issues/1820.
  auto mm_type = GetTensorTypeOrDie(mm_result);
  const int64_t m_dim = mm_type.getShape()[0];
  const int64_t n_dim = mm_type.getShape()[1];
  TT_ASSIGN_OR_RETURN(scale_a,
                      ReshapeScaleIfNeeded(scale_a, Dimensions{m_dim, 1}));
  TT_ASSIGN_OR_RETURN(scale_b,
                      ReshapeScaleIfNeeded(scale_b, Dimensions{1, n_dim}));

  // Combine scale_a and scale_b into a single scale tensor to reduce
  // multiplications.
  TT_ASSIGN_OR_RETURN(auto broadcasted_scales,
                      ApplyBroadcastIfNeeded<2>({scale_a, scale_b}));

  mlir::MlirOp combined_scale =
      mlir::stablehlo::Mul(broadcasted_scales[0], broadcasted_scales[1]);

  // If there is no bias, we can fold scale_result into the combined scale to
  // further reduce multiplications.
  bool folded_scale_result = false;
  if (!bias.has_value() && scale_result.has_value()) {
    TT_ASSIGN_OR_RETURN(
        auto bcast_scale_result,
        ApplyBroadcastIfNeeded<2>({combined_scale, *scale_result}));

    combined_scale =
        mlir::stablehlo::Mul(bcast_scale_result[0], bcast_scale_result[1]);
    folded_scale_result = true;
  }

  // Scale the matrix multiplication result.
  TT_ASSIGN_OR_RETURN(auto broadcasted_mm_scale,
                      ApplyBroadcastIfNeeded<2>({mm_result, combined_scale}));

  mlir::MlirOp scaled_result =
      mlir::stablehlo::Mul(broadcasted_mm_scale[0], broadcasted_mm_scale[1]);

  if (bias.has_value()) {
    TT_ASSIGN_OR_RETURN(mlir::MlirOp bias_f32,
                        CastIfNeeded(*bias, mlir::ElementType::F32));
    TT_ASSIGN_OR_RETURN(auto broadcasted_bias,
                        ApplyBroadcastIfNeeded<2>({scaled_result, bias_f32}));

    scaled_result =
        mlir::stablehlo::Add(broadcasted_bias[0], broadcasted_bias[1]);
  }

  if (scale_result.has_value() && !folded_scale_result) {
    TT_ASSIGN_OR_RETURN(mlir::MlirOp scale_result_f32,
                        CastIfNeeded(*scale_result, mlir::ElementType::F32));
    TT_ASSIGN_OR_RETURN(
        auto broadcasted_scale_result,
        ApplyBroadcastIfNeeded<2>({scaled_result, scale_result_f32}));

    scaled_result = mlir::stablehlo::Mul(broadcasted_scale_result[0],
                                         broadcasted_scale_result[1]);
  }

  // 5. Cast to out_dtype if present.
  if (out_dtype.has_value()) {
    scaled_result =
        mlir::stablehlo::ConvertElementType(scaled_result, *out_dtype);
  }

  return scaled_result;
}

// SWIZZLE_32_4_4 requires fixed 128x4 hardware tiles (interleaving
// 4 groups of 32 rows). Get the expected element count for the scaler.
[[nodiscard]] int64_t SwizzledScaleNumel(const int64_t outer,
                                         const int64_t k_logical) {
  return at::ceil_div(outer, int64_t{128}) * 128 *
         at::ceil_div(k_logical, int64_t{4}) * 4;
}

absl::Status ValidateContractionDim(const at::IntArrayRef contraction_dim) {
  if (contraction_dim.empty()) {
    return absl::OkStatus();
  }
  TT_RET_CHECK(contraction_dim.size() == 2, error::kInvalidArgument)
      << "expected contraction_dim to be empty or have length 2 (only supports "
         "contraction_dim [1, 0] and negative equivalents), got "
      << ToString(contraction_dim);
  const bool valid_axes =
      (contraction_dim[0] == 1 || contraction_dim[0] == -1) &&
      (contraction_dim[1] == 0 || contraction_dim[1] == -2);
  TT_RET_CHECK(valid_axes, error::kPythonNotImplementedError)
      << "expected contraction_dim to be [1, 0] (only supports contraction_dim "
         "[1, 0] and negative equivalents), got "
      << ToString(contraction_dim);
  return absl::OkStatus();
}

absl::Status ValidateOperandMatDtype(const at::Tensor& mat,
                                     const std::string_view name) {
  const at::ScalarType dt = mat.scalar_type();
  TT_RET_CHECK(dt == at::kFloat8_e4m3fn || dt == at::kFloat8_e5m2 ||
                   dt == at::kFloat4_e2m1fn_x2,
               error::kInvalidArgument)
      << "expected " << name << " dtype to be " << ToString(at::kFloat8_e4m3fn)
      << ", " << ToString(at::kFloat8_e5m2) << ", or "
      << ToString(at::kFloat4_e2m1fn_x2) << ", got " << ToString(dt);
  return absl::OkStatus();
}

absl::Status ValidateTensorWiseScale(const at::Tensor& scale,
                                     const std::string_view label) {
  TT_RET_CHECK(scale.scalar_type() == at::kFloat, error::kInvalidArgument)
      << "expected " << label << " dtype to be " << ToString(at::kFloat)
      << ", got " << ToString(scale.scalar_type());
  TT_RET_CHECK(scale.numel() == 1, error::kInvalidArgument)
      << "expected " << label << " to have 1 element, got " << scale.numel();
  return absl::OkStatus();
}

absl::Status ValidateRowWiseScale(const at::Tensor& scale,
                                  const std::string_view side,
                                  const Operand operand, const int64_t outer) {
  TT_RET_CHECK(scale.scalar_type() == at::kFloat, error::kInvalidArgument)
      << "expected scale_" << side << " dtype to be " << ToString(at::kFloat)
      << ", got " << ToString(scale.scalar_type());
  const bool is_lhs = (operand == Operand::kLhs);
  const int64_t exp_d0 = is_lhs ? outer : 1;
  const int64_t exp_d1 = is_lhs ? 1 : outer;
  const bool valid_shape =
      (scale.dim() == 1 && scale.size(0) == outer) ||
      (scale.dim() == 2 && scale.size(0) == exp_d0 && scale.size(1) == exp_d1);
  TT_RET_CHECK(valid_shape, error::kInvalidArgument)
      << "expected scale_" << side << " to have shape [" << outer << "] or ["
      << exp_d0 << ", " << exp_d1 << "], got " << ToString(scale.sizes());
  return absl::OkStatus();
}

absl::Status ValidateBlockwiseScale(const at::Tensor& scale,
                                    const std::string_view side,
                                    const Operand operand, const int64_t outer,
                                    const int64_t k_unpacked,
                                    const int64_t block_size,
                                    const at::blas::SwizzleType swizzle) {
  TT_RET_CHECK(k_unpacked % block_size == 0, error::kPythonNotImplementedError)
      << "expected unpacked contraction dimension to be divisible by "
      << block_size << ", got " << k_unpacked;
  const at::ScalarType expected_fp8 =
      (block_size == 32) ? at::kFloat8_e8m0fnu : at::kFloat8_e4m3fn;
  TT_RET_CHECK(
      scale.scalar_type() == expected_fp8 || scale.scalar_type() == at::kFloat,
      error::kInvalidArgument)
      << "expected scale_" << side << " dtype to be " << ToString(expected_fp8)
      << " or " << ToString(at::kFloat) << ", got "
      << ToString(scale.scalar_type());

  const int64_t k_logical = k_unpacked / block_size;
  if (swizzle == at::blas::SwizzleType::SWIZZLE_32_4_4) {
    const int64_t expected_numel = SwizzledScaleNumel(outer, k_logical);
    TT_RET_CHECK(scale.numel() == expected_numel, error::kInvalidArgument)
        << "expected swizzled scale_" << side << " to have " << expected_numel
        << " elements, got " << scale.numel();
    return absl::OkStatus();
  }

  const Dimensions expected_shape = (operand == Operand::kLhs)
                                        ? Dimensions{outer, k_logical}
                                        : Dimensions{k_logical, outer};
  TT_RET_CHECK(scale.dim() == 2 && scale.size(0) == expected_shape[0] &&
                   scale.size(1) == expected_shape[1],
               error::kInvalidArgument)
      << "expected scale_" << side << " to have shape "
      << ToString(expected_shape) << ", got " << ToString(scale.sizes());
  return absl::OkStatus();
}

struct ParsedOperandRecipes {
  at::blas::ScalingType primary;
  std::optional<at::blas::ScalingType> secondary;
};

absl::StatusOr<ParsedOperandRecipes> ParseOperandRecipes(
    const at::IntArrayRef recipe, const std::string_view side) {
  if (recipe.size() == 1) {
    const std::optional<at::blas::ScalingType> parsed_primary =
        ParseSupportedScalingType(recipe[0]);
    TT_RET_CHECK(parsed_primary.has_value(), error::kPythonNotImplementedError)
        << "expected scaling recipe for scale_" << side
        << " to be TensorWise, RowWise, BlockWise1x32, or BlockWise1x16, got "
        << recipe[0];
    return ParsedOperandRecipes{.primary = *parsed_primary,
                                .secondary = std::nullopt};
  }
  const bool valid_two_level =
      recipe[0] == static_cast<int64_t>(at::blas::ScalingType::BlockWise1x16) &&
      recipe[1] == static_cast<int64_t>(at::blas::ScalingType::TensorWise);
  TT_RET_CHECK(valid_two_level, error::kPythonNotImplementedError)
      << "expected two-level scaling recipe for scale_" << side
      << " to be [BlockWise1x16, TensorWise], got " << ToString(recipe);
  return ParsedOperandRecipes{.primary = at::blas::ScalingType::BlockWise1x16,
                              .secondary = at::blas::ScalingType::TensorWise};
}

absl::StatusOr<ScaledOperandSpec> ParseAndValidateOperandScaling(
    const at::Tensor& mat, const absl::Span<const at::Tensor> scales,
    const at::IntArrayRef recipe, const at::IntArrayRef swizzle,
    const std::string_view side, const Operand operand) {
  TT_RET_CHECK(recipe.size() == 1 || recipe.size() == 2,
               error::kInvalidArgument)
      << "expected recipe_" << side << " list to have length 1 or 2, got "
      << recipe.size();
  TT_RET_CHECK(scales.size() == recipe.size(), error::kInvalidArgument)
      << "expected scale_" << side << " list to have length " << recipe.size()
      << ", got " << scales.size();
  TT_RET_CHECK(swizzle.empty() || swizzle.size() == recipe.size(),
               error::kInvalidArgument)
      << "expected swizzle_" << side << " list to be empty or have length "
      << recipe.size() << ", got " << swizzle.size();

  TT_ASSIGN_OR_RETURN(const ParsedOperandRecipes parsed_recipes,
                      ParseOperandRecipes(recipe, side));
  const at::blas::ScalingType primary_recipe = parsed_recipes.primary;
  const std::optional<at::blas::ScalingType> secondary_recipe =
      parsed_recipes.secondary;

  const int64_t raw_primary_swizzle =
      swizzle.empty() ? static_cast<int64_t>(at::blas::SwizzleType::NO_SWIZZLE)
                      : swizzle[0];
  const std::optional<at::blas::SwizzleType> parsed_swizzle =
      ParseSupportedSwizzleType(raw_primary_swizzle);
  TT_RET_CHECK(parsed_swizzle.has_value(), error::kPythonNotImplementedError)
      << "expected swizzle type for scale_" << side
      << " to be NO_SWIZZLE or SWIZZLE_32_4_4, got " << raw_primary_swizzle;
  const at::blas::SwizzleType primary_swizzle = *parsed_swizzle;

  const int64_t block_size = BlockSizeForRecipe(primary_recipe);
  TT_RET_CHECK(
      primary_swizzle == at::blas::SwizzleType::NO_SWIZZLE || block_size > 0,
      error::kInvalidArgument)
      << "swizzle type SWIZZLE_32_4_4 is only supported with BlockWise1x32 or "
         "BlockWise1x16";

  if (secondary_recipe.has_value() && !swizzle.empty()) {
    TT_RET_CHECK(
        swizzle[1] == static_cast<int64_t>(at::blas::SwizzleType::NO_SWIZZLE),
        error::kInvalidArgument)
        << "expected secondary swizzle for scale_" << side
        << " to be NO_SWIZZLE, got " << swizzle[1];
  }

  const bool is_lhs = (operand == Operand::kLhs);
  const int64_t outer = is_lhs ? mat.size(0) : mat.size(1);
  const int64_t k_packed = is_lhs ? mat.size(1) : mat.size(0);
  const int64_t k_unpacked =
      (mat.scalar_type() == at::kFloat4_e2m1fn_x2 ? 2 : 1) * k_packed;

  switch (primary_recipe) {
    case at::blas::ScalingType::TensorWise:
      TT_RETURN_IF_ERROR(
          ValidateTensorWiseScale(scales[0], absl::StrCat("scale_", side)));
      break;
    case at::blas::ScalingType::RowWise:
      TT_RETURN_IF_ERROR(ValidateRowWiseScale(scales[0], side, operand, outer));
      break;
    case at::blas::ScalingType::BlockWise1x32:
    case at::blas::ScalingType::BlockWise1x16:
      TT_RETURN_IF_ERROR(ValidateBlockwiseScale(scales[0], side, operand, outer,
                                                k_unpacked, block_size,
                                                primary_swizzle));
      break;
    default:
      ABSL_CHECK(false)  // CRASH_OK=validated by ParseSupportedScalingType
          << "Unexpected scaling recipe: " << static_cast<int>(primary_recipe)
          << ". This is a TorchTPU bug.";
  }

  if (secondary_recipe.has_value()) {
    TT_RETURN_IF_ERROR(ValidateTensorWiseScale(
        scales[1], absl::StrCat("secondary scale_", side)));
  }

  return ScaledOperandSpec{.primary_recipe = primary_recipe,
                           .secondary_recipe = secondary_recipe,
                           .primary_swizzle = primary_swizzle};
}

absl::Status ValidateFp4KPacked(const at::Tensor& mat,
                                const std::string_view name,
                                const int64_t k_dim) {
  if (mat.scalar_type() != at::kFloat4_e2m1fn_x2 || mat.numel() == 0) {
    return absl::OkStatus();
  }
  TT_ASSIGN_OR_RETURN(const TpuLayout layout, ResolveTpuLayout(mat));
  const Dimensions expected_unpacked =
      (k_dim == 1) ? Dimensions{mat.size(0), 2 * mat.size(1)}
                   : Dimensions{2 * mat.size(0), mat.size(1)};
  TT_RET_CHECK(layout.sizes == expected_unpacked, error::kInvalidArgument)
      << "expected float4_e2m1fn_x2 " << name
      << " to be packed along contraction dimension " << k_dim
      << " (unpacked shape " << ToString(expected_unpacked) << "), got "
      << ToString(layout.sizes);
  return absl::OkStatus();
}

struct ScaledMmV2Specs {
  ScaledOperandSpec spec_a;
  ScaledOperandSpec spec_b;
};

absl::StatusOr<ScaledMmV2Specs> ValidateScaledMmV2CommonInputs(
    const at::Tensor& mat1, const at::Tensor& mat2,
    const std::string_view mat1_name,
    const absl::Span<const at::Tensor> scale_a, const at::IntArrayRef recipe_a,
    const at::IntArrayRef swizzle_a, const absl::Span<const at::Tensor> scale_b,
    const at::IntArrayRef recipe_b, const at::IntArrayRef swizzle_b,
    const at::IntArrayRef contraction_dim) {
  TT_RETURN_IF_ERROR(ValidateContractionDim(contraction_dim));
  TT_RETURN_IF_ERROR(ValidateIsMatrix(mat1, mat1_name));
  TT_RETURN_IF_ERROR(ValidateIsMatrix(mat2, "mat2"));
  TT_RETURN_IF_ERROR(ValidateOperandMatDtype(mat1, mat1_name));
  TT_RETURN_IF_ERROR(ValidateOperandMatDtype(mat2, "mat2"));
  const bool mat1_is_fp4 = (mat1.scalar_type() == at::kFloat4_e2m1fn_x2);
  const bool mat2_is_fp4 = (mat2.scalar_type() == at::kFloat4_e2m1fn_x2);
  TT_RET_CHECK(mat1_is_fp4 == mat2_is_fp4, error::kInvalidArgument)
      << "expected " << mat1_name << " and mat2 to both be "
      << ToString(at::kFloat4_e2m1fn_x2) << " or both be float8, got "
      << ToString(mat1.scalar_type()) << " and "
      << ToString(mat2.scalar_type());
  TT_RET_CHECK(mat1.size(1) == mat2.size(0), error::kInvalidArgument)
      << "expected column size of first matrix to match row size of second "
         "matrix, got shapes "
      << ToString(mat1.sizes()) << " and " << ToString(mat2.sizes());
  TT_RETURN_IF_ERROR(ValidateFp4KPacked(mat1, mat1_name, /*k_dim=*/1));
  TT_RETURN_IF_ERROR(ValidateFp4KPacked(mat2, "mat2", /*k_dim=*/0));

  TT_ASSIGN_OR_RETURN(
      ScaledOperandSpec spec_a,
      ParseAndValidateOperandScaling(mat1, scale_a, recipe_a, swizzle_a, "a",
                                     Operand::kLhs));
  TT_ASSIGN_OR_RETURN(
      ScaledOperandSpec spec_b,
      ParseAndValidateOperandScaling(mat2, scale_b, recipe_b, swizzle_b, "b",
                                     Operand::kRhs));
  return ScaledMmV2Specs{.spec_a = spec_a, .spec_b = spec_b};
}

absl::StatusOr<ScaledMmV2Specs> ValidateScaledMmV2Inputs(
    const at::Tensor& self, const at::Tensor& mat2,
    const absl::Span<const at::Tensor> scale_a, const at::IntArrayRef recipe_a,
    const at::IntArrayRef swizzle_a, const absl::Span<const at::Tensor> scale_b,
    const at::IntArrayRef recipe_b, const at::IntArrayRef swizzle_b,
    const std::optional<at::Tensor>& bias,
    const std::optional<at::ScalarType> out_dtype,
    const at::IntArrayRef contraction_dim) {
  TT_ASSIGN_OR_RETURN(ScaledMmV2Specs specs,
                      ValidateScaledMmV2CommonInputs(
                          self, mat2, "self", scale_a, recipe_a, swizzle_a,
                          scale_b, recipe_b, swizzle_b, contraction_dim));

  if (bias.has_value() && bias->defined()) {
    TT_RET_CHECK(bias->dim() == 1 || bias->dim() == 2, error::kInvalidArgument)
        << "expected bias to be 1D or 2D tensor, got " << bias->dim() << "D";
    TT_RET_CHECK(bias->scalar_type() == at::kFloat ||
                     bias->scalar_type() == at::kBFloat16,
                 error::kInvalidArgument)
        << "expected bias dtype to be " << ToString(at::kFloat) << " or "
        << ToString(at::kBFloat16) << ", got " << ToString(bias->scalar_type());
  }

  if (out_dtype.has_value()) {
    TT_RET_CHECK(*out_dtype == at::kFloat || *out_dtype == at::kBFloat16 ||
                     *out_dtype == at::kHalf,
                 error::kInvalidArgument)
        << "expected out dtype to be " << ToString(at::kFloat) << ", "
        << ToString(at::kBFloat16) << ", or " << ToString(at::kHalf) << ", got "
        << ToString(*out_dtype);
  }

  return specs;
}

// Unswizzles a SWIZZLE_32_4_4 block-scale buffer back to its logical shape.
//
// SWIZZLE_32_4_4 is NVIDIA's blocked scale-factor layout. The logical [outer,
// K_logical] scale matrix is cut into 128x4 tiles visited in row-block-major
// order, and each tile is flattened to 512 contiguous elements by dealing its
// 128 rows into 32 groups of 4, like dealing cards: group 0 takes rows 0, 32,
// 64, 96; group 1 takes rows 1, 33, 65, 97; and so on up to group 31. Every row
// brings its 4 column values, so a group occupies 16 contiguous elements:
//
//   group 0   elem   0  1  2  3 | 4  5  6  7 | 8  9 10 11 | 12 13 14 15
//             row    0  0  0  0 |32 32 32 32 |64 64 64 64 | 96 96 96 96
//             col    0  1  2  3 | 0  1  2  3 | 0  1  2  3 |  0  1  2  3
//
// Reading the whole tile end to end, its 128 rows therefore come out in this
// order, and we want them back in plain order:
//
//   stored order:  0, 32, 64, 96, 1, 33, 65, 97, 2, 34, 66, 98, ... 31, 63, ...
//   wanted order:  0,  1,  2,  3, 4,  5,  6,  7, 8,  9, 10, 11, ...
//
// A row's 4 column values stay glued together throughout, so this is a
// permutation of 128 four-element chunks.
//
// `outer` is the non-contraction extent the 128-tiling
// applies to: M for the LHS (with shape [M, K]), N for the RHS (with shape
// [N, K]). The RHS result is transposed back to the [K_logical, N] orientation
// that BuildDequantizeBlockWise expects.
absl::StatusOr<mlir::MlirOp> BuildUnswizzle(mlir::MlirOp scale,
                                            const Operand operand,
                                            const int64_t outer,
                                            const int64_t k_logical) {
  // PyTorch to_blocked pads non-multiples to ceil_div multiples of (128, 4).
  const int64_t outer_blocks = at::ceil_div(outer, int64_t{128});
  const int64_t k_blocks = at::ceil_div(k_logical, int64_t{4});
  const int64_t padded_outer = outer_blocks * 128;
  const int64_t padded_k = k_blocks * 4;
  const auto scale_type = GetTensorTypeOrDie(scale);

  ABSL_CHECK_EQ(  // CRASH_OK=checked in ValidateBlockwiseScale
      scale_type.getNumElements(), padded_outer * padded_k)
      << "Unexpected scale buffer shape for outer=" << outer
      << " and k_logical=" << k_logical << ": "
      << ToString(scale_type.getShape()) << ". This is a TorchTPU bug.";

  // Worked example: outer = 256, K_logical = 8, i.e. a 256x8 logical scale
  // matrix stored as a 2x2 grid of 128x4 swizzled tiles, arriving flat.

  // 1. Reshape the flat scale from [padded_outer * padded_k] to
  //    [outer_blocks, k_blocks, 32, 4, 4], isolating the 32x4x4 swizzled tiles,
  //    each identified by [row_block, col_block]:
  //    [row_block, col_block, group, position, column]
  const Dimensions shape1 = {outer_blocks, k_blocks, 32, 4, 4};
  TT_ASSIGN_OR_RETURN(mlir::MlirOp op1,
                      ReshapeFromStaticDimensions(
                          scale, CopyIntVector(scale_type.getShape()), shape1));

  // 2. Transpose each [32, 4, 4] tile to [4, 32, 4], which undoes the deal:
  //    its rows now read 0, 1, 2, ... 127 instead of 0, 32, 64, 96, 1, 33, ...
  const Dimensions perm1 = {0, 1, 3, 2, 4};
  mlir::MlirOp op2 = mlir::stablehlo::Transpose(op1, perm1);

  // 3. Reshape to [outer_blocks, k_blocks, 128, 4], collapsing each tile into a
  //    plain row-major 128x4 block.
  const Dimensions shape2 = {outer_blocks, k_blocks, 128, 4};
  TT_ASSIGN_OR_RETURN(mlir::MlirOp op3,
                      ReshapeFromStaticDimensions(
                          op2, {outer_blocks, k_blocks, 4, 32, 4}, shape2));

  // 4. Transpose to [outer_blocks, 128, k_blocks, 4], i.e.
  //    [row_block, row, col_block, col], putting each grid index next to the
  //    extent it indexes so the two row axes and the two column axes pair up.
  const Dimensions perm2 = {0, 2, 1, 3};
  mlir::MlirOp op4 = mlir::stablehlo::Transpose(op3, perm2);

  // 5. Reshape to [padded_outer, padded_k], the padded logical scale matrix.
  const Dimensions shape3 = {padded_outer, padded_k};
  TT_ASSIGN_OR_RETURN(mlir::MlirOp unswizzled,
                      ReshapeFromStaticDimensions(
                          op4, {outer_blocks, 128, k_blocks, 4}, shape3));

  // 6. Slice to [outer, k_logical] if the input buffer was padded.
  if (padded_outer != outer || padded_k != k_logical) {
    unswizzled =
        mlir::stablehlo::Slice(unswizzled, {0, 0}, {outer, k_logical}, {1, 1});
  }

  // The RHS is blocked over [N, K_logical]; flip it to the [K_logical, N]
  // orientation the dequantize step expects.
  if (operand == Operand::kRhs) {
    const Dimensions perm = {1, 0};
    unswizzled = mlir::stablehlo::Transpose(unswizzled, perm);
  }

  return unswizzled;
}

absl::StatusOr<mlir::MlirOp> BuildDequantizeBlockWise(
    mlir::MlirOp input, mlir::MlirOp scale, const Operand operand,
    const int64_t block_size) {
  const StaticAtBounds static_in = MakeStaticAtBounds(input);
  const StaticAtBounds static_scale = MakeStaticAtBounds(scale);
  const Dimensions in_static_shape = GetStaticShape(static_in.op);

  const bool is_lhs = (operand == Operand::kLhs);
  const int64_t m_or_n = is_lhs ? in_static_shape[0] : in_static_shape[1];
  const int64_t k = is_lhs ? in_static_shape[1] : in_static_shape[0];
  const int64_t k_blocks = k / block_size;

  TT_ASSIGN_OR_RETURN(mlir::MlirOp input_f32,
                      CastIfNeeded(static_in.op, mlir::ElementType::F32));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp scale_f32,
                      CastIfNeeded(static_scale.op, mlir::ElementType::F32));

  const Dimensions reshape_in_dims =
      is_lhs ? Dimensions{m_or_n, k_blocks, block_size}
             : Dimensions{k_blocks, block_size, m_or_n};
  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp input_reshaped,
      ReshapeFromStaticDimensions(input_f32, in_static_shape, reshape_in_dims));
  const Dimensions scale_bcast_dims =
      is_lhs ? Dimensions{0, 1} : Dimensions{0, 2};
  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp scale_bcast,
      BroadcastIfNeeded(scale_f32, input_reshaped, scale_bcast_dims));
  mlir::MlirOp dequantized = mlir::stablehlo::Mul(input_reshaped, scale_bcast);

  TT_ASSIGN_OR_RETURN(dequantized,
                      ReshapeFromStaticDimensions(dequantized, reshape_in_dims,
                                                  in_static_shape));
  return RestoreDynamicDimSizes(dequantized, static_in.runtime_sizes);
}

absl::StatusOr<mlir::MlirOp> PrepareBlockwiseOperand(
    mlir::MlirOp operand_op, mlir::MlirOp scale, const Operand operand,
    const ScaledOperandSpec& spec) {
  const int64_t block_size = BlockSizeForRecipe(spec.primary_recipe);
  const auto op_type = GetTensorTypeOrDie(operand_op);
  const bool is_lhs = (operand == Operand::kLhs);
  const int64_t k_dim = is_lhs ? 1 : 0;
  const bool scale_has_dynamic_k =
      spec.primary_swizzle == at::blas::SwizzleType::NO_SWIZZLE &&
      GetTensorTypeOrDie(scale).isDynamicDim(k_dim);
  TT_RET_CHECK(!op_type.isDynamicDim(k_dim) && !scale_has_dynamic_k,
               error::kPythonNotImplementedError)
      << "dynamic dimension " << k_dim
      << " is not supported for blockwise scaling";

  if (spec.primary_swizzle == at::blas::SwizzleType::SWIZZLE_32_4_4) {
    TT_RET_CHECK(
        op_type.hasStaticShape() && GetTensorTypeOrDie(scale).hasStaticShape(),
        error::kPythonNotImplementedError)
        << "dynamic swizzled scale tensor is not supported";
    const Dimensions op_static_shape = GetStaticShape(operand_op);
    const int64_t outer = is_lhs ? op_static_shape[0] : op_static_shape[1];
    const int64_t k_static = is_lhs ? op_static_shape[1] : op_static_shape[0];
    TT_ASSIGN_OR_RETURN(
        scale, BuildUnswizzle(scale, operand, outer, k_static / block_size));
  }
  return BuildDequantizeBlockWise(operand_op, scale, operand, block_size);
}

absl::Status AccumulateScalarFactor(std::optional<mlir::MlirOp>& combined,
                                    mlir::MlirOp factor) {
  TT_ASSIGN_OR_RETURN(mlir::MlirOp factor_f32,
                      CastIfNeeded(factor, mlir::ElementType::F32));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp scalar_f32,
                      ReshapeToStaticDimensions(factor_f32, Dimensions{}));
  if (combined.has_value()) {
    combined = mlir::stablehlo::Mul(*combined, scalar_f32);
  } else {
    combined = scalar_f32;
  }
  return absl::OkStatus();
}

absl::StatusOr<mlir::MlirOp> ApplyRowWiseScale(
    mlir::MlirOp mm_f32, mlir::MlirOp scale, const int64_t axis,
    std::optional<mlir::MlirOp>& combined_scalar) {
  TT_ASSIGN_OR_RETURN(mlir::MlirOp scale_f32,
                      CastIfNeeded(scale, mlir::ElementType::F32));
  if (combined_scalar.has_value()) {
    TT_ASSIGN_OR_RETURN(mlir::MlirOp scalar_bcast,
                        BroadcastIfNeeded(*combined_scalar, scale_f32));
    scale_f32 = mlir::stablehlo::Mul(scale_f32, scalar_bcast);
    combined_scalar.reset();
  }
  mlir::MlirOp scale_bcast;
  if (GetTensorTypeOrDie(scale_f32).getRank() == 1) {
    TT_ASSIGN_OR_RETURN(
        scale_bcast,
        BroadcastIfNeeded(scale_f32, mm_f32, /*broadcast_dimensions=*/{axis}));
  } else {
    TT_ASSIGN_OR_RETURN(scale_bcast, BroadcastIfNeeded(scale_f32, mm_f32));
  }
  return mlir::stablehlo::Mul(mm_f32, scale_bcast);
}

absl::StatusOr<mlir::MlirOp> ApplyPostGemmScalingF32(
    mlir::MlirOp mm_f32, mlir::MlirOp scale_a_primary,
    std::optional<mlir::MlirOp> scale_a_secondary, mlir::MlirOp scale_b_primary,
    std::optional<mlir::MlirOp> scale_b_secondary,
    std::optional<mlir::MlirOp> alpha_op, const ScaledOperandSpec& spec_a,
    const ScaledOperandSpec& spec_b) {
  std::optional<mlir::MlirOp> combined_scalar;
  if (spec_a.primary_recipe == at::blas::ScalingType::TensorWise) {
    TT_RETURN_IF_ERROR(
        AccumulateScalarFactor(combined_scalar, scale_a_primary));
  } else if (scale_a_secondary.has_value()) {
    TT_RETURN_IF_ERROR(
        AccumulateScalarFactor(combined_scalar, *scale_a_secondary));
  }

  if (spec_b.primary_recipe == at::blas::ScalingType::TensorWise) {
    TT_RETURN_IF_ERROR(
        AccumulateScalarFactor(combined_scalar, scale_b_primary));
  } else if (scale_b_secondary.has_value()) {
    TT_RETURN_IF_ERROR(
        AccumulateScalarFactor(combined_scalar, *scale_b_secondary));
  }

  if (alpha_op.has_value()) {
    TT_RETURN_IF_ERROR(AccumulateScalarFactor(combined_scalar, *alpha_op));
  }

  if (spec_a.primary_recipe == at::blas::ScalingType::RowWise) {
    TT_ASSIGN_OR_RETURN(mm_f32, ApplyRowWiseScale(mm_f32, scale_a_primary,
                                                  /*axis=*/0, combined_scalar));
  }
  if (spec_b.primary_recipe == at::blas::ScalingType::RowWise) {
    TT_ASSIGN_OR_RETURN(mm_f32, ApplyRowWiseScale(mm_f32, scale_b_primary,
                                                  /*axis=*/1, combined_scalar));
  }
  if (combined_scalar.has_value()) {
    TT_ASSIGN_OR_RETURN(mlir::MlirOp scalar_bcast,
                        BroadcastIfNeeded(*combined_scalar, mm_f32));
    mm_f32 = mlir::stablehlo::Mul(mm_f32, scalar_bcast);
  }
  return mm_f32;
}

[[nodiscard]] bool IsNativeFp8ElementType(const mlir::ElementType et) {
  return et == mlir::ElementType::F8E4M3FN || et == mlir::ElementType::F8E5M2;
}

struct ScaledMmOperandOps {
  mlir::MlirOp lhs;
  mlir::MlirOp rhs;
  mlir::MlirOp scale_a_primary;
  std::optional<mlir::MlirOp> scale_a_secondary;
  mlir::MlirOp scale_b_primary;
  std::optional<mlir::MlirOp> scale_b_secondary;
};

[[nodiscard]] ScaledMmOperandOps UnpackScaledMmOperands(
    const absl::Span<mlir::MlirOp> builder_inputs, size_t& idx,
    const ScaledOperandSpec& spec_a, const ScaledOperandSpec& spec_b) {
  ScaledMmOperandOps ops;
  ops.lhs = builder_inputs[idx++];
  ops.rhs = builder_inputs[idx++];
  ops.scale_a_primary = builder_inputs[idx++];
  if (spec_a.secondary_recipe.has_value()) {
    ops.scale_a_secondary = builder_inputs[idx++];
  }
  ops.scale_b_primary = builder_inputs[idx++];
  if (spec_b.secondary_recipe.has_value()) {
    ops.scale_b_secondary = builder_inputs[idx++];
  }
  return ops;
}

absl::StatusOr<mlir::MlirOp> BuildScaledMmV2CoreF32Shlo(
    const ScaledMmOperandOps& ops, std::optional<mlir::MlirOp> alpha_op,
    const mlir::stablehlo::Precision precision, const ScaledOperandSpec& spec_a,
    const ScaledOperandSpec& spec_b) {
  mlir::MlirOp lhs_dot = ops.lhs;
  mlir::MlirOp rhs_dot = ops.rhs;
  if (BlockSizeForRecipe(spec_a.primary_recipe) > 0) {
    TT_ASSIGN_OR_RETURN(lhs_dot,
                        PrepareBlockwiseOperand(ops.lhs, ops.scale_a_primary,
                                                Operand::kLhs, spec_a));
  }
  if (BlockSizeForRecipe(spec_b.primary_recipe) > 0) {
    TT_ASSIGN_OR_RETURN(rhs_dot,
                        PrepareBlockwiseOperand(ops.rhs, ops.scale_b_primary,
                                                Operand::kRhs, spec_b));
  }

  const mlir::ElementType lhs_et = GetElementTypeOrDie(lhs_dot);
  const mlir::ElementType rhs_et = GetElementTypeOrDie(rhs_dot);
  if (!(IsNativeFp8ElementType(lhs_et) && lhs_et == rhs_et)) {
    TT_ASSIGN_OR_RETURN(lhs_dot, CastIfNeeded(lhs_dot, mlir::ElementType::F32));
    TT_ASSIGN_OR_RETURN(rhs_dot, CastIfNeeded(rhs_dot, mlir::ElementType::F32));
  }

  TT_ASSIGN_OR_RETURN(mlir::MlirOp mm_f32,
                      BuildDotGeneralF32(lhs_dot, rhs_dot, precision));
  return ApplyPostGemmScalingF32(
      mm_f32, ops.scale_a_primary, ops.scale_a_secondary, ops.scale_b_primary,
      ops.scale_b_secondary, alpha_op, spec_a, spec_b);
}

absl::StatusOr<mlir::stablehlo::Precision> ResolveScaledDotPrecision(
    const bool use_fast_accum, OpParamCacheKeys& param_keys) {
  if (use_fast_accum) {
    const auto precision = mlir::stablehlo::Precision::
        DEFAULT;  // EXPLICIT_PRECISION_OK=use_fast_accum
                  // explicitly requests fast
                  // accumulator precision on TPU
    TT_RETURN_IF_ERROR(param_keys.SetParam("precision", precision));
    return precision;
  }
  return GetAndAddPrecisionTo(param_keys);
}

absl::Status ValidateScaledMmInputs(
    const at::Tensor& self, const at::Tensor& mat2, const at::Tensor& scale_a,
    const at::Tensor& scale_b, const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& scale_result) {
  TT_RETURN_IF_ERROR(ValidateIsMatrix(self, "self"));
  TT_RETURN_IF_ERROR(ValidateIsMatrix(mat2, "mat2"));

  const int64_t k_a = self.size(1);
  const int64_t k_b = mat2.size(0);
  TT_RET_CHECK(k_a == k_b, error::kInvalidArgument)
      << "expected column size of first matrix to match row size of second "
         "matrix, got shapes "
      << ToString(self.sizes()) << " and " << ToString(mat2.sizes());

  const int64_t m_dim = self.size(0);
  const int64_t n_dim = mat2.size(1);
  TT_RET_CHECK(scale_a.numel() == 1 || scale_a.numel() == m_dim,
               error::kPythonNotImplementedError)
      << "expected scale_a to have numel 1 (tensorwise) or " << m_dim
      << " (row-wise), got numel " << scale_a.numel();
  TT_RET_CHECK(scale_b.numel() == 1 || scale_b.numel() == n_dim,
               error::kPythonNotImplementedError)
      << "expected scale_b to have numel 1 (tensorwise) or " << n_dim
      << " (per-channel), got numel " << scale_b.numel();

  // A 2-D row-wise scale_a must be [M, 1] and a 2-D per-channel scale_b must be
  // [1, N]. Reject other orientations (e.g. [1, M]) so a transposed scale is a
  // clean error rather than a silent wrong-axis broadcast. 1-D scales ([M]/[N])
  // are unambiguous and allowed.
  if (scale_a.numel() == m_dim && m_dim != 1 && scale_a.dim() == 2) {
    TT_RET_CHECK(scale_a.size(0) == m_dim && scale_a.size(1) == 1,
                 error::kInvalidArgument)
        << "expected row-wise scale_a to have shape [" << m_dim << ", 1], got "
        << ToString(scale_a.sizes());
  }
  if (scale_b.numel() == n_dim && n_dim != 1 && scale_b.dim() == 2) {
    TT_RET_CHECK(scale_b.size(0) == 1 && scale_b.size(1) == n_dim,
                 error::kInvalidArgument)
        << "expected per-channel scale_b to have shape [1, " << n_dim
        << "], got " << ToString(scale_b.sizes());
  }

  if (scale_result.has_value() && scale_result->defined()) {
    TT_RET_CHECK(scale_result->numel() == 1, error::kPythonNotImplementedError)
        << "expected scale_result to have numel 1, got numel "
        << scale_result->numel();
  }

  return absl::OkStatus();
}

auto GetScaledMmOpBuilder(bool has_bias, bool has_scale_result,
                          mlir::ElementType target_elem_dtype,
                          mlir::stablehlo::Precision current_precision) {
  return [has_bias, has_scale_result, target_elem_dtype, current_precision](
             absl::Span<mlir::MlirOp> builder_inputs,
             mlir::MlirBuilder& builder) -> absl::StatusOr<mlir::MlirOp> {
    mlir::MlirOp lhs_op = builder_inputs[0];
    mlir::MlirOp rhs_op = builder_inputs[1];
    mlir::MlirOp scale_a_op = builder_inputs[2];
    mlir::MlirOp scale_b_op = builder_inputs[3];

    std::optional<mlir::MlirOp> bias_op;
    std::optional<mlir::MlirOp> scale_result_op;

    if (has_bias) {
      bias_op = builder_inputs[4];
    }
    if (has_scale_result) {
      scale_result_op = builder_inputs[has_bias ? 5 : 4];
    }

    TT_ASSIGN_OR_RETURN(std::optional<mlir::Type> out_dtype_mlir,
                        GetMlirType(builder.getContext(), target_elem_dtype));

    return BuildScaledMmShlo(lhs_op, rhs_op, scale_a_op, scale_b_op, bias_op,
                             scale_result_op, out_dtype_mlir,
                             current_precision);
  };
}

std::vector<at::Tensor> BuildScaledMmInputs(
    const at::Tensor& self, const at::Tensor& mat2, const at::Tensor& scale_a,
    const at::Tensor& scale_b, const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& scale_result, bool has_bias,
    bool has_scale_result) {
  std::vector<at::Tensor> inputs = {self, mat2, scale_a, scale_b};
  if (has_bias) {
    inputs.push_back(*bias);
  }
  if (has_scale_result) {
    inputs.push_back(*scale_result);
  }
  return inputs;
}

absl::Status ScaledMmOut(const at::Tensor& self, const at::Tensor& mat2,
                         const at::Tensor& scale_a, const at::Tensor& scale_b,
                         std::optional<at::Tensor> bias,
                         std::optional<at::Tensor> scale_result,
                         std::optional<at::ScalarType> out_dtype,
                         OpParamCacheKeys param_keys, at::Tensor& out) {
  TT_RETURN_IF_ERROR(
      ValidateScaledMmInputs(self, mat2, scale_a, scale_b, bias, scale_result));

  Dimensions output_dims = {self.size(0), mat2.size(1)};
  at::ScalarType target_scalar_type =
      out_dtype.has_value() ? *out_dtype : self.scalar_type();
  TT_RETURN_IF_ERROR(ValidateOutDtype(out, target_scalar_type,
                                      /*allow_out_dtype_cast=*/false));
  TT_ASSIGN_OR_RETURN(mlir::ElementType target_elem_dtype,
                      ConvertTo<mlir::ElementType>(target_scalar_type));

  TT_ASSIGN_OR_RETURN(mlir::ElementType self_elem_dtype,
                      ConvertTo<mlir::ElementType>(self.scalar_type()));
  TT_ASSIGN_OR_RETURN(mlir::ElementType comp_dtype,
                      InferComputationDtype(self_elem_dtype));

  const mlir::stablehlo::Precision current_precision =
      GetAndAddPrecisionTo(param_keys);

  bool has_bias = bias.has_value() && bias->defined();
  bool has_scale_result = scale_result.has_value() && scale_result->defined();

  std::vector<at::Tensor> inputs =
      BuildScaledMmInputs(self, mat2, scale_a, scale_b, bias, scale_result,
                          has_bias, has_scale_result);
  auto op_builder = GetScaledMmOpBuilder(has_bias, has_scale_result,
                                         target_elem_dtype, current_precision);

  return DispatchOpOut<kDynamicSize>(
      std::move(op_builder), inputs, out,
      {.out_dtype = target_elem_dtype,
       .out_dims = output_dims,
       .computation_dtype = comp_dtype,
       .op_param_cache_keys = std::move(param_keys)});
}

struct PreparedScaledOp {
  NAryMlirOpBuilder<kDynamicSize, 1> op_builder;
  std::vector<at::Tensor> inputs;
  mlir::ElementType out_dtype;
  Dimensions out_dims;
  OpParamCacheKeys param_keys;
};

absl::StatusOr<PreparedScaledOp> PrepareScaledMmV2(
    const at::Tensor& self, const at::Tensor& mat2,
    const absl::Span<const at::Tensor> scale_a, const at::IntArrayRef recipe_a,
    const at::IntArrayRef swizzle_a, const absl::Span<const at::Tensor> scale_b,
    const at::IntArrayRef recipe_b, const at::IntArrayRef swizzle_b,
    const std::optional<at::Tensor>& bias,
    const std::optional<at::ScalarType> out_dtype,
    const at::IntArrayRef contraction_dim, const bool use_fast_accum,
    OpParamCacheKeys param_keys, const at::Tensor* out_tensor) {
  TT_ASSIGN_OR_RETURN(
      ScaledMmV2Specs specs,
      ValidateScaledMmV2Inputs(self, mat2, scale_a, recipe_a, swizzle_a,
                               scale_b, recipe_b, swizzle_b, bias, out_dtype,
                               contraction_dim));

  Dimensions output_dims = {self.size(0), mat2.size(1)};
  const at::ScalarType target_scalar_type =
      out_dtype.has_value() ? *out_dtype : self.scalar_type();
  if (out_tensor != nullptr) {
    TT_RETURN_IF_ERROR(ValidateOutDtype(*out_tensor, target_scalar_type,
                                        /*allow_out_dtype_cast=*/false));
  }
  TT_ASSIGN_OR_RETURN(const mlir::ElementType target_elem_dtype,
                      ConvertTo<mlir::ElementType>(target_scalar_type));

  TT_RETURN_IF_ERROR(param_keys.SetParam(
      "swizzle_a", static_cast<int64_t>(specs.spec_a.primary_swizzle)));
  TT_RETURN_IF_ERROR(param_keys.SetParam(
      "swizzle_b", static_cast<int64_t>(specs.spec_b.primary_swizzle)));
  TT_ASSIGN_OR_RETURN(const mlir::stablehlo::Precision precision,
                      ResolveScaledDotPrecision(use_fast_accum, param_keys));

  const bool has_bias = bias.has_value() && bias->defined();
  std::vector<at::Tensor> inputs;
  inputs.reserve(2 + scale_a.size() + scale_b.size() + (has_bias ? 1 : 0));
  inputs.push_back(self);
  inputs.push_back(mat2);
  for (const at::Tensor& s : scale_a) {
    inputs.push_back(s);
  }
  for (const at::Tensor& s : scale_b) {
    inputs.push_back(s);
  }
  if (has_bias) {
    inputs.push_back(*bias);
  }

  NAryMlirOpBuilder<kDynamicSize, 1> op_builder =
      [has_bias, target_elem_dtype, precision, spec_a = specs.spec_a,
       spec_b = specs.spec_b](
          const absl::Span<mlir::MlirOp> builder_inputs,
          mlir::MlirBuilder& /*builder*/) -> absl::StatusOr<mlir::MlirOp> {
    size_t idx = 0;
    const ScaledMmOperandOps ops =
        UnpackScaledMmOperands(builder_inputs, idx, spec_a, spec_b);
    std::optional<mlir::MlirOp> bias_op;
    if (has_bias) {
      bias_op = builder_inputs[idx++];
    }

    TT_ASSIGN_OR_RETURN(
        mlir::MlirOp result_f32,
        BuildScaledMmV2CoreF32Shlo(ops, /*alpha_op=*/std::nullopt, precision,
                                   spec_a, spec_b));
    if (bias_op.has_value()) {
      TT_ASSIGN_OR_RETURN(mlir::MlirOp bias_f32,
                          CastIfNeeded(*bias_op, mlir::ElementType::F32));
      TT_ASSIGN_OR_RETURN(mlir::MlirOp bias_bcast,
                          BroadcastIfNeeded(bias_f32, result_f32));
      result_f32 = mlir::stablehlo::Add(result_f32, bias_bcast);
    }
    return CastIfNeeded(result_f32, target_elem_dtype);
  };

  return PreparedScaledOp{.op_builder = std::move(op_builder),
                          .inputs = std::move(inputs),
                          .out_dtype = target_elem_dtype,
                          .out_dims = std::move(output_dims),
                          .param_keys = std::move(param_keys)};
}

#if TT_TORCH_VERSION_GE(2, 16)

enum class BetaMode { kZero, kOne, kTensor };
enum class GemmAlphaMode { kSkipGemm, kOne, kTensor };

absl::Status ValidateTpuSameDevice(const at::Tensor& ref, const at::Tensor& t,
                                   const std::string_view name) {
  TT_RET_CHECK(t.device() == ref.device(), error::kInvalidArgument)
      << "expected " << name << " to be on device " << ref.device() << ", got "
      << t.device();
  return GetBaseBuffer(t).status();
}

absl::Status ValidateScaledAddmmDevices(
    const at::Tensor& self, const at::Tensor& mat1, const at::Tensor& mat2,
    const absl::Span<const at::Tensor> scale_a,
    const absl::Span<const at::Tensor> scale_b, const at::Tensor* out_tensor) {
  TT_RETURN_IF_ERROR(GetBaseBuffer(self).status());
  TT_RETURN_IF_ERROR(ValidateTpuSameDevice(self, mat1, "mat1"));
  TT_RETURN_IF_ERROR(ValidateTpuSameDevice(self, mat2, "mat2"));
  for (const at::Tensor& s : scale_a) {
    TT_RETURN_IF_ERROR(ValidateTpuSameDevice(self, s, "scale_a"));
  }
  for (const at::Tensor& s : scale_b) {
    TT_RETURN_IF_ERROR(ValidateTpuSameDevice(self, s, "scale_b"));
  }
  if (out_tensor != nullptr) {
    TT_RETURN_IF_ERROR(ValidateTpuSameDevice(self, *out_tensor, "out"));
  }
  return absl::OkStatus();
}

absl::StatusOr<ScaledMmV2Specs> ValidateScaledAddmmInputs(
    const at::Tensor& self, const at::Tensor& mat1, const at::Tensor& mat2,
    const absl::Span<const at::Tensor> scale_a, const at::IntArrayRef recipe_a,
    const at::IntArrayRef swizzle_a, const absl::Span<const at::Tensor> scale_b,
    const at::IntArrayRef recipe_b, const at::IntArrayRef swizzle_b,
    const at::IntArrayRef contraction_dim, const MaybePromotedScalar& beta,
    const MaybePromotedScalar& alpha, const at::Tensor* out_tensor) {
  // 1. Validate TPU residency & matching device index on every tensor before
  // any alpha/beta/empty short-circuit.
  TT_RETURN_IF_ERROR(ValidateScaledAddmmDevices(self, mat1, mat2, scale_a,
                                                scale_b, out_tensor));

  // 2. Real alpha and beta only.
  TT_RET_CHECK(!beta.scalar().isComplex() && !alpha.scalar().isComplex(),
               error::kInvalidArgument)
      << "expected real alpha and beta, got "
      << ToString(beta.scalar().isComplex() ? beta.scalar().type()
                                            : alpha.scalar().type());

  // 3. Validate contraction_dim.
  TT_RETURN_IF_ERROR(ValidateContractionDim(contraction_dim));

  // 4. Validate self matrix constraints.
  TT_RETURN_IF_ERROR(ValidateIsMatrix(self, "self"));
  TT_RET_CHECK(self.scalar_type() == at::kBFloat16 ||
                   self.scalar_type() == at::kHalf ||
                   self.scalar_type() == at::kFloat,
               error::kInvalidArgument)
      << "expected self dtype to be " << ToString(at::kBFloat16) << ", "
      << ToString(at::kHalf) << ", or " << ToString(at::kFloat) << ", got "
      << ToString(self.scalar_type());
  const int64_t expected_stride0 = std::max<int64_t>(1, self.size(1));
  TT_RET_CHECK(self.stride(1) == 1 && self.stride(0) == expected_stride0,
               error::kInvalidArgument)
      << "expected self to have canonical contiguous row-major strides ["
      << expected_stride0 << ", 1], got " << ToString(self.strides());

  // 5. Validate mat1, mat2, shapes, recipes, swizzles, and scales.
  TT_ASSIGN_OR_RETURN(ScaledMmV2Specs specs,
                      ValidateScaledMmV2CommonInputs(
                          mat1, mat2, "mat1", scale_a, recipe_a, swizzle_a,
                          scale_b, recipe_b, swizzle_b, contraction_dim));
  TT_RET_CHECK(self.size(0) == mat1.size(0) && self.size(1) == mat2.size(1),
               error::kInvalidArgument)
      << "expected self to have shape [" << mat1.size(0) << ", " << mat2.size(1)
      << "], got " << ToString(self.sizes());

  // 6. Validate out dtype if .out overload.
  if (out_tensor != nullptr) {
    TT_RETURN_IF_ERROR(ValidateOutDtype(*out_tensor, self.scalar_type(),
                                        /*allow_out_dtype_cast=*/false));
  }
  return specs;
}

[[nodiscard]] std::vector<at::Tensor> PackScaledAddmmInputs(
    const at::Tensor& self, const at::Tensor& mat1, const at::Tensor& mat2,
    const absl::Span<const at::Tensor> scale_a,
    const absl::Span<const at::Tensor> scale_b, const BetaMode beta_mode,
    const GemmAlphaMode alpha_mode, std::optional<at::Tensor> beta_tensor,
    std::optional<at::Tensor> alpha_tensor) {
  std::vector<at::Tensor> inputs;
  const bool pass_beta = (beta_mode == BetaMode::kTensor);
  if (alpha_mode == GemmAlphaMode::kSkipGemm) {
    inputs.reserve(pass_beta ? 2 : 1);
    inputs.push_back(self);
    if (pass_beta) {
      inputs.push_back(std::move(*beta_tensor));
    }
    return inputs;
  }

  const bool use_self = (beta_mode != BetaMode::kZero);
  const bool pass_alpha = (alpha_mode == GemmAlphaMode::kTensor);
  inputs.reserve((use_self ? 1 : 0) + 2 + scale_a.size() + scale_b.size() +
                 (pass_beta ? 1 : 0) + (pass_alpha ? 1 : 0));
  if (use_self) {
    inputs.push_back(self);
  }
  inputs.push_back(mat1);
  inputs.push_back(mat2);
  for (const at::Tensor& s : scale_a) {
    inputs.push_back(s);
  }
  for (const at::Tensor& s : scale_b) {
    inputs.push_back(s);
  }
  if (pass_beta) {
    inputs.push_back(std::move(*beta_tensor));
  }
  if (pass_alpha) {
    inputs.push_back(std::move(*alpha_tensor));
  }
  return inputs;
}

absl::StatusOr<mlir::MlirOp> BuildScaledAddmmNoGemmShlo(
    const absl::Span<mlir::MlirOp> builder_inputs, const BetaMode beta_mode,
    const mlir::ElementType out_dtype) {
  mlir::MlirOp self_op = builder_inputs[0];
  switch (beta_mode) {
    case BetaMode::kZero:
      // Case 1: beta == 0 and (alpha == 0 or empty GEMM). Use self_op as a
      // shape/bounds reference only without reading its values.
      return MakeConstantLike(self_op, 0.0, out_dtype);
    case BetaMode::kOne:
      // Case 2a: beta == 1 and (alpha == 0 or empty GEMM).
      return self_op;
    case BetaMode::kTensor: {
      // Case 2b: general beta != 0 and (alpha == 0 or empty GEMM).
      TT_ASSIGN_OR_RETURN(mlir::MlirOp self_f32,
                          CastIfNeeded(self_op, mlir::ElementType::F32));
      TT_ASSIGN_OR_RETURN(mlir::MlirOp beta_bcast,
                          BroadcastIfNeeded(builder_inputs[1], self_f32));
      mlir::MlirOp scaled_self = mlir::stablehlo::Mul(self_f32, beta_bcast);
      return CastIfNeeded(scaled_self, out_dtype);
    }
  }
}

absl::StatusOr<mlir::MlirOp> BuildScaledAddmmGemmShlo(
    const absl::Span<mlir::MlirOp> builder_inputs, const BetaMode beta_mode,
    const GemmAlphaMode alpha_mode, const mlir::ElementType out_dtype,
    const mlir::stablehlo::Precision precision, const ScaledOperandSpec& spec_a,
    const ScaledOperandSpec& spec_b) {
  size_t idx = 0;
  std::optional<mlir::MlirOp> self_op;
  if (beta_mode != BetaMode::kZero) {
    self_op = builder_inputs[idx++];
  }
  const ScaledMmOperandOps ops =
      UnpackScaledMmOperands(builder_inputs, idx, spec_a, spec_b);
  std::optional<mlir::MlirOp> beta_op;
  if (beta_mode == BetaMode::kTensor) {
    beta_op = builder_inputs[idx++];
  }
  std::optional<mlir::MlirOp> alpha_op;
  if (alpha_mode == GemmAlphaMode::kTensor) {
    alpha_op = builder_inputs[idx++];
  }

  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp mm_f32,
      BuildScaledMmV2CoreF32Shlo(ops, alpha_op, precision, spec_a, spec_b));
  if (beta_mode == BetaMode::kZero) {
    // Case 3: beta == 0 and non-empty GEMM with alpha != 0.
    return CastIfNeeded(mm_f32, out_dtype);
  }

  // Case 4: beta != 0 and non-empty GEMM with alpha != 0.
  TT_ASSIGN_OR_RETURN(mlir::MlirOp self_f32,
                      CastIfNeeded(*self_op, mlir::ElementType::F32));
  if (beta_mode == BetaMode::kTensor) {
    TT_ASSIGN_OR_RETURN(mlir::MlirOp beta_bcast,
                        BroadcastIfNeeded(*beta_op, self_f32));
    self_f32 = mlir::stablehlo::Mul(self_f32, beta_bcast);
  }
  mlir::MlirOp sum_f32 = mlir::stablehlo::Add(self_f32, mm_f32);
  return CastIfNeeded(sum_f32, out_dtype);
}

absl::StatusOr<PreparedScaledOp> PrepareScaledAddmm(
    const at::Tensor& self, const at::Tensor& mat1, const at::Tensor& mat2,
    const at::ITensorListRef& scale_a, const at::IntArrayRef recipe_a,
    const at::IntArrayRef swizzle_a, const at::ITensorListRef& scale_b,
    const at::IntArrayRef recipe_b, const at::IntArrayRef swizzle_b,
    const at::IntArrayRef contraction_dim, MaybePromotedScalar beta,
    MaybePromotedScalar alpha, const bool use_fast_accum,
    OpParamCacheKeys param_keys, const at::Tensor* out_tensor) {
  const std::vector<at::Tensor> scale_a_vec = ToTensorVector(scale_a);
  const std::vector<at::Tensor> scale_b_vec = ToTensorVector(scale_b);
  TT_ASSIGN_OR_RETURN(
      ScaledMmV2Specs specs,
      ValidateScaledAddmmInputs(self, mat1, mat2, scale_a_vec, recipe_a,
                                swizzle_a, scale_b_vec, recipe_b, swizzle_b,
                                contraction_dim, beta, alpha, out_tensor));

  // Materialize promoted scalars after validation succeeds so CheckTensorsUsed
  // is satisfied even on empty-GEMM short-circuits.
  std::optional<at::Tensor> beta_tensor;
  if (!beta.ValueMatchesExclude()) {
    TT_ASSIGN_OR_RETURN(beta_tensor, beta.GetTensor(at::kFloat));
  }
  std::optional<at::Tensor> alpha_tensor;
  if (!alpha.ValueMatchesExclude()) {
    TT_ASSIGN_OR_RETURN(alpha_tensor, alpha.GetTensor(at::kFloat));
  }

  TT_ASSIGN_OR_RETURN(const mlir::ElementType out_dtype,
                      ConvertTo<mlir::ElementType>(self.scalar_type()));
  Dimensions out_dims = {self.size(0), self.size(1)};

  const bool is_empty_gemm =
      (mat1.size(0) == 0 || mat1.size(1) == 0 || mat2.size(1) == 0);
  const BetaMode beta_mode =
      beta.IsZero() ? BetaMode::kZero
                    : (beta.IsOne() ? BetaMode::kOne : BetaMode::kTensor);
  const GemmAlphaMode alpha_mode =
      (alpha.IsZero() || is_empty_gemm)
          ? GemmAlphaMode::kSkipGemm
          : (alpha.IsOne() ? GemmAlphaMode::kOne : GemmAlphaMode::kTensor);

  TT_RETURN_IF_ERROR(param_keys.SetParam(
      "swizzle_a", static_cast<int64_t>(specs.spec_a.primary_swizzle)));
  TT_RETURN_IF_ERROR(param_keys.SetParam(
      "swizzle_b", static_cast<int64_t>(specs.spec_b.primary_swizzle)));
  TT_RETURN_IF_ERROR(
      param_keys.SetParam("run_gemm", alpha_mode != GemmAlphaMode::kSkipGemm));
  TT_ASSIGN_OR_RETURN(const mlir::stablehlo::Precision precision,
                      ResolveScaledDotPrecision(use_fast_accum, param_keys));

  std::vector<at::Tensor> inputs = PackScaledAddmmInputs(
      self, mat1, mat2, scale_a_vec, scale_b_vec, beta_mode, alpha_mode,
      std::move(beta_tensor), std::move(alpha_tensor));

  NAryMlirOpBuilder<kDynamicSize, 1> op_builder =
      [beta_mode, alpha_mode, out_dtype, precision, spec_a = specs.spec_a,
       spec_b = specs.spec_b](
          const absl::Span<mlir::MlirOp> builder_inputs,
          mlir::MlirBuilder& /*builder*/) -> absl::StatusOr<mlir::MlirOp> {
    if (alpha_mode == GemmAlphaMode::kSkipGemm) {
      return BuildScaledAddmmNoGemmShlo(builder_inputs, beta_mode, out_dtype);
    }
    return BuildScaledAddmmGemmShlo(builder_inputs, beta_mode, alpha_mode,
                                    out_dtype, precision, spec_a, spec_b);
  };

  return PreparedScaledOp{.op_builder = std::move(op_builder),
                          .inputs = std::move(inputs),
                          .out_dtype = out_dtype,
                          .out_dims = std::move(out_dims),
                          .param_keys = std::move(param_keys)};
}

#endif  // TT_TORCH_VERSION_GE(2, 16)

}  // namespace

at::Tensor AtenScaledMm(const at::Tensor& self, const at::Tensor& mat2,
                        const at::Tensor& scale_a, const at::Tensor& scale_b,
                        const std::optional<at::Tensor>& bias,
                        const std::optional<at::Tensor>& scale_result,
                        std::optional<at::ScalarType> out_dtype,
                        bool use_fast_accum) {
  TT_KERNEL(OpName::kScaledMm, param_keys,
            (self, mat2, scale_a, scale_b, bias, scale_result, out_dtype,
             IgnoreInCacheKey(use_fast_accum, "Doesn't affect SHLO")),
            {
              at::ScalarType target_scalar_type =
                  out_dtype.has_value() ? *out_dtype : self.scalar_type();
              const int64_t n = mat2.size(1);
              TT_ASSIGN_OR_THROW(
                  at::Tensor out,
                  MakeEmptyTensor({self.size(0), n}, target_scalar_type,
                                  self.device()));
              // use_fast_accum is accepted and ignored: the MXU always
              // accumulates in F32.
              TT_THROW_IF_ERROR(ScaledMmOut(self, mat2, scale_a, scale_b, bias,
                                            scale_result, out_dtype,
                                            std::move(param_keys), out));
              return out;
            });
}

at::Tensor& AtenScaledMmOut(const at::Tensor& self, const at::Tensor& mat2,
                            const at::Tensor& scale_a,
                            const at::Tensor& scale_b,
                            const std::optional<at::Tensor>& bias,
                            const std::optional<at::Tensor>& scale_result,
                            std::optional<at::ScalarType> out_dtype,
                            bool use_fast_accum, at::Tensor& out) {
  TT_KERNEL(OpName::kScaledMmOut, param_keys,
            (self, mat2, scale_a, scale_b, bias, scale_result, out_dtype,
             IgnoreInCacheKey(use_fast_accum, "Doesn't affect SHLO"), out),
            {
              // use_fast_accum is accepted and ignored: the MXU always
              // accumulates in F32.
              TT_THROW_IF_ERROR(ScaledMmOut(self, mat2, scale_a, scale_b, bias,
                                            scale_result, out_dtype,
                                            std::move(param_keys), out));
              return out;
            });
}

#if TT_TORCH_VERSION_GE(2, 14)  // See scaled_mm_aten_kernels.h.
at::Tensor AtenScaledMmV2(
    const at::Tensor& self, const at::Tensor& mat2,
    const at::ITensorListRef& scale_a, const at::IntArrayRef recipe_a,
    const at::IntArrayRef swizzle_a, const at::ITensorListRef& scale_b,
    const at::IntArrayRef recipe_b, const at::IntArrayRef swizzle_b,
    const std::optional<at::Tensor>& bias,
    const std::optional<at::ScalarType> out_dtype,
    const at::IntArrayRef contraction_dim, const bool use_fast_accum) {
#else
at::Tensor AtenScaledMmV2(
    const at::Tensor& self, const at::Tensor& mat2,
    const at::TensorList scale_a, const at::IntArrayRef recipe_a,
    const at::IntArrayRef swizzle_a, const at::TensorList scale_b,
    const at::IntArrayRef recipe_b, const at::IntArrayRef swizzle_b,
    const std::optional<at::Tensor>& bias,
    const std::optional<at::ScalarType> out_dtype,
    const at::IntArrayRef contraction_dim, const bool use_fast_accum) {
#endif
  TT_KERNEL(
      OpName::kScaledMmV2, param_keys,
      (self, mat2, scale_a, recipe_a,
       IgnoreInCacheKey(swizzle_a, "Normalized and recorded in param_keys"),
       scale_b, recipe_b,
       IgnoreInCacheKey(swizzle_b, "Normalized and recorded in param_keys"),
       bias, out_dtype,
       IgnoreInCacheKey(contraction_dim,
                        "Validated upfront; doesn't affect SHLO"),
       IgnoreInCacheKey(use_fast_accum, "Resolved into precision param_key")),
      {
        const std::vector<at::Tensor> scale_a_vec = ToTensorVector(scale_a);
        const std::vector<at::Tensor> scale_b_vec = ToTensorVector(scale_b);
        TT_ASSIGN_OR_THROW(
            PreparedScaledOp prepared,
            PrepareScaledMmV2(self, mat2, scale_a_vec, recipe_a, swizzle_a,
                              scale_b_vec, recipe_b, swizzle_b, bias, out_dtype,
                              contraction_dim, use_fast_accum,
                              std::move(param_keys), /*out_tensor=*/nullptr));
        TT_ASSIGN_OR_THROW(
            DeviceBufferRef result_buffer,
            DispatchOp<kDynamicSize>(
                std::move(prepared.op_builder), prepared.inputs,
                DispatchOpOptions<1>{
                    .out_dtype = prepared.out_dtype,
                    .out_dims = prepared.out_dims,
                    .op_param_cache_keys = std::move(prepared.param_keys)}));
        return MakeTensor(std::move(result_buffer));
      });
}

#if TT_TORCH_VERSION_GE(2, 14)  // See scaled_mm_aten_kernels.h.
at::Tensor& AtenScaledMmV2Out(const at::Tensor& self, const at::Tensor& mat2,
                              const at::ITensorListRef& scale_a,
                              const at::IntArrayRef recipe_a,
                              const at::IntArrayRef swizzle_a,
                              const at::ITensorListRef& scale_b,
                              const at::IntArrayRef recipe_b,
                              const at::IntArrayRef swizzle_b,
                              const std::optional<at::Tensor>& bias,
                              const std::optional<at::ScalarType> out_dtype,
                              const at::IntArrayRef contraction_dim,
                              const bool use_fast_accum, at::Tensor& out) {
#else
at::Tensor& AtenScaledMmV2Out(const at::Tensor& self, const at::Tensor& mat2,
                              const at::TensorList scale_a,
                              const at::IntArrayRef recipe_a,
                              const at::IntArrayRef swizzle_a,
                              const at::TensorList scale_b,
                              const at::IntArrayRef recipe_b,
                              const at::IntArrayRef swizzle_b,
                              const std::optional<at::Tensor>& bias,
                              const std::optional<at::ScalarType> out_dtype,
                              const at::IntArrayRef contraction_dim,
                              const bool use_fast_accum, at::Tensor& out) {
#endif
  TT_KERNEL(
      OpName::kScaledMmV2Out, param_keys,
      (self, mat2, scale_a, recipe_a,
       IgnoreInCacheKey(swizzle_a, "Normalized and recorded in param_keys"),
       scale_b, recipe_b,
       IgnoreInCacheKey(swizzle_b, "Normalized and recorded in param_keys"),
       bias, out_dtype,
       IgnoreInCacheKey(contraction_dim,
                        "Validated upfront; doesn't affect SHLO"),
       IgnoreInCacheKey(use_fast_accum, "Resolved into precision param_key"),
       out),
      {
        const std::vector<at::Tensor> scale_a_vec = ToTensorVector(scale_a);
        const std::vector<at::Tensor> scale_b_vec = ToTensorVector(scale_b);
        TT_ASSIGN_OR_THROW(
            PreparedScaledOp prepared,
            PrepareScaledMmV2(self, mat2, scale_a_vec, recipe_a, swizzle_a,
                              scale_b_vec, recipe_b, swizzle_b, bias, out_dtype,
                              contraction_dim, use_fast_accum,
                              std::move(param_keys), /*out_tensor=*/&out));
        TT_THROW_IF_ERROR(DispatchOpOut<kDynamicSize>(
            std::move(prepared.op_builder), prepared.inputs, out,
            DispatchOpOptions<1>{
                .op_name = OpName::kScaledMmV2,
                .out_dtype = prepared.out_dtype,
                .out_dims = prepared.out_dims,
                .op_param_cache_keys = std::move(prepared.param_keys)}));
        return out;
      });
}

#if TT_TORCH_VERSION_GE(2, 16)

at::Tensor AtenScaledAddmm(
    const at::Tensor& self, const at::Tensor& mat1, const at::Tensor& mat2,
    const at::ITensorListRef& scale_a, const at::IntArrayRef recipe_a,
    const at::IntArrayRef swizzle_a, const at::ITensorListRef& scale_b,
    const at::IntArrayRef recipe_b, const at::IntArrayRef swizzle_b,
    const at::IntArrayRef contraction_dim, const at::Scalar& beta,
    const at::Scalar& alpha, const bool use_fast_accum) {
  auto promoted_beta =
      PromoteScalar(beta).AvoidPromoting(ScalarValue::kZero, ScalarValue::kOne);
  auto promoted_alpha = PromoteScalar(alpha).AvoidPromoting(ScalarValue::kZero,
                                                            ScalarValue::kOne);
  TT_KERNEL(
      OpName::kScaledAddmm, param_keys,
      (self, mat1, mat2, scale_a, recipe_a,
       IgnoreInCacheKey(swizzle_a, "Normalized and recorded in param_keys"),
       scale_b, recipe_b,
       IgnoreInCacheKey(swizzle_b, "Normalized and recorded in param_keys"),
       IgnoreInCacheKey(contraction_dim,
                        "Validated upfront; doesn't affect SHLO"),
       promoted_beta, promoted_alpha,
       IgnoreInCacheKey(use_fast_accum, "Resolved into precision param_key")),
      {
        TT_ASSIGN_OR_THROW(
            PreparedScaledOp prepared,
            PrepareScaledAddmm(self, mat1, mat2, scale_a, recipe_a, swizzle_a,
                               scale_b, recipe_b, swizzle_b, contraction_dim,
                               std::move(promoted_beta),
                               std::move(promoted_alpha), use_fast_accum,
                               std::move(param_keys), /*out_tensor=*/nullptr));
        TT_ASSIGN_OR_THROW(
            DeviceBufferRef result_buffer,
            DispatchOp<kDynamicSize>(
                std::move(prepared.op_builder), prepared.inputs,
                DispatchOpOptions<1>{
                    .out_dtype = prepared.out_dtype,
                    .out_dims = prepared.out_dims,
                    .op_param_cache_keys = std::move(prepared.param_keys)}));
        return MakeTensor(std::move(result_buffer));
      });
}

at::Tensor& AtenScaledAddmm_(
    at::Tensor& self, const at::Tensor& mat1, const at::Tensor& mat2,
    const at::ITensorListRef& scale_a, const at::IntArrayRef recipe_a,
    const at::IntArrayRef swizzle_a, const at::ITensorListRef& scale_b,
    const at::IntArrayRef recipe_b, const at::IntArrayRef swizzle_b,
    const at::IntArrayRef contraction_dim, const at::Scalar& beta,
    const at::Scalar& alpha, const bool use_fast_accum) {
  auto promoted_beta =
      PromoteScalar(beta).AvoidPromoting(ScalarValue::kZero, ScalarValue::kOne);
  auto promoted_alpha = PromoteScalar(alpha).AvoidPromoting(ScalarValue::kZero,
                                                            ScalarValue::kOne);
  TT_KERNEL(
      OpName::kScaledAddmm_, param_keys,
      (self, mat1, mat2, scale_a, recipe_a,
       IgnoreInCacheKey(swizzle_a, "Normalized and recorded in param_keys"),
       scale_b, recipe_b,
       IgnoreInCacheKey(swizzle_b, "Normalized and recorded in param_keys"),
       IgnoreInCacheKey(contraction_dim,
                        "Validated upfront; doesn't affect SHLO"),
       promoted_beta, promoted_alpha,
       IgnoreInCacheKey(use_fast_accum, "Resolved into precision param_key")),
      {
        TT_ASSIGN_OR_THROW(
            PreparedScaledOp prepared,
            PrepareScaledAddmm(self, mat1, mat2, scale_a, recipe_a, swizzle_a,
                               scale_b, recipe_b, swizzle_b, contraction_dim,
                               std::move(promoted_beta),
                               std::move(promoted_alpha), use_fast_accum,
                               std::move(param_keys), /*out_tensor=*/&self));
        TT_THROW_IF_ERROR(DispatchOpOut<kDynamicSize>(
            std::move(prepared.op_builder), prepared.inputs, self,
            DispatchOpOptions<1>{
                .op_name = OpName::kScaledAddmm,
                .out_dtype = prepared.out_dtype,
                .out_dims = prepared.out_dims,
                .op_param_cache_keys = std::move(prepared.param_keys),
                .version_bump = VersionBump::kSkip}));
        return self;
      });
}

at::Tensor& AtenScaledAddmmOut(
    const at::Tensor& self, const at::Tensor& mat1, const at::Tensor& mat2,
    const at::ITensorListRef& scale_a, const at::IntArrayRef recipe_a,
    const at::IntArrayRef swizzle_a, const at::ITensorListRef& scale_b,
    const at::IntArrayRef recipe_b, const at::IntArrayRef swizzle_b,
    const at::IntArrayRef contraction_dim, const at::Scalar& beta,
    const at::Scalar& alpha, const bool use_fast_accum, at::Tensor& out) {
  auto promoted_beta =
      PromoteScalar(beta).AvoidPromoting(ScalarValue::kZero, ScalarValue::kOne);
  auto promoted_alpha = PromoteScalar(alpha).AvoidPromoting(ScalarValue::kZero,
                                                            ScalarValue::kOne);
  TT_KERNEL(
      OpName::kScaledAddmmOut, param_keys,
      (self, mat1, mat2, scale_a, recipe_a,
       IgnoreInCacheKey(swizzle_a, "Normalized and recorded in param_keys"),
       scale_b, recipe_b,
       IgnoreInCacheKey(swizzle_b, "Normalized and recorded in param_keys"),
       IgnoreInCacheKey(contraction_dim,
                        "Validated upfront; doesn't affect SHLO"),
       promoted_beta, promoted_alpha,
       IgnoreInCacheKey(use_fast_accum, "Resolved into precision param_key"),
       out),
      {
        TT_ASSIGN_OR_THROW(
            PreparedScaledOp prepared,
            PrepareScaledAddmm(self, mat1, mat2, scale_a, recipe_a, swizzle_a,
                               scale_b, recipe_b, swizzle_b, contraction_dim,
                               std::move(promoted_beta),
                               std::move(promoted_alpha), use_fast_accum,
                               std::move(param_keys), /*out_tensor=*/&out));
        TT_THROW_IF_ERROR(DispatchOpOut<kDynamicSize>(
            std::move(prepared.op_builder), prepared.inputs, out,
            DispatchOpOptions<1>{
                .op_name = OpName::kScaledAddmm,
                .out_dtype = prepared.out_dtype,
                .out_dims = prepared.out_dims,
                .op_param_cache_keys = std::move(prepared.param_keys),
                .version_bump = VersionBump::kSkip}));
        return out;
      });
}

#endif  // TT_TORCH_VERSION_GE(2, 16)

}  // namespace torch_tpu
