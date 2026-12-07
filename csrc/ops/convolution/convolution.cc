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

#include "csrc/ops/convolution/convolution.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>

#include "absl/algorithm/container.h"
#include "absl/container/inlined_vector.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/common/aten_utils.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/to_string.h"
#include "csrc/ops/convolution/convolution_checks.h"
#include "csrc/ops/op_builder_utils.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Support/DebugStringHelper.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "stablehlo/transforms/StablehloBroadcastLowering.h"
#include "torch/csrc/distributed/c10d/Types.hpp"

namespace torch_tpu {

namespace stablehlo = mlir::stablehlo;

namespace {

struct SpatialPadding {
  int64_t lo;
  int64_t hi;
};

// Calculates the padding required for the adjoint (backward/transposed)
// convolution to match a target output dimension.
//
// Adjoint convolution padding logic:
// pad_total = output_dim + k_eff - 1 - ((input_dim - 1) * stride + 1)
// pad_lo = k_eff - 1 - padding
SpatialPadding CalculateAdjointPadding(int64_t input_dim, int64_t output_dim,
                                       int64_t kernel, int64_t stride,
                                       int64_t padding, int64_t dilation) {
  int64_t k_eff = (kernel - 1) * dilation + 1;
  int64_t pad_total = output_dim + k_eff - 1 - ((input_dim - 1) * stride + 1);
  int64_t pad_lo = k_eff - 1 - padding;
  return {pad_lo, pad_total - pad_lo};
}

// Calculates the asymmetric padding of a convolution operand of size
// `operand_dim` read by `num_windows` windows of the dilated `kernel`, placed
// with `stride` after the symmetric forward `padding`. pad_lo is `padding` and
// pad_hi is chosen so that the padded operand ends exactly at the end of the
// last window, (num_windows - 1) * stride + k_eff. In a strided convolution the
// windows may not cover the trailing elements of the padded operand
// (overhang), which would otherwise add elements to the inferred result. pad_hi
// may be negative (a crop), and strongly negative when `operand_dim` and
// `num_windows` are independent upper bounds, which relies on XLA cropping
// with negative window padding.
//
// Used for the weight gradient, where the operand is the input and the windows
// are the forward windows of the kernel, and for the input gradient of a
// transposed convolution, where the operand is grad_output and the windows
// produce the input gradient.
SpatialPadding CalculateWindowAlignedPadding(int64_t operand_dim,
                                             int64_t num_windows,
                                             int64_t kernel, int64_t stride,
                                             int64_t padding,
                                             int64_t dilation) {
  int64_t k_eff = (kernel - 1) * dilation + 1;
  int64_t last_window_end = (num_windows - 1) * stride + k_eff;
  int64_t overhang = (operand_dim + 2 * padding) - last_window_end;
  return {padding, padding - overhang};
}

enum class ConvFastPathKind {
  kNone,
  kPointwise,
  kPatchify,
};

// Returns whether convolution qualifies for pointwise or patchify fast path.
[[nodiscard]] ConvFastPathKind GetConvFastPathKind(
    const mlir::RankedTensorType input_type,
    const mlir::RankedTensorType weight_type,
    const absl::Span<const int64_t> stride,
    const absl::Span<const int64_t> padding,
    const absl::Span<const int64_t> dilation, const int64_t groups,
    const bool transposed, const bool has_result_dims = false) {
  if (transposed || groups != 1 || has_result_dims) {
    return ConvFastPathKind::kNone;
  }
  if (!input_type || !weight_type || !input_type.hasStaticShape() ||
      !weight_type.hasStaticShape()) {
    return ConvFastPathKind::kNone;
  }
  const int64_t num_spatial_dims = stride.size();
  if (num_spatial_dims < 1 || num_spatial_dims > 3) {
    return ConvFastPathKind::kNone;
  }
  if (input_type.getRank() != 2 + num_spatial_dims ||
      weight_type.getRank() != 2 + num_spatial_dims) {
    return ConvFastPathKind::kNone;
  }
  for (const int64_t p : padding) {
    if (p != 0) {
      return ConvFastPathKind::kNone;
    }
  }
  for (const int64_t d : dilation) {
    if (d != 1) {
      return ConvFastPathKind::kNone;
    }
  }
  bool is_pointwise = true;
  bool is_patchify = true;
  for (int i = 0; i < num_spatial_dims; ++i) {
    const int64_t k = weight_type.getDimSize(2 + i);
    const int64_t s = stride[i];
    const int64_t in_s = input_type.getDimSize(2 + i);
    if (k <= 0 || s <= 0) {
      return ConvFastPathKind::kNone;
    }
    if (k != 1 || s != 1) {
      is_pointwise = false;
    }
    if (s != k || in_s % k != 0) {
      is_patchify = false;
    }
  }
  if (is_pointwise) {
    return ConvFastPathKind::kPointwise;
  }
  if (is_patchify) {
    return ConvFastPathKind::kPatchify;
  }
  return ConvFastPathKind::kNone;
}

// Builds unpadded pointwise or patchify convolution using DotGeneral.
[[nodiscard]] absl::StatusOr<mlir::MlirOp> BuildConvolutionFastPath(
    mlir::MlirOp input, mlir::MlirOp weight, std::optional<mlir::MlirOp> bias,
    const absl::Span<const int64_t> stride, const ConvFastPathKind kind,
    const mlir::ElementType output_dtype,
    const mlir::stablehlo::Precision precision) {
  mlir::MlirBuilder& builder = input.getBuilder();
  mlir::MLIRContext& ctx = builder.getContext();
  const int64_t num_spatial_dims = stride.size();
  const mlir::RankedTensorType input_type = GetTensorTypeOrDie(input);
  const mlir::RankedTensorType weight_type = GetTensorTypeOrDie(weight);
  const int64_t n = input_type.getDimSize(0);
  const int64_t c_in = input_type.getDimSize(1);
  const int64_t c_out = weight_type.getDimSize(0);

  input = stablehlo::ConvertElementType(input, output_dtype);
  weight = stablehlo::ConvertElementType(weight, output_dtype);
  const auto elem_type = mlir::getElementType(ctx, output_dtype);

  const stablehlo::Precision precisions[2] = {precision, precision};
  const auto precision_config =
      stablehlo::PrecisionConfigAttr::get(&ctx, precisions);

  mlir::MlirOp dot_op;
  if (kind == ConvFastPathKind::kPointwise) {
    const auto weight_2d_type =
        mlir::RankedTensorType::get({c_out, c_in}, elem_type);
    mlir::MlirOp weight_2d = stablehlo::Reshape(weight_2d_type, weight);
    const auto dot_dims = stablehlo::DotDimensionNumbersAttr::get(
        &ctx, /*lhs_batching_dimensions=*/{}, /*rhs_batching_dimensions=*/{},
        /*lhs_contracting_dimensions=*/{1},
        /*rhs_contracting_dimensions=*/{1});
    dot_op =
        stablehlo::DotGeneral(input, weight_2d, dot_dims, precision_config);
  } else {
    Dimensions reshaped_input_dims;
    reshaped_input_dims.reserve(2 + 2 * num_spatial_dims);
    reshaped_input_dims.push_back(n);
    reshaped_input_dims.push_back(c_in);
    Dimensions lhs_contracting;
    lhs_contracting.reserve(1 + num_spatial_dims);
    lhs_contracting.push_back(1);
    Dimensions rhs_contracting;
    rhs_contracting.reserve(1 + num_spatial_dims);
    rhs_contracting.push_back(1);

    for (int i = 0; i < num_spatial_dims; ++i) {
      const int64_t k = weight_type.getDimSize(2 + i);
      const int64_t p = input_type.getDimSize(2 + i) / k;
      reshaped_input_dims.push_back(p);
      reshaped_input_dims.push_back(k);
      lhs_contracting.push_back(3 + 2 * i);
      rhs_contracting.push_back(2 + i);
    }
    const auto reshaped_input_type =
        mlir::RankedTensorType::get(reshaped_input_dims, elem_type);
    mlir::MlirOp reshaped_input =
        stablehlo::Reshape(reshaped_input_type, input);
    const auto dot_dims = stablehlo::DotDimensionNumbersAttr::get(
        &ctx, /*lhs_batching_dimensions=*/{}, /*rhs_batching_dimensions=*/{},
        /*lhs_contracting_dimensions=*/
        llvm::ArrayRef<int64_t>(lhs_contracting.data(), lhs_contracting.size()),
        /*rhs_contracting_dimensions=*/
        llvm::ArrayRef<int64_t>(rhs_contracting.data(),
                                rhs_contracting.size()));
    dot_op = stablehlo::DotGeneral(reshaped_input, weight, dot_dims,
                                   precision_config);
  }

  Dimensions transpose_perm;
  transpose_perm.reserve(2 + num_spatial_dims);
  transpose_perm.push_back(0);
  transpose_perm.push_back(1 + num_spatial_dims);
  for (int i = 0; i < num_spatial_dims; ++i) {
    transpose_perm.push_back(1 + i);
  }
  mlir::MlirOp conv_op = stablehlo::Transpose(dot_op, transpose_perm);

  if (!bias.has_value()) {
    return conv_op;
  }
  const mlir::RankedTensorType bias_type = GetTensorTypeOrDie(*bias);
  TT_RETURN_IF_ERROR(ValidateConvolutionBias(bias_type.getShape(), c_out));
  mlir::MlirOp converted_bias =
      stablehlo::ConvertElementType(*bias, output_dtype);
  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp shaped_bias,
      BroadcastIfNeeded(converted_bias, conv_op, /*broadcast_dimensions=*/{1}));
  return stablehlo::Add(conv_op, shaped_bias);
}

// Builds input gradient for unpadded pointwise or patchify convolution.
[[nodiscard]] absl::StatusOr<mlir::MlirOp>
BuildConvolutionBackwardInputFastPath(
    mlir::MlirOp grad_output, mlir::MlirOp input, mlir::MlirOp weight,
    const absl::Span<const int64_t> stride, const ConvFastPathKind kind,
    const mlir::ElementType output_dtype,
    const mlir::stablehlo::Precision precision) {
  mlir::MlirBuilder& builder = grad_output.getBuilder();
  mlir::MLIRContext& ctx = builder.getContext();
  const int64_t num_spatial_dims = stride.size();
  const mlir::RankedTensorType input_type = GetTensorTypeOrDie(input);
  const mlir::RankedTensorType weight_type = GetTensorTypeOrDie(weight);
  const int64_t c_in = weight_type.getDimSize(1);
  const int64_t c_out = weight_type.getDimSize(0);

  grad_output = stablehlo::ConvertElementType(grad_output, output_dtype);
  weight = stablehlo::ConvertElementType(weight, output_dtype);
  const auto elem_type = mlir::getElementType(ctx, output_dtype);

  const stablehlo::Precision precisions[2] = {precision, precision};
  const auto precision_config =
      stablehlo::PrecisionConfigAttr::get(&ctx, precisions);

  if (kind == ConvFastPathKind::kPointwise) {
    const auto weight_2d_type =
        mlir::RankedTensorType::get({c_out, c_in}, elem_type);
    mlir::MlirOp weight_2d = stablehlo::Reshape(weight_2d_type, weight);
    const auto dot_dims = stablehlo::DotDimensionNumbersAttr::get(
        &ctx, /*lhs_batching_dimensions=*/{}, /*rhs_batching_dimensions=*/{},
        /*lhs_contracting_dimensions=*/{1},
        /*rhs_contracting_dimensions=*/{0});
    mlir::MlirOp dot_op = stablehlo::DotGeneral(grad_output, weight_2d,
                                                dot_dims, precision_config);
    Dimensions transpose_perm;
    transpose_perm.reserve(2 + num_spatial_dims);
    transpose_perm.push_back(0);
    transpose_perm.push_back(1 + num_spatial_dims);
    for (int i = 0; i < num_spatial_dims; ++i) {
      transpose_perm.push_back(1 + i);
    }
    return stablehlo::Transpose(dot_op, transpose_perm);
  }

  const auto dot_dims = stablehlo::DotDimensionNumbersAttr::get(
      &ctx, /*lhs_batching_dimensions=*/{}, /*rhs_batching_dimensions=*/{},
      /*lhs_contracting_dimensions=*/{1},
      /*rhs_contracting_dimensions=*/{0});
  mlir::MlirOp dot_op =
      stablehlo::DotGeneral(grad_output, weight, dot_dims, precision_config);

  Dimensions transpose_perm;
  transpose_perm.reserve(2 + 2 * num_spatial_dims);
  transpose_perm.push_back(0);
  transpose_perm.push_back(1 + num_spatial_dims);
  for (int i = 0; i < num_spatial_dims; ++i) {
    transpose_perm.push_back(1 + i);
    transpose_perm.push_back(2 + num_spatial_dims + i);
  }
  mlir::MlirOp transposed = stablehlo::Transpose(dot_op, transpose_perm);
  const auto result_type =
      mlir::RankedTensorType::get(input_type.getShape(), elem_type);
  return stablehlo::Reshape(result_type, transposed);
}

// Builds weight gradient for unpadded pointwise or patchify convolution.
[[nodiscard]] absl::StatusOr<mlir::MlirOp>
BuildConvolutionBackwardWeightFastPath(
    mlir::MlirOp input, mlir::MlirOp grad_output, mlir::MlirOp weight,
    const absl::Span<const int64_t> stride, const ConvFastPathKind kind,
    const mlir::ElementType output_dtype,
    const mlir::stablehlo::Precision precision) {
  mlir::MlirBuilder& builder = input.getBuilder();
  mlir::MLIRContext& ctx = builder.getContext();
  const int64_t num_spatial_dims = stride.size();
  const mlir::RankedTensorType input_type = GetTensorTypeOrDie(input);
  const mlir::RankedTensorType weight_type = GetTensorTypeOrDie(weight);
  const int64_t n = input_type.getDimSize(0);
  const int64_t c_in = input_type.getDimSize(1);

  input = stablehlo::ConvertElementType(input, output_dtype);
  grad_output = stablehlo::ConvertElementType(grad_output, output_dtype);
  const auto elem_type = mlir::getElementType(ctx, output_dtype);

  const stablehlo::Precision precisions[2] = {precision, precision};
  const auto precision_config =
      stablehlo::PrecisionConfigAttr::get(&ctx, precisions);

  if (kind == ConvFastPathKind::kPointwise) {
    Dimensions contracting_dims;
    contracting_dims.reserve(1 + num_spatial_dims);
    contracting_dims.push_back(0);
    for (int i = 0; i < num_spatial_dims; ++i) {
      contracting_dims.push_back(2 + i);
    }
    const auto dot_dims = stablehlo::DotDimensionNumbersAttr::get(
        &ctx, /*lhs_batching_dimensions=*/{}, /*rhs_batching_dimensions=*/{},
        /*lhs_contracting_dimensions=*/
        llvm::ArrayRef<int64_t>(contracting_dims.data(),
                                contracting_dims.size()),
        /*rhs_contracting_dimensions=*/
        llvm::ArrayRef<int64_t>(contracting_dims.data(),
                                contracting_dims.size()));
    mlir::MlirOp dot_op =
        stablehlo::DotGeneral(grad_output, input, dot_dims, precision_config);
    const auto result_type =
        mlir::RankedTensorType::get(weight_type.getShape(), elem_type);
    return stablehlo::Reshape(result_type, dot_op);
  }

  Dimensions reshaped_input_dims;
  reshaped_input_dims.reserve(2 + 2 * num_spatial_dims);
  reshaped_input_dims.push_back(n);
  reshaped_input_dims.push_back(c_in);
  Dimensions lhs_contracting;
  lhs_contracting.reserve(1 + num_spatial_dims);
  lhs_contracting.push_back(0);
  Dimensions rhs_contracting;
  rhs_contracting.reserve(1 + num_spatial_dims);
  rhs_contracting.push_back(0);

  for (int i = 0; i < num_spatial_dims; ++i) {
    const int64_t k = weight_type.getDimSize(2 + i);
    const int64_t p = input_type.getDimSize(2 + i) / k;
    reshaped_input_dims.push_back(p);
    reshaped_input_dims.push_back(k);
    lhs_contracting.push_back(2 + i);
    rhs_contracting.push_back(2 + 2 * i);
  }
  const auto reshaped_input_type =
      mlir::RankedTensorType::get(reshaped_input_dims, elem_type);
  mlir::MlirOp reshaped_input = stablehlo::Reshape(reshaped_input_type, input);

  const auto dot_dims = stablehlo::DotDimensionNumbersAttr::get(
      &ctx, /*lhs_batching_dimensions=*/{}, /*rhs_batching_dimensions=*/{},
      /*lhs_contracting_dimensions=*/
      llvm::ArrayRef<int64_t>(lhs_contracting.data(), lhs_contracting.size()),
      /*rhs_contracting_dimensions=*/
      llvm::ArrayRef<int64_t>(rhs_contracting.data(), rhs_contracting.size()));
  return stablehlo::DotGeneral(grad_output, reshaped_input, dot_dims,
                               precision_config);
}

absl::StatusOr<mlir::MlirOp> BuildTransposedConvolution(
    mlir::MlirOp input, mlir::MlirOp weight, std::optional<mlir::MlirOp> bias,
    absl::Span<const int64_t> stride, absl::Span<const int64_t> padding,
    absl::Span<const int64_t> dilation,
    absl::Span<const int64_t> output_padding, int64_t groups,
    absl::Span<const int64_t> output_dims, mlir::ElementType output_dtype,
    mlir::stablehlo::Precision precision) {
  mlir::MlirBuilder& builder = input.getBuilder();
  mlir::MLIRContext& ctx = builder.getContext();
  const int num_spatial_dims = stride.size();

  const mlir::RankedTensorType weight_type = GetTensorTypeOrDie(weight);

  // Dimension numbers for transposed convolution. We transform the weight
  // to match forward convolution format (out, in/G, spatial...) so we can
  // use the same dimension numbers and grouped convolution logic.
  Dimensions input_spatial_dims(num_spatial_dims);
  absl::c_iota(input_spatial_dims, 2);
  Dimensions kernel_spatial_dims(num_spatial_dims);
  absl::c_iota(kernel_spatial_dims, 2);
  Dimensions output_spatial_dims(num_spatial_dims);
  absl::c_iota(output_spatial_dims, 2);

  const auto dimension_numbers = stablehlo::ConvDimensionNumbersAttr::get(
      &ctx,
      /*inputBatchDimension*/ 0,
      /*inputFeatureDimension*/ 1, input_spatial_dims,
      /*kernelInputFeatureDimension*/ 1,
      /*kernelOutputFeatureDimension*/ 0, kernel_spatial_dims,
      /*outputBatchDimension*/ 0,
      /*outputFeatureDimension*/ 1, output_spatial_dims);

  // PyTorch weight: (C_in, C_out/G, kH, kW)
  // Desired weight: (C_out, C_in/G, kH, kW)
  mlir::MlirOp transformed_weight = weight;
  if (groups > 1) {
    int64_t c_in = weight_type.getDimSize(0);
    int64_t c_out_group = weight_type.getDimSize(1);
    int64_t c_in_group = c_in / groups;

    // 1. Reshape to (G, C_in/G, C_out/G, ...)
    Dimensions reshaped_dims = {groups, c_in_group, c_out_group};
    for (size_t i = 2; i < weight_type.getRank(); ++i) {
      reshaped_dims.push_back(weight_type.getDimSize(i));
    }
    transformed_weight =
        stablehlo::Reshape(mlir::RankedTensorType::get(
                               reshaped_dims, weight_type.getElementType()),
                           transformed_weight);

    // 2. Transpose to (G, C_out/G, C_in/G, ...) -> Actually, to get
    // (C_out, C_in/G), we want (G * C_out/G, C_in/G).
    // So we transpose to (G, C_out/G, C_in/G, ...) then reshape.
    Dimensions transpose_perm = {0, 2, 1};
    for (size_t i = 3; i < reshaped_dims.size(); ++i) {
      transpose_perm.push_back(i);
    }
    transformed_weight =
        stablehlo::Transpose(transformed_weight, transpose_perm);

    // 3. Reshape to (C_out, C_in/G, ...)
    Dimensions final_dims = {groups * c_out_group, c_in_group};
    for (size_t i = 2; i < weight_type.getRank(); ++i) {
      final_dims.push_back(weight_type.getDimSize(i));
    }
    transformed_weight = stablehlo::Reshape(
        mlir::RankedTensorType::get(final_dims, weight_type.getElementType()),
        transformed_weight);
  } else {
    // (C_in, C_out) -> (C_out, C_in)
    Dimensions transpose_perm = {1, 0};
    for (size_t i = 2; i < weight_type.getRank(); ++i) {
      transpose_perm.push_back(i);
    }
    transformed_weight =
        stablehlo::Transpose(transformed_weight, transpose_perm);
  }

  const auto window_strides =
      mlir::DenseI64ArrayAttr::get(&ctx, Dimensions(num_spatial_dims, 1));
  const auto lhs_dilation = mlir::DenseI64ArrayAttr::get(&ctx, stride);
  const auto rhs_dilation = mlir::DenseI64ArrayAttr::get(&ctx, dilation);

  // PyTorch conv_transpose2d uses window_reversal=true for the adjoint logic.
  absl::InlinedVector<bool, kNumInlinedDimensions> window_reversal_vec(
      num_spatial_dims, true);
  const auto window_reversal =
      mlir::DenseBoolArrayAttr::get(&ctx, window_reversal_vec);

  Dimensions symmetric_padding_dims;
  symmetric_padding_dims.reserve(num_spatial_dims * 2);
  for (int i = 0; i < num_spatial_dims; ++i) {
    // The adjoint padding only depends on the kernel, so it also holds for
    // bounded dynamic input spatial dimensions. It gives the output size
    // (input - 1) * stride - 2 * padding + dilation * (kernel - 1) +
    // output_padding + 1.
    const int64_t dilated_kernel =
        (weight_type.getDimSize(2 + i) - 1) * dilation[i] + 1;
    const int64_t pad_lo = dilated_kernel - 1 - padding[i];
    const int64_t pad_hi =
        pad_lo + (output_padding.empty() ? 0 : output_padding[i]);
    symmetric_padding_dims.push_back(pad_lo);
    symmetric_padding_dims.push_back(pad_hi);
  }

  const mlir::RankedTensorType padding_type = mlir::RankedTensorType::get(
      {num_spatial_dims, 2}, builder.getOpBuilder().getI64Type());
  const auto dims_padding = mlir::DenseIntElementsAttr::get(
      padding_type, mlir::ArrayRef<int64_t>(symmetric_padding_dims));

  const stablehlo::Precision precisions[2] = {precision, precision};
  const auto precision_config =
      stablehlo::PrecisionConfigAttr::get(&ctx, precisions);

  TT_ASSIGN_OR_RETURN(const mlir::ElementType computation_dtype,
                      InferComputationDtype(output_dtype));
  const mlir::RankedTensorType result_type = mlir::RankedTensorType::get(
      output_dims, mlir::getElementType(ctx, computation_dtype));

  mlir::MlirOp conv_input = stablehlo::ConvertElementType(input, output_dtype);
  transformed_weight =
      stablehlo::ConvertElementType(transformed_weight, output_dtype);

  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp conv_op,
      ConvolutionLike(result_type, conv_input, transformed_weight,
                      dimension_numbers, groups, /*batch_group_count=*/1,
                      window_strides, dims_padding, lhs_dilation, rhs_dilation,
                      window_reversal, precision_config));

  if (bias.has_value()) {
    // Intentionally add bias in `computation_dtype` before converting back to
    // `output_dtype`. This diverges from eager cuDNN (which rounds the
    // convolution output before adding bias) to avoid bfloat16 double-rounding
    // and float16 intermediate overflow before bias cancellation.
    mlir::MlirOp computation_bias =
        stablehlo::ConvertElementType(*bias, computation_dtype);
    TT_ASSIGN_OR_RETURN(mlir::MlirOp shaped_bias,
                        BroadcastIfNeeded(computation_bias, conv_op,
                                          /*broadcast_dimensions=*/{1}));
    conv_op = stablehlo::Add(conv_op, shaped_bias);
  }

  return stablehlo::ConvertElementType(conv_op, output_dtype);
}

absl::StatusOr<mlir::MlirOp> BuildConvolution(
    mlir::MlirOp input, mlir::MlirOp weight, std::optional<mlir::MlirOp> bias,
    absl::Span<const int64_t> stride, absl::Span<const int64_t> padding,
    absl::Span<const int64_t> dilation, int64_t groups,
    absl::Span<const int64_t> output_dims, mlir::ElementType output_dtype,
    mlir::stablehlo::Precision precision,
    const std::optional<stablehlo::Dimensions>& result_dims = std::nullopt) {
  mlir::MlirBuilder& builder = input.getBuilder();
  mlir::MLIRContext& ctx = builder.getContext();
  const int num_spatial_dims = stride.size();

  // Strides will have one entry per spatial dimension (1D, 2D, 3D, etc.)
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Callers guarantees that padding.size()
                 // will always have the right size.
      padding.size() == num_spatial_dims * 2, error::kInvalidArgument)
      << "expected the padding size to be " << num_spatial_dims * 2
      << " (2 elements for each of the " << num_spatial_dims
      << " spatial dimensions), got " << padding.size() << " integers "
      << ToString(padding);

  TT_RETURN_IF_ERROR(ValidateConvolutionSpatialDimensionsMatch(
      num_spatial_dims, dilation, "dilation"));

  const mlir::RankedTensorType input_type = GetTensorTypeOrDie(input);
  // Input should be shaped as (B, C_in, *spatial_dims)
  //   B = batch dimension
  //   C_in = in_channels
  TT_RETURN_IF_ERROR(ValidateConvolutionInput(input_type.getShape()));

  const int64_t in_channels = GetDimensions(input)[1].size;
  const mlir::RankedTensorType weight_type = GetTensorTypeOrDie(weight);

  // Weight should be shaped as (C_out, C_in / groups, *spatial_dims)
  //   C_out = out_channels
  TT_RETURN_IF_ERROR(ValidateConvolutionWeight(
      weight_type.getShape(), num_spatial_dims, in_channels, groups,
      /*transposed=*/false));

  // Spatial dims are all but the first two dimensions.
  Dimensions input_spatial_dims(num_spatial_dims);
  absl::c_iota(input_spatial_dims, 2);
  Dimensions kernel_spatial_dims(num_spatial_dims);
  absl::c_iota(kernel_spatial_dims, 2);
  Dimensions output_spatial_dims(num_spatial_dims);
  absl::c_iota(output_spatial_dims, 2);

  // Operation axes are (B, C_in, *spatial_dims) x (C_out, C_in / groups,
  //   *spatial_dims) -> (B, C_out, *spatial_dims)
  const auto dimension_numbers = stablehlo::ConvDimensionNumbersAttr::get(
      &ctx,
      /*inputBatchDimension*/ 0,
      /*inputFeatureDimension*/ 1, input_spatial_dims,
      /*kernelInputFeatureDimension*/ 1,
      /*kernelOutputFeatureDimension*/ 0, kernel_spatial_dims,
      /*outputBatchDimension*/ 0,
      /*outputFeatureDimension*/ 1, output_spatial_dims);

  const int64_t feature_group_count = groups;
  // Torch does not group over batch, only over features.
  const int64_t batch_group_count = 1;
  const auto window_strides = mlir::DenseI64ArrayAttr::get(&ctx, stride);

  const mlir::RankedTensorType padding_type = mlir::RankedTensorType::get(
      {num_spatial_dims, 2}, builder.getOpBuilder().getI64Type());
  const auto dims_padding = mlir::DenseIntElementsAttr::get(
      padding_type, mlir::ArrayRef<int64_t>(padding));

  // Torch only dilates the filter, not the input.
  const mlir::DenseI64ArrayAttr lhs_dilation = {};
  const auto rhs_dilation = mlir::DenseI64ArrayAttr::get(&ctx, dilation);
  // Torch does not support window reversal.
  const mlir::DenseBoolArrayAttr window_reversal = {};

  const stablehlo::Precision precisions[2] = {precision, precision};
  const auto precision_config =
      stablehlo::PrecisionConfigAttr::get(&ctx, precisions);

  TT_ASSIGN_OR_RETURN(const mlir::ElementType computation_dtype,
                      InferComputationDtype(output_dtype));
  const mlir::RankedTensorType result_type = mlir::RankedTensorType::get(
      output_dims, mlir::getElementType(ctx, computation_dtype));

  const ConvFastPathKind fast_path_kind = GetConvFastPathKind(
      input_type, weight_type, stride, padding, dilation, groups,
      /*transposed=*/false, result_dims.has_value());
  if (fast_path_kind != ConvFastPathKind::kNone) {
    return BuildConvolutionFastPath(input, weight, bias, stride, fast_path_kind,
                                    output_dtype, precision);
  }

  input = stablehlo::ConvertElementType(input, output_dtype);
  weight = stablehlo::ConvertElementType(weight, output_dtype);

  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp conv_op,
      ConvolutionLike(result_type, input, weight, dimension_numbers,
                      feature_group_count, batch_group_count, window_strides,
                      dims_padding, lhs_dilation, rhs_dilation, window_reversal,
                      precision_config, result_dims));

  if (bias.has_value()) {
    const int64_t out_channels = weight_type.getDimSize(0);
    const mlir::RankedTensorType bias_type = GetTensorTypeOrDie(*bias);

    // If it exists, bias should be shaped as (C_out,)
    TT_RETURN_IF_ERROR(
        ValidateConvolutionBias(bias_type.getShape(), out_channels));

    // Intentionally add bias in `computation_dtype` before converting back to
    // `output_dtype`. This diverges from eager cuDNN (which rounds the
    // convolution output before adding bias) to avoid bfloat16 double-rounding
    // and float16 intermediate overflow before bias cancellation.
    mlir::MlirOp computation_bias =
        stablehlo::ConvertElementType(*bias, computation_dtype);
    // Broadcast bias from shape (C_out,) to (B, C_out, *result_spatial_dims)...
    TT_ASSIGN_OR_RETURN(mlir::MlirOp shaped_bias,
                        BroadcastIfNeeded(computation_bias, conv_op,
                                          /*broadcast_dimensions=*/{1}));
    conv_op = stablehlo::Add(conv_op, shaped_bias);
  }

  return stablehlo::ConvertElementType(conv_op, output_dtype);
}

}  // namespace

absl::StatusOr<mlir::MlirOp> BuildConvolution(
    mlir::MlirOp input, mlir::MlirOp weight, std::optional<mlir::MlirOp> bias,
    absl::Span<const int64_t> stride, absl::Span<const int64_t> padding,
    absl::Span<const int64_t> dilation, bool transposed,
    absl::Span<const int64_t> output_padding, int64_t groups,
    absl::Span<const int64_t> output_dims, mlir::ElementType output_dtype,
    mlir::stablehlo::Precision precision) {
  if (transposed) {
    return BuildTransposedConvolution(input, weight, bias, stride, padding,
                                      dilation, output_padding, groups,
                                      output_dims, output_dtype, precision);
  }

  // Torch pads symmetrically (above and below) on each spatial dimension,
  // so padding is 1D of shape (spatial_dims,).
  // StableHLO allows asymmetric padding, expecting a 2D array of shape
  // (spatial_dims, 2).
  Dimensions symmetric_padding_dims;
  symmetric_padding_dims.reserve(padding.size() * 2);
  for (int64_t p : padding) {
    symmetric_padding_dims.push_back(p);
    symmetric_padding_dims.push_back(p);
  }
  return BuildConvolution(input, weight, bias, stride, symmetric_padding_dims,
                          dilation, groups, output_dims, output_dtype,
                          precision);
}

// From the chain The gradient of loss function L w.r.t. input x equals dL/y *
// dy/dx, where y = conv(x, w) is the output of the convolution. For
// colvolution, dL/dx = transposed_convolution(dL/dy, w).
absl::StatusOr<mlir::MlirOp> BuildConvolutionBackwardInput(
    mlir::MlirOp grad_output, mlir::MlirOp input, mlir::MlirOp weight,
    absl::Span<const int64_t> stride, absl::Span<const int64_t> padding,
    absl::Span<const int64_t> dilation, int64_t groups, bool transposed,
    mlir::ElementType output_dtype, mlir::stablehlo::Precision precision) {
  // The padding below depends on the kernel sizes, so unlike grad_output and
  // input, the weight can't be made static at its upper bounds.
  const mlir::RankedTensorType weight_type = GetTensorTypeOrDie(weight);
  TT_RET_CHECK(weight_type.hasStaticShape(), error::kPythonNotImplementedError)
      << "expected a weight with static shape, got bounded dynamic weight of "
         "type "
      << mlir::debugString(weight_type)
      << "; only the batch and spatial dimensions of the input and "
         "grad_output may be bounded dynamic";
  const auto weight_shape = weight_type.getShape();
  const stablehlo::Dimensions grad_out_dims = GetDimensions(grad_output);
  const stablehlo::Dimensions input_dims = GetDimensions(input);
  const stablehlo::Dimensions weight_dims = GetDimensions(weight);
  const Dimensions output_dims = GetStaticShape(input_dims);

  const ConvFastPathKind fast_path_kind =
      GetConvFastPathKind(GetTensorTypeOrDie(input), weight_type, stride,
                          padding, dilation, groups, transposed);
  if (fast_path_kind != ConvFastPathKind::kNone &&
      GetTensorTypeOrDie(grad_output).hasStaticShape()) {
    return BuildConvolutionBackwardInputFastPath(grad_output, input, weight,
                                                 stride, fast_path_kind,
                                                 output_dtype, precision);
  }

  if (transposed) {
    // When computing the gradient w.r.t. input for a transposed convolution,
    // we perform a standard convolution of grad_output with the kernel. The
    // forward (transposed) output size is
    //   (input - 1) * stride - 2 * padding + k_eff + output_padding,
    // so for exact sizes the padding inverting it is pad_lo = padding and
    // pad_hi = padding - output_padding, which may be negative (a crop).
    // CalculateWindowAlignedPadding derives the same pad_hi from the sizes,
    // which also holds for the upper bounds of bounded dynamic sizes.
    Dimensions asymmetric_padding;
    asymmetric_padding.reserve(stride.size() * 2);
    for (size_t i = 0; i < stride.size(); ++i) {
      auto [pad_lo, pad_hi] = CalculateWindowAlignedPadding(
          grad_out_dims[2 + i].size, input_dims[2 + i].size,
          weight_dims[2 + i].size, stride[i], padding[i], dilation[i]);
      asymmetric_padding.push_back(pad_lo);
      asymmetric_padding.push_back(pad_hi);
    }
    return BuildConvolution(grad_output, weight, std::nullopt, stride,
                            asymmetric_padding, dilation, groups, output_dims,
                            output_dtype, precision, input_dims);
  }

  mlir::MlirBuilder& builder = grad_output.getBuilder();
  mlir::MLIRContext& ctx = builder.getContext();
  const int num_spatial_dims = stride.size();

  if (groups > 1) {
    // Current weight shape: (C_out, C_in/groups, spatial...)
    // C_out = groups * (C_out/groups).

    // We want to transform it to be compatible with grouped convolution where
    // Input is GradOutput (C_out split into groups), and Output is GradInput
    // (C_in split into groups).

    // GradOutput: (N, C_out, ...) -> (N, G, C_out/G, ...)
    // GradInput: (N, C_in, ...) -> (N, G, C_in/G, ...)

    // Kernel should map C_out/G to C_in/G for each group G.
    // Original Weight: (C_out, C_in/G, ...)
    // Reshaped Weight: (G, C_out/G, C_in/G, ...)
    // Transpose to: (G, C_in/G, C_out/G, ...) for Conv Backprop Input logic?
    //
    // Actually, to use feature_group_count = G:
    // LHS (GradOutput): (N, C_out, ...) -> (N, G * C_out/G, ...)
    // RHS (Kernel): needs to map C_out/G -> C_in/G.
    // Kernel Input Feature Dim Size: C_out/G.
    // Kernel Output Feature Dim Size: C_in (G * C_in/G).
    //
    // So we need Kernel shape to have InputFeatureDim = C_out/G and
    // OutputFeatureDim = C_in.
    //
    // Original Weight: (C_out, C_in/G, ...).
    // Reshape: (G, C_out/G, C_in/G, ...).
    // Transpose to: (C_out/G, G, C_in/G, ...).
    // Reshape to: (C_out/G, G * C_in/G, ...) = (C_out/G, C_in, ...).
    //
    // Then set dnums:
    // Kernel Input Feature = 0.
    // Kernel Output Feature = 1.

    int64_t c_out = weight_shape[0];
    int64_t c_in_group = weight_shape[1];
    int64_t c_out_group = c_out / groups;

    Dimensions reshaped_dims;
    reshaped_dims.push_back(groups);
    reshaped_dims.push_back(c_out_group);
    reshaped_dims.push_back(c_in_group);
    for (size_t i = 2; i < weight_shape.size(); ++i) {
      reshaped_dims.push_back(weight_shape[i]);
    }

    auto reshaped_type = mlir::RankedTensorType::get(
        reshaped_dims, weight_type.getElementType());
    weight = stablehlo::Reshape(reshaped_type, weight);

    // Transpose to (C_out/group, groups, C_in/group, spatial...)
    Dimensions transpose_perm;
    transpose_perm.push_back(1);
    transpose_perm.push_back(0);
    transpose_perm.push_back(2);
    for (size_t i = 3; i < reshaped_dims.size(); ++i) {
      transpose_perm.push_back(i);
    }

    // Transpose doesn't take result type
    weight = stablehlo::Transpose(weight, transpose_perm);

    // Reshape to (C_out/group, C_in, spatial...)
    // C_in = groups * c_in_group
    Dimensions final_dims;
    final_dims.push_back(c_out_group);
    final_dims.push_back(groups * c_in_group);
    for (size_t i = 2; i < weight_shape.size(); ++i) {
      final_dims.push_back(weight_shape[i]);
    }

    auto final_type =
        mlir::RankedTensorType::get(final_dims, weight_type.getElementType());
    weight = stablehlo::Reshape(final_type, weight);
  }

  Dimensions input_spatial_dims(num_spatial_dims);
  absl::c_iota(input_spatial_dims, 2);
  Dimensions kernel_spatial_dims(num_spatial_dims);
  absl::c_iota(kernel_spatial_dims, 2);
  Dimensions output_spatial_dims(num_spatial_dims);
  absl::c_iota(output_spatial_dims, 2);

  // Input: grad_output (B, C_out, ...)
  // Weight: (C_out, C_in/G, ...)
  // Output: grad_input (B, C_in, ...)
  const auto dimension_numbers = stablehlo::ConvDimensionNumbersAttr::get(
      &ctx,
      /*inputBatchDimension*/ 0,
      /*inputFeatureDimension*/ 1, input_spatial_dims,
      /*kernelInputFeatureDimension*/ 0,
      /*kernelOutputFeatureDimension*/ 1, kernel_spatial_dims,
      /*outputBatchDimension*/ 0,
      /*outputFeatureDimension*/ 1, output_spatial_dims);

  // lhs_dilation = stride
  const auto window_strides =
      mlir::DenseI64ArrayAttr::get(&ctx, Dimensions(num_spatial_dims, 1));
  const auto lhs_dilation = mlir::DenseI64ArrayAttr::get(&ctx, stride);
  const auto rhs_dilation = mlir::DenseI64ArrayAttr::get(&ctx, dilation);

  // window_reversal = true
  absl::InlinedVector<bool, kNumInlinedDimensions> window_reversal_vec(
      num_spatial_dims, true);
  const auto window_reversal =
      mlir::DenseBoolArrayAttr::get(&ctx, window_reversal_vec);

  // Padding
  Dimensions symmetric_padding_dims;
  symmetric_padding_dims.reserve(num_spatial_dims * 2);
  for (int i = 0; i < num_spatial_dims; ++i) {
    int64_t k = weight_dims[2 + i].size;
    int64_t d = dilation[i];
    int64_t s = stride[i];
    int64_t p = padding[i];
    int64_t in_dim = input_dims[2 + i].size;
    int64_t out_dim = grad_out_dims[2 + i].size;

    auto [pad_lo, pad_hi] =
        CalculateAdjointPadding(out_dim, in_dim, k, s, p, d);

    symmetric_padding_dims.push_back(pad_lo);
    symmetric_padding_dims.push_back(pad_hi);
  }

  const mlir::RankedTensorType padding_type = mlir::RankedTensorType::get(
      {num_spatial_dims, 2}, builder.getOpBuilder().getI64Type());
  const auto dims_padding = mlir::DenseIntElementsAttr::get(
      padding_type, mlir::ArrayRef<int64_t>(symmetric_padding_dims));

  const stablehlo::Precision precisions[2] = {precision, precision};
  const auto precision_config =
      stablehlo::PrecisionConfigAttr::get(&ctx, precisions);

  TT_ASSIGN_OR_RETURN(const mlir::ElementType computation_dtype,
                      InferComputationDtype(output_dtype));
  const mlir::RankedTensorType result_type = mlir::RankedTensorType::get(
      output_dims, mlir::getElementType(ctx, computation_dtype));

  grad_output = stablehlo::ConvertElementType(grad_output, output_dtype);
  weight = stablehlo::ConvertElementType(weight, output_dtype);

  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp grad_input,
      ConvolutionLike(result_type, grad_output, weight, dimension_numbers,
                      groups, /*batch_group_count=*/1, window_strides,
                      dims_padding, lhs_dilation, rhs_dilation, window_reversal,
                      precision_config, input_dims));
  return stablehlo::ConvertElementType(grad_input, output_dtype);
}

absl::StatusOr<mlir::MlirOp> BuildConvolutionBackwardWeight(
    mlir::MlirOp input, mlir::MlirOp grad_output, mlir::MlirOp weight,
    absl::Span<const int64_t> stride, absl::Span<const int64_t> padding,
    absl::Span<const int64_t> dilation, int64_t groups, bool transposed,
    mlir::ElementType output_dtype, mlir::stablehlo::Precision precision) {
  const ConvFastPathKind fast_path_kind =
      GetConvFastPathKind(GetTensorTypeOrDie(input), GetTensorTypeOrDie(weight),
                          stride, padding, dilation, groups, transposed);
  if (fast_path_kind != ConvFastPathKind::kNone &&
      GetTensorTypeOrDie(grad_output).hasStaticShape()) {
    return BuildConvolutionBackwardWeightFastPath(input, grad_output, weight,
                                                  stride, fast_path_kind,
                                                  output_dtype, precision);
  }

  if (transposed) {
    std::swap(input, grad_output);
  }
  mlir::MlirBuilder& builder = input.getBuilder();
  mlir::MLIRContext& ctx = builder.getContext();
  const int num_spatial_dims = stride.size();

  // Weight gradient computation: grad_weight = input * grad_output.
  //
  // Forward convolution computes: Y = X * W
  // where X has shape [N, C_in, ...], W has shape [C_out, C_in/G, ...],
  // and Y has shape [N, C_out, ...].
  //
  // The gradient with respect to weight contracts X against grad_output
  // over the batch dimension N. We treat X as LHS and grad_output as RHS:
  // - LHS (input): batch dimension is C_in (dim 1), contracting feature
  //   dimension is N (dim 0).
  // - RHS (grad_output): contracting feature dimension is N (dim 0),
  //   output feature dimension is C_out (dim 1).
  const int input_batch_dimension = 1;
  const int input_feature_dimension = 0;
  const int kernel_input_feature_dimension = 0;
  const int kernel_output_feature_dimension = 1;

  Dimensions input_spatial_dims(num_spatial_dims);
  absl::c_iota(input_spatial_dims, 2);
  Dimensions kernel_spatial_dims(num_spatial_dims);
  absl::c_iota(kernel_spatial_dims, 2);
  Dimensions output_spatial_dims(num_spatial_dims);
  absl::c_iota(output_spatial_dims, 2);

  // Dimension numbers configuration:
  // PyTorch weight tensors are laid out as [C_out, C_in/G, spatial...].
  // By mapping outputBatchDimension=1 (mapping LHS batch dim C_in to dim 1)
  // and outputFeatureDimension=0 (mapping RHS feature dim C_out to dim 0),
  // the convolution output directly produces [C_out, C_in/G, spatial...].
  // This matches PyTorch's native weight layout without requiring a post-hoc
  // transpose permuting [1, 0, 2, ...], eliminating an unnecessary buffer copy
  // and improving memory bandwidth efficiency on TPU hardware.
  const auto dimension_numbers = stablehlo::ConvDimensionNumbersAttr::get(
      &ctx, input_batch_dimension, input_feature_dimension, input_spatial_dims,
      kernel_input_feature_dimension, kernel_output_feature_dimension,
      kernel_spatial_dims,
      /*outputBatchDimension=*/1,
      /*outputFeatureDimension=*/0, output_spatial_dims);

  // In the adjoint convolution for weight gradient:
  // - window_strides equals forward dilation: spatial steps over input match
  //   forward kernel dilation.
  // - rhs_dilation equals forward stride: grad_output is dilated by the
  //   forward stride to reconstruct the sub-sampled spatial positions.
  // - lhs_dilation is 1 (no dilation on input).
  const auto window_strides = mlir::DenseI64ArrayAttr::get(&ctx, dilation);
  const auto lhs_dilation =
      mlir::DenseI64ArrayAttr::get(&ctx, Dimensions(num_spatial_dims, 1));
  const auto rhs_dilation = mlir::DenseI64ArrayAttr::get(&ctx, stride);
  absl::InlinedVector<bool, kNumInlinedDimensions> window_reversal_vec(
      num_spatial_dims, false);
  const auto window_reversal =
      mlir::DenseBoolArrayAttr::get(&ctx, window_reversal_vec);

  const stablehlo::Dimensions grad_dims = GetDimensions(grad_output);
  const stablehlo::Dimensions input_dims = GetDimensions(input);
  const stablehlo::Dimensions weight_dims = GetDimensions(weight);

  Dimensions symmetric_padding_dims;
  symmetric_padding_dims.reserve(num_spatial_dims * 2);

  for (int i = 0; i < num_spatial_dims; ++i) {
    int64_t p = padding[i];
    int64_t s = stride[i];
    int64_t d = dilation[i];
    int64_t k = weight_dims[2 + i].size;
    int64_t in_dim = input_dims[2 + i].size;
    int64_t out_dim = grad_dims[2 + i].size;

    auto [pad_lo, pad_hi] =
        CalculateWindowAlignedPadding(in_dim, out_dim, k, s, p, d);

    symmetric_padding_dims.push_back(pad_lo);
    symmetric_padding_dims.push_back(pad_hi);
  }

  const mlir::RankedTensorType padding_type = mlir::RankedTensorType::get(
      {num_spatial_dims, 2}, builder.getOpBuilder().getI64Type());
  const auto dims_padding = mlir::DenseIntElementsAttr::get(
      padding_type, mlir::ArrayRef<int64_t>(symmetric_padding_dims));

  const stablehlo::Precision precisions[2] = {precision, precision};
  const auto precision_config =
      stablehlo::PrecisionConfigAttr::get(&ctx, precisions);

  TT_ASSIGN_OR_RETURN(const mlir::ElementType computation_dtype,
                      InferComputationDtype(output_dtype));
  const mlir::RankedTensorType result_type =
      mlir::RankedTensorType::get(GetStaticShape(weight_dims),
                                  mlir::getElementType(ctx, computation_dtype));
  input = stablehlo::ConvertElementType(input, output_dtype);
  grad_output = stablehlo::ConvertElementType(grad_output, output_dtype);

  // Directly instantiate the convolution with result_type matching weight_dims
  // [C_out, C_in/groups, spatial...]. batch_group_count=groups contracts the
  // batch dimension within each group slice.
  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp grad_weight,
      ConvolutionLike(result_type, input, grad_output, dimension_numbers,
                      /*feature_group_count=*/1,
                      /*batch_group_count=*/groups, window_strides,
                      dims_padding, lhs_dilation, rhs_dilation, window_reversal,
                      precision_config, weight_dims));
  return stablehlo::ConvertElementType(grad_weight, output_dtype);
}

absl::StatusOr<mlir::MlirOp> BuildConvolutionBackwardBias(
    mlir::MlirOp grad_output, mlir::ElementType output_dtype) {
  mlir::MlirBuilder& builder = grad_output.getBuilder();
  mlir::RankedTensorType grad_type = GetTensorTypeOrDie(grad_output);
  int64_t rank = grad_type.getRank();
  SmallInt64Vector reduction_dims;
  reduction_dims.push_back(0);  // Batch
  for (int64_t i = 2; i < rank; ++i) {
    reduction_dims.push_back(i);  // Spatial
  }

  TT_ASSIGN_OR_RETURN(const mlir::ElementType computation_dtype,
                      InferComputationDtype(output_dtype));
  grad_output = stablehlo::ConvertElementType(grad_output, computation_dtype);

  mlir::MlirOp init_val = MakeScalarConstant(builder, 0, computation_dtype);

  absl::Status reduce_status;
  auto body_builder =
      [&](mlir::RegionBuilder& rb) {  // REF_CAPTURE_OK=called locally
        reduce_status = BuildReduceBody(
            rb, mlir::getElementType(builder.getContext(), computation_dtype),
            c10d::ReduceOp::SUM);
      };

  auto results = stablehlo::Reduce(builder, {grad_output}, {init_val},
                                   body_builder, reduction_dims);
  TT_RETURN_IF_ERROR(reduce_status);
  return stablehlo::ConvertElementType(results[0], output_dtype);
}

}  // namespace torch_tpu
