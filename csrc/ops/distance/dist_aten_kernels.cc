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

#include "csrc/ops/distance/dist_aten_kernels.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string_view>
#include <utility>

#include "ATen/core/TensorBody.h"
#include "absl/algorithm/container.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/common/aten_utils.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/fixed_size_span.h"
#include "csrc/common/to_string.h"
#include "csrc/common/utils.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/op_dispatcher.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/ops/binary.h"
#include "csrc/ops/index_select/index_select.h"
#include "csrc/ops/linalg/vector_norm/pnorm.h"
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/reductions/reductions.h"
#include "csrc/ops/reductions/sum.h"
#include "csrc/ops/unary.h"
#include "llvm/ADT/ArrayRef.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Types.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "stablehlo/transforms/StablehloBroadcastLowering.h"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {

namespace {

// When p=0, compute the 0-norm (Hamming distance equivalent), which counts
// non-zero elements in the vector while propagating NaN elements:
//
// 1. Compare input elements with 0.0 to get a boolean non-zero mask, and cast
//    it to the input floating-point type (0.0 or 1.0).
// 2. Preserve NaN inputs (where input != input) instead of mapping them to 1.0.
// 3. Sum the values along the reduction dimension.
absl::StatusOr<mlir::MlirOp> BuildZeroNorm(mlir::MlirOp input,
                                           const int64_t reduce_dim,
                                           const mlir::Type element_type) {
  mlir::MlirBuilder& builder = input.getBuilder();

  // Create a scalar zero for the reduce initial value.
  mlir::MlirOp zero = MakeScalarConstant(builder, 0.0, element_type);
  const mlir::RankedTensorType input_type = GetTensorTypeOrDie(input);
  mlir::MlirOp zero_bcast = MakeConstantLike(input, 0.0);

  mlir::MlirOp is_non_zero = mlir::stablehlo::Compare(
      input, zero_bcast, mlir::stablehlo::ComparisonDirection::NE);
  mlir::MlirOp is_nan = mlir::stablehlo::Compare(
      input, input, mlir::stablehlo::ComparisonDirection::NE);

  // Convert bool to float (0.0 or 1.0) while preserving NaN elements.
  mlir::MlirOp is_non_zero_casted =
      mlir::stablehlo::Convert(input_type, is_non_zero);
  mlir::MlirOp terms =
      mlir::stablehlo::Select(is_nan, input, is_non_zero_casted);

  mlir::SmallVector<mlir::MlirOp> reduce_op = mlir::stablehlo::Reduce(
      builder,
      /*inputs=*/{terms},
      /*init_values=*/{zero},
      /*body_builder=*/
      [&](mlir::RegionBuilder& rb) {  // REF_CAPTURE_OK=called synchronously
        mlir::stablehlo::buildReduceBody<mlir::stablehlo::AddOp>(
            element_type, rb.getRegion(), rb.getOpBuilder());
      },
      /*dimensions=*/{reduce_dim});

  return reduce_op[0];
}

// Broadcasts `x1_op` of shape (B1..., R1, C) and `x2_op` of shape (B2..., R2,
// C) to (B_common..., R1, R2, C) directly via `BroadcastIfNeeded` (avoiding an
// extra `Unsqueeze`/`dynamic_reshape` op) and returns `x1 - x2`.
absl::StatusOr<mlir::MlirOp> BuildCdistDiffShlo(mlir::MlirOp x1_op,
                                                mlir::MlirOp x2_op) {
  const mlir::stablehlo::Dimensions x1_dims = GetDimensions(x1_op);
  const mlir::stablehlo::Dimensions x2_dims = GetDimensions(x2_op);
  const int64_t x1_rank = static_cast<int64_t>(x1_dims.size());
  const int64_t x2_rank = static_cast<int64_t>(x2_dims.size());
  const int64_t x1_batch_rank = x1_rank - 2;
  const int64_t x2_batch_rank = x2_rank - 2;

  TT_ASSIGN_OR_RETURN(
      mlir::stablehlo::Dimensions target_dims,
      InferBroadcastDimensions(
          absl::MakeConstSpan(x1_dims).subspan(0, x1_batch_rank),
          absl::MakeConstSpan(x2_dims).subspan(0, x2_batch_rank)));
  const int64_t common_batch_rank = static_cast<int64_t>(target_dims.size());
  target_dims.push_back(x1_dims[x1_rank - 2]);  // R1
  target_dims.push_back(x2_dims[x2_rank - 2]);  // R2
  target_dims.push_back(x1_dims.back());        // C

  const int64_t x1_offset = common_batch_rank - x1_batch_rank;
  Dimensions x1_bcast_dims;
  x1_bcast_dims.reserve(x1_rank);
  for (int64_t i = 0; i < x1_batch_rank; ++i) {
    x1_bcast_dims.push_back(i + x1_offset);
  }
  x1_bcast_dims.push_back(common_batch_rank);      // R1
  x1_bcast_dims.push_back(common_batch_rank + 2);  // C

  const int64_t x2_offset = common_batch_rank - x2_batch_rank;
  Dimensions x2_bcast_dims;
  x2_bcast_dims.reserve(x2_rank);
  for (int64_t i = 0; i < x2_batch_rank; ++i) {
    x2_bcast_dims.push_back(i + x2_offset);
  }
  x2_bcast_dims.push_back(common_batch_rank + 1);  // R2
  x2_bcast_dims.push_back(common_batch_rank + 2);  // C

  TT_ASSIGN_OR_RETURN(mlir::MlirOp x1_bcast,
                      BroadcastIfNeeded(x1_op, target_dims, x1_bcast_dims));
  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp x2_bcast,
      BroadcastIfNeeded(x2_op, std::move(target_dims), x2_bcast_dims));
  return mlir::stablehlo::Subtract(x1_bcast, x2_bcast);
}

// Computes the p-norm distance of the difference between each pair of row
// vectors in x1 and x2.
// x1 shape: (B..., R1, C)
// x2 shape: (B..., R2, C)
// Output shape: (B..., R1, R2)
absl::StatusOr<mlir::MlirOp> BuildCdistForwardShlo(mlir::MlirOp x1_op,
                                                   mlir::MlirOp x2_op,
                                                   double p) {
  TT_ASSIGN_OR_RETURN(mlir::ElementType out_type, GetElementType(x1_op));
  TT_ASSIGN_OR_RETURN(mlir::ElementType compute_dtype,
                      InferComputationDtype(out_type));

  TT_ASSIGN_OR_RETURN(x1_op, CastIfNeeded(x1_op, compute_dtype));
  TT_ASSIGN_OR_RETURN(x2_op, CastIfNeeded(x2_op, compute_dtype));

  // Compute diff = X1 - X2, shape (B_common..., R1, R2, C).
  TT_ASSIGN_OR_RETURN(mlir::MlirOp diff_op, BuildCdistDiffShlo(x1_op, x2_op));

  // Reduce over the C dimension.
  const mlir::RankedTensorType diff_type = GetTensorTypeOrDie(diff_op);
  const int64_t reduce_dim_idx = diff_type.getRank() - 1;
  if (p == 0.0) {
    // Special handling for 0-norm (Hamming distance with NaN propagation;
    // BuildPNormShlo follows vector_norm semantics which map NaN to 1.0).
    TT_ASSIGN_OR_RETURN(
        mlir::MlirOp res,
        BuildZeroNorm(diff_op, reduce_dim_idx, diff_type.getElementType()));
    return CastIfNeeded(res, out_type);
  }
  return BuildPNormShlo(diff_op, p, {reduce_dim_idx}, ReductionMode::kDropDims,
                        out_type);
}

// Computes the p-norm distance of the difference between each pair of elements
// in input.
// Input shape: (B..., R, C)
// Output shape: (B..., R(R-1)/2)
absl::StatusOr<mlir::MlirOp> BuildPdistForwardHlo(mlir::MlirOp input_op,
                                                  double p) {
  TT_ASSIGN_OR_RETURN(mlir::ElementType out_type, GetElementType(input_op));
  TT_ASSIGN_OR_RETURN(mlir::ElementType compute_dtype,
                      InferComputationDtype(out_type));
  TT_ASSIGN_OR_RETURN(input_op, CastIfNeeded(input_op, compute_dtype));

  mlir::MlirBuilder& builder = input_op.getBuilder();
  const mlir::RankedTensorType input_type = GetTensorTypeOrDie(input_op);
  const mlir::Type element_type = input_type.getElementType();

  const int64_t n = input_type.getDimSize(0);
  const int64_t num_pairs = n * (n - 1) / 2;

  // Create tensors of indices for pairs (i, j) such that i < j.
  Dimensions idx_left;
  Dimensions idx_right;
  idx_left.reserve(num_pairs);
  idx_right.reserve(num_pairs);

  for (int64_t i = 0; i < n; ++i) {
    for (int64_t j = i + 1; j < n; ++j) {
      idx_left.push_back(i);
      idx_right.push_back(j);
    }
  }

  auto indices_type = mlir::RankedTensorType::get(
      {num_pairs}, builder.getOpBuilder().getI64Type());
  mlir::MlirOp idx_left_op = mlir::stablehlo::Constant(
      builder, mlir::cast<mlir::DenseElementsAttr>(mlir::makeConstant(
                   llvm::ArrayRef<int64_t>(idx_left), indices_type)));
  mlir::MlirOp idx_right_op = mlir::stablehlo::Constant(
      builder, mlir::cast<mlir::DenseElementsAttr>(mlir::makeConstant(
                   llvm::ArrayRef<int64_t>(idx_right), indices_type)));

  mlir::MlirOp lhs = BuildIndexSelectShlo(input_op, /*dim=*/0, idx_left_op);
  mlir::MlirOp rhs = BuildIndexSelectShlo(input_op, /*dim=*/0, idx_right_op);

  mlir::MlirOp diff_op = mlir::stablehlo::Subtract(lhs, rhs);

  if (p == 0.0) {
    // Special handling for 0-norm (hamming distance equivalent)
    TT_ASSIGN_OR_RETURN(mlir::MlirOp res,
                        BuildZeroNorm(diff_op, /*reduce_dim=*/1, element_type));
    return CastIfNeeded(res, out_type);
  }
  // General case for p-norm
  return BuildPNormShlo(diff_op, p, {1}, ReductionMode::kDropDims, out_type);
}

absl::StatusOr<mlir::MlirOp> BuildPdistBackwardShlo(mlir::MlirOp grad_op,
                                                    mlir::MlirOp self_op,
                                                    double p,
                                                    mlir::MlirOp pdist_op) {
  mlir::MlirBuilder& builder = self_op.getBuilder();
  const mlir::RankedTensorType self_type = GetTensorTypeOrDie(self_op);
  const mlir::Type element_type = self_type.getElementType();
  TT_ASSIGN_OR_RETURN(mlir::ElementType out_type, GetElementType(self_op));

  const int64_t n = self_type.getDimSize(0);
  const int64_t m = self_type.getDimSize(1);
  const int64_t num_pairs = n * (n - 1) / 2;

  // Create tensors of indices for pairs (i, j) such that i < j.
  Dimensions idx_left;
  Dimensions idx_right;
  idx_left.reserve(num_pairs);
  idx_right.reserve(num_pairs);

  for (int64_t i = 0; i < n; ++i) {
    for (int64_t j = i + 1; j < n; ++j) {
      idx_left.push_back(i);
      idx_right.push_back(j);
    }
  }

  auto indices_type = mlir::RankedTensorType::get(
      {num_pairs}, builder.getOpBuilder().getI64Type());
  mlir::MlirOp idx_left_op = mlir::stablehlo::Constant(
      builder, mlir::cast<mlir::DenseElementsAttr>(mlir::makeConstant(
                   llvm::ArrayRef<int64_t>(idx_left), indices_type)));
  mlir::MlirOp idx_right_op = mlir::stablehlo::Constant(
      builder, mlir::cast<mlir::DenseElementsAttr>(mlir::makeConstant(
                   llvm::ArrayRef<int64_t>(idx_right), indices_type)));

  mlir::MlirOp lhs = BuildIndexSelectShlo(self_op, /*dim=*/0, idx_left_op);
  mlir::MlirOp rhs = BuildIndexSelectShlo(self_op, /*dim=*/0, idx_right_op);

  mlir::MlirOp diff = mlir::stablehlo::Subtract(lhs, rhs);

  // Reshape grad and pdist from (num_pairs) to (num_pairs, 1)
  mlir::RankedTensorType reshaped_type =
      mlir::RankedTensorType::get({num_pairs, 1}, element_type);
  mlir::MlirOp grad_reshaped = mlir::stablehlo::Reshape(reshaped_type, grad_op);
  mlir::MlirOp pdist_reshaped =
      mlir::stablehlo::Reshape(reshaped_type, pdist_op);

  // Broadcast grad and pdist to (num_pairs, m)
  mlir::RankedTensorType bcast_type =
      mlir::RankedTensorType::get({num_pairs, m}, element_type);
  mlir::MlirOp grad_bcast =
      mlir::stablehlo::BroadcastInDim(bcast_type, grad_reshaped, {0, 1});
  mlir::MlirOp pdist_bcast =
      mlir::stablehlo::BroadcastInDim(bcast_type, pdist_reshaped, {0, 1});

  mlir::MlirOp unreduced_grad;
  if (p == 0.0) {
    // Case 1: p = 0.0
    auto zero = MakeScalarConstant(builder, 0.0, out_type);
    unreduced_grad = mlir::stablehlo::BroadcastInDim(bcast_type, zero, {});
  } else if (p == 1.0) {
    // Case 2: p = 1.0
    TT_ASSIGN_OR_RETURN(auto sign_diff, BuildSignShlo(diff));
    TT_ASSIGN_OR_RETURN(unreduced_grad, BuildMulShlo(grad_bcast, sign_diff));
  } else if (p == 2.0) {
    // Case 3: p = 2.0
    auto zero = MakeScalarConstant(builder, 0.0, out_type);
    auto zero_bcast = mlir::stablehlo::BroadcastInDim(bcast_type, zero, {});
    auto one = MakeScalarConstant(builder, 1.0, out_type);
    auto one_bcast = mlir::stablehlo::BroadcastInDim(bcast_type, one, {});
    auto cdist_is_zero = mlir::stablehlo::Compare(
        pdist_bcast, zero_bcast, mlir::stablehlo::ComparisonDirection::EQ);
    auto safe_cdist =
        mlir::stablehlo::Select(cdist_is_zero, one_bcast, pdist_bcast);
    TT_ASSIGN_OR_RETURN(auto grad_mul_diff, BuildMulShlo(grad_bcast, diff));
    TT_ASSIGN_OR_RETURN(auto div, BuildDivShlo(grad_mul_diff, safe_cdist));
    unreduced_grad = mlir::stablehlo::Select(cdist_is_zero, zero_bcast, div);
  } else if (std::isinf(p)) {
    // Case 4: p = infinity
    TT_ASSIGN_OR_RETURN(auto sign_diff, BuildSignShlo(diff));
    TT_ASSIGN_OR_RETURN(auto abs_diff, BuildAbsShlo(diff));
    auto is_max = mlir::stablehlo::Compare(
        abs_diff, pdist_bcast, mlir::stablehlo::ComparisonDirection::EQ);
    auto is_max_float = mlir::stablehlo::Convert(bcast_type, is_max);
    TT_ASSIGN_OR_RETURN(auto grad_mul_sign,
                        BuildMulShlo(grad_bcast, sign_diff));
    TT_ASSIGN_OR_RETURN(unreduced_grad,
                        BuildMulShlo(grad_mul_sign, is_max_float));
  } else {
    // Case 5: General p
    // Gradient: sign(diff) * (|diff| / pdist)^(p-1) * grad
    // Normalize |diff| / pdist before exponentiation to avoid float32 overflow
    // and precision loss when p is large.
    auto zero = MakeScalarConstant(builder, 0.0, out_type);
    auto zero_bcast = mlir::stablehlo::BroadcastInDim(bcast_type, zero, {});
    auto one = MakeScalarConstant(builder, 1.0, out_type);
    auto one_bcast = mlir::stablehlo::BroadcastInDim(bcast_type, one, {});

    auto cdist_is_zero = mlir::stablehlo::Compare(
        pdist_bcast, zero_bcast, mlir::stablehlo::ComparisonDirection::EQ);

    auto diff_is_zero = mlir::stablehlo::Compare(
        diff, zero_bcast, mlir::stablehlo::ComparisonDirection::EQ);

    mlir::MlirOp cond = cdist_is_zero;
    if (p < 1.0) {
      cond = mlir::stablehlo::Or(cdist_is_zero, diff_is_zero);
    }

    auto p_minus_1 = MakeScalarConstant(builder, p - 1.0, out_type);
    auto p_minus_1_bcast =
        mlir::stablehlo::BroadcastInDim(bcast_type, p_minus_1, {});

    TT_ASSIGN_OR_RETURN(auto abs_diff, BuildAbsShlo(diff));
    auto safe_abs_diff = mlir::stablehlo::Select(cond, one_bcast, abs_diff);
    auto safe_cdist = mlir::stablehlo::Select(cond, one_bcast, pdist_bcast);

    TT_ASSIGN_OR_RETURN(mlir::MlirOp ratio,
                        BuildDivShlo(safe_abs_diff, safe_cdist));
    TT_ASSIGN_OR_RETURN(mlir::MlirOp pow_ratio,
                        BuildPowShlo(ratio, p_minus_1_bcast));

    TT_ASSIGN_OR_RETURN(mlir::MlirOp sign_diff, BuildSignShlo(diff));
    TT_ASSIGN_OR_RETURN(mlir::MlirOp term1, BuildMulShlo(sign_diff, pow_ratio));
    TT_ASSIGN_OR_RETURN(mlir::MlirOp unmasked_grad,
                        BuildMulShlo(term1, grad_bcast));

    unreduced_grad = mlir::stablehlo::Select(cond, zero_bcast, unmasked_grad);
  }

  // Create self_grad filled with zeros
  auto zero_scalar = MakeScalarConstant(builder, 0.0, out_type);
  mlir::MlirOp self_grad =
      mlir::stablehlo::BroadcastInDim(self_type, zero_scalar, {});

  // Reshape indices to (num_pairs, 1) for Scatter
  auto indices_scatter_type = mlir::RankedTensorType::get(
      {num_pairs, 1}, builder.getOpBuilder().getI64Type());
  mlir::MlirOp idx_left_scatter =
      mlir::stablehlo::Reshape(indices_scatter_type, idx_left_op);
  mlir::MlirOp idx_right_scatter =
      mlir::stablehlo::Reshape(indices_scatter_type, idx_right_op);

  // Setup scatter dimensions numbers (scatter to dim 0 of self_grad)
  mlir::stablehlo::ScatterDimensionNumbersAttr scatter_dimension_numbers =
      mlir::stablehlo::ScatterDimensionNumbersAttr::get(
          &self_op.getContext(),
          /*update_window_dims=*/{1},
          /*inserted_window_dims=*/{0},
          /*input_batching_dims=*/{},
          /*scatter_indices_batching_dims=*/{},
          /*scatter_dims_to_operand_dims=*/{0},
          /*index_vector_dim=*/1);

  // Setup add region builder
  auto block_type = self_type.clone({}, element_type);
  auto add_region_builder = [block_type](mlir::RegionBuilder& r_builder) {
    auto arg0 = mlir::Argument(r_builder, block_type);
    auto arg1 = mlir::Argument(r_builder, block_type);
    mlir::MlirOp result = mlir::stablehlo::Add(arg0, arg1);
    mlir::stablehlo::Return(r_builder, {result});
  };

  // Setup sub region builder (for rhs contribution)
  auto sub_region_builder = [block_type](mlir::RegionBuilder& r_builder) {
    auto arg0 = mlir::Argument(r_builder, block_type);
    auto arg1 = mlir::Argument(r_builder, block_type);
    mlir::MlirOp result = mlir::stablehlo::Subtract(arg0, arg1);
    mlir::stablehlo::Return(r_builder, {result});
  };

  // Scatter add unreduced_grad to left indices
  mlir::MlirOp grad_left = mlir::stablehlo::Scatter(
      {self_grad}, idx_left_scatter, {unreduced_grad}, add_region_builder,
      scatter_dimension_numbers)[0];

  // Scatter subtract unreduced_grad from right indices
  mlir::MlirOp grad_final = mlir::stablehlo::Scatter(
      {grad_left}, idx_right_scatter, {unreduced_grad}, sub_region_builder,
      scatter_dimension_numbers)[0];

  return grad_final;
}

absl::StatusOr<mlir::MlirOp> BuildCdistBackwardShlo(mlir::MlirOp grad_op,
                                                    mlir::MlirOp x1_op,
                                                    mlir::MlirOp x2_op,
                                                    const double p,
                                                    mlir::MlirOp cdist_op) {
  TT_ASSIGN_OR_RETURN(const mlir::ElementType out_type, GetElementType(x1_op));
  TT_ASSIGN_OR_RETURN(const mlir::ElementType compute_dtype,
                      InferComputationDtype(out_type));
  TT_ASSIGN_OR_RETURN(grad_op, CastIfNeeded(grad_op, compute_dtype));
  TT_ASSIGN_OR_RETURN(x1_op, CastIfNeeded(x1_op, compute_dtype));
  TT_ASSIGN_OR_RETURN(x2_op, CastIfNeeded(x2_op, compute_dtype));
  TT_ASSIGN_OR_RETURN(cdist_op, CastIfNeeded(cdist_op, compute_dtype));

  // diff = x1 - x2, shape (B_common..., R1, R2, C).
  TT_ASSIGN_OR_RETURN(mlir::MlirOp diff, BuildCdistDiffShlo(x1_op, x2_op));

  // Broadcast grad and cdist from (B_common..., R1, R2) to
  // (B_common..., R1, R2, C) directly via BroadcastIfNeeded, avoiding an extra
  // Unsqueeze/dynamic_reshape op.
  const int64_t diff_rank = GetTensorTypeOrDie(diff).getRank();
  Dimensions grad_bcast_dims(diff_rank - 1);
  absl::c_iota(grad_bcast_dims, 0);
  TT_ASSIGN_OR_RETURN(mlir::MlirOp grad_bcast,
                      BroadcastIfNeeded(grad_op, diff, grad_bcast_dims));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp cdist_bcast,
                      BroadcastIfNeeded(cdist_op, diff, grad_bcast_dims));

  mlir::MlirOp unreduced_grad;
  if (p == 0.0) {
    // Case 1: p = 0.0 (Hamming distance gradient is 0.0)
    unreduced_grad = MakeConstantLike(diff, 0.0);
  } else if (p == 1.0) {
    // Case 2: p = 1.0 (Manhattan distance, gradient: grad * sign(diff))
    TT_ASSIGN_OR_RETURN(auto sign_diff, BuildSignShlo(diff));
    TT_ASSIGN_OR_RETURN(unreduced_grad, BuildMulShlo(grad_bcast, sign_diff));
  } else if (p == 2.0) {
    // Case 3: p = 2.0 (Euclidean distance, gradient: grad * diff / cdist)
    // Replace cdist with 1.0 where cdist is 0.0 to avoid division-by-zero,
    // then mask those positions to 0.0.
    auto zero_bcast = MakeConstantLike(diff, 0.0);
    auto one_bcast = MakeConstantLike(diff, 1.0);
    auto cdist_is_zero = mlir::stablehlo::Compare(
        cdist_bcast, zero_bcast, mlir::stablehlo::ComparisonDirection::EQ);
    auto safe_cdist =
        mlir::stablehlo::Select(cdist_is_zero, one_bcast, cdist_bcast);
    TT_ASSIGN_OR_RETURN(auto grad_mul_diff, BuildMulShlo(grad_bcast, diff));
    TT_ASSIGN_OR_RETURN(auto div, BuildDivShlo(grad_mul_diff, safe_cdist));
    unreduced_grad = mlir::stablehlo::Select(cdist_is_zero, zero_bcast, div);
  } else if (std::isinf(p)) {
    // Case 4: p = infinity, gradient: grad * sign(diff) * [abs(diff) == cdist])
    TT_ASSIGN_OR_RETURN(auto sign_diff, BuildSignShlo(diff));
    TT_ASSIGN_OR_RETURN(auto abs_diff, BuildAbsShlo(diff));
    auto is_max = mlir::stablehlo::Compare(
        abs_diff, cdist_bcast, mlir::stablehlo::ComparisonDirection::EQ);
    TT_ASSIGN_OR_RETURN(mlir::MlirOp is_max_float,
                        CastIfNeeded(is_max, compute_dtype));
    TT_ASSIGN_OR_RETURN(auto grad_mul_sign,
                        BuildMulShlo(grad_bcast, sign_diff));
    TT_ASSIGN_OR_RETURN(unreduced_grad,
                        BuildMulShlo(grad_mul_sign, is_max_float));
  } else {
    // Case 5: General p (Minkowski distance)
    // Gradient: sign(diff) * (|diff| / cdist)^(p-1) * grad
    // Normalize |diff| / cdist before exponentiation to avoid float32 overflow
    // and precision loss when p is large, and use safety condition to mask
    // division-by-zero positions to 0.0.
    auto zero_bcast = MakeConstantLike(diff, 0.0);
    auto one_bcast = MakeConstantLike(diff, 1.0);

    auto cdist_is_zero = mlir::stablehlo::Compare(
        cdist_bcast, zero_bcast, mlir::stablehlo::ComparisonDirection::EQ);

    auto diff_is_zero = mlir::stablehlo::Compare(
        diff, zero_bcast, mlir::stablehlo::ComparisonDirection::EQ);

    mlir::MlirOp cond = cdist_is_zero;
    if (p < 1.0) {
      cond = mlir::stablehlo::Or(cdist_is_zero, diff_is_zero);
    }

    auto p_minus_1_bcast = MakeConstantLike(diff, p - 1.0);

    TT_ASSIGN_OR_RETURN(auto abs_diff, BuildAbsShlo(diff));
    auto safe_abs_diff = mlir::stablehlo::Select(cond, one_bcast, abs_diff);
    auto safe_cdist = mlir::stablehlo::Select(cond, one_bcast, cdist_bcast);

    TT_ASSIGN_OR_RETURN(mlir::MlirOp ratio,
                        BuildDivShlo(safe_abs_diff, safe_cdist));
    TT_ASSIGN_OR_RETURN(mlir::MlirOp pow_ratio,
                        BuildPowShlo(ratio, p_minus_1_bcast));

    TT_ASSIGN_OR_RETURN(mlir::MlirOp sign_diff, BuildSignShlo(diff));
    TT_ASSIGN_OR_RETURN(mlir::MlirOp term1, BuildMulShlo(sign_diff, pow_ratio));
    TT_ASSIGN_OR_RETURN(mlir::MlirOp unmasked_grad,
                        BuildMulShlo(term1, grad_bcast));

    unreduced_grad = mlir::stablehlo::Select(cond, zero_bcast, unmasked_grad);
  }

  // Reduce sum over R2 (second-to-last dimension of (B_common..., R1, R2, C)).
  const int64_t r2_dim = GetTensorTypeOrDie(unreduced_grad).getRank() - 2;
  return BuildSumShlo(unreduced_grad, {r2_dim}, ReductionMode::kDropDims,
                      out_type);
}

bool IsBFloatOrHalf(const at::Tensor& tensor) {
  return tensor.scalar_type() == at::ScalarType::BFloat16 ||
         tensor.scalar_type() == at::ScalarType::Half;
}

absl::Status ValidateIsFloatingPoint(const at::Tensor& tensor,
                                     const std::string_view name) {
  TT_RET_CHECK(IsFloatingPoint(tensor), error::kInvalidArgument)
      << "expected the " << name << " dtype to be floating point, got "
      << ToString(tensor.scalar_type());
  return absl::OkStatus();
}

absl::Status ValidateNotBFloatOrHalf(const at::Tensor& tensor,
                                     const std::string_view name) {
  TT_RET_CHECK(!IsBFloatOrHalf(tensor), error::kInvalidArgument)
      << "expected the " << name << " dtype not to be bfloat16 or float16, got "
      << ToString(tensor.scalar_type());
  return absl::OkStatus();
}

absl::Status ValidatePdistForwardInputs(const at::Tensor& self, double p) {
  TT_RETURN_IF_ERROR(ValidateIsFloatingPoint(self, "input"));
  TT_RET_CHECK(self.dim() == 2, error::kInvalidArgument)
      << "expected the input to be a 2D tensor, got " << self.dim() << "D";
  TT_RET_CHECK(p >= 0, error::kInvalidArgument)
      << "expected the p value to be >= 0, got " << p;
  TT_RET_CHECK(self.is_contiguous(), error::kInvalidArgument)
      << "expected the input to be contiguous, got non-contiguous tensor";
  return absl::OkStatus();
}

absl::Status ValidatePdistBackwardInputs(const at::Tensor& grad,
                                         const at::Tensor& self, double p,
                                         const at::Tensor& pdist) {
  TT_RETURN_IF_ERROR(ValidatePdistForwardInputs(self, p));
  TT_RETURN_IF_ERROR(ValidateIsFloatingPoint(grad, "gradient"));
  TT_RETURN_IF_ERROR(ValidateIsFloatingPoint(pdist, "pdist"));
  TT_RET_CHECK(pdist.is_contiguous(), error::kInvalidArgument)
      << "expected pdist to be contiguous, got non-contiguous tensor";
  TT_RET_CHECK(
      self.device() == grad.device() && self.device() == pdist.device(),
      error::kInvalidArgument)
      << "expected grad, input, and pdist to be on the same device, got "
      << grad.device() << ", " << self.device() << ", and " << pdist.device();
  return absl::OkStatus();
}

absl::Status ValidateCdistForwardInputs(const at::Tensor& x1,
                                        const at::Tensor& x2, const double p,
                                        const int64_t mode) {
  TT_RET_CHECK(x1.dim() >= 2, error::kInvalidArgument)
      << "expected the first argument to have at least 2 dimensions, got dim "
      << x1.dim() << " with shape " << ToString(x1.sizes());
  TT_RET_CHECK(x2.dim() >= 2, error::kInvalidArgument)
      << "expected the second argument to have at least 2 dimensions, got dim "
      << x2.dim() << " with shape " << ToString(x2.sizes());
  TT_RET_CHECK(x1.size(-1) == x2.size(-1), error::kInvalidArgument)
      << "expected the first and second arguments to have the same number of "
         "columns, got "
      << x1.size(-1) << " and " << x2.size(-1);
  TT_RETURN_IF_ERROR(ValidateIsFloatingPoint(x1, "first argument's"));
  TT_RETURN_IF_ERROR(ValidateIsFloatingPoint(x2, "second argument's"));
  TT_RET_CHECK(p >= 0, error::kInvalidArgument)
      << "expected the p value to be >= 0, got " << p;
  TT_RET_CHECK(x1.device() == x2.device(), error::kInvalidArgument)
      << "expected the first and second arguments to be on the same device, "
         "got "
      << x1.device() << " and " << x2.device();
  TT_RET_CHECK(mode >= 0 && mode <= 2, error::kInvalidArgument)
      << "expected compute_mode to be in range [0, 2], got " << mode;
  return absl::OkStatus();
}

absl::Status ValidateCdistBackwardInputs(const at::Tensor& grad,
                                         const at::Tensor& x1,
                                         const at::Tensor& x2, const double p,
                                         const at::Tensor& cdist) {
  TT_RET_CHECK(x1.dim() >= 2, error::kInvalidArgument)
      << "expected the first argument to have at least 2 dimensions, got dim "
      << x1.dim() << " with shape " << ToString(x1.sizes());
  TT_RET_CHECK(x2.dim() >= 2, error::kInvalidArgument)
      << "expected the second argument to have at least 2 dimensions, got dim "
      << x2.dim() << " with shape " << ToString(x2.sizes());
  TT_RETURN_IF_ERROR(ValidateIsFloatingPoint(x1, "first argument's"));
  TT_RETURN_IF_ERROR(ValidateIsFloatingPoint(x2, "second argument's"));
  TT_RETURN_IF_ERROR(ValidateIsFloatingPoint(grad, "gradient"));
  TT_RETURN_IF_ERROR(ValidateIsFloatingPoint(cdist, "cdist"));
  TT_RET_CHECK(p >= 0, error::kInvalidArgument)
      << "expected p to be >= 0, got " << p;
  return absl::OkStatus();
}

// Returns zeros with the shape, dtype and device of `like`. The zeros are
// lowered here rather than obtained from another ATen kernel, which
// CompositeOpCheck does not allow.
absl::StatusOr<at::Tensor> MakeZerosLike(const at::Tensor& like,
                                         OpParamCacheKeys param_keys) {
  if (like.numel() == 0) {
    return MakeEmptyTensor(like.sizes(), like.scalar_type(), like.device());
  }
  TT_ASSIGN_OR_RETURN(const mlir::ElementType dtype,
                      ConvertTo<mlir::ElementType>(like.scalar_type()));
  auto op_builder = [](mlir::MlirOp like_op) -> absl::StatusOr<mlir::MlirOp> {
    return MakeConstantLike(like_op, 0.0);
  };
  TT_ASSIGN_OR_RETURN(
      DeviceBufferRef result_buf,
      DispatchOp<1>(std::move(op_builder), {like},
                    {.out_dtype = dtype,
                     .out_dims = CopyIntVector(like.sizes()),
                     .op_param_cache_keys = std::move(param_keys)}));
  return MakeTensor(std::move(result_buf));
}

}  // namespace

at::Tensor AtenCdistForward(const at::Tensor& x1, const at::Tensor& x2,
                            double p, std::optional<int64_t> compute_mode) {
  TT_KERNEL(OpName::kCdistForward, param_keys, (x1, x2, p, compute_mode), {
    TT_ASSIGN_OR_THROW(auto out_dtype,
                       ConvertTo<mlir::ElementType>(x1.scalar_type()));

    const int64_t mode = compute_mode.value_or(0);
    TT_THROW_IF_ERROR(ValidateCdistForwardInputs(x1, x2, p, mode));

    const int64_t c = x1.size(-1);
    const int64_t r1 = x1.size(-2);
    const int64_t r2 = x2.size(-2);

    Dimensions batch_tensor1 = CopyIntVector(x1.sizes().slice(0, x1.dim() - 2));
    Dimensions batch_tensor2 = CopyIntVector(x2.sizes().slice(0, x2.dim() - 2));
    TT_ASSIGN_OR_THROW(Dimensions common_batch_shape,
                       InferSize(batch_tensor1, batch_tensor2));

    // Output shape: (B_common..., R1, R2)
    Dimensions output_shape(common_batch_shape);
    output_shape.insert(output_shape.end(), {r1, r2});

    // If the output shape contains a 0 dimension, return an empty tensor
    for (int64_t dim : output_shape) {
      if (dim == 0) {
        TT_ASSIGN_OR_THROW(
            at::Tensor out,
            MakeEmptyTensor(output_shape, x1.scalar_type(), x1.device()));
        return out;
      }
    }

    // Add check for bf16 and float16 after the empty/zero dimension check,
    // because they are supported when c == 0 or output is empty.
    if (c > 0) {
      TT_THROW_IF_ERROR(ValidateNotBFloatOrHalf(x1, "first argument's"));
      TT_THROW_IF_ERROR(ValidateNotBFloatOrHalf(x2, "second argument's"));
      TT_CHECK_THROW(x1.scalar_type() == x2.scalar_type(),
                     error::kInvalidArgument)
          << "expected the first and second arguments to have the same dtype, "
             "got "
          << ToString(x1.scalar_type()) << " and "
          << ToString(x2.scalar_type());
    }

    auto op_builder = [p](FixedSizeSpan<mlir::MlirOp, 2> inputs)
        -> absl::StatusOr<mlir::MlirOp> {
      auto& [x1_op, x2_op] = inputs;
      return BuildCdistForwardShlo(x1_op, x2_op, p);
    };

    TT_ASSIGN_OR_THROW(
        auto result_buf,
        DispatchOp<2>(std::move(op_builder), {x1, x2},
                      {.out_dtype = out_dtype,
                       .out_dims = output_shape,
                       .op_param_cache_keys = std::move(param_keys)}));

    return MakeTensor(std::move(result_buf));
  });
}

at::Tensor AtenCdistBackward(const at::Tensor& grad, const at::Tensor& x1,
                             const at::Tensor& x2, double p,
                             const at::Tensor& cdist) {
  TT_KERNEL(OpName::kCdistBackward, param_keys, (grad, x1, x2, p, cdist), {
    TT_ASSIGN_OR_THROW(auto out_dtype,
                       ConvertTo<mlir::ElementType>(x1.scalar_type()));

    TT_THROW_IF_ERROR(ValidateCdistBackwardInputs(grad, x1, x2, p, cdist));

    const int64_t r1 = x1.size(-2);
    const int64_t c = x1.size(-1);
    const int64_t r2 = x2.size(-2);
    Dimensions batch_tensor1 = CopyIntVector(x1.sizes().slice(0, x1.dim() - 2));
    Dimensions batch_tensor2 = CopyIntVector(x2.sizes().slice(0, x2.dim() - 2));
    TT_ASSIGN_OR_THROW(Dimensions common_batch_shape,
                       InferSize(batch_tensor1, batch_tensor2));

    // Like PyTorch, return zeros shaped like `x1` (and not like its broadcast
    // shape) when there are no distances to differentiate.
    if (r1 == 0 || r2 == 0 || c == 0 ||
        absl::c_linear_search(common_batch_shape, 0)) {
      TT_ASSIGN_OR_THROW(at::Tensor out,
                         MakeZerosLike(x1, std::move(param_keys)));
      return out;
    }

    Dimensions out_shape(common_batch_shape);
    out_shape.insert(out_shape.end(), {r1, c});

    TT_THROW_IF_ERROR(ValidateNotBFloatOrHalf(x1, "first argument's"));
    TT_THROW_IF_ERROR(ValidateNotBFloatOrHalf(x2, "second argument's"));
    TT_CHECK_THROW(x1.scalar_type() == x2.scalar_type() &&
                       x1.scalar_type() == grad.scalar_type() &&
                       x1.scalar_type() == cdist.scalar_type(),
                   error::kInvalidArgument)
        << "expected grad, x1, x2, and cdist to have the same dtype, got "
        << ToString(grad.scalar_type()) << ", " << ToString(x1.scalar_type())
        << ", " << ToString(x2.scalar_type()) << ", and "
        << ToString(cdist.scalar_type());

    auto op_builder = [p](FixedSizeSpan<mlir::MlirOp, 4> inputs)
        -> absl::StatusOr<mlir::MlirOp> {
      auto& [grad_op, x1_op, x2_op, cdist_op] = inputs;
      return BuildCdistBackwardShlo(grad_op, x1_op, x2_op, p, cdist_op);
    };

    TT_ASSIGN_OR_THROW(
        auto result_buf,
        DispatchOp<4>(std::move(op_builder), {grad, x1, x2, cdist},
                      {.out_dtype = out_dtype,
                       .out_dims = out_shape,
                       .op_param_cache_keys = std::move(param_keys)}));

    return MakeTensor(std::move(result_buf));
  });
}

at::Tensor AtenPdistForward(const at::Tensor& self, double p) {
  TT_KERNEL(OpName::kPdistForward, param_keys, (self, p), {
    TT_ASSIGN_OR_THROW(auto out_dtype,
                       ConvertTo<mlir::ElementType>(self.scalar_type()));

    TT_THROW_IF_ERROR(ValidatePdistForwardInputs(self, p));

    // If input has shape (n, m), output will have shape n(n-1)/2.
    const int64_t n = self.size(0);
    const int64_t num_pairs = n * (n - 1) / 2;
    Dimensions output_shape = {num_pairs};

    // If there are no pairs to compute the distance for, return an empty tensor
    if (num_pairs == 0) {
      TT_ASSIGN_OR_THROW(
          at::Tensor out,
          MakeEmptyTensor(output_shape, self.scalar_type(), self.device()));
      return out;
    }

    // Add check for bfloat16 and float16 after the empty dimension check,
    // because empty tensors are supported for these dtypes
    if (self.size(1) > 0) {
      TT_THROW_IF_ERROR(ValidateNotBFloatOrHalf(self, /* name= */ "input"));
    }

    auto op_builder = [p](mlir::MlirOp input) -> absl::StatusOr<mlir::MlirOp> {
      return BuildPdistForwardHlo(input, p);
    };

    TT_ASSIGN_OR_THROW(
        auto result_buf,
        DispatchOp<1>(std::move(op_builder), self,
                      {.out_dtype = out_dtype,
                       .out_dims = output_shape,
                       .op_param_cache_keys = std::move(param_keys)}));

    return MakeTensor(std::move(result_buf));
  });
}

at::Tensor AtenPdistBackward(const at::Tensor& grad, const at::Tensor& self,
                             double p, const at::Tensor& pdist) {
  TT_KERNEL(OpName::kPdistBackward, param_keys, (grad, self, p, pdist), {
    TT_ASSIGN_OR_THROW(auto out_dtype,
                       ConvertTo<mlir::ElementType>(self.scalar_type()));

    TT_THROW_IF_ERROR(ValidatePdistBackwardInputs(grad, self, p, pdist));

    const int64_t n = self.size(0);
    const int64_t m = self.size(1);
    Dimensions output_shape = {n, m};

    // With fewer than two rows there are no pairs, so the gradient is all
    // zeros (and empty if `self` is).
    if (n <= 1 || m == 0) {
      TT_ASSIGN_OR_THROW(at::Tensor out,
                         MakeZerosLike(self, std::move(param_keys)));
      return out;
    }

    TT_THROW_IF_ERROR(ValidateNotBFloatOrHalf(self, "input"));
    TT_THROW_IF_ERROR(ValidateNotBFloatOrHalf(grad, "gradient"));
    TT_THROW_IF_ERROR(ValidateNotBFloatOrHalf(pdist, "pdist"));
    TT_CHECK_THROW(self.scalar_type() == grad.scalar_type() &&
                       self.scalar_type() == pdist.scalar_type(),
                   error::kInvalidArgument)
        << "expected grad, input, and pdist to have the same dtype, got "
        << ToString(grad.scalar_type()) << ", " << ToString(self.scalar_type())
        << ", and " << ToString(pdist.scalar_type());

    auto op_builder = [p](FixedSizeSpan<mlir::MlirOp, 3> inputs)
        -> absl::StatusOr<mlir::MlirOp> {
      auto& [grad_op, self_op, pdist_op] = inputs;
      return BuildPdistBackwardShlo(grad_op, self_op, p, pdist_op);
    };

    TT_ASSIGN_OR_THROW(
        auto result_buf,
        DispatchOp<3>(std::move(op_builder), {grad, self, pdist},
                      {.out_dtype = out_dtype,
                       .out_dims = output_shape,
                       .op_param_cache_keys = std::move(param_keys)}));

    return MakeTensor(std::move(result_buf));
  });
}

}  // namespace torch_tpu
