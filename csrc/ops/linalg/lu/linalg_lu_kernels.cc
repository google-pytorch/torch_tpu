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
#include "csrc/ops/linalg/lu/linalg_lu_kernels.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "ATen/MemoryOverlap.h"
#include "ATen/core/ATen_fwd.h"
#include "ATen/core/IListRef_inl.h"
#include "ATen/ops/_linalg_check_errors.h"
#include "ATen/ops/add.h"
#include "ATen/ops/any.h"
#include "ATen/ops/argmax.h"
#include "ATen/ops/diagonal.h"
#include "ATen/ops/empty.h"
#include "ATen/ops/empty_like.h"
#include "ATen/ops/eq.h"
#include "ATen/ops/where.h"
#include "absl/algorithm/container.h"
#include "absl/log/absl_check.h"
#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "c10/core/ScalarType.h"
#include "csrc/common/aten_utils.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/device_type.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/fixed_size_span.h"
#include "csrc/common/to_string.h"
#include "csrc/common/utils.h"
#include "csrc/eager/op_dispatcher.h"
#include "csrc/ops/copy_from/copy_from_aten_kernels.h"
#include "csrc/ops/linalg/solve_triangular/linalg_solve_triangular_kernels.h"
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/resize/resize_aten_kernels.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "stablehlo/transforms/StablehloBroadcastLowering.h"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {

namespace {

absl::Status ValidateLuSupportedDtype(const at::Tensor& tensor) {
  const c10::ScalarType dtype = tensor.scalar_type();
  const bool is_f32_or_f64 = (dtype == c10::kFloat || dtype == c10::kDouble);
  const bool is_c64_or_c128 =
      (dtype == c10::kComplexFloat || dtype == c10::kComplexDouble);
  TT_RET_CHECK(is_f32_or_f64 || is_c64_or_c128, error::kInvalidArgument)
      << "expected the input dtype to be " << ToString(c10::kFloat) << ", "
      << ToString(c10::kDouble) << ", " << ToString(c10::kComplexFloat)
      << ", or " << ToString(c10::kComplexDouble) << ", got "
      << ToString(dtype);
  return absl::OkStatus();
}

absl::StatusOr<MlirOpResults<2>> BuildComplexL2PivotedLuShlo(
    mlir::MlirOp input) {
  mlir::MlirBuilder& builder = input.getBuilder();
  mlir::OpBuilder& op_builder = builder.getOpBuilder();

  const auto a_type = GetTensorTypeOrDie(input);
  const auto a_shape = a_type.getShape();
  const int64_t rank = a_shape.size();
  const int64_t n = a_shape[rank - 2];
  const int64_t row_dim = rank - 2;
  const int64_t col_dim = rank - 1;
  Dimensions batch_dims = CopyIntVector(a_shape.drop_back(2));

  auto make_shape_1d = [&](int64_t d) {  // REF_CAPTURE_OK=called locally
    Dimensions s = batch_dims;
    s.push_back(d);
    return s;
  };

  Dimensions batch_dim_indices(row_dim);
  std::iota(batch_dim_indices.begin(), batch_dim_indices.end(), 0);
  Dimensions batch_and_row_dims = batch_dim_indices;
  batch_and_row_dims.push_back(row_dim);
  Dimensions batch_and_col_dims = batch_dim_indices;
  batch_and_col_dims.push_back(col_dim);
  const Dimensions slice_strides(rank, 1);

  mlir::Type complex_type = a_type.getElementType();
  mlir::Type f32_type = op_builder.getF32Type();
  mlir::Type i32_type = op_builder.getI32Type();

  mlir::MlirOp zero_f32 = MakeScalarConstant(builder, 0.0f, f32_type);
  mlir::MlirOp one_f32 = MakeScalarConstant(builder, 1.0f, f32_type);
  mlir::MlirOp zero_complex = mlir::stablehlo::Complex(zero_f32, zero_f32);
  mlir::MlirOp one_complex = mlir::stablehlo::Complex(one_f32, zero_f32);
  mlir::MlirOp zero_c_mat =
      mlir::stablehlo::BroadcastInDim(a_type, zero_complex, {});
  mlir::MlirOp neg_inf_f32 = MakeScalarConstant(
      builder, -std::numeric_limits<float>::infinity(), f32_type);

  auto col_1d_f32_type =
      mlir::RankedTensorType::get(make_shape_1d(n), f32_type);
  auto col_1d_i32_type =
      mlir::RankedTensorType::get(make_shape_1d(n), i32_type);
  auto mat_i32_type = mlir::RankedTensorType::get(a_shape, i32_type);

  mlir::MlirOp row_iota_1d =
      mlir::stablehlo::Iota(builder, col_1d_i32_type, row_dim);
  mlir::MlirOp row_iota_2d =
      mlir::stablehlo::Iota(builder, mat_i32_type, row_dim);
  mlir::MlirOp neg_inf_1d =
      mlir::stablehlo::BroadcastInDim(col_1d_f32_type, neg_inf_f32, {});

  mlir::MlirOp a = input;
  std::vector<mlir::MlirOp> pivot_slices;
  pivot_slices.reserve(n);

  for (int64_t k = 0; k < n; ++k) {
    Dimensions col_starts(rank, 0);
    col_starts[col_dim] = k;
    Dimensions col_limits = CopyIntVector(a_shape);
    col_limits[col_dim] = k + 1;
    mlir::MlirOp col_k_2d =
        mlir::stablehlo::Slice(a, col_starts, col_limits, slice_strides);
    mlir::MlirOp col_k_1d =
        mlir::stablehlo::Reshape(col_k_2d, make_shape_1d(n));
    mlir::MlirOp mag_1d = mlir::stablehlo::Abs(col_k_1d);

    mlir::MlirOp k_scalar =
        MakeScalarConstant(builder, static_cast<int32_t>(k), i32_type);
    if (k > 0) {
      mlir::MlirOp k_1d =
          mlir::stablehlo::BroadcastInDim(col_1d_i32_type, k_scalar, {});
      mlir::MlirOp valid_mask = mlir::stablehlo::Compare(
          row_iota_1d, k_1d, mlir::stablehlo::ComparisonDirection::GE);
      mag_1d = mlir::stablehlo::Select(valid_mask, mag_1d, neg_inf_1d);
    }

    auto argmax_body = [f32_type, i32_type](mlir::RegionBuilder& rb) {
      mlir::Type ranked_f32 = mlir::RankedTensorType::get({}, f32_type);
      mlir::Type ranked_i32 = mlir::RankedTensorType::get({}, i32_type);
      auto val0 = mlir::Argument(rb, ranked_f32);
      auto idx0 = mlir::Argument(rb, ranked_i32);
      auto val1 = mlir::Argument(rb, ranked_f32);
      auto idx1 = mlir::Argument(rb, ranked_i32);
      auto is_gt = mlir::stablehlo::Compare(
          val0, val1, mlir::stablehlo::ComparisonDirection::GT);
      auto is_eq = mlir::stablehlo::Compare(
          val0, val1, mlir::stablehlo::ComparisonDirection::EQ);
      auto lhs_is_nan = mlir::stablehlo::Compare(
          val0, val0, mlir::stablehlo::ComparisonDirection::NE);
      auto rhs_is_nan = mlir::stablehlo::Compare(
          val1, val1, mlir::stablehlo::ComparisonDirection::NE);
      auto rhs_not_nan = mlir::stablehlo::Compare(
          val1, val1, mlir::stablehlo::ComparisonDirection::EQ);
      auto lhs_only_nan = mlir::stablehlo::And(lhs_is_nan, rhs_not_nan);
      auto both_nan = mlir::stablehlo::And(lhs_is_nan, rhs_is_nan);
      is_gt = mlir::stablehlo::Or(is_gt, lhs_only_nan);
      is_eq = mlir::stablehlo::Or(is_eq, both_nan);
      auto max_val = mlir::stablehlo::Max(val0, val1);
      auto min_idx = mlir::stablehlo::Min(idx0, idx1);
      auto gt_idx = mlir::stablehlo::Select(is_gt, idx0, idx1);
      auto out_idx = mlir::stablehlo::Select(is_eq, min_idx, gt_idx);
      mlir::stablehlo::Return(rb, {max_val, out_idx});
    };

    mlir::MlirOp pivot_k_0d = mlir::stablehlo::Reduce(
        builder, {mag_1d, row_iota_1d}, {neg_inf_f32, k_scalar}, argmax_body,
        {row_dim})[1];
    pivot_slices.push_back(
        mlir::stablehlo::Reshape(pivot_k_0d, make_shape_1d(1)));

    // Swap row k and row pivot_k.
    Dimensions row_starts(rank, 0);
    row_starts[row_dim] = k;
    Dimensions row_limits = CopyIntVector(a_shape);
    row_limits[row_dim] = k + 1;
    mlir::MlirOp row_k_slice =
        mlir::stablehlo::Slice(a, row_starts, row_limits, slice_strides);
    mlir::MlirOp row_k_1d =
        mlir::stablehlo::Reshape(row_k_slice, make_shape_1d(n));
    mlir::MlirOp row_k_2d =
        mlir::stablehlo::BroadcastInDim(a_type, row_k_1d, batch_and_col_dims);

    mlir::MlirOp pivot_k_2d = mlir::stablehlo::BroadcastInDim(
        mat_i32_type, pivot_k_0d, batch_dim_indices);
    mlir::MlirOp is_piv_row = mlir::stablehlo::Compare(
        row_iota_2d, pivot_k_2d, mlir::stablehlo::ComparisonDirection::EQ);
    mlir::MlirOp masked_piv =
        mlir::stablehlo::Select(is_piv_row, a, zero_c_mat);
    auto sum_complex_body = [complex_type](mlir::RegionBuilder& rb) {
      mlir::stablehlo::buildReduceBody<mlir::stablehlo::AddOp>(
          complex_type, rb.getRegion(), rb.getOpBuilder());
    };
    mlir::MlirOp row_piv_1d = mlir::stablehlo::Reduce(
        builder, {masked_piv}, {zero_complex}, sum_complex_body, {row_dim})[0];
    mlir::MlirOp row_piv_2d =
        mlir::stablehlo::BroadcastInDim(a_type, row_piv_1d, batch_and_col_dims);

    mlir::MlirOp k_2d =
        mlir::stablehlo::BroadcastInDim(mat_i32_type, k_scalar, {});
    mlir::MlirOp is_k_row = mlir::stablehlo::Compare(
        row_iota_2d, k_2d, mlir::stablehlo::ComparisonDirection::EQ);
    mlir::MlirOp swapped_piv = mlir::stablehlo::Select(is_piv_row, row_k_2d, a);
    a = mlir::stablehlo::Select(is_k_row, row_piv_2d, swapped_piv);

    if (k + 1 < n) {
      const int64_t rem = n - k - 1;
      Dimensions akk_starts(rank, 0);
      akk_starts[row_dim] = k;
      akk_starts[col_dim] = k;
      Dimensions akk_limits = CopyIntVector(a_shape);
      akk_limits[row_dim] = k + 1;
      akk_limits[col_dim] = k + 1;
      mlir::MlirOp a_kk =
          mlir::stablehlo::Slice(a, akk_starts, akk_limits, slice_strides);
      auto akk_type = GetTensorTypeOrDie(a_kk);
      mlir::MlirOp zero_akk =
          mlir::stablehlo::BroadcastInDim(akk_type, zero_complex, {});
      mlir::MlirOp one_akk =
          mlir::stablehlo::BroadcastInDim(akk_type, one_complex, {});
      mlir::MlirOp akk_nonzero = mlir::stablehlo::Compare(
          a_kk, zero_akk, mlir::stablehlo::ComparisonDirection::NE);
      mlir::MlirOp safe_akk =
          mlir::stablehlo::Select(akk_nonzero, a_kk, one_akk);

      Dimensions l_starts(rank, 0);
      l_starts[row_dim] = k + 1;
      l_starts[col_dim] = k;
      Dimensions l_limits = CopyIntVector(a_shape);
      l_limits[row_dim] = n;
      l_limits[col_dim] = k + 1;
      mlir::MlirOp sub_col =
          mlir::stablehlo::Slice(a, l_starts, l_limits, slice_strides);
      auto l_col_type = GetTensorTypeOrDie(sub_col);
      mlir::MlirOp safe_akk_1d =
          mlir::stablehlo::Reshape(safe_akk, make_shape_1d(1));
      mlir::MlirOp safe_akk_bcast = mlir::stablehlo::BroadcastInDim(
          l_col_type, safe_akk_1d, batch_and_col_dims);
      mlir::MlirOp l_col = mlir::stablehlo::Div(sub_col, safe_akk_bcast);

      Dimensions u_starts(rank, 0);
      u_starts[row_dim] = k;
      u_starts[col_dim] = k + 1;
      Dimensions u_limits = CopyIntVector(a_shape);
      u_limits[row_dim] = k + 1;
      u_limits[col_dim] = n;
      mlir::MlirOp u_row =
          mlir::stablehlo::Slice(a, u_starts, u_limits, slice_strides);

      Dimensions trail_starts(rank, 0);
      trail_starts[row_dim] = k + 1;
      trail_starts[col_dim] = k + 1;
      Dimensions trail_limits = CopyIntVector(a_shape);
      trail_limits[row_dim] = n;
      trail_limits[col_dim] = n;
      mlir::MlirOp trail_sub =
          mlir::stablehlo::Slice(a, trail_starts, trail_limits, slice_strides);
      auto trail_type = GetTensorTypeOrDie(trail_sub);

      mlir::MlirOp l_col_1d =
          mlir::stablehlo::Reshape(l_col, make_shape_1d(rem));
      mlir::MlirOp u_row_1d =
          mlir::stablehlo::Reshape(u_row, make_shape_1d(rem));
      mlir::MlirOp l_bcast = mlir::stablehlo::BroadcastInDim(
          trail_type, l_col_1d, batch_and_row_dims);
      mlir::MlirOp u_bcast = mlir::stablehlo::BroadcastInDim(
          trail_type, u_row_1d, batch_and_col_dims);
      mlir::MlirOp outer = mlir::stablehlo::Mul(l_bcast, u_bcast);
      mlir::MlirOp updated_trail = mlir::stablehlo::Subtract(trail_sub, outer);

      mlir::MlirOp bottom_rows = updated_trail;
      if (k == 0) {
        bottom_rows = mlir::stablehlo::Concatenate(
            builder, {l_col, updated_trail}, col_dim);
      } else {
        Dimensions left_starts(rank, 0);
        left_starts[row_dim] = k + 1;
        Dimensions left_limits = CopyIntVector(a_shape);
        left_limits[row_dim] = n;
        left_limits[col_dim] = k;
        mlir::MlirOp bottom_left =
            mlir::stablehlo::Slice(a, left_starts, left_limits, slice_strides);
        bottom_rows = mlir::stablehlo::Concatenate(
            builder, {bottom_left, l_col, updated_trail}, col_dim);
      }

      Dimensions top_starts(rank, 0);
      Dimensions top_limits = CopyIntVector(a_shape);
      top_limits[row_dim] = k + 1;
      mlir::MlirOp top_rows =
          mlir::stablehlo::Slice(a, top_starts, top_limits, slice_strides);
      a = mlir::stablehlo::Concatenate(builder, {top_rows, bottom_rows},
                                       row_dim);
    }
  }

  mlir::MlirOp pivots =
      mlir::stablehlo::Concatenate(builder, pivot_slices, row_dim);
  return {{a, pivots}};
}

absl::StatusOr<MlirOpResults<2>> LuDecompositionBuilder(mlir::MlirOp input) {
  auto& builder = input.getBuilder();
  auto& op_builder = builder.getOpBuilder();
  auto& ctx = builder.getContext();

  const auto a_type = GetTensorTypeOrDie(input);
  const auto a_shape = a_type.getShape();
  int rank = a_shape.size();
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Dimensions constraints are checked
                 // before Mlir lowering.
      rank >= 2, error::kInvalidArgument)
      << "expected input tensor to have at least 2 dimensions, got " << rank;

  const int n = a_shape[rank - 2];
  const int m = a_shape[rank - 1];
  Dimensions batch_dims = CopyIntVector(a_shape.drop_back(2));
  int64_t batch_count = 1;
  for (int64_t d : batch_dims) {
    batch_count *= d;
  }

  // Batched square complex64 LU decomposition (`batch >= 2 && n == m`)
  // requires selecting pivots using the Euclidean L2 magnitude `|z|_2` instead
  // of the L1 magnitude `|Re(z)| + |Im(z)|`.
  if (a_type.hasStaticShape() &&
      GetElementTypeOrDie(input) == mlir::ElementType::COMPLEXF32 && n == m &&
      n > 1 && batch_count >= 2 && n <= 64) {
    return BuildComplexL2PivotedLuShlo(input);
  }

  Dimensions pivot_dims = batch_dims;
  pivot_dims.push_back(std::min(n, m));
  Dimensions perm_dims = batch_dims;
  perm_dims.push_back(n);

  auto pivot_type =
      mlir::RankedTensorType::get(pivot_dims, op_builder.getI32Type());
  auto perm_type =
      mlir::RankedTensorType::get(perm_dims, op_builder.getI32Type());

  auto call_target_attr = op_builder.getNamedAttr(
      "call_target_name", op_builder.getStringAttr("LuDecomposition"));
  auto has_side_effect_attr =
      op_builder.getNamedAttr("has_side_effect", op_builder.getBoolAttr(false));
  auto backend_config_attr = op_builder.getNamedAttr(
      "backend_config", op_builder.getDictionaryAttr({}));
  auto api_version_attr = op_builder.getNamedAttr(
      "api_version",
      mlir::stablehlo::CustomCallApiVersionAttr::get(
          &ctx, mlir::stablehlo::CustomCallApiVersion::API_VERSION_TYPED_FFI));

  mlir::stablehlo::CustomCallOp lu_op = mlir::stablehlo::CustomCallOp::create(
      op_builder, input.getBuilder().getLoc(), /*resultTypes=*/
      {
          a_type,
          pivot_type,
          perm_type,
      },
      /*operands=*/{input.getValue()},
      {call_target_attr, has_side_effect_attr, backend_config_attr,
       api_version_attr});
  mlir::MlirOp lu(builder, lu_op.getResult(0));
  mlir::MlirOp pivots(builder, lu_op.getResult(1));
  return {{lu, pivots}};
}

absl::Status ValidatePivotsShape(const at::Tensor& tensor,
                                 const at::Tensor& pivots, int64_t size) {
  int rank = tensor.dim();
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Error is caught before this check.
      rank >= 2, error::kInvalidArgument)
      << "tensor must have at least 2 dimensions, got " << rank;
  TT_RET_CHECK(pivots.dim() == rank - 1, error::kInvalidArgument)
      << "expected pivots to have one less dimension than the tensor, got "
      << pivots.dim() << " and " << rank;
  // TODO: PyTorch actually expects: pivots.size(-1) >= size
  // Otherwise, it accesses out-of-bounds memory.
  //
  // See link below:
  // https://github.com/pytorch/pytorch/blob/b323a6e5a358588d36e6f797ac81d89bf199546c/aten/src/ATen/native/BatchLinearAlgebraKernel.cpp#L1193-L1195
  TT_RET_CHECK(pivots.size(-1) <= size, error::kInvalidArgument)
      << "expected pivots size to be <= " << size
      << " (the size of the matrix), got " << pivots.size(-1) << " and "
      << size;
  Dimensions tensor_batch_dims =
      CopyIntVector(tensor.sizes().slice(0, rank - 2));
  Dimensions pivots_batch_dims =
      CopyIntVector(pivots.sizes().slice(0, pivots.dim() - 1));
  TT_RET_CHECK(tensor_batch_dims == pivots_batch_dims, error::kInvalidArgument)
      << "expected pivots and tensor to have the same batch dimensions, got "
      << ToString(tensor_batch_dims) << " and " << ToString(pivots_batch_dims);
  return absl::OkStatus();
}

absl::StatusOr<int64_t> GetPivotedDimSize(const int64_t rows,
                                          const int64_t cols,
                                          const LuPivotTarget target) {
  switch (target) {
    case LuPivotTarget::kRows:
      return rows;
    case LuPivotTarget::kColumns:
      return cols;
    default:
      return TT_ERROR(  // ERROR_COV_INFEASIBLE=invalid enum
                 error::kInvalidArgument)
             << "unsupported LU pivot target: " << static_cast<int>(target);
  }
}

absl::StatusOr<std::string_view> PivotTargetCacheKey(
    const LuPivotTarget target) {
  switch (target) {
    case LuPivotTarget::kRows:
      return "rows";
    case LuPivotTarget::kColumns:
      return "columns";
    default:
      return TT_ERROR(  // ERROR_COV_INFEASIBLE=invalid enum
                 error::kInvalidArgument)
             << "unsupported LU pivot target: " << static_cast<int>(target);
  }
}

absl::StatusOr<std::string_view> PivotDirectionCacheKey(
    const LuPivotDirection direction) {
  switch (direction) {
    case LuPivotDirection::kForward:
      return "forward";
    case LuPivotDirection::kInverse:
      return "inverse";
    default:
      return TT_ERROR(  // ERROR_COV_INFEASIBLE=invalid enum
                 error::kInvalidArgument)
             << "unsupported LU pivot direction: "
             << static_cast<int>(direction);
  }
}

// Applies permutation represented by `pivots` in-place to either rows or
// columns of `tensor`.
absl::Status ApplyPivotsInPlace(at::Tensor& tensor, const at::Tensor& pivots,
                                const LuPivotOptions& options) {
  TT_ASSIGN_OR_RETURN(
      const int64_t size,
      GetPivotedDimSize(tensor.size(-2), tensor.size(-1), options.target));
  TT_ASSIGN_OR_RETURN(const std::string_view target_key,
                      PivotTargetCacheKey(options.target));
  TT_ASSIGN_OR_RETURN(const std::string_view direction_key,
                      PivotDirectionCacheKey(options.direction));
  TT_RETURN_IF_ERROR(ValidatePivotsShape(tensor, pivots, size));

  if (tensor.numel() == 0 || pivots.numel() == 0) {
    return absl::OkStatus();
  }

  TT_ASSIGN_OR_RETURN(const mlir::ElementType out_dtype,
                      ConvertTo<mlir::ElementType>(tensor.scalar_type()));
  auto cache_keys = OpParamCacheKeys::Empty();
  TT_RETURN_IF_ERROR(cache_keys.SetParam("step", "P"));
  TT_RETURN_IF_ERROR(cache_keys.SetParam("target", target_key));
  TT_RETURN_IF_ERROR(cache_keys.SetParam("direction", direction_key));

  auto op_builder = [options](FixedSizeSpan<mlir::MlirOp, 2> inputs)
      -> absl::StatusOr<mlir::MlirOp> {
    return ApplyLuPivots(inputs[0], inputs[1], options);
  };
  return DispatchOpOut<2>(std::move(op_builder), {tensor, pivots}, tensor,
                          {.out_dtype = out_dtype,
                           .out_dims = tensor.sizes(),
                           .op_param_cache_keys = std::move(cache_keys)});
}

struct LuSliceRuntimeSizes {
  std::vector<std::optional<mlir::MlirOp>> l_sizes;
  std::vector<std::optional<mlir::MlirOp>> u_sizes;
};

LuSliceRuntimeSizes BuildLuSliceRuntimeSizes(mlir::MlirOp lu_op,
                                             const Dimensions& shape) {
  const mlir::RankedTensorType lu_type = GetTensorTypeOrDie(lu_op);
  const int64_t rank = lu_type.getRank();
  LuSliceRuntimeSizes result{std::vector<std::optional<mlir::MlirOp>>(rank),
                             std::vector<std::optional<mlir::MlirOp>>(rank)};
  if (lu_type.hasStaticShape()) {
    return result;
  }
  for (int64_t dim = 0; dim < rank; ++dim) {
    if (lu_type.isDynamicDim(dim)) {
      mlir::MlirOp dim_size = mlir::stablehlo::GetDimensionSize(lu_op, dim);
      result.l_sizes[dim] = dim_size;
      result.u_sizes[dim] = dim_size;
    }
  }
  const int64_t m_bound = shape[rank - 2];
  const int64_t n_bound = shape[rank - 1];
  const int64_t k_bound = std::min(m_bound, n_bound);
  const std::optional<mlir::MlirOp>& m_runtime = result.l_sizes[rank - 2];
  const std::optional<mlir::MlirOp>& n_runtime = result.l_sizes[rank - 1];
  std::optional<mlir::MlirOp> k_runtime;
  if ((m_runtime.has_value() || n_runtime.has_value()) && k_bound >= 2) {
    mlir::MlirBuilder& builder = lu_op.getBuilder();
    mlir::MlirOp m_op =
        m_runtime.has_value()
            ? *m_runtime
            : MakeScalarConstant(builder, m_bound, mlir::ElementType::I32);
    mlir::MlirOp n_op =
        n_runtime.has_value()
            ? *n_runtime
            : MakeScalarConstant(builder, n_bound, mlir::ElementType::I32);
    k_runtime = mlir::stablehlo::Min(m_op, n_op);
  }
  result.l_sizes[rank - 1] = k_runtime;
  result.u_sizes[rank - 2] = k_runtime;
  return result;
}

absl::StatusOr<MlirOpResults<2>> BuildLuUnpackDataShlo(mlir::MlirOp lu_op) {
  mlir::MlirBuilder& builder = lu_op.getBuilder();
  const mlir::RankedTensorType lu_type = GetTensorTypeOrDie(lu_op);
  const int64_t rank = lu_type.getRank();
  const mlir::Type i32_type = builder.getOpBuilder().getI32Type();
  const Dimensions shape = GetStaticShape(lu_op);
  const int64_t k_bound = std::min(shape[rank - 2], shape[rank - 1]);
  const Indices zeros(rank, 0);
  const Indices ones(rank, 1);
  Indices l_limits = shape;
  l_limits[rank - 1] = k_bound;
  Indices u_limits = shape;
  u_limits[rank - 2] = k_bound;

  const LuSliceRuntimeSizes runtime_sizes =
      BuildLuSliceRuntimeSizes(lu_op, shape);
  mlir::MlirOp l_slice =
      Slice(lu_op, zeros, l_limits, ones, runtime_sizes.l_sizes);
  mlir::MlirOp u_slice =
      Slice(lu_op, zeros, u_limits, ones, runtime_sizes.u_sizes);

  TT_ASSIGN_OR_RETURN(mlir::MlirOp row_l, Iota(l_slice, rank - 2, i32_type));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp col_l, Iota(l_slice, rank - 1, i32_type));
  mlir::MlirOp zero_l = MakeConstantLike(l_slice, 0);
  mlir::MlirOp one_l = MakeConstantLike(l_slice, 1);
  mlir::MlirOp is_strictly_lower = mlir::stablehlo::Compare(
      row_l, col_l, mlir::stablehlo::ComparisonDirection::GT);
  mlir::MlirOp is_diag = mlir::stablehlo::Compare(
      row_l, col_l, mlir::stablehlo::ComparisonDirection::EQ);
  mlir::MlirOp l_strict =
      mlir::stablehlo::Select(is_strictly_lower, l_slice, zero_l);
  mlir::MlirOp l_out = mlir::stablehlo::Select(is_diag, one_l, l_strict);

  TT_ASSIGN_OR_RETURN(mlir::MlirOp row_u, Iota(u_slice, rank - 2, i32_type));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp col_u, Iota(u_slice, rank - 1, i32_type));
  mlir::MlirOp zero_u = MakeConstantLike(u_slice, 0);
  mlir::MlirOp is_upper = mlir::stablehlo::Compare(
      row_u, col_u, mlir::stablehlo::ComparisonDirection::LE);
  mlir::MlirOp u_out = mlir::stablehlo::Select(is_upper, u_slice, zero_u);
  return MlirOpResults<2>{l_out, u_out};
}

absl::StatusOr<mlir::MlirOp> BuildLuIdentityMatrixShlo(mlir::MlirOp lu_op) {
  mlir::MlirBuilder& builder = lu_op.getBuilder();
  const mlir::RankedTensorType lu_type = GetTensorTypeOrDie(lu_op);
  const int64_t rank = lu_type.getRank();
  const mlir::Type elem_type = lu_type.getElementType();
  const mlir::Type i32_type = builder.getOpBuilder().getI32Type();

  mlir::stablehlo::Dimensions p_dims = GetDimensions(lu_op);
  p_dims[rank - 1] = p_dims[rank - 2];
  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp zero,
      BroadcastIfNeeded(MakeScalarConstant(builder, 0, elem_type), p_dims));
  mlir::MlirOp one = MakeConstantLike(zero, 1);
  TT_ASSIGN_OR_RETURN(mlir::MlirOp rows, Iota(zero, rank - 2, i32_type));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp cols, Iota(zero, rank - 1, i32_type));
  mlir::MlirOp is_diag = mlir::stablehlo::Compare(
      rows, cols, mlir::stablehlo::ComparisonDirection::EQ);
  return mlir::stablehlo::Select(is_diag, one, zero);
}

absl::Status ValidateLuUnpackInputs(const at::Tensor& lu_data,
                                    const at::Tensor& lu_pivots,
                                    bool unpack_pivots, const at::Tensor& p,
                                    const at::Tensor& l, const at::Tensor& u) {
  TT_RET_CHECK(IsPrivateUse1Device(p) && IsPrivateUse1Device(l) &&
                   IsPrivateUse1Device(u),
               error::kInvalidArgument)
      << "expected all output tensors to be on "
      << GetPrivateUse1DeviceDebugName() << ", got " << p.device() << ", "
      << l.device() << ", and " << u.device();
  TT_RET_CHECK(lu_data.dim() >= 2, error::kInvalidArgument)
      << "expected lu_data to have at least 2 dimensions, got "
      << lu_data.dim();
  TT_RETURN_IF_ERROR(ValidateOutDtype(p, lu_data.scalar_type(),
                                      /*allow_out_dtype_cast=*/false));
  TT_RETURN_IF_ERROR(ValidateOutDtype(l, lu_data.scalar_type(),
                                      /*allow_out_dtype_cast=*/false));
  TT_RETURN_IF_ERROR(ValidateOutDtype(u, lu_data.scalar_type(),
                                      /*allow_out_dtype_cast=*/false));
  if (unpack_pivots) {
    TT_RET_CHECK(lu_pivots.scalar_type() == at::kInt, error::kInvalidArgument)
        << "expected lu_pivots dtype to be int32, got "
        << ToString(lu_pivots.scalar_type());
    TT_RET_CHECK(lu_pivots.dim() >= 1, error::kInvalidArgument)
        << "expected lu_pivots to have at least 1 dimension, got "
        << lu_pivots.dim();
    Dimensions expected_pivots_dims(lu_data.sizes().begin(),
                                    lu_data.sizes().end() - 2);
    expected_pivots_dims.push_back(
        std::min(lu_data.size(-2), lu_data.size(-1)));
    TT_RET_CHECK(CopyIntVector(lu_pivots.sizes()) == expected_pivots_dims,
                 error::kInvalidArgument)
        << "expected lu_pivots to have shape " << ToString(expected_pivots_dims)
        << ", got " << ToString(lu_pivots.sizes());
  }
  return absl::OkStatus();
}

absl::Status UnpackLuData(const at::Tensor& lu_data, bool unpack_data,
                          const Dimensions& batch_dims, int64_t m, int64_t n,
                          int64_t k, at::Tensor& l, at::Tensor& u) {
  if (!unpack_data) {
    TT_RETURN_IF_ERROR(ResizeTensorIfShapeDiffers(l, {0}));
    TT_RETURN_IF_ERROR(ResizeTensorIfShapeDiffers(u, {0}));
    return absl::OkStatus();
  }
  const at::Tensor lu_src = (lu_data.is_alias_of(l) || lu_data.is_alias_of(u))
                                ? lu_data.clone()
                                : lu_data;
  Dimensions l_dims = batch_dims;
  l_dims.reserve(l_dims.size() + 2);
  l_dims.push_back(m);
  l_dims.push_back(k);
  TT_RETURN_IF_ERROR(ResizeTensorIfShapeDiffers(l, l_dims));

  Dimensions u_dims = batch_dims;
  u_dims.reserve(u_dims.size() + 2);
  u_dims.push_back(k);
  u_dims.push_back(n);
  TT_RETURN_IF_ERROR(ResizeTensorIfShapeDiffers(u, u_dims));

  if (l.numel() == 0 && u.numel() == 0) {
    l.zero_();
    u.zero_();
    return absl::OkStatus();
  }
  TT_ASSIGN_OR_RETURN(const mlir::ElementType lu_elem_type,
                      ConvertTo<mlir::ElementType>(lu_src.scalar_type()));
  auto data_keys = OpParamCacheKeys::Empty();
  TT_RETURN_IF_ERROR(data_keys.SetParam("part", "lu_data"));
  return DispatchOpOut<1, 2>(BuildLuUnpackDataShlo, lu_src, {l, u},
                             {.out_dtypes = {lu_elem_type, lu_elem_type},
                              .out_dims_list = {l_dims, u_dims},
                              .op_param_cache_keys = std::move(data_keys)});
}

absl::Status UnpackLuPivots(const at::Tensor& lu_data,
                            const at::Tensor& lu_pivots, bool unpack_pivots,
                            const Dimensions& batch_dims, int64_t m,
                            at::Tensor& p) {
  if (!unpack_pivots) {
    TT_RETURN_IF_ERROR(ResizeTensorIfShapeDiffers(p, {0}));
    return absl::OkStatus();
  }
  const at::Tensor lu_src = lu_data.is_alias_of(p) ? lu_data.clone() : lu_data;
  Dimensions p_dims = batch_dims;
  p_dims.reserve(p_dims.size() + 2);
  p_dims.push_back(m);
  p_dims.push_back(m);
  TT_RETURN_IF_ERROR(ResizeTensorIfShapeDiffers(p, p_dims));

  // Build permutation matrix from pivots.
  // pivots[..., i] = j means that in the i-th step of the algorithm, the i-th
  // row was swapped with the j-th row. (So j >= i).
  if (p.numel() > 0) {
    TT_ASSIGN_OR_RETURN(const mlir::ElementType lu_elem_type,
                        ConvertTo<mlir::ElementType>(lu_src.scalar_type()));
    auto eye_keys = OpParamCacheKeys::Empty();
    TT_RETURN_IF_ERROR(eye_keys.SetParam("part", "eye"));
    TT_RETURN_IF_ERROR(
        DispatchOpOut<1>(BuildLuIdentityMatrixShlo, lu_src, p,
                         {.out_dtype = lu_elem_type,
                          .out_dims = p_dims,
                          .op_param_cache_keys = std::move(eye_keys)}));
  }
  return ApplyPivotsInPlace(p, lu_pivots,
                            {.target = LuPivotTarget::kRows,
                             .direction = LuPivotDirection::kForward});
}

absl::Status ValidateLuSolveDtypesAndDevice(const at::Tensor& lu,
                                            const at::Tensor& pivots,
                                            const at::Tensor& b,
                                            const at::Tensor& out) {
  TT_RET_CHECK(IsPrivateUse1Device(out), error::kInvalidArgument)
      << "expected output tensor to be on " << GetPrivateUse1DeviceDebugName()
      << ", got " << out.device();
  TT_RETURN_IF_ERROR(ValidateLuSupportedDtype(lu));
  TT_RET_CHECK(lu.scalar_type() == b.scalar_type(), error::kInvalidArgument)
      << "expected lu and b to have the same dtype, got "
      << ToString(lu.scalar_type()) << " and " << ToString(b.scalar_type());
  TT_RETURN_IF_ERROR(ValidateOutDtype(out, b.scalar_type(),
                                      /*allow_out_dtype_cast=*/false));
  TT_RET_CHECK(pivots.scalar_type() == at::kInt, error::kInvalidArgument)
      << "expected pivots dtype to be int32, got "
      << ToString(pivots.scalar_type());
  return absl::OkStatus();
}

absl::StatusOr<Dimensions> ValidateAndInferLuSolveBatchDims(
    const at::Tensor& lu, const at::Tensor& pivots, const at::Tensor& b,
    bool left) {
  TT_RET_CHECK(lu.dim() >= 2, error::kInvalidArgument)
      << "expected lu to have at least 2 dimensions, got " << lu.dim();
  TT_RET_CHECK(lu.size(-2) == lu.size(-1), error::kInvalidArgument)
      << "expected lu to be square, got " << lu.size(-2) << " and "
      << lu.size(-1);
  TT_RET_CHECK(pivots.dim() >= 1, error::kInvalidArgument)
      << "expected pivots to have at least 1 dimension, got " << pivots.dim();
  TT_RET_CHECK(b.dim() >= 2, error::kInvalidArgument)
      << "expected b to have at least 2 dimensions, got " << b.dim();
  if (left) {
    TT_RET_CHECK(b.size(-2) == lu.size(-2), error::kInvalidArgument)
        << "expected b second-to-last dimension to match the second-to-last "
           "dimension of lu ("
        << lu.size(-2) << ") when left=True, got " << b.size(-2);
  } else {
    TT_RET_CHECK(b.size(-1) == lu.size(-1), error::kInvalidArgument)
        << "expected b last dimension to match the last dimension of lu ("
        << lu.size(-1) << ") when left=False, got " << b.size(-1);
  }
  TT_RETURN_IF_ERROR(ValidatePivotsShape(lu, pivots, lu.size(-1)));
  TT_RET_CHECK(pivots.size(-1) == lu.size(-1), error::kInvalidArgument)
      << "expected pivots size to match the size of the matrix (" << lu.size(-1)
      << "), got " << pivots.size(-1);
  return InferSize(b.sizes().slice(0, b.dim() - 2),
                   lu.sizes().slice(0, lu.dim() - 2));
}

absl::Status ValidateLuFactorExInputs(const at::Tensor& a, const at::Tensor& lu,
                                      const at::Tensor& pivots,
                                      const at::Tensor& info) {
  TT_RET_CHECK(IsPrivateUse1Device(lu) && IsPrivateUse1Device(pivots) &&
                   IsPrivateUse1Device(info),
               error::kInvalidArgument)
      << "expected all output tensors to be on "
      << GetPrivateUse1DeviceDebugName() << ", got " << lu.device() << ", "
      << pivots.device() << ", and " << info.device();
  TT_RET_CHECK(a.dim() >= 2, error::kInvalidArgument)
      << "expected input tensor to have at least 2 dimensions, got " << a.dim();
  TT_RETURN_IF_ERROR(ValidateOutDtype(lu, a.scalar_type(),
                                      /*allow_out_dtype_cast=*/false));
  TT_RETURN_IF_ERROR(ValidateOutDtype(pivots, at::kInt,
                                      /*allow_out_dtype_cast=*/false));
  TT_RETURN_IF_ERROR(ValidateOutDtype(info, at::kInt,
                                      /*allow_out_dtype_cast=*/false));
  TT_RET_CHECK(at::get_overlap_status(lu, a) != at::MemOverlapStatus::Partial,
               error::kInvalidArgument)
      << "unsupported operation: some elements of the input tensor and the "
         "written-to tensor refer to a single memory location";
  return absl::OkStatus();
}

// Converts 1-indexed LU pivots into 0-indexed I32 pivots flattened to
// `{num_batches, num_pivots}`, filling padded positions past runtime `P` with
// identity swaps and clamping indices to `[0, size - 1]`.
mlir::MlirOp BuildNormalizedPivots(const StaticAtBounds& static_pivots,
                                   const int64_t pivots_rank,
                                   const int64_t num_batches,
                                   const int64_t num_pivots,
                                   const int64_t size) {
  namespace stablehlo = mlir::stablehlo;
  mlir::MlirOp pivots_i32 =
      stablehlo::ConvertElementType(static_pivots.op, mlir::ElementType::I32);
  mlir::MlirOp ones_piv = MakeConstantLike(pivots_i32, 1);
  mlir::MlirOp pivots_zero_based = stablehlo::Subtract(pivots_i32, ones_piv);
  mlir::MlirOp identity_pivots = stablehlo::IotaLike(
      pivots_zero_based, pivots_rank - 1, mlir::ElementType::I32);
  mlir::MlirOp filled_pivots = FillPastRuntimeSizes(
      pivots_zero_based, identity_pivots, static_pivots.runtime_sizes);
  mlir::MlirOp zero_piv = MakeConstantLike(filled_pivots, 0);
  mlir::MlirOp max_piv = MakeConstantLike(filled_pivots, size - 1);
  mlir::MlirOp clamped_pivots =
      stablehlo::Clamp(zero_piv, filled_pivots, max_piv);
  return stablehlo::Reshape(clamped_pivots, {num_batches, num_pivots});
}

// Builds the `{num_batches, size}` permutation index map by iteratively
// applying each step's swap `(k, pivots[k])` to an identity iota.
absl::StatusOr<mlir::MlirOp> BuildPivotPermutation(
    mlir::MlirOp pivots_flat, const int64_t num_batches,
    const int64_t num_pivots, const int64_t size,
    const LuPivotDirection direction) {
  namespace stablehlo = mlir::stablehlo;
  switch (direction) {
    case LuPivotDirection::kForward:
    case LuPivotDirection::kInverse:
      break;
    default:
      return TT_ERROR(  // ERROR_COV_INFEASIBLE=invalid enum
                 error::kInvalidArgument)
             << "unsupported LU pivot direction: "
             << static_cast<int>(direction);
  }

  mlir::MlirBuilder& builder = pivots_flat.getBuilder();
  const mlir::RankedTensorType perm_type = mlir::makeTensorType(
      builder.getContext(), {num_batches, size}, mlir::ElementType::I32);
  mlir::MlirOp init_perm =
      stablehlo::Iota(builder, perm_type, /*iota_dimension=*/1);
  mlir::MlirOp zero_i32 =
      MakeScalarConstant(builder, 0, mlir::ElementType::I32);

  mlir::SmallVector<mlir::MlirOp> while_results = stablehlo::While(
      builder, {zero_i32, init_perm, pivots_flat},
      [num_pivots](mlir::RegionBuilder& cond) {
        mlir::SmallVector<mlir::MlirOp> args =
            stablehlo::Arguments(cond, cond.getOp<stablehlo::WhileOp>());
        mlir::MlirOp limit =
            MakeScalarConstant(cond, num_pivots, mlir::ElementType::I32);
        mlir::MlirOp cond_val = stablehlo::Compare(
            args[0], limit, stablehlo::ComparisonDirection::LT);
        stablehlo::Return(cond, cond_val);
      },
      [num_batches, num_pivots, size, direction,
       perm_type](mlir::RegionBuilder& body) {
        mlir::SmallVector<mlir::MlirOp> args =
            stablehlo::Arguments(body, body.getOp<stablehlo::WhileOp>());
        mlir::MlirOp step = args[0];
        mlir::MlirOp perm = args[1];
        mlir::MlirOp pivs = args[2];

        mlir::MlirOp one_i32 =
            MakeScalarConstant(body, 1, mlir::ElementType::I32);
        mlir::MlirOp next_step = stablehlo::Add(step, one_i32);

        mlir::MlirOp k = step;
        switch (direction) {
          case LuPivotDirection::kForward: {
            mlir::MlirOp last_idx = MakeScalarConstant(body, num_pivots - 1,
                                                       mlir::ElementType::I32);
            k = stablehlo::Subtract(last_idx, step);
            break;
          }
          case LuPivotDirection::kInverse:
            break;
          default:
            ABSL_LOG(FATAL)  // CRASH_OK=validated before stablehlo::While.
                << "Unsupported LU pivot direction: "
                << static_cast<int>(direction) << ". This is a TorchTPU bug.";
        }

        mlir::MlirOp zero_idx =
            MakeScalarConstant(body, 0, mlir::ElementType::I32);
        mlir::MlirOp pk_slice =
            stablehlo::DynamicSlice(pivs, {zero_idx, k}, {num_batches, 1});
        mlir::MlirOp val_at_k_slice =
            stablehlo::DynamicSlice(perm, {zero_idx, k}, {num_batches, 1});

        mlir::MlirOp col_iota =
            stablehlo::Iota(body, perm_type, /*iota_dimension=*/1);
        mlir::MlirOp pk_bcast =
            stablehlo::BroadcastInDim(perm_type, pk_slice, {0, 1});
        mlir::MlirOp k_bcast = stablehlo::BroadcastInDim(perm_type, k, {});
        mlir::MlirOp val_at_k_bcast =
            stablehlo::BroadcastInDim(perm_type, val_at_k_slice, {0, 1});

        mlir::MlirOp is_pk = stablehlo::Compare(
            col_iota, pk_bcast, stablehlo::ComparisonDirection::EQ);
        mlir::MlirOp zero_perm = MakeConstantLike(perm, 0);
        mlir::MlirOp masked_at_pk = stablehlo::Select(is_pk, perm, zero_perm);
        mlir::MlirOp val_at_pk_1d =
            stablehlo::Reduce(body, {masked_at_pk}, {zero_idx},
                              [](mlir::RegionBuilder& rb) {
                                stablehlo::buildReduceBody<stablehlo::AddOp>(
                                    rb.getOpBuilder().getI32Type(),
                                    rb.getRegion(), rb.getOpBuilder());
                              },
                              {1})[0];
        mlir::MlirOp val_at_pk_bcast =
            stablehlo::BroadcastInDim(perm_type, val_at_pk_1d, {0});

        mlir::MlirOp is_k = stablehlo::Compare(
            col_iota, k_bcast, stablehlo::ComparisonDirection::EQ);
        mlir::MlirOp after_pk = stablehlo::Select(is_pk, val_at_k_bcast, perm);
        mlir::MlirOp next_perm =
            stablehlo::Select(is_k, val_at_pk_bcast, after_pk);
        if (num_pivots > size) {
          // When `pivots` has a bounded dynamic upper bound > `size`, loop
          // steps `k >= size` are past runtime `P <= size`; explicitly keep
          // `perm` unchanged rather than relying on DynamicSlice/Clamp
          // clamping.
          mlir::MlirOp size_i32 =
              MakeScalarConstant(body, size, mlir::ElementType::I32);
          mlir::MlirOp k_in_bounds = stablehlo::Compare(
              k, size_i32, stablehlo::ComparisonDirection::LT);
          mlir::MlirOp in_bounds_bcast = stablehlo::BroadcastInDim(
              GetTensorTypeOrDie(is_k), k_in_bounds, {});
          next_perm = stablehlo::Select(in_bounds_bcast, next_perm, perm);
        }
        stablehlo::Return(body, {next_step, next_perm, pivs});
      });
  return while_results[1];
}

// Gathers whole row or column slices of `static_input` according to
// `final_perm` and restores `static_input`'s bounded dynamic dimensions.
absl::StatusOr<mlir::MlirOp> GatherPermutedTensor(
    const StaticAtBounds& static_input, mlir::MlirOp final_perm,
    const int64_t num_batches, const int64_t rows, const int64_t cols,
    const int64_t size, const LuPivotTarget target) {
  namespace stablehlo = mlir::stablehlo;
  int64_t offset_dim = 0;
  int64_t collapsed_dim = 0;
  Dimensions slice_sizes;
  switch (target) {
    case LuPivotTarget::kRows:
      offset_dim = 2;
      collapsed_dim = 1;
      slice_sizes = {1, 1, cols};
      break;
    case LuPivotTarget::kColumns:
      offset_dim = 1;
      collapsed_dim = 2;
      slice_sizes = {1, rows, 1};
      break;
    default:
      return TT_ERROR(  // ERROR_COV_INFEASIBLE=invalid enum
                 error::kInvalidArgument)
             << "unsupported LU pivot target: " << static_cast<int>(target);
  }

  const mlir::RankedTensorType static_in_type =
      GetTensorTypeOrDie(static_input.op);
  mlir::MlirOp flat_input =
      stablehlo::Reshape(static_input.op, {num_batches, rows, cols});
  mlir::MlirOp gather_indices =
      stablehlo::Reshape(final_perm, {num_batches, size, 1});

  const stablehlo::GatherDimensionNumbersAttr gather_dnums =
      stablehlo::GatherDimensionNumbersAttr::get(
          static_in_type.getContext(),
          /*offset_dims=*/{offset_dim},
          /*collapsed_slice_dims=*/{collapsed_dim},
          /*operand_batching_dims=*/{0},
          /*start_indices_batching_dims=*/{0},
          /*start_index_map=*/{collapsed_dim},
          /*index_vector_dim=*/2);
  mlir::MlirOp permuted_flat =
      stablehlo::Gather(flat_input, gather_indices, gather_dnums, slice_sizes,
                        /*indices_are_sorted=*/false);
  mlir::MlirOp permuted =
      stablehlo::Reshape(permuted_flat, static_in_type.getShape());
  return RestoreDynamicDimSizes(permuted, static_input.runtime_sizes);
}

}  // namespace

absl::StatusOr<mlir::MlirOp> ApplyLuPivots(mlir::MlirOp input,
                                           mlir::MlirOp pivots,
                                           const LuPivotOptions& options) {
  const mlir::RankedTensorType input_type = GetTensorTypeOrDie(input);
  const mlir::RankedTensorType pivots_type = GetTensorTypeOrDie(pivots);
  const int64_t rank = input_type.getRank();
  const int64_t pivots_rank = pivots_type.getRank();
  ABSL_CHECK_GE(rank, 2)  // CRASH_OK=internal invariant.
      << "Expected rank >= 2, got " << rank << ". This is a TorchTPU bug.";
  ABSL_CHECK_EQ(pivots_rank, rank - 1)  // CRASH_OK=internal invariant.
      << "Expected pivots rank (" << pivots_rank << ") == input rank - 1 ("
      << (rank - 1) << "). This is a TorchTPU bug.";

  // Convert to static upper bounds so multi-dimensional bounded batches can be
  // reshaped into `{num_batches, ...}`, stepped inside the fixed-type
  // `stablehlo::While` loop (padding past runtime `P` with identity pivots),
  // and permuted via whole-slice `stablehlo::Gather` instead of broadcasting
  // indices for elementwise `BuildGatherShlo`. Dynamic sizes are restored on
  // return.
  const StaticAtBounds static_input = MakeStaticAtBounds(input);
  const StaticAtBounds static_pivots = MakeStaticAtBounds(pivots);
  const mlir::RankedTensorType static_in_type =
      GetTensorTypeOrDie(static_input.op);
  const mlir::RankedTensorType static_piv_type =
      GetTensorTypeOrDie(static_pivots.op);

  int64_t num_batches = 1;
  for (int64_t d = 0; d < rank - 2; ++d) {
    TT_RET_CHECK(static_in_type.getDimSize(d) == static_piv_type.getDimSize(d),
                 error::kInvalidArgument)
        << "expected input and pivots to have matching batch upper bounds at "
           "dimension "
        << d << ", got " << static_in_type.getDimSize(d) << " and "
        << static_piv_type.getDimSize(d);
    num_batches *= static_in_type.getDimSize(d);
  }
  const int64_t rows = static_in_type.getDimSize(rank - 2);
  const int64_t cols = static_in_type.getDimSize(rank - 1);
  TT_ASSIGN_OR_RETURN(const int64_t size,
                      GetPivotedDimSize(rows, cols, options.target));
  const int64_t num_pivots = static_piv_type.getDimSize(pivots_rank - 1);
  if (num_batches == 0 || rows == 0 || cols == 0 || num_pivots == 0) {
    return input;
  }

  const mlir::MlirOp pivots_flat = BuildNormalizedPivots(
      static_pivots, pivots_rank, num_batches, num_pivots, size);
  TT_ASSIGN_OR_RETURN(
      const mlir::MlirOp final_perm,
      BuildPivotPermutation(pivots_flat, num_batches, num_pivots, size,
                            options.direction));
  return GatherPermutedTensor(static_input, final_perm, num_batches, rows, cols,
                              size, options.target);
}

std::tuple<at::Tensor&, at::Tensor&, at::Tensor&> AtenLinalgLuFactorExOut(
    const at::Tensor& a, bool pivot, bool check_errors, at::Tensor& lu,
    at::Tensor& pivots, at::Tensor& info) {
  TT_KERNEL(
      OpName::kLinalgLuFactorExOut, param_keys,
      (a, pivot, IgnoreInCacheKey(check_errors, "Doesn't affect SHLO"), lu,
       pivots, info),
      {
        TT_THROW_IF_ERROR(ValidateLuFactorExInputs(a, lu, pivots, info));

        const int n = a.size(a.dim() - 2);
        const int m = a.size(a.dim() - 1);
        const int num_batch_dims = a.dim() - 2;
        Dimensions batch_dims =
            CopyIntVector(a.sizes().slice(0, num_batch_dims));
        Dimensions pivot_dims = batch_dims;
        pivot_dims.push_back(std::min(n, m));

        if (a.numel() == 0) {
          TT_THROW_IF_ERROR(ResizeTensorIfShapeDiffers(lu, a.sizes()));
          TT_THROW_IF_ERROR(ResizeTensorIfShapeDiffers(pivots, pivot_dims));
          TT_THROW_IF_ERROR(ResizeTensorIfShapeDiffers(info, batch_dims));
          info.zero_();
          return std::forward_as_tuple(lu, pivots, info);
        }

        TT_THROW_IF_ERROR(ValidateLuSupportedDtype(a));
        TT_CHECK_THROW(pivot, error::kInvalidArgument)
            << "non-pivoting decomposition is not supported";

        TT_ASSIGN_OR_THROW(mlir::ElementType out_mlir_type,
                           ConvertTo<mlir::ElementType>(a.scalar_type()));

        TT_THROW_IF_ERROR((DispatchOpOut<1, 2>(
            LuDecompositionBuilder, a, {lu, pivots},
            {.out_dtypes = {out_mlir_type, mlir::ElementType::I32},
             .out_dims_list = {a.sizes(), pivot_dims},
             .op_param_cache_keys = std::move(param_keys)})));
        // Pivots are 0-based, but torch uses 1-based indexing.
        pivots.add_(1);
        // If pivots and info alias the same storage, writing info below would
        // overwrite the shared element with 0 (an invalid 1-based pivot index).
        // Upstream PyTorch/LAPACK (getrf) initializes info=0 before writing
        // 1-based pivots. Snapshot pivots so _linalg_check_errors inspects the
        // true computed info, then restore pivots afterwards to keep valid
        // 1-based pivot indices (note: two aliased outputs physically cannot
        // hold both values simultaneously).
        at::Tensor saved_pivots =
            pivots.is_alias_of(info) ? pivots.clone() : at::Tensor();
        // Find the first non-zero diagonal element.
        auto diagonal = at::diagonal(lu, /*offset=*/0, -2, -1);
        auto zeros = at::eq(diagonal, 0).to(c10::ScalarType::Double);
        auto has_zeros = at::any(zeros, -1);
        TT_THROW_IF_ERROR(ResizeTensorIfShapeDiffers(info, batch_dims));
        info.zero_();
        auto indices = at::add(at::argmax(zeros, -1), 1);
        CopyTensor(at::where(has_zeros, indices, 0).to(c10::kInt), info);
        if (check_errors) {
          at::_linalg_check_errors(info, "torch.linalg.lu_factor_ex",
                                   a.dim() == 2);
        }
        if (saved_pivots.defined()) {
          pivots.copy_(saved_pivots);
        }
        return {lu, pivots, info};
      });
}

std::tuple<at::Tensor&, at::Tensor&, at::Tensor&> AtenLuUnpackOut(
    const at::Tensor& lu_data, const at::Tensor& lu_pivots, bool unpack_data,
    bool unpack_pivots, at::Tensor& p, at::Tensor& l, at::Tensor& u) {
  TT_KERNEL(
      OpName::kLuUnpackOut, _,
      (lu_data, lu_pivots, IgnoreInCacheKey(unpack_data, "Doesn't affect SHLO"),
       IgnoreInCacheKey(unpack_pivots, "Doesn't affect SHLO"), p, l, u),
      {
        TT_THROW_IF_ERROR(
            ValidateLuUnpackInputs(lu_data, lu_pivots, unpack_pivots, p, l, u));

        const int64_t m = lu_data.size(-2);
        const int64_t n = lu_data.size(-1);
        const int64_t k = std::min(m, n);
        Dimensions batch_dims =
            CopyIntVector(lu_data.sizes().slice(0, lu_data.dim() - 2));

        TT_THROW_IF_ERROR(
            UnpackLuData(lu_data, unpack_data, batch_dims, m, n, k, l, u));
        TT_THROW_IF_ERROR(UnpackLuPivots(lu_data, lu_pivots, unpack_pivots,
                                         batch_dims, m, p));
        return {p, l, u};
      });
}

at::Tensor& AtenLinalgLuSolveOut(const at::Tensor& lu, const at::Tensor& pivots,
                                 const at::Tensor& b, bool left, bool adjoint,
                                 at::Tensor& out) {
  TT_KERNEL(
      OpName::kLinalgLuSolveOut, param_keys,
      (lu, pivots, b, left, adjoint, out), {
        TT_THROW_IF_ERROR(ValidateLuSolveDtypesAndDevice(lu, pivots, b, out));
        TT_ASSIGN_OR_THROW(
            const Dimensions batch_dims,
            ValidateAndInferLuSolveBatchDims(lu, pivots, b, left));
        Dimensions b_broad_shape = batch_dims;
        b_broad_shape.push_back(b.size(-2));
        b_broad_shape.push_back(b.size(-1));

        if (absl::c_linear_search(b_broad_shape, 0)) {
          TT_THROW_IF_ERROR(ResizeTensorIfShapeDiffers(out, b_broad_shape));
          return out;
        }

        const at::Tensor lu_src = out.is_alias_of(lu) ? lu.clone() : lu;
        const at::Tensor pivots_src =
            out.is_alias_of(pivots) ? pivots.clone() : pivots;
        const bool b_needs_clone =
            out.is_alias_of(b) &&
            (!out.is_same(b) || !out.sizes().equals(b_broad_shape));
        const at::Tensor b_src = b_needs_clone ? b.clone() : b;

        TT_THROW_IF_ERROR(ResizeTensorIfShapeDiffers(out, b_broad_shape));

        const at::Tensor b_expanded = b_src.sizes().equals(b_broad_shape)
                                          ? b_src
                                          : b_src.expand(b_broad_shape);

        // Note: the four cases we are dealing with here are
        // 1. left=True, adjoint=False: P L U X = B
        // 2. left=False, adjoint=False: X P L U = B
        // 3. left=False, adjoint=True: X (P L U)^H = B <-> X U^H L^H P^T = B
        // 4. left=True, adjoint=True: (P L U)^H X = B <-> U^H L^H P^T X = B
        // In each case, an `inversion` is moving the outer-most matrix from the
        // left to the right side of the equation.
        // Obs: If P B applies a permutation to the rows of B, then B P applies
        // the inverse permutation to the columns of B.

        // This is true in cases 1 and 3.
        const bool inversion_order_is_p_l_u = left ^ adjoint;

        Dimensions pivots_broad_shape = batch_dims;
        pivots_broad_shape.push_back(pivots_src.size(-1));
        const at::Tensor pivots_expanded =
            pivots_src.sizes().equals(pivots_broad_shape)
                ? pivots_src
                : pivots_src.expand(pivots_broad_shape);

        const LuPivotOptions pivot_options{
            .target = left ? LuPivotTarget::kRows : LuPivotTarget::kColumns,
            .direction = inversion_order_is_p_l_u ? LuPivotDirection::kInverse
                                                  : LuPivotDirection::kForward,
        };
        const auto p_inversion =
            [pivots_expanded, pivot_options](at::Tensor& t) -> absl::Status {
          TT_RETURN_IF_ERROR(
              ApplyPivotsInPlace(t, pivots_expanded, pivot_options));
          return absl::OkStatus();
        };

        const auto solve_triangular_step =
            [lu_src, left, adjoint, &param_keys = param_keys](
                at::Tensor& t, bool upper, bool unitriangular,
                std::string_view step_name) -> absl::Status {
          TT_ASSIGN_OR_RETURN(mlir::ElementType out_dtype,
                              ConvertTo<mlir::ElementType>(t.scalar_type()));
          auto step_keys = param_keys.Clone();
          TT_RETURN_IF_ERROR(step_keys.SetParam("step", step_name));

          return DispatchOpOut<2>(
              LinalgSolveTriangularBuilder({.upper = upper,
                                            .left = left,
                                            .unitriangular = unitriangular,
                                            .adjoint = adjoint}),
              {lu_src, t}, t,
              {.out_dtype = out_dtype,
               .out_dims = t.sizes(),
               .op_param_cache_keys = std::move(step_keys)});
        };

        const auto l_inversion =
            [&](at::Tensor& t) {  // REF_CAPTURE_OK=called locally
              return solve_triangular_step(t, /*upper=*/false,
                                           /*unitriangular=*/true, "L");
            };

        const auto u_inversion =
            [&](at::Tensor& t) {  // REF_CAPTURE_OK=called locally
              return solve_triangular_step(t, /*upper=*/true,
                                           /*unitriangular=*/false, "U");
            };

        if (!out.is_same(b_expanded)) {
          out.copy_(b_expanded);
        }
        if (inversion_order_is_p_l_u) {
          TT_THROW_IF_ERROR(p_inversion(out));
          TT_THROW_IF_ERROR(l_inversion(out));
          TT_THROW_IF_ERROR(u_inversion(out));
        } else {
          TT_THROW_IF_ERROR(u_inversion(out));
          TT_THROW_IF_ERROR(l_inversion(out));
          TT_THROW_IF_ERROR(p_inversion(out));
        }

        return out;
      });
}

std::tuple<at::Tensor&, at::Tensor&, at::Tensor&> AtenLinalgLuOut(
    const at::Tensor& a, bool pivot, at::Tensor& p, at::Tensor& l,
    at::Tensor& u) {
  TT_KERNEL(
      OpName::kLinalgLuOut, _,
      (a, IgnoreInCacheKey(pivot, "Delegates to AtenLinalgLuFactorExOut"), p, l,
       u),
      {
        TT_CHECK_THROW(IsPrivateUse1Device(p) && IsPrivateUse1Device(l) &&
                           IsPrivateUse1Device(u),
                       error::kInvalidArgument)
            << "expected all output tensors to be on "
            << GetPrivateUse1DeviceDebugName() << ", got " << p.device() << ", "
            << l.device() << ", and " << u.device();
        TT_CHECK_THROW(a.dim() >= 2, error::kInvalidArgument)
            << "expected input tensor to have at least 2 dimensions, got dim "
            << a.dim() << " with shape " << ToString(a.sizes());
        TT_THROW_IF_ERROR(ValidateOutDtype(p, a.scalar_type(),
                                           /*allow_out_dtype_cast=*/false));
        TT_THROW_IF_ERROR(ValidateOutDtype(l, a.scalar_type(),
                                           /*allow_out_dtype_cast=*/false));
        TT_THROW_IF_ERROR(ValidateOutDtype(u, a.scalar_type(),
                                           /*allow_out_dtype_cast=*/false));

        at::Tensor lu = at::empty_like(a);
        Dimensions batch_dims(a.sizes().begin(), a.sizes().end() - 2);
        Dimensions pivot_dims = batch_dims;
        pivot_dims.push_back(std::min(a.size(-2), a.size(-1)));
        at::Tensor pivots = at::empty(pivot_dims, a.options().dtype(at::kInt));
        at::Tensor info = at::empty(batch_dims, a.options().dtype(at::kInt));
        AtenLinalgLuFactorExOut(a, pivot, /*check_errors=*/false, lu, pivots,
                                info);
        AtenLuUnpackOut(lu, pivots, /*unpack_data=*/true,
                        /*unpack_pivots=*/true, p, l, u);
        return {p, l, u};
      });
}

}  // namespace torch_tpu
