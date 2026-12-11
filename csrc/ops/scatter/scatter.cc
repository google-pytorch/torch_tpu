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

#include "csrc/ops/scatter/scatter.h"

#include <cstdint>
#include <optional>
#include <vector>

#include "absl/log/absl_check.h"
#include "absl/log/absl_log.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/to_string.h"
#include "csrc/common/utils.h"
#include "csrc/ops/index_add/index_add.h"
#include "csrc/ops/op_builder_utils.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/DebugStringHelper.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"

namespace torch_tpu {
namespace {

// Returns the identity value for the given scatter op and computation type
// only when include_self is kNo.
mlir::MlirOp GetIdentityValue(mlir::MlirBuilder& builder, mlir::Type type,
                              ScatterOp op) {
  if (op == ScatterOp::kProd || op == ScatterOp::kMul) {
    return MakeScalarConstant(builder, 1.0, type);
  }
  if (op == ScatterOp::kAmax || op == ScatterOp::kAmin) {
    const bool is_max = (op == ScatterOp::kAmax);
    mlir::Attribute attr =
        is_max ? GetMaxReductionIdentityAttr(type, builder.getOpBuilder())
               : GetMinReductionIdentityAttr(type, builder.getOpBuilder());
    return mlir::stablehlo::Constant(
        builder, mlir::DenseElementsAttr::get(
                     mlir::RankedTensorType::get({}, type), attr));
  }
  // kSum, kAdd, kMean, kReplace have 0.0 as identity value.
  // For kMean, sum and count are computed separately, so identity should be
  // 0.0 when include_self is kNo.
  return MakeScalarConstant(builder, 0.0, type);
}

// If `index` (guaranteed statically shaped by the caller) is a broadcast of a
// static 1-D tensor of length `index.size(dim)` that is constant along every
// dimension except `dim` -- i.e. the `ids[:, None].expand_as(src)` form emitted
// by the idiomatic top-k MoE token-combine -- returns that original 1-D tensor,
// else nullopt. For such an index the per-element scatter update
// `out[index[i][j], j] += src[i][j]` is invariant in `j`, so a scatter-add
// collapses exactly to an index_add over the 1-D tensor. Both eager and
// compiled execution hand this builder the broadcast, so detecting it here
// fixes the lowering for every execution mode.
std::optional<mlir::MlirOp> GetRowBroadcastIndex(
    mlir::MlirOp index, const mlir::RankedTensorType index_type,
    const int64_t dim) {
  if (index_type.getRank() < 2) {
    return std::nullopt;
  }
  auto broadcast = mlir::dyn_cast_or_null<mlir::stablehlo::BroadcastInDimOp>(
      index.getValue().getDefiningOp());
  if (!broadcast) {
    return std::nullopt;
  }
  const auto operand_type =
      mlir::dyn_cast<mlir::RankedTensorType>(broadcast.getOperand().getType());
  if (!operand_type || operand_type.getRank() != 1) {
    return std::nullopt;
  }
  // The single input dim must map only to the scatter dim, so the broadcast
  // introduces constant values along every other dim.
  const llvm::ArrayRef<int64_t> broadcast_dims =
      broadcast.getBroadcastDimensions();
  if (broadcast_dims.size() != 1 || broadcast_dims[0] != dim) {
    return std::nullopt;
  }
  // Reject length-changing (e.g. size 1 -> 4) or dynamic-extent (kDynamic !=
  // static extent) broadcasts along `dim`; index_add requires a static 1-D
  // index matching `index.size(dim)`.
  if (operand_type.getDimSize(0) != index_type.getDimSize(dim)) {
    return std::nullopt;
  }
  return mlir::MlirOp(index.getBuilder(), broadcast.getOperand());
}

bool ReshapeScalarsToRank1(mlir::MlirOp& self,
                           mlir::RankedTensorType& self_type, mlir::MlirOp& src,
                           mlir::RankedTensorType& src_type,
                           mlir::MlirOp& index,
                           mlir::RankedTensorType& index_type) {
  const bool are_scalars = self_type.getRank() == 0 ||
                           src_type.getRank() == 0 || index_type.getRank() == 0;
  if (!are_scalars) {
    return false;
  }
  if (self_type.getRank() == 0) {
    self = mlir::stablehlo::Reshape(self, {1});
    self_type = GetTensorTypeOrDie(self);
  }
  if (src_type.getRank() == 0) {
    src = mlir::stablehlo::Reshape(src, {1});
    src_type = GetTensorTypeOrDie(src);
  }
  if (index_type.getRank() == 0) {
    index = mlir::stablehlo::Reshape(index, {1});
    index_type = GetTensorTypeOrDie(index);
  }
  return true;
}

bool ShapesMatchOffScatterDim(mlir::RankedTensorType self_type,
                              mlir::RankedTensorType src_type, int64_t dim) {
  for (int64_t d = 0; d < self_type.getRank(); ++d) {
    if (d != dim && self_type.getDimSize(d) != src_type.getDimSize(d)) {
      return false;
    }
  }
  return true;
}

struct BroadcastScatterPlan {
  mlir::MlirOp base_op;
  mlir::RankedTensorType base_type;
  int64_t base_scatter_dim = -1;
  Dimensions batch_dims;
  Dimensions rhs_batch_dims;
  Dimensions free_dims;
};

bool ParseBroadcastScatterAxes(mlir::RankedTensorType base_type,
                               mlir::RankedTensorType index_type,
                               llvm::ArrayRef<int64_t> bcast_dims,
                               Dimensions& base_pos_for_dim,
                               Dimensions& squeezed_shape,
                               bool& has_size1_expand) {
  const int64_t rank = index_type.getRank();
  for (int64_t i = 0; i < static_cast<int64_t>(bcast_dims.size()); ++i) {
    const int64_t d = bcast_dims[i];
    if (d < 0 || d >= rank || base_pos_for_dim[d] != -1) {
      return false;
    }
    const int64_t base_dim = base_type.getDimSize(i);
    const int64_t out_dim = index_type.getDimSize(d);
    if (base_dim == out_dim) {
      base_pos_for_dim[d] = static_cast<int64_t>(squeezed_shape.size());
      squeezed_shape.push_back(base_dim);
    } else if (base_dim == 1 && out_dim > 1) {
      has_size1_expand = true;
    } else {
      return false;
    }
  }
  return true;
}

void PartitionBroadcastScatterAxes(int64_t rank, int64_t dim,
                                   absl::Span<const int64_t> base_pos_for_dim,
                                   BroadcastScatterPlan& plan) {
  for (int64_t d = 0; d < rank; ++d) {
    if (d == dim) continue;
    if (base_pos_for_dim[d] != -1) {
      plan.batch_dims.push_back(d);
      plan.rhs_batch_dims.push_back(base_pos_for_dim[d]);
    } else {
      plan.free_dims.push_back(d);
    }
  }
}

std::optional<BroadcastScatterPlan> MatchBroadcastScatterIndex(
    mlir::MlirBuilder& builder, mlir::RankedTensorType self_type, int64_t dim,
    mlir::MlirOp index, mlir::RankedTensorType index_type) {
  mlir::Value raw_index_val = index.getValue();
  while (auto conv = mlir::dyn_cast_or_null<mlir::stablehlo::ConvertOp>(
             raw_index_val.getDefiningOp())) {
    raw_index_val = conv.getOperand();
  }
  auto broadcast = mlir::dyn_cast_or_null<mlir::stablehlo::BroadcastInDimOp>(
      raw_index_val.getDefiningOp());
  if (!broadcast) {
    return std::nullopt;
  }
  auto base_type =
      mlir::dyn_cast<mlir::RankedTensorType>(broadcast.getOperand().getType());
  if (!base_type || base_type.getRank() < 2 || !base_type.hasStaticShape() ||
      base_type.getNumElements() <= 0) {
    return std::nullopt;
  }
  const int64_t rank = self_type.getRank();
  Dimensions base_pos_for_dim(rank, -1);
  Dimensions squeezed_shape;
  bool has_size1_expand = false;
  if (!ParseBroadcastScatterAxes(
          base_type, index_type, broadcast.getBroadcastDimensions(),
          base_pos_for_dim, squeezed_shape, has_size1_expand) ||
      base_pos_for_dim[dim] == -1) {
    return std::nullopt;
  }
  const int64_t target_len = self_type.getDimSize(dim);
  const int64_t src_len = index_type.getDimSize(dim);
  if (target_len <= 0 || src_len <= 0 || target_len > 1024 || src_len > 1024 ||
      base_type.getNumElements() * target_len > 268435456) {
    return std::nullopt;
  }
  mlir::MlirOp base_op(builder, broadcast.getOperand());
  if (has_size1_expand) {
    base_op = mlir::stablehlo::Reshape(base_op, squeezed_shape);
    base_type = GetTensorTypeOrDie(base_op);
  }
  BroadcastScatterPlan plan{
      .base_op = base_op,
      .base_type = base_type,
      .base_scatter_dim = base_pos_for_dim[dim],
  };
  PartitionBroadcastScatterAxes(rank, dim, base_pos_for_dim, plan);
  if (plan.free_dims.empty()) {
    return std::nullopt;
  }
  return plan;
}

mlir::MlirOp EmitBroadcastScatterDot(mlir::MlirOp self,
                                     mlir::RankedTensorType self_type,
                                     int64_t dim, mlir::MlirOp src,
                                     mlir::RankedTensorType src_type,
                                     mlir::Type fast_comp_type,
                                     mlir::Type original_element_type,
                                     const BroadcastScatterPlan& plan) {
  mlir::MlirBuilder& fast_builder = self.getBuilder();
  const int64_t rank = self_type.getRank();
  const int64_t target_len = self_type.getDimSize(dim);
  const mlir::Type i32_type =
      mlir::getElementType(self.getContext(), mlir::ElementType::I32);
  mlir::MlirOp self_conv =
      self_type.getElementType() != fast_comp_type
          ? mlir::stablehlo::ConvertElementType(self, fast_comp_type)
          : self;
  mlir::MlirOp src_conv =
      src_type.getElementType() != fast_comp_type
          ? mlir::stablehlo::ConvertElementType(src, fast_comp_type)
          : src;
  mlir::MlirOp base_i32 =
      mlir::stablehlo::ConvertElementType(plan.base_op, i32_type);
  const int64_t base_rank = plan.base_type.getRank();
  Dimensions ind_shape = CopyIntVector(plan.base_type.getShape());
  ind_shape.push_back(target_len);
  Dimensions bcast_to_ind(base_rank);
  for (int64_t i = 0; i < base_rank; ++i) {
    bcast_to_ind[i] = i;
  }
  auto ind_i32_type = mlir::RankedTensorType::get(ind_shape, i32_type);
  mlir::MlirOp idx_expanded =
      mlir::stablehlo::BroadcastInDim(ind_i32_type, base_i32, bcast_to_ind);
  mlir::MlirOp iota_p = mlir::stablehlo::Iota(fast_builder, ind_i32_type,
                                              /*iota_dimension=*/base_rank);
  mlir::MlirOp mask = mlir::stablehlo::Compare(
      idx_expanded, iota_p, mlir::stablehlo::ComparisonDirection::EQ);
  mlir::MlirOp weights =
      mlir::stablehlo::ConvertElementType(mask, fast_comp_type);
  auto dot_dims = mlir::stablehlo::DotDimensionNumbersAttr::get(
      &self.getContext(),
      /*lhsBatchingDimensions=*/plan.batch_dims,
      /*rhsBatchingDimensions=*/plan.rhs_batch_dims,
      /*lhsContractingDimensions=*/{dim},
      /*rhsContractingDimensions=*/{plan.base_scatter_dim});
  mlir::ArrayAttr precision_config;
  if (fast_comp_type.isF32()) {
    const mlir::stablehlo::Precision precisions[2] = {
        mlir::stablehlo::Precision::
            HIGHEST,  // EXPLICIT_PRECISION_OK=f32_scatter
        mlir::stablehlo::Precision::
            DEFAULT,  // EXPLICIT_PRECISION_OK=one_hot_rhs
    };
    precision_config = mlir::stablehlo::PrecisionConfigAttr::get(
        &self.getContext(), precisions);
  }
  mlir::MlirOp dot_out = mlir::stablehlo::DotGeneral(
      src_conv, weights, dot_dims, /*precisionConfig=*/precision_config);
  Dimensions dot_out_axes;
  dot_out_axes.insert(dot_out_axes.end(), plan.batch_dims.begin(),
                      plan.batch_dims.end());
  dot_out_axes.insert(dot_out_axes.end(), plan.free_dims.begin(),
                      plan.free_dims.end());
  dot_out_axes.push_back(dim);
  Dimensions perm(rank);
  for (int64_t pos = 0; pos < rank; ++pos) {
    perm[dot_out_axes[pos]] = pos;
  }
  mlir::MlirOp delta = mlir::stablehlo::Transpose(dot_out, perm);
  mlir::MlirOp result = mlir::stablehlo::Add(self_conv, delta);
  if (GetTensorTypeOrDie(result).getElementType() != original_element_type) {
    result = mlir::stablehlo::ConvertElementType(result, original_element_type);
  }
  return result;
}

mlir::RegionBuilderCallback BuildScatterRegion(
    mlir::RankedTensorType block_type, ScatterOp scatter_op) {
  return [block_type, scatter_op](mlir::RegionBuilder& builder) {
    auto arg0 = mlir::Argument(builder, block_type);  // current
    auto arg1 = mlir::Argument(builder, block_type);  // update
    mlir::MlirOp result;
    switch (scatter_op) {
      case ScatterOp::kAdd:
      case ScatterOp::kSum:
      case ScatterOp::kMean:  // Compute sum separately first
        result = mlir::stablehlo::Add(arg0, arg1);
        break;
      case ScatterOp::kMul:
      case ScatterOp::kProd:
        result = mlir::stablehlo::Mul(arg0, arg1);
        break;
      case ScatterOp::kAmax:
        result = mlir::stablehlo::Max(arg0, arg1);
        break;
      case ScatterOp::kAmin:
        result = mlir::stablehlo::Min(arg0, arg1);
        break;
      case ScatterOp::kReplace:
        result = arg1;
        break;
    }
    mlir::stablehlo::Return(builder, {result});
  };
}

mlir::MlirOp ApplyScatterMeanCount(
    mlir::MlirBuilder& builder, mlir::MlirOp self, mlir::MlirOp sum_result,
    mlir::MlirOp scatter_indices, mlir::RankedTensorType index_type,
    mlir::Type computation_type, mlir::RankedTensorType block_type,
    mlir::stablehlo::ScatterDimensionNumbersAttr scatter_dimension_numbers,
    ScatterIncludeSelf include_self) {
  // Complex types do not support ordered comparisons (`GT`), so accumulate the
  // update count in the real component type and divide component-wise. This
  // lowering is libtpu-version-independent, though executing complex128
  // scatter on TPU requires libtpu >= 0.0.51 (earlier versions abort in
  // XPrecisionRewriter::HandleScatter, matching other complex128 scatter ops).
  const auto complex_type = mlir::dyn_cast<mlir::ComplexType>(computation_type);
  const mlir::Type count_type =
      complex_type ? complex_type.getElementType() : computation_type;
  const mlir::RankedTensorType count_block_type =
      complex_type ? mlir::RankedTensorType::get({}, count_type) : block_type;

  mlir::MlirOp one = MakeScalarConstant(builder, 1.0, count_type);
  mlir::MlirOp zero = MakeScalarConstant(builder, 0.0, count_type);

  auto updates_count_type = index_type.clone(count_type);
  mlir::MlirOp ones_updates =
      mlir::stablehlo::BroadcastInDim(updates_count_type, one, {});

  auto total_count_type = GetTensorTypeOrDie(self).clone(count_type);
  mlir::MlirOp initial_count = mlir::stablehlo::BroadcastInDim(
      total_count_type, include_self == ScatterIncludeSelf::kYes ? one : zero,
      {});

  auto count_reducer = [count_block_type](mlir::RegionBuilder& rb) {
    auto a0 = mlir::Argument(rb, count_block_type);
    auto a1 = mlir::Argument(rb, count_block_type);
    mlir::stablehlo::Return(rb, {mlir::stablehlo::Add(a0, a1)});
  };
  mlir::MlirOp total_count = mlir::stablehlo::Scatter(
      {initial_count}, scatter_indices, {ones_updates}, count_reducer,
      scatter_dimension_numbers, /*indices_are_sorted=*/false,
      /*unique_indices=*/false)[0];

  mlir::MlirOp div_res;
  if (complex_type) {
    mlir::MlirOp sum_real = mlir::stablehlo::Real(sum_result);
    mlir::MlirOp sum_imag = mlir::stablehlo::Imag(sum_result);
    mlir::MlirOp div_real = mlir::stablehlo::Div(sum_real, total_count);
    mlir::MlirOp div_imag = mlir::stablehlo::Div(sum_imag, total_count);
    div_res = mlir::stablehlo::Complex(div_real, div_imag);
  } else {
    div_res = mlir::stablehlo::Div(sum_result, total_count);
  }
  mlir::MlirOp zero_bcast =
      mlir::stablehlo::BroadcastInDim(total_count_type, zero, {});
  if (computation_type.isSignlessInteger() && !computation_type.isInteger(1)) {
    // PyTorch floors an integer mean, while `Div` truncates it. For lanes that
    // survive `is_hit` below (`total_count > 0`), the two differ (by 1) exactly
    // when the remainder, which has the sign of the sum, is < 0. Compute the
    // remainder from `div_res` instead of `Rem` to avoid a second integer
    // division on TPU.
    mlir::MlirOp truncated_sum = mlir::stablehlo::Mul(div_res, total_count);
    mlir::MlirOp remainder =
        mlir::stablehlo::Subtract(sum_result, truncated_sum);
    mlir::MlirOp has_negative_remainder = mlir::stablehlo::Compare(
        remainder, zero_bcast, mlir::stablehlo::ComparisonDirection::LT);
    mlir::MlirOp one_bcast =
        mlir::stablehlo::BroadcastInDim(total_count_type, one, {});
    mlir::MlirOp floored = mlir::stablehlo::Subtract(div_res, one_bcast);
    div_res = mlir::stablehlo::Select(has_negative_remainder, floored, div_res);
  }
  mlir::MlirOp is_hit = mlir::stablehlo::Compare(
      total_count, zero_bcast, mlir::stablehlo::ComparisonDirection::GT);
  return mlir::stablehlo::Select(is_hit, div_res, self);
}

}  // namespace

absl::StatusOr<mlir::MlirOp> BuildScatterShlo(
    mlir::MlirOp self, int64_t dim, mlir::MlirOp index, mlir::MlirOp src,
    ScatterOp scatter_op, mlir::ElementType computation_element_type,
    ScatterIncludeSelf include_self) {
  mlir::RankedTensorType self_type = GetTensorTypeOrDie(self);
  mlir::RankedTensorType src_type = GetTensorTypeOrDie(src);
  mlir::RankedTensorType index_type = GetTensorTypeOrDie(index);
  ABSL_VLOG(2) << "BuildScatterShlo:"
               << ", dim: " << dim
               << ", self_type: " << mlir::debugString(self_type)
               << ", src_type: " << mlir::debugString(src_type)
               << ", index_type: " << mlir::debugString(index_type)
               << ", scatter_op: " << EncodeParamCacheKey(scatter_op)
               << ", include_self: " << EncodeParamCacheKey(include_self);

  if (src_type.getRank() == 0) {
    TT_ASSIGN_OR_RETURN(src, BroadcastIfNeeded(src, index));
    src_type = GetTensorTypeOrDie(src);
  }

  // If arguments are scalars, temporarily reshape them to rank 1.
  const bool are_scalars =
      ReshapeScalarsToRank1(self, self_type, src, src_type, index, index_type);

  ABSL_CHECK_EQ(self_type.getRank(),  // CRASH_OK=checked in Scatter()
                src_type.getRank())
      << "expected the self tensor of shape " << ToString(self_type.getShape())
      << " to have the same rank as the src tensor of shape "
      << ToString(src_type.getShape()) << ", got " << self_type.getRank()
      << " vs. " << src_type.getRank();
  ABSL_CHECK_EQ(self_type.getRank(),  // CRASH_OK=checked in Scatter()
                index_type.getRank())
      << "expected the self tensor of shape " << ToString(self_type.getShape())
      << " to have the same rank as the index tensor of shape "
      << ToString(index_type.getShape()) << ", got " << self_type.getRank()
      << " vs. " << index_type.getRank();

  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Caught by the `SafeWrapDim()` function
                 // call in the caller.
      dim >= 0 && dim < self_type.getRank(), error::kInvalidArgument)
      << "dim must be in the range [0, self.getRank())";

  // The fast path rewrites the scatter as an index_add, which adds each `src`
  // slice onto a same-shaped slice of `self`, so it requires `self` and `src`
  // to have equal extents on every dim except `dim`. Plain scatter_add allows
  // `self` to be larger on those dims (writing only a sub-slice of each row),
  // which index_add cannot express -- so restrict the fast path to the case
  // where the shapes match off the scatter dim.
  const bool self_src_match_off_scatter_dim =
      ShapesMatchOffScatterDim(self_type, src_type, dim);

  // Fast path for a broadcast index (`ids[:, None].expand_as(src)`, the top-k
  // MoE token-combine idiom). When the index is constant along every dim except
  // `dim`, scatter_add is exactly index_add over the original 1-D index, which
  // lowers to an efficient row (window) scatter -- far faster on TPU than the
  // per-element scalar scatter built below, which materializes a full index
  // tensor. Restricted to what index_add can express: add/sum with include_self
  // and matching shapes.
  // Require static self and index shapes: bounded dims compare equal in
  // ShapesMatchOffScatterDim and getShape(), but index_add and broadcast-dot
  // require equal runtime extents (static index + matching getShape() implies
  // static src).
  const mlir::Type original_element_type = self_type.getElementType();
  const bool is_matching_add =
      (scatter_op == ScatterOp::kAdd || scatter_op == ScatterOp::kSum) &&
      include_self == ScatterIncludeSelf::kYes &&
      self_src_match_off_scatter_dim &&
      src_type.getShape() == index_type.getShape() &&
      self_type.hasStaticShape() && index_type.hasStaticShape();
  if (is_matching_add) {
    if (std::optional<mlir::MlirOp> index_1d =
            GetRowBroadcastIndex(index, index_type, dim)) {
      mlir::MlirBuilder& fast_builder = self.getBuilder();
      mlir::Type fast_computation_type =
          mlir::getElementType(self.getContext(), computation_element_type);
      mlir::MlirOp alpha =
          MakeScalarConstant(fast_builder, 1.0, fast_computation_type);
      TT_ASSIGN_OR_RETURN(mlir::MlirOp result,
                          BuildIndexAddShlo(self, dim, *index_1d, src, alpha,
                                            computation_element_type));
      if (GetTensorTypeOrDie(result).getElementType() !=
          original_element_type) {
        result =
            mlir::stablehlo::ConvertElementType(result, original_element_type);
      }
      return result;
    }
  }

  // Fast path for multidimensional broadcast indices (both rank-expanding
  // `[Q, K] -> [H, Q, K]` and size-1 axis broadcasts `[B, 1, Q, K] -> [B, H, Q,
  // K]`): when `index` is invariant along one or more non-scatter dimensions
  // `free_dims` and the scatter axis is bounded, contract `src` with the shared
  // 1-bit indicator matrix on the MXU instead of flattening all batching
  // dimensions into a 64-bit scalar scatter loop.
  if (is_matching_add) {
    const mlir::Type fast_comp_type =
        mlir::getElementType(self.getContext(), computation_element_type);
    if ((fast_comp_type.isF32() || fast_comp_type.isBF16()) &&
        self_type.getRank() >= 3) {
      if (std::optional<BroadcastScatterPlan> plan = MatchBroadcastScatterIndex(
              self.getBuilder(), self_type, dim, index, index_type)) {
        return EmitBroadcastScatterDot(self, self_type, dim, src, src_type,
                                       fast_comp_type, original_element_type,
                                       *plan);
      }
    }
  }

  // Convert arguments to the computation type if necessary.
  mlir::Type computation_type =
      mlir::getElementType(self.getContext(), computation_element_type);
  ABSL_VLOG(2) << "computation_type: " << mlir::debugString(computation_type);
  if (self_type.getElementType() != computation_type) {
    self = mlir::stablehlo::ConvertElementType(self, computation_type);
  }
  if (src_type.getElementType() != computation_type) {
    src = mlir::stablehlo::ConvertElementType(src, computation_type);
  }

  mlir::MlirBuilder& builder = self.getBuilder();

  // Slice src to match index shape if necessary. PyTorch allows src to be
  // larger than index, but StableHLO requires exact match for updates.
  if (src_type.getShape() != index_type.getShape()) {
    Indices start_indices(src_type.getRank(), 0);
    Indices limit_indices = CopyIntVector(index_type.getShape());
    Indices strides(src_type.getRank(), 1);
    src = mlir::stablehlo::Slice(src, start_indices, limit_indices, strides);
  }

  mlir::MlirOp full_self = self;
  self = SliceBatchDimensions(self, dim, index_type);
  self_type = GetTensorTypeOrDie(self);
  const int64_t rank = self_type.getRank();
  TT_ASSIGN_OR_RETURN(mlir::MlirOp scatter_indices, Unsqueeze(index, -1));
  const Dimensions batching_dims = GetBatchDimensions(rank, dim);

  const mlir::stablehlo::ScatterDimensionNumbersAttr scatter_dimension_numbers =
      mlir::stablehlo::ScatterDimensionNumbersAttr::get(
          &self.getContext(),
          /*update_window_dims=*/{},
          /*inserted_window_dims=*/{dim},
          /*input_batching_dims=*/batching_dims,
          /*scatter_indices_batching_dims=*/batching_dims,
          /*scatter_dims_to_operand_dims=*/{dim},
          /*index_vector_dim=*/rank);
  ABSL_VLOG(2) << "BuildScatterShlo: ScatterDimensionNumbers = "
               << mlir::debugString(scatter_dimension_numbers);

  // Handle include_self=false by resetting scattered locations to identity
  auto block_type = mlir::RankedTensorType::get({}, computation_type);

  if (include_self == ScatterIncludeSelf::kNo) {
    mlir::MlirOp identity =
        GetIdentityValue(builder, computation_type, scatter_op);
    auto identity_updates_type = index_type.clone(computation_type);
    mlir::MlirOp identity_updates =
        mlir::stablehlo::BroadcastInDim(identity_updates_type, identity, {});

    self = mlir::stablehlo::Scatter(
        {self}, scatter_indices, {identity_updates},
        [block_type](mlir::RegionBuilder& rb) {
          // Ignore current value and return a1 (identity)
          mlir::Argument(rb, block_type);
          auto arg1 = mlir::Argument(rb, block_type);
          mlir::stablehlo::Return(rb, {arg1});
        },
        scatter_dimension_numbers, /*indices_are_sorted=*/false,
        /*unique_indices=*/false)[0];
  }

  auto result = mlir::stablehlo::Scatter(
      {self}, scatter_indices, {src},
      BuildScatterRegion(block_type, scatter_op), scatter_dimension_numbers,
      /*indices_are_sorted=*/false,
      /*unique_indices=*/false)[0];

  // Handle mean separately as it requires division by the number of updates
  if (scatter_op == ScatterOp::kMean) {
    result = ApplyScatterMeanCount(builder, self, result, scatter_indices,
                                   index_type, computation_type, block_type,
                                   scatter_dimension_numbers, include_self);
  }

  const bool is_sliced = GetTensorTypeOrDie(self).getShape() !=
                         GetTensorTypeOrDie(full_self).getShape();
  if (is_sliced) {
    const mlir::MlirOp zero =
        MakeScalarConstant(builder, 0, mlir::ElementType::I64);
    result = mlir::stablehlo::DynamicUpdateSlice(
        full_self, result, std::vector<mlir::MlirOp>(rank, zero));
  }

  result = mlir::stablehlo::ConvertElementType(result, original_element_type);

  if (are_scalars) {
    result = mlir::stablehlo::Reshape(result, {});
  }
  return result;
}

}  // namespace torch_tpu
