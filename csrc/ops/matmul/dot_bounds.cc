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

#include "csrc/ops/matmul/dot_bounds.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

#include "absl/log/absl_check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/error_utils.h"
#include "csrc/ops/op_builder_utils.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "stablehlo/transforms/StablehloBroadcastLowering.h"

namespace torch_tpu {
namespace {

namespace stablehlo = mlir::stablehlo;

// Slices axis `dim` of `op` down to static upper bound `target_bound` while
// preserving dynamic runtime sizes on all other axes.
mlir::MlirOp SliceDimWithBoundsPreserved(mlir::MlirOp op, const int64_t dim,
                                         const int64_t target_bound) {
  StaticAtBounds static_op = MakeStaticAtBounds(op);
  const Dimensions upper_bounds = GetStaticShape(op);
  const Dimensions starts(upper_bounds.size(), 0);
  Dimensions limits = upper_bounds;
  limits[dim] = target_bound;
  const Dimensions strides(upper_bounds.size(), 1);
  mlir::MlirOp sliced = stablehlo::Slice(static_op.op, starts, limits, strides);
  static_op.runtime_sizes[dim] = std::nullopt;
  return RestoreDynamicDimSizes(sliced, static_op.runtime_sizes);
}

// Resizes axis `dim` of `op` to upper bound `target_bound` (if needed) and
// tags its dynamic runtime size with `new_runtime_size`.
mlir::MlirOp ResizeBoundedDimension(mlir::MlirOp op, const int64_t dim,
                                    const int64_t target_bound,
                                    mlir::MlirOp new_runtime_size) {
  const Dimensions upper_bounds = GetStaticShape(op);
  if (upper_bounds[dim] != target_bound) {
    op = SliceDimWithBoundsPreserved(op, dim, target_bound);
  }
  return stablehlo::SetDimensionSize(op, new_runtime_size, dim);
}

// Computes the reconciled `i32` runtime dimension size for a paired axis whose
// upper bound is `target_bound` (`> 0`).
mlir::MlirOp GetReconciledRuntimeSize(mlir::MlirBuilder& builder,
                                      const stablehlo::DimensionInfo& a,
                                      const stablehlo::DimensionInfo& b,
                                      const int64_t target_bound) {
  if (a.boundOp.has_value() && b.boundOp.has_value()) {
    mlir::MlirOp a_bound(builder, *a.boundOp);
    mlir::MlirOp b_bound(builder, *b.boundOp);
    mlir::MlirOp a_size = stablehlo::GetDimensionSize(a_bound, a.boundOpDim);
    mlir::MlirOp b_size = stablehlo::GetDimensionSize(b_bound, b.boundOpDim);
    return stablehlo::Min(a_size, b_size);
  }
  const stablehlo::DimensionInfo& dyn_dim = a.boundOp.has_value() ? a : b;
  mlir::MlirOp dyn_bound(builder, *dyn_dim.boundOp);
  mlir::MlirOp runtime_size =
      stablehlo::GetDimensionSize(dyn_bound, dyn_dim.boundOpDim);
  if (dyn_dim.size > target_bound) {
    mlir::MlirOp max_bound = MakeScalarConstant(
        builder, target_bound, builder.getOpBuilder().getI32Type());
    return stablehlo::Min(runtime_size, max_bound);
  }
  return runtime_size;
}

// Validates that all indices in `batch_dims` and `contract_dims` lie in
// `[0, rank)` and are disjoint without duplicates.
absl::Status ValidateOperandDotDims(const int64_t rank,
                                    absl::Span<const int64_t> batch_dims,
                                    absl::Span<const int64_t> contract_dims,
                                    const std::string_view operand_name) {
  llvm::SmallVector<bool, 8> seen(rank, false);
  for (const int64_t d : batch_dims) {
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Covered by dot_bounds_test.
        d >= 0 && d < rank, error::kInvalidArgument)
        << operand_name << " batch dimension " << d
        << " out of bounds for rank " << rank;
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Covered by dot_bounds_test.
        !seen[d], error::kInvalidArgument)
        << "duplicate " << operand_name << " batch dimension " << d;
    seen[d] = true;
  }
  for (const int64_t d : contract_dims) {
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Covered by dot_bounds_test.
        d >= 0 && d < rank, error::kInvalidArgument)
        << operand_name << " contracting dimension " << d
        << " out of bounds for rank " << rank;
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Covered by dot_bounds_test.
        !seen[d], error::kInvalidArgument)
        << operand_name << " dimension " << d
        << " cannot be both batch/contracting or duplicated";
    seen[d] = true;
  }
  return absl::OkStatus();
}

// Reconciles a single paired `(d_l, d_r)` axis for `lhs` and `rhs`.
absl::Status ReconcileSingleDotDimPair(mlir::MlirOp& lhs, mlir::MlirOp& rhs,
                                       const int64_t d_l, const int64_t d_r,
                                       const stablehlo::DimensionInfo& l_dim,
                                       const stablehlo::DimensionInfo& r_dim,
                                       const size_t pair_idx,
                                       const std::string_view kind) {
  const bool l_dyn = l_dim.boundOp.has_value();
  const bool r_dyn = r_dim.boundOp.has_value();
  if (!l_dyn && !r_dyn) {
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Covered by dot_bounds_test.
        l_dim.size == r_dim.size, error::kInvalidArgument)
        << kind << " dimension sizes do not match at pair " << pair_idx << ": "
        << l_dim.size << " vs " << r_dim.size;
    return absl::OkStatus();
  }
  if (l_dyn && r_dyn && l_dim.size == r_dim.size) {
    return absl::OkStatus();
  }
  if (!l_dyn) {
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Covered by dot_bounds_test.
        l_dim.size <= r_dim.size, error::kInvalidArgument)
        << kind << " static dimension size " << l_dim.size
        << " exceeds bounded dynamic upper bound " << r_dim.size << " at pair "
        << pair_idx;
    if (l_dim.size == 0) {
      rhs = SliceDimWithBoundsPreserved(rhs, d_r, /*target_bound=*/0);
      return absl::OkStatus();
    }
  } else if (!r_dyn) {
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Covered by dot_bounds_test.
        r_dim.size <= l_dim.size, error::kInvalidArgument)
        << kind << " static dimension size " << r_dim.size
        << " exceeds bounded dynamic upper bound " << l_dim.size << " at pair "
        << pair_idx;
    if (r_dim.size == 0) {
      lhs = SliceDimWithBoundsPreserved(lhs, d_l, /*target_bound=*/0);
      return absl::OkStatus();
    }
  }
  const int64_t target_bound = std::min(l_dim.size, r_dim.size);
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Covered by dot_bounds_test.
      target_bound > 0, error::kInvalidArgument)
      << "cannot reconcile bounded dynamic " << kind
      << " dimension with zero bound: " << l_dim.size << " vs " << r_dim.size;
  mlir::MlirOp runtime_size =
      GetReconciledRuntimeSize(lhs.getBuilder(), l_dim, r_dim, target_bound);
  lhs = ResizeBoundedDimension(lhs, d_l, target_bound, runtime_size);
  rhs = ResizeBoundedDimension(rhs, d_r, target_bound, runtime_size);
  return absl::OkStatus();
}

absl::Status ReconcilePairedDotDimensions(mlir::MlirOp& lhs, mlir::MlirOp& rhs,
                                          absl::Span<const int64_t> l_indices,
                                          absl::Span<const int64_t> r_indices,
                                          const std::string_view kind) {
  // Capture the current `GetDimensions` snapshot for this pass so prior
  // updates (e.g., batch reconciliation before contracting) are visible.
  const stablehlo::Dimensions lhs_dims = GetDimensions(lhs);
  const stablehlo::Dimensions rhs_dims = GetDimensions(rhs);
  for (size_t i = 0; i < l_indices.size(); ++i) {
    const int64_t d_l = l_indices[i];
    const int64_t d_r = r_indices[i];
    TT_RETURN_IF_ERROR(ReconcileSingleDotDimPair(
        lhs, rhs, d_l, d_r, lhs_dims[d_l], rhs_dims[d_r], i, kind));
  }
  return absl::OkStatus();
}

// Reconciles two non-unit aligned batch dimensions (neither has upper bound 1)
// for NumPy batch broadcasting.
absl::StatusOr<stablehlo::DimensionInfo> ReconcileNonUnitBroadcastBatchDim(
    const stablehlo::DimensionInfo& l_dim,
    const stablehlo::DimensionInfo& r_dim) {
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Covered by dot_bounds_test.
      (l_dim.boundOp.has_value() || l_dim.size <= r_dim.size) &&
          (r_dim.boundOp.has_value() || r_dim.size <= l_dim.size),
      error::kInvalidArgument)
      << "batch dimensions are not broadcastable: " << l_dim.size << " vs "
      << r_dim.size;
  const int64_t target_bound = std::min(l_dim.size, r_dim.size);
  // Zero-sized dimensions cannot carry a nonzero dynamic bound (`boundOp`):
  // keep them static `0` so `ApplyDimensionBounds` never emits
  // `set_dimension_size` on a size-0 axis.
  if (target_bound == 0) {
    return stablehlo::DimensionInfo{0};
  }
  const bool prefer_lhs =
      l_dim.boundOp.has_value() &&
      (!r_dim.boundOp.has_value() || l_dim.size <= r_dim.size);
  const stablehlo::DimensionInfo& chosen = prefer_lhs ? l_dim : r_dim;
  return stablehlo::DimensionInfo{target_bound, chosen.boundOp,
                                  chosen.boundOpDim};
}

absl::StatusOr<stablehlo::DimensionInfo> ComputeSingleBroadcastBatchDim(
    const int64_t i, const int64_t batch_rank,
    const stablehlo::Dimensions& lhs_dims,
    const stablehlo::Dimensions& rhs_dims) {
  const int64_t lhs_batch_rank =
      std::max<int64_t>(0, static_cast<int64_t>(lhs_dims.size()) - 2);
  const int64_t rhs_batch_rank =
      std::max<int64_t>(0, static_cast<int64_t>(rhs_dims.size()) - 2);
  const int64_t lhs_idx = i - (batch_rank - lhs_batch_rank);
  const int64_t rhs_idx = i - (batch_rank - rhs_batch_rank);
  if (lhs_idx < 0) {
    return rhs_dims[rhs_idx];
  }
  if (rhs_idx < 0) {
    return lhs_dims[lhs_idx];
  }
  const stablehlo::DimensionInfo& l_dim = lhs_dims[lhs_idx];
  const stablehlo::DimensionInfo& r_dim = rhs_dims[rhs_idx];
  if (l_dim.size == 1 && r_dim.size == 1) {
    // Prefer a bounded-dynamic `?<=1` axis over static `1` so a runtime size
    // of `0` is preserved instead of silently expanding padding to `1`.
    return l_dim.boundOp.has_value() ? l_dim : r_dim;
  }
  // Treat upper-bound-1 dimensions (including `?<=1` singleton dynamic markers
  // produced by `torch.compile`) as broadcastable to the paired axis.
  if (l_dim.size == 1) {
    return r_dim;
  }
  if (r_dim.size == 1) {
    return l_dim;
  }
  return ReconcileNonUnitBroadcastBatchDim(l_dim, r_dim);
}

// Reconciles one leading batch axis of `matrix` before `BroadcastIfNeeded`:
//   - Non-unit (`size > 1`) or zero-sized (`size == 0`) axes retain `cur_dim`
//     so paired mismatches are reconciled cleanly inside `dot_general`.
//   - Bounded `?<=1` axes being broadcast against a non-unit or static-1 axis
//     are anchored to static `1` so `BroadcastIfNeeded` can expand them.
void ReconcileMatrixBatchAxis(mlir::MlirOp& matrix,
                              stablehlo::Dimensions& matrix_dims,
                              const int64_t axis,
                              stablehlo::DimensionInfo& target_dim) {
  const stablehlo::DimensionInfo& cur_dim = matrix_dims[axis];
  if (cur_dim.size != 1) {
    target_dim = cur_dim;
    return;
  }
  if (!cur_dim.boundOp.has_value()) {
    return;
  }
  if (target_dim.size > 1 || target_dim.size == 0 ||
      !target_dim.boundOp.has_value()) {
    mlir::MlirOp one =
        MakeScalarConstant(matrix.getBuilder(), 1,
                           matrix.getBuilder().getOpBuilder().getI32Type());
    matrix = stablehlo::SetDimensionSize(matrix, one, axis);
    matrix_dims = GetDimensions(matrix);
    return;
  }
  target_dim = cur_dim;
}

}  // namespace

mlir::MlirOp ApplyDimensionBounds(mlir::MlirOp input,
                                  const stablehlo::Dimensions& dims) {
  ABSL_CHECK_EQ(  // CRASH_OK=Mismatched dims size is an internal caller bug.
      static_cast<int64_t>(dims.size()), GetTensorTypeOrDie(input).getRank())
      << "Expected dims to match input rank. This is a TorchTPU bug.";
  for (int64_t dim = 0; dim < static_cast<int64_t>(dims.size()); ++dim) {
    if (!dims[dim].boundOp.has_value() || dims[dim].size == 0) {
      continue;
    }
    mlir::MlirOp bound_op(input.getBuilder(), *dims[dim].boundOp);
    mlir::MlirOp size =
        stablehlo::GetDimensionSize(bound_op, dims[dim].boundOpDim);
    const Dimensions src_shape = GetStaticShape(bound_op);
    if (src_shape[dims[dim].boundOpDim] > dims[dim].size) {
      mlir::MlirOp max_bound =
          MakeScalarConstant(input.getBuilder(), dims[dim].size,
                             input.getBuilder().getOpBuilder().getI32Type());
      size = stablehlo::Min(size, max_bound);
    }
    input = stablehlo::SetDimensionSize(input, size, dim);
  }
  return input;
}

absl::Status ValidateAndReconcileDotDimensions(
    mlir::MlirOp& lhs, mlir::MlirOp& rhs,
    absl::Span<const int64_t> lhs_batching,
    absl::Span<const int64_t> rhs_batching,
    absl::Span<const int64_t> lhs_contracting,
    absl::Span<const int64_t> rhs_contracting) {
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Covered by dot_bounds_test.
      &lhs != &rhs, error::kInvalidArgument)
      << "lhs and rhs must be distinct operands";
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Covered by dot_bounds_test.
      lhs_batching.size() == rhs_batching.size(), error::kInvalidArgument)
      << "lhs and rhs batching dimension counts must match: "
      << lhs_batching.size() << " vs " << rhs_batching.size();
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Covered by dot_bounds_test.
      lhs_contracting.size() == rhs_contracting.size(), error::kInvalidArgument)
      << "lhs and rhs contracting dimension counts must match: "
      << lhs_contracting.size() << " vs " << rhs_contracting.size();

  const int64_t lhs_rank = GetTensorTypeOrDie(lhs).getRank();
  const int64_t rhs_rank = GetTensorTypeOrDie(rhs).getRank();
  TT_RETURN_IF_ERROR(
      ValidateOperandDotDims(lhs_rank, lhs_batching, lhs_contracting, "lhs"));
  TT_RETURN_IF_ERROR(
      ValidateOperandDotDims(rhs_rank, rhs_batching, rhs_contracting, "rhs"));
  TT_RETURN_IF_ERROR(ReconcilePairedDotDimensions(lhs, rhs, lhs_batching,
                                                  rhs_batching, "batch"));
  return ReconcilePairedDotDimensions(lhs, rhs, lhs_contracting,
                                      rhs_contracting, "contracting");
}

absl::StatusOr<stablehlo::Dimensions> ComputeBroadcastBatchDims(
    const stablehlo::Dimensions& lhs_dims,
    const stablehlo::Dimensions& rhs_dims) {
  const int64_t lhs_batch_rank =
      std::max<int64_t>(0, static_cast<int64_t>(lhs_dims.size()) - 2);
  const int64_t rhs_batch_rank =
      std::max<int64_t>(0, static_cast<int64_t>(rhs_dims.size()) - 2);
  const int64_t batch_rank = std::max(lhs_batch_rank, rhs_batch_rank);
  stablehlo::Dimensions batch_dims;
  batch_dims.reserve(batch_rank);
  for (int64_t i = 0; i < batch_rank; ++i) {
    TT_ASSIGN_OR_RETURN(
        const stablehlo::DimensionInfo dim,
        ComputeSingleBroadcastBatchDim(i, batch_rank, lhs_dims, rhs_dims));
    batch_dims.push_back(dim);
  }
  return batch_dims;
}

absl::StatusOr<mlir::MlirOp> BroadcastMatrixBatchDims(
    mlir::MlirOp matrix, const stablehlo::Dimensions& batch_dims) {
  stablehlo::Dimensions matrix_dims = GetDimensions(matrix);
  const int64_t rank = static_cast<int64_t>(matrix_dims.size());
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Covered by dot_bounds_test.
      rank >= 2, error::kInvalidArgument)
      << "expected matrix rank >= 2, got " << rank;
  const int64_t matrix_batch_rank = rank - 2;
  const int64_t rank_offset =
      static_cast<int64_t>(batch_dims.size()) - matrix_batch_rank;
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Covered by dot_bounds_test.
      rank_offset >= 0, error::kInvalidArgument)
      << "target batch rank " << batch_dims.size()
      << " is smaller than matrix batch rank " << matrix_batch_rank;
  stablehlo::Dimensions target_dims = batch_dims;

  for (int64_t i = 0; i < matrix_batch_rank; ++i) {
    ReconcileMatrixBatchAxis(matrix, matrix_dims, i,
                             target_dims[rank_offset + i]);
  }

  target_dims.push_back(matrix_dims[rank - 2]);
  target_dims.push_back(matrix_dims[rank - 1]);
  return BroadcastIfNeeded(matrix, target_dims);
}

}  // namespace torch_tpu
