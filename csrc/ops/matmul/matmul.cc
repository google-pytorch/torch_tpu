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

#include "csrc/ops/matmul/matmul.h"

#include <algorithm>
#include <cstdint>
#include <optional>

#include "absl/algorithm/container.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/error_utils.h"
#include "csrc/ops/matmul/dot_bounds.h"
#include "csrc/ops/matmul/dot_general.h"
#include "csrc/ops/matmul/dot_precision.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/unary.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Types.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "stablehlo/transforms/StablehloBroadcastLowering.h"

namespace torch_tpu {
namespace {

namespace stablehlo = mlir::stablehlo;

Dimensions MakeIotaDims(const int64_t count) {
  Dimensions dims(count);
  absl::c_iota(dims, 0);
  return dims;
}

// Emits `stablehlo.reshape` only when `op`'s static shape differs from
// `target_shape`.
mlir::MlirOp ReshapeIfChanged(mlir::MlirOp op,
                              absl::Span<const int64_t> target_shape) {
  const llvm::ArrayRef<int64_t> target_ref = AsArrayRef(target_shape);
  if (GetTensorTypeOrDie(op).getShape() == target_ref) {
    return op;
  }
  return stablehlo::Reshape(op, target_ref);
}

// Emits `stablehlo.transpose` only when `perm` is not the identity permutation.
mlir::MlirOp TransposeIfNeeded(mlir::MlirOp op,
                               absl::Span<const int64_t> perm) {
  if (absl::c_is_sorted(perm)) {
    return op;
  }
  return stablehlo::Transpose(op, AsArrayRef(perm));
}

int64_t GetLhsContractingDim(const int64_t lhs_rank,
                             const MatrixTranspose transpose_lhs) {
  if (lhs_rank == 1) {
    return 0;
  }
  return transpose_lhs == MatrixTranspose::kTransposeLastTwo ? lhs_rank - 2
                                                             : lhs_rank - 1;
}

int64_t GetLhsFreeMatrixDim(const int64_t lhs_rank,
                            const MatrixTranspose transpose_lhs) {
  return transpose_lhs == MatrixTranspose::kTransposeLastTwo ? lhs_rank - 1
                                                             : lhs_rank - 2;
}

int64_t GetRhsContractingDim(const int64_t rhs_rank,
                             const MatrixTranspose transpose_rhs) {
  if (rhs_rank == 1) {
    return 0;
  }
  return transpose_rhs == MatrixTranspose::kTransposeLastTwo ? rhs_rank - 1
                                                             : rhs_rank - 2;
}

int64_t GetRhsFreeMatrixDim(const int64_t rhs_rank,
                            const MatrixTranspose transpose_rhs) {
  return transpose_rhs == MatrixTranspose::kTransposeLastTwo ? rhs_rank - 2
                                                             : rhs_rank - 1;
}

absl::StatusOr<mlir::MlirOp> MaybeConjugateOperand(mlir::MlirOp op,
                                                   const ConjugateMode mode) {
  if (mode == ConjugateMode::kConjugate &&
      mlir::isa<mlir::ComplexType>(GetElementTypeOrSelf(op))) {
    return BuildConjPhysicalShlo(op);
  }
  return op;
}

// Validates contracting dimensions before handling zero-element tensors so
// mismatched static sizes or static sizes exceeding bounded-dynamic upper
// bounds are rejected consistently even when another axis is zero-sized.
absl::Status ValidateContractingDims(const stablehlo::DimensionInfo& l_dim,
                                     const stablehlo::DimensionInfo& r_dim) {
  const bool l_dyn = l_dim.boundOp.has_value();
  const bool r_dyn = r_dim.boundOp.has_value();
  if (!l_dyn && !r_dyn) {
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Covered by matmul_test.
        l_dim.size == r_dim.size, error::kInvalidArgument)
        << "contracting dimensions do not match: " << l_dim.size << " vs "
        << r_dim.size;
    return absl::OkStatus();
  }
  if (!l_dyn) {
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Covered by matmul_test.
        l_dim.size <= r_dim.size, error::kInvalidArgument)
        << "contracting static dimension size " << l_dim.size
        << " exceeds bounded dynamic upper bound " << r_dim.size;
  } else if (!r_dyn) {
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Covered by matmul_test.
        r_dim.size <= l_dim.size, error::kInvalidArgument)
        << "contracting static dimension size " << r_dim.size
        << " exceeds bounded dynamic upper bound " << l_dim.size;
  }
  return absl::OkStatus();
}

// Classification of each aligned forward batch axis `(l_size, r_size)` for
// zero-broadcast static batched matmul.
enum class ForwardBatchAxisKind {
  kTrivial,
  kShared,
  kLhsOnly,
  kRhsOnly,
};

struct CoalescedForwardAxis {
  ForwardBatchAxisKind kind;
  int64_t size;
};

absl::StatusOr<ForwardBatchAxisKind> ClassifyForwardBatchAxis(
    const int64_t l_size, const int64_t r_size) {
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Covered by matmul_test.
      l_size == r_size || l_size == 1 || r_size == 1, error::kInvalidArgument)
      << "batch dimensions are not broadcastable: " << l_size << " vs "
      << r_size;
  if (l_size == 1 && r_size == 1) {
    return ForwardBatchAxisKind::kTrivial;
  }
  if (l_size == r_size) {
    return ForwardBatchAxisKind::kShared;
  }
  return l_size > 1 ? ForwardBatchAxisKind::kLhsOnly
                    : ForwardBatchAxisKind::kRhsOnly;
}

// Right-aligns leading batch dimensions of `lhs_shape` and `rhs_shape`, drops
// `kTrivial` (`1 vs 1`) axes, and coalesces adjacent axes of the same kind.
absl::StatusOr<llvm::SmallVector<CoalescedForwardAxis>>
CoalesceForwardBatchAxes(llvm::ArrayRef<int64_t> lhs_shape,
                         llvm::ArrayRef<int64_t> rhs_shape) {
  const int64_t lhs_batch_rank =
      std::max<int64_t>(0, static_cast<int64_t>(lhs_shape.size()) - 2);
  const int64_t rhs_batch_rank =
      std::max<int64_t>(0, static_cast<int64_t>(rhs_shape.size()) - 2);
  const int64_t batch_rank = std::max(lhs_batch_rank, rhs_batch_rank);
  llvm::SmallVector<CoalescedForwardAxis> axes;
  axes.reserve(batch_rank);
  for (int64_t i = 0; i < batch_rank; ++i) {
    const int64_t lhs_idx = i - (batch_rank - lhs_batch_rank);
    const int64_t rhs_idx = i - (batch_rank - rhs_batch_rank);
    const int64_t l_size = lhs_idx < 0 ? 1 : lhs_shape[lhs_idx];
    const int64_t r_size = rhs_idx < 0 ? 1 : rhs_shape[rhs_idx];
    TT_ASSIGN_OR_RETURN(const ForwardBatchAxisKind kind,
                        ClassifyForwardBatchAxis(l_size, r_size));
    if (kind == ForwardBatchAxisKind::kTrivial) {
      continue;
    }
    const int64_t bcast_size = std::max(l_size, r_size);
    if (!axes.empty() && axes.back().kind == kind) {
      TT_ASSIGN_OR_RETURN(axes.back().size,
                          SafeMultiply(axes.back().size, bcast_size));
    } else {
      axes.push_back({kind, bcast_size});
    }
  }
  return axes;
}

struct PreparedForwardBatchShapes {
  Dimensions lhs_target_shape;
  Dimensions rhs_target_shape;
  Dimensions lhs_batch_dims;
  Dimensions rhs_batch_dims;
  int64_t num_lhs_only = 0;
  int64_t num_rhs_only = 0;
};

PreparedForwardBatchShapes PrepareForwardBatchShapes(
    absl::Span<const CoalescedForwardAxis> axes,
    llvm::ArrayRef<int64_t> lhs_shape, llvm::ArrayRef<int64_t> rhs_shape) {
  PreparedForwardBatchShapes shapes;
  for (const CoalescedForwardAxis& axis : axes) {
    if (axis.kind == ForwardBatchAxisKind::kShared) {
      shapes.lhs_batch_dims.push_back(shapes.lhs_target_shape.size());
      shapes.lhs_target_shape.push_back(axis.size);
      shapes.rhs_batch_dims.push_back(shapes.rhs_target_shape.size());
      shapes.rhs_target_shape.push_back(axis.size);
    } else if (axis.kind == ForwardBatchAxisKind::kLhsOnly) {
      shapes.lhs_target_shape.push_back(axis.size);
      ++shapes.num_lhs_only;
    } else {
      shapes.rhs_target_shape.push_back(axis.size);
      ++shapes.num_rhs_only;
    }
  }
  const int64_t lhs_rank = lhs_shape.size();
  const int64_t rhs_rank = rhs_shape.size();
  shapes.lhs_target_shape.push_back(lhs_shape[lhs_rank - 2]);
  shapes.lhs_target_shape.push_back(lhs_shape[lhs_rank - 1]);
  shapes.rhs_target_shape.push_back(rhs_shape[rhs_rank - 2]);
  shapes.rhs_target_shape.push_back(rhs_shape[rhs_rank - 1]);
  return shapes;
}

// Builds the permutation re-interleaving `stablehlo.dot_general` output dims
// (`[kShared..., kLhsOnly..., M, kRhsOnly..., N]`) back into canonical batch
// order `[coalesced_batch..., M, N]`.
Dimensions BuildForwardOutputPermutation(
    absl::Span<const CoalescedForwardAxis> axes, const int64_t num_shared,
    const int64_t num_lhs_only, const int64_t num_rhs_only) {
  Dimensions perm;
  perm.reserve(axes.size() + 2);
  int64_t shared_idx = 0;
  int64_t lhs_only_idx = num_shared;
  const int64_t m_idx = num_shared + num_lhs_only;
  int64_t rhs_only_idx = m_idx + 1;
  const int64_t n_idx = rhs_only_idx + num_rhs_only;
  for (const CoalescedForwardAxis& axis : axes) {
    if (axis.kind == ForwardBatchAxisKind::kShared) {
      perm.push_back(shared_idx++);
    } else if (axis.kind == ForwardBatchAxisKind::kLhsOnly) {
      perm.push_back(lhs_only_idx++);
    } else {
      perm.push_back(rhs_only_idx++);
    }
  }
  perm.push_back(m_idx);
  perm.push_back(n_idx);
  return perm;
}

absl::StatusOr<stablehlo::Dimensions> ComputeMatmulOutputDimensions(
    const stablehlo::Dimensions& lhs_dims,
    const stablehlo::Dimensions& rhs_dims, const MatmulShloOptions& options) {
  const int64_t lhs_rank = lhs_dims.size();
  const int64_t rhs_rank = rhs_dims.size();
  TT_ASSIGN_OR_RETURN(stablehlo::Dimensions output_dims,
                      ComputeBroadcastBatchDims(lhs_dims, rhs_dims));
  if (lhs_rank >= 2) {
    output_dims.push_back(
        lhs_dims[GetLhsFreeMatrixDim(lhs_rank, options.transpose_lhs)]);
  }
  if (rhs_rank >= 2) {
    output_dims.push_back(
        rhs_dims[GetRhsFreeMatrixDim(rhs_rank, options.transpose_rhs)]);
  }
  return output_dims;
}

// Handles matmul when either operand contains a zero-sized dimension:
//   - If the output shape contains a zero dimension, returns an empty tensor.
//   - If only the contracting dimension is zero, returns a zero-filled tensor
//     (additive identity of the empty dot sum).
// Preserves bounded-dynamic metadata on non-zero output axes via
// `ApplyDimensionBounds`.
absl::StatusOr<mlir::MlirOp> EmitZeroElementMatmul(
    mlir::MlirOp lhs, mlir::MlirOp rhs, const stablehlo::Dimensions& lhs_dims,
    const stablehlo::Dimensions& rhs_dims, const MatmulShloOptions& options) {
  TT_ASSIGN_OR_RETURN(
      const stablehlo::Dimensions output_dims,
      ComputeMatmulOutputDimensions(lhs_dims, rhs_dims, options));
  const Dimensions output_shape = GetStaticShape(output_dims);
  const mlir::Type lhs_elem = GetElementTypeOrSelf(lhs);
  const mlir::Type rhs_elem = GetElementTypeOrSelf(rhs);
  const std::optional<mlir::ElementType> resolved_preferred =
      ResolvePreferredDotElementType(lhs_elem, rhs_elem,
                                     options.preferred_element_type);
  const mlir::Type element_type =
      resolved_preferred.has_value()
          ? mlir::getElementType(lhs.getContext(), *resolved_preferred)
          : lhs_elem;
  const llvm::ArrayRef<int64_t> out_shape_ref =
      AsArrayRef(absl::MakeConstSpan(output_shape));
  mlir::MlirOp result;
  if (llvm::is_contained(output_shape, 0)) {
    TT_ASSIGN_OR_RETURN(
        result,
        MakeZeroSizedTensor(lhs.getBuilder(), element_type, out_shape_ref));
  } else {
    result = MakeConstant(lhs.getBuilder(), 0, element_type, out_shape_ref);
  }
  return ApplyDimensionBounds(result, output_dims);
}

// Returns true when an `ND x 1D` or `ND x 2D` matmul (`lhs_rank >= 3`,
// `rhs_rank <= 2`) can collapse `[..., M, K]` into `[prod(..., M), K]` as a
// free TPU bitcast.
//
// Conditions:
//   - Static shape and non-`complex<f64>` (`!use_broadcast_batched_path`).
//   - `LeadingDimFolding::kAuto`.
//   - Non-transposed `lhs` and `rhs` (`transpose_rhs == kTransposeLastTwo` is
//     excluded so XLA's `TpuConvCanonicalizer` does not misclassify
//     `Reshape(3D->2D) + Dot(lhs_contract=1, rhs_contract=1) + Reshape` as a
//     3D windowed convolution).
//   - Second-to-last dimension `M` (`lhs_shape[lhs_rank - 2]`) is a multiple
//     of `kTpuSublaneTileRows` (8) so collapsing avoids `T(8,128)` relayout
//     copies on non-tile-aligned shapes (e.g. 77, 197, 577, 729, 1500).
bool CanFoldLhsTo2D(llvm::ArrayRef<int64_t> lhs_shape, const int64_t rhs_rank,
                    const bool use_broadcast_batched_path,
                    const MatmulShloOptions& options) {
  const int64_t lhs_rank = lhs_shape.size();
  return !use_broadcast_batched_path &&
         options.leading_dim_folding == LeadingDimFolding::kAuto &&
         lhs_rank >= 3 && rhs_rank <= 2 &&
         options.transpose_lhs == MatrixTranspose::kNone &&
         (rhs_rank == 1 || options.transpose_rhs == MatrixTranspose::kNone) &&
         lhs_shape[lhs_rank - 2] % kTpuSublaneTileRows == 0;
}

absl::StatusOr<mlir::MlirOp> EmitFoldedLhsMatmul(
    mlir::MlirOp lhs, mlir::MlirOp rhs, const MatmulShloOptions& options,
    const MatmulPrecisionPair precision) {
  const llvm::ArrayRef<int64_t> lhs_shape = GetTensorTypeOrDie(lhs).getShape();
  const llvm::ArrayRef<int64_t> rhs_shape = GetTensorTypeOrDie(rhs).getShape();
  const int64_t rhs_rank = rhs_shape.size();
  TT_ASSIGN_OR_RETURN(const int64_t leading_rows,
                      NumElements(absl::MakeConstSpan(lhs_shape.drop_back(1))));
  const int64_t k_dim = lhs_shape.back();
  mlir::MlirOp lhs_2d = ReshapeIfChanged(lhs, Dimensions{leading_rows, k_dim});
  const int64_t rhs_contract_dim =
      GetRhsContractingDim(rhs_rank, options.transpose_rhs);
  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp dot_2d,
      BuildTypedDotGeneral(lhs_2d, rhs, /*lhs_batching=*/{},
                           /*rhs_batching=*/{}, /*lhs_contracting=*/{1},
                           /*rhs_contracting=*/{rhs_contract_dim}, precision,
                           options.preferred_element_type, options.algorithm));
  Dimensions output_shape(lhs_shape.begin(), lhs_shape.end() - 1);
  if (rhs_rank == 2) {
    output_shape.push_back(rhs_shape.back());
  }
  return ReshapeIfChanged(dot_2d, output_shape);
}

// Lowers static `ND x ND` (`rhs_rank >= 3`) batched matmul without
// materializing `stablehlo.broadcast_in_dim` copies.
absl::StatusOr<mlir::MlirOp> EmitStaticBatchedMatmul(
    mlir::MlirOp lhs, mlir::MlirOp rhs, const MatmulShloOptions& options,
    const MatmulPrecisionPair precision) {
  const llvm::ArrayRef<int64_t> lhs_shape = GetTensorTypeOrDie(lhs).getShape();
  const llvm::ArrayRef<int64_t> rhs_shape = GetTensorTypeOrDie(rhs).getShape();
  const int64_t lhs_rank = lhs_shape.size();
  const int64_t rhs_rank = rhs_shape.size();
  if (lhs_rank == rhs_rank &&
      lhs_shape.drop_back(2) == rhs_shape.drop_back(2)) {
    const Dimensions batch_dims = MakeIotaDims(lhs_rank - 2);
    const int64_t lhs_contract =
        GetLhsContractingDim(lhs_rank, options.transpose_lhs);
    const int64_t rhs_contract =
        GetRhsContractingDim(rhs_rank, options.transpose_rhs);
    return BuildTypedDotGeneral(
        lhs, rhs, batch_dims, batch_dims, {lhs_contract}, {rhs_contract},
        precision, options.preferred_element_type, options.algorithm);
  }
  TT_ASSIGN_OR_RETURN(const llvm::SmallVector<CoalescedForwardAxis> axes,
                      CoalesceForwardBatchAxes(lhs_shape, rhs_shape));
  TT_ASSIGN_OR_RETURN(
      Dimensions output_shape,
      InferSize(lhs_shape.drop_back(2), rhs_shape.drop_back(2)));
  output_shape.push_back(
      lhs_shape[GetLhsFreeMatrixDim(lhs_rank, options.transpose_lhs)]);
  output_shape.push_back(
      rhs_shape[GetRhsFreeMatrixDim(rhs_rank, options.transpose_rhs)]);

  const PreparedForwardBatchShapes shapes =
      PrepareForwardBatchShapes(axes, lhs_shape, rhs_shape);
  lhs = ReshapeIfChanged(lhs, shapes.lhs_target_shape);
  rhs = ReshapeIfChanged(rhs, shapes.rhs_target_shape);
  const int64_t lhs_contract = GetLhsContractingDim(
      shapes.lhs_target_shape.size(), options.transpose_lhs);
  const int64_t rhs_contract = GetRhsContractingDim(
      shapes.rhs_target_shape.size(), options.transpose_rhs);
  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp result,
      BuildTypedDotGeneral(lhs, rhs, shapes.lhs_batch_dims,
                           shapes.rhs_batch_dims, {lhs_contract},
                           {rhs_contract}, precision,
                           options.preferred_element_type, options.algorithm));
  const Dimensions perm =
      BuildForwardOutputPermutation(axes, shapes.lhs_batch_dims.size(),
                                    shapes.num_lhs_only, shapes.num_rhs_only);
  result = TransposeIfNeeded(result, perm);
  return ReshapeIfChanged(result, output_shape);
}

// Broadcast-aligns leading batch dimensions and emits a batched `dot_general`
// (used when bounded dynamic dimensions or 3D+ `complex<f64>` are present).
absl::StatusOr<mlir::MlirOp> EmitBroadcastBatchedMatmul(
    mlir::MlirOp lhs, mlir::MlirOp rhs, const stablehlo::Dimensions& lhs_dims,
    const stablehlo::Dimensions& rhs_dims, const MatmulShloOptions& options,
    const MatmulPrecisionPair precision) {
  TT_ASSIGN_OR_RETURN(const stablehlo::Dimensions batch_dims,
                      ComputeBroadcastBatchDims(lhs_dims, rhs_dims));
  TT_ASSIGN_OR_RETURN(lhs, BroadcastMatrixBatchDims(lhs, batch_dims));
  TT_ASSIGN_OR_RETURN(rhs, BroadcastMatrixBatchDims(rhs, batch_dims));
  const int64_t batch_rank = batch_dims.size();
  const Dimensions batch_indices = MakeIotaDims(batch_rank);
  const int64_t bcast_lhs_contract =
      GetLhsContractingDim(batch_rank + 2, options.transpose_lhs);
  const int64_t bcast_rhs_contract =
      GetRhsContractingDim(batch_rank + 2, options.transpose_rhs);
  return BuildTypedDotGeneral(lhs, rhs, batch_indices, batch_indices,
                              {bcast_lhs_contract}, {bcast_rhs_contract},
                              precision, options.preferred_element_type,
                              options.algorithm);
}

}  // namespace

absl::StatusOr<mlir::MlirOp> BuildMatmulShlo(
    mlir::MlirOp lhs, mlir::MlirOp rhs, const MatmulPrecisionPair precision,
    const MatmulShloOptions& options) {
  const mlir::RankedTensorType init_lhs_type = GetTensorTypeOrDie(lhs);
  const mlir::RankedTensorType init_rhs_type = GetTensorTypeOrDie(rhs);
  const int64_t lhs_rank = init_lhs_type.getRank();
  const int64_t rhs_rank = init_rhs_type.getRank();
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Covered by matmul_test.
      lhs_rank >= 1 && rhs_rank >= 1, error::kInvalidArgument)
      << "both arguments to matmul need to be at least 1D, but they are "
      << lhs_rank << "D and " << rhs_rank << "D";

  TT_RETURN_IF_ERROR(ValidateDotTypesAndAlgorithm(
      init_lhs_type.getElementType(), init_rhs_type.getElementType(), precision,
      options.preferred_element_type, options.algorithm));

  const stablehlo::Dimensions init_lhs_dims = GetDimensions(lhs);
  const stablehlo::Dimensions init_rhs_dims = GetDimensions(rhs);
  const int64_t lhs_contract =
      GetLhsContractingDim(lhs_rank, options.transpose_lhs);
  const int64_t rhs_contract =
      GetRhsContractingDim(rhs_rank, options.transpose_rhs);
  TT_RETURN_IF_ERROR(ValidateContractingDims(init_lhs_dims[lhs_contract],
                                             init_rhs_dims[rhs_contract]));

  const Dimensions lhs_static_shape = GetStaticShape(init_lhs_dims);
  const Dimensions rhs_static_shape = GetStaticShape(init_rhs_dims);
  if (llvm::is_contained(lhs_static_shape, 0) ||
      llvm::is_contained(rhs_static_shape, 0)) {
    return EmitZeroElementMatmul(lhs, rhs, init_lhs_dims, init_rhs_dims,
                                 options);
  }

  TT_ASSIGN_OR_RETURN(lhs, MaybeConjugateOperand(lhs, options.conjugate_lhs));
  TT_ASSIGN_OR_RETURN(rhs, MaybeConjugateOperand(rhs, options.conjugate_rhs));

  const mlir::RankedTensorType lhs_type = GetTensorTypeOrDie(lhs);
  const mlir::RankedTensorType rhs_type = GetTensorTypeOrDie(rhs);
  const bool has_dynamic_dims =
      lhs_type.getNumDynamicDims() > 0 || rhs_type.getNumDynamicDims() > 0;
  // Route 3D+ `complex<f64>` through the explicit broadcast path to avoid
  // emitting `stablehlo.reshape` / `stablehlo.transpose` on `complex<f64>`
  // tensors, which can trigger XLA:TPU `TpuLayoutAssignment` `X128Combine`
  // layout-copy bugs before `ComplexRewriter`.
  const bool has_complex_f64 = IsComplexF64(lhs_type.getElementType()) ||
                               IsComplexF64(rhs_type.getElementType());
  const bool use_broadcast_batched_path = has_dynamic_dims || has_complex_f64;

  if (CanFoldLhsTo2D(lhs_type.getShape(), rhs_rank, use_broadcast_batched_path,
                     options)) {
    return EmitFoldedLhsMatmul(lhs, rhs, options, precision);
  }
  if (lhs_rank == 1 || rhs_rank == 1 || rhs_rank == 2) {
    return BuildTypedDotGeneral(
        lhs, rhs, /*lhs_batching=*/{}, /*rhs_batching=*/{}, {lhs_contract},
        {rhs_contract}, precision, options.preferred_element_type,
        options.algorithm);
  }
  if (!use_broadcast_batched_path) {
    return EmitStaticBatchedMatmul(lhs, rhs, options, precision);
  }
  return EmitBroadcastBatchedMatmul(lhs, rhs, GetDimensions(lhs),
                                    GetDimensions(rhs), options, precision);
}

}  // namespace torch_tpu
