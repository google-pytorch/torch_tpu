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
#ifndef TORCH_TPU_CSRC_OPS_LINALG_LU_LINALG_LU_KERNELS_H_
#define TORCH_TPU_CSRC_OPS_LINALG_LU_LINALG_LU_KERNELS_H_

#include <tuple>

#include "ATen/core/ATen_fwd.h"
#include "absl/status/statusor.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"

namespace torch_tpu {

enum class LuPivotTarget {
  kRows,
  kColumns,
};

enum class LuPivotDirection {
  // Applies P by iterating swaps in reverse order (`k = num_pivots - 1 .. 0`).
  kForward,
  // Applies P^T by iterating swaps in forward order (`k = 0 .. num_pivots -
  // 1`).
  kInverse,
};

struct LuPivotOptions {
  LuPivotTarget target = LuPivotTarget::kRows;
  LuPivotDirection direction = LuPivotDirection::kForward;
};

// Applies a batch of 1-indexed LAPACK/PyTorch LU pivot swaps (`pivots` of shape
// `(B..., P)`) to the rows or columns of `input` (of shape `(B..., R, C)`).
// Supports both static and bounded dynamic batch and matrix dimensions by
// operating at the static upper-bound shapes (`MakeStaticAtBounds`), masking
// padding positions beyond the runtime `P` with identity pivots
// (`FillPastRuntimeSizes`), and restoring `input`'s dynamic dimension sizes on
// the result (`RestoreDynamicDimSizes`). Static upper bounds are used instead
// of dynamic lower-level primitives (such as bounded `BuildGatherShlo`) because
// flattening arbitrary bounded batch dimensions into `{num_batches, ...}`,
// running the fixed-shape `stablehlo::While` permutation loop with
// `DynamicSlice`, and gathering whole row/column slices via `stablehlo::Gather`
// all require static tensor shapes, while `BuildGatherShlo` would also require
// broadcasting indices to the full matrix shape.
// Callers must ensure that the runtime `P` is at most the runtime size of the
// pivoted dimension (`R` for rows, `C` for columns). `pivots`'s static upper
// bound may exceed the static upper bound of the pivoted dimension (for example
// when only `pivots` is marked dynamic); any loop steps at or above the
// pivoted dimension's upper bound are masked to no-ops.
absl::StatusOr<mlir::MlirOp> ApplyLuPivots(mlir::MlirOp input,
                                           mlir::MlirOp pivots,
                                           const LuPivotOptions& options);

// Computes LU factorization of a matrix or batch of matrices `A` using
// partial pivoting. Returns a tuple containing:
// - LU: tensor containing L and U factors. L is stored in the strictly lower
// part of the tensor (with implied 1s on the diagonal), and U is stored in the
// upper part, including the main diagonal.
// - pivots: tensor containing pivot indices (1-based indexing).
// - info: tensor containing for each batch, the index (1-based) of the first
// zero of the diagonal (or zero if no zeros are found).
std::tuple<at::Tensor&, at::Tensor&, at::Tensor&> AtenLinalgLuFactorExOut(
    const at::Tensor& a, bool pivot, bool check_errors, at::Tensor& lu,
    at::Tensor& pivots, at::Tensor& info);

// Unpacks LU factorization results into P, L, and U matrices.
// LU_data and LU_pivots are outputs from AtenLinalgLuFactorExOut.
// P is the permutation matrix, L is the lower triangular matrix, and U is the
// upper triangular matrix.
std::tuple<at::Tensor&, at::Tensor&, at::Tensor&> AtenLuUnpackOut(
    const at::Tensor& lu_data, const at::Tensor& lu_pivots, bool unpack_data,
    bool unpack_pivots, at::Tensor& p, at::Tensor& l, at::Tensor& u);

// Solves a system of linear equations given LU factorization of A.
// LU and pivots contain the LU factorization of A, B is the right-hand side.
// left: if true, solve C * X = B, otherwise solve X * C = B, where
// C = A if adjoint == false, and C = A^H if adjoing == true.
at::Tensor& AtenLinalgLuSolveOut(const at::Tensor& lu, const at::Tensor& pivots,
                                 const at::Tensor& b, bool left, bool adjoint,
                                 at::Tensor& out);

// Computes PLU factorization of a matrix or batch of matrices `A`.
// Returns P, L, U matrices. This is a combination of
// AtenLinalgLuFactorExOut and AtenLuUnpackOut.
std::tuple<at::Tensor&, at::Tensor&, at::Tensor&> AtenLinalgLuOut(
    const at::Tensor& a, bool pivot, at::Tensor& p, at::Tensor& l,
    at::Tensor& u);

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_OPS_LINALG_LU_LINALG_LU_KERNELS_H_
