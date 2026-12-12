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

#ifndef TORCH_TPU_CSRC_OPS_MATMUL_DOT_BOUNDS_H_
#define TORCH_TPU_CSRC_OPS_MATMUL_DOT_BOUNDS_H_

#include <cstdint>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/transforms/StablehloBroadcastLowering.h"

namespace torch_tpu {

// Applies dynamic dimension size bounds recorded in `dims` onto `input` via
// `stablehlo.get_dimension_size` / `stablehlo.set_dimension_size`. When a
// source `boundOp` axis has a larger static upper bound than `dims[dim].size`,
// the runtime size is clamped to `dims[dim].size` to maintain StableHLO's
// `0 <= size <= dim_size` invariant. Static and zero-sized dimensions are left
// unchanged. Requires `dims.size() == rank(input)`.
[[nodiscard]] mlir::MlirOp ApplyDimensionBounds(
    mlir::MlirOp input, const mlir::stablehlo::Dimensions& dims);

// Validates `lhs_batching`/`rhs_batching` and `lhs_contracting`/
// `rhs_contracting` indices and reconciles paired bounded-dynamic dimensions
// so both `lhs` and `rhs` agree on upper bounds and dynamic dimension metadata
// for `stablehlo.dot_general`. Requires `&lhs != &rhs`, and all dynamic
// dimensions on `lhs` and `rhs` must be bounded via `TypeExtensionsAttr`.
absl::Status ValidateAndReconcileDotDimensions(
    mlir::MlirOp& lhs, mlir::MlirOp& rhs,
    absl::Span<const int64_t> lhs_batching,
    absl::Span<const int64_t> rhs_batching,
    absl::Span<const int64_t> lhs_contracting,
    absl::Span<const int64_t> rhs_contracting);

// Computes the right-aligned NumPy-broadcasted batch prefix for the leading
// batch dimensions (`[0 .. rank - 3]`) of `lhs_dims` and `rhs_dims`,
// propagating bounded-dynamic dimension metadata. Non-unit (`size > 1`) paired
// dimensions with mismatched static/bounded metadata are assumed equal at
// runtime (or truncated to `min(lhs_bound, rhs_bound)`).
absl::StatusOr<mlir::stablehlo::Dimensions> ComputeBroadcastBatchDims(
    const mlir::stablehlo::Dimensions& lhs_dims,
    const mlir::stablehlo::Dimensions& rhs_dims);

// Broadcasts the leading batch dimensions of a rank >= 2 `matrix` from
// `[orig_batch..., R, C]` to `[batch_dims..., R, C]`, normalizing bounded
// `?<=1` singleton axes to static `1` before calling `BroadcastIfNeeded` when
// broadcast against a non-unit or static-`1` axis, and keeping non-unit axes
// aligned for subsequent `dot_general` reconciliation.
absl::StatusOr<mlir::MlirOp> BroadcastMatrixBatchDims(
    mlir::MlirOp matrix, const mlir::stablehlo::Dimensions& batch_dims);

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_OPS_MATMUL_DOT_BOUNDS_H_
