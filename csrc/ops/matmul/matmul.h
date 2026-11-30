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

#ifndef TORCH_TPU_CSRC_OPS_MATMUL_MATMUL_H_
#define TORCH_TPU_CSRC_OPS_MATMUL_MATMUL_H_

#include <cstdint>
#include <optional>

#include "absl/status/statusor.h"
#include "csrc/ops/matmul/dot_precision.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"

namespace torch_tpu {

// Number of rows in a TPU memory tile (`T(8,128)` / `T(8,128)(2,1)`).
// Collapsing leading `[..., M, K]` dimensions into `[prod(..., M), K]` can be
// a free bitcast only when `M` is a multiple of this constant.
inline constexpr int64_t kTpuSublaneTileRows = 8;

// Controls whether the last two dimensions of a rank >= 2 matrix operand are
// logically transposed before contracting:
//   - `kNone`: For `lhs` of shape `[..., M, K]`, contracts along the last
//     dimension `K` (`rank - 1`). For `rhs` of shape `[..., K, N]`, contracts
//     along the second-to-last dimension `K` (`rank - 2`).
//   - `kTransposeLastTwo`: Swaps the contracting and free matrix dimensions of
//     the operand inside `DotDimensionNumbersAttr` without emitting a separate
//     `stablehlo.transpose` op. For `lhs` of shape `[..., K, M]`, contracts
//     along `rank - 2`; for `rhs` of shape `[..., N, K]`, contracts along
//     `rank - 1`. Ignored for 1D operands.
enum class MatrixTranspose {
  kNone,
  kTransposeLastTwo,
};

// Controls whether physical complex conjugation (`BuildConjPhysicalShlo`) is
// applied to an operand before contracting:
//   - `kNone`: Leave the operand unchanged.
//   - `kConjugate`: Negate the imaginary component of complex operands before
//     contracting (a no-op on real/integer operands).
enum class ConjugateMode {
  kNone,
  kConjugate,
};

// Controls whether `BuildMatmulShlo` collapses `lhs` `[..., M, K]` to 2D
// `[prod(..., M), K]` when `rhs` is 1D or 2D:
//   - `kAuto`: Collapse static non-transposed `lhs` when `rhs` is 1D or
//     non-transposed 2D AND the second-to-last dimension `M` is a multiple of
//     `kTpuSublaneTileRows` (8) so the collapse is a free bitcast on TPU
//     rather than a `T(8,128)` relayout copy.
//   - `kNever`: Preserve `lhs` rank as free dimensions in `dot_general`.
enum class LeadingDimFolding {
  kAuto,
  kNever,
};

// Configuration options for `BuildMatmulShlo`.
//
// `preferred_element_type` is forwarded directly to `stablehlo.dot_general`
// (without pre-casting operands), preserving native hardware mixed-precision
// paths such as `i8 x i8 -> i32`, `bf16 x bf16 -> f32`, and FP8 contractions.
// Callers that require explicit operand casts (e.g., sub-64-bit integer
// promotion to float before contraction) must convert operands explicitly
// before calling `BuildMatmulShlo`.
struct MatmulShloOptions {
  MatrixTranspose transpose_lhs = MatrixTranspose::kNone;
  MatrixTranspose transpose_rhs = MatrixTranspose::kNone;
  ConjugateMode conjugate_lhs = ConjugateMode::kNone;
  ConjugateMode conjugate_rhs = ConjugateMode::kNone;
  LeadingDimFolding leading_dim_folding = LeadingDimFolding::kAuto;
  std::optional<mlir::ElementType> preferred_element_type = std::nullopt;
  std::optional<mlir::stablehlo::DotAlgorithmAttr> algorithm = std::nullopt;
};

// Builds the StableHLO computation for general matrix multiplication
// (`torch.matmul` and derived rank contractions), supporting all 5 PyTorch
// rank combinations (`1D x 1D`, `2D x 2D`, `ND x 1D`, `1D x ND`, `ND x ND`)
// with zero-broadcast static batch coalescing, NumPy batch broadcasting for
// bounded dynamic shapes, zero-sized dimensions, and optional transpose /
// conjugation / preferred accumulation type / dot algorithm via `options`.
absl::StatusOr<mlir::MlirOp> BuildMatmulShlo(
    mlir::MlirOp lhs, mlir::MlirOp rhs, MatmulPrecisionPair precision,
    const MatmulShloOptions& options = {});

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_OPS_MATMUL_MATMUL_H_
