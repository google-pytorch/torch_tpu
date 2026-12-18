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

#ifndef TORCH_TPU_CSRC_OPS_MATMUL_DOT_GENERAL_H_
#define TORCH_TPU_CSRC_OPS_MATMUL_DOT_GENERAL_H_

#include <cstdint>
#include <optional>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/ops/matmul/dot_precision.h"
#include "mlir/IR/Types.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"

namespace torch_tpu {

// Returns true if `element_type` is `complex<f64>`.
[[nodiscard]] bool IsComplexF64(mlir::Type element_type);

// Resolves `preferred_element_type` when either operand element type is
// complex: if `preferred_element_type` is a real float (`F32` or `F64`), maps
// it to the corresponding complex element type (`COMPLEXF32` or `COMPLEXF64`)
// so `stablehlo.dot_general` receives a valid complex result element type.
[[nodiscard]] std::optional<mlir::ElementType> ResolvePreferredDotElementType(
    mlir::Type lhs_elem_type, mlir::Type rhs_elem_type,
    std::optional<mlir::ElementType> preferred_element_type);

// Validates operand element types, `precision`, `preferred_element_type`, and
// optional `DotAlgorithmAttr` consistency before emitting any MLIR ops:
//   - Mixed element types require an explicit `preferred_element_type`.
//   - Mixing 64-bit integer with non-`complex<f64>` complex operands is
//     rejected.
//   - When `algorithm` is set, it must be non-null, `precision` must be
//     `{DEFAULT, DEFAULT}` (StableHLO `dot_general_c21`), and operands cannot
//     require emulated 64-bit integer lowering via `f64` `HIGHEST`.
absl::Status ValidateDotTypesAndAlgorithm(
    mlir::Type lhs_elem, mlir::Type rhs_elem, MatmulPrecisionPair precision,
    std::optional<mlir::ElementType> preferred_element_type = std::nullopt,
    std::optional<mlir::stablehlo::DotAlgorithmAttr> algorithm = std::nullopt);

// Emits a `stablehlo.dot_general` operation over arbitrary batching and
// contracting dimension lists with unified TPU type and shape handling:
//   - Dimension validation & bounded-dynamic reconciliation: Validates batch
//     and contracting dimension lists and reconciles mismatched upper bounds or
//     mixed static/bounded-dynamic dimensions on paired axes (run once before
//     any type-specific decomposition).
//   - Mixed-dtype guard: If `lhs` and `rhs` have different element types (e.g.,
//     FP8 mixed-format contractions), requires an explicit
//     `preferred_element_type`.
//   - `complex<f64>`: Decomposes into 4 real `f64` `dot_general` calls
//     (`ac - bd`, `ad + bc`) and recombines via `stablehlo.complex` to avoid
//     XLA:TPU `C128` `ComplexRewriter` / `TpuBroadcastRewriter` failures.
//   - 64-bit integers (`i64` / `ui64`): Converts operands to `f64`, runs
//     `dot_general` with `Precision::HIGHEST` (preserving 53-bit integer
//     accuracy up to `2^53`), and converts the result back to
//     `preferred_element_type` if specified or the original `lhs` element type
//     (preserving `ui64` unsignedness). Incompatible with `algorithm`.
//   - Bounded-dynamic 0D scalar output (`out_rank == 0`): Unsqueezes `lhs` with
//     a trailing size-1 dimension before `dot_general` and reshapes the 1D
//     result back to `{}` to work around StableHLO `inferDotGeneralOp`
//     retaining non-empty bounds on rank-0 results.
//   - Attaches `PrecisionConfigAttr{precision.lhs, precision.rhs}`, optional
//     `preferred_element_type`, and optional `DotAlgorithmAttr` (`algorithm`).
//     Per StableHLO `dot_general_c21`, `algorithm` requires `DEFAULT` precision
//     on both operands.
absl::StatusOr<mlir::MlirOp> BuildTypedDotGeneral(
    mlir::MlirOp lhs, mlir::MlirOp rhs, absl::Span<const int64_t> lhs_batching,
    absl::Span<const int64_t> rhs_batching,
    absl::Span<const int64_t> lhs_contracting,
    absl::Span<const int64_t> rhs_contracting, MatmulPrecisionPair precision,
    std::optional<mlir::ElementType> preferred_element_type = std::nullopt,
    std::optional<mlir::stablehlo::DotAlgorithmAttr> algorithm = std::nullopt);

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_OPS_MATMUL_DOT_GENERAL_H_
