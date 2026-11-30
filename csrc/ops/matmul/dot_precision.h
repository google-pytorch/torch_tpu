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

// ANY_OP_IMPL_FILENAME_OK=Shared matmul StableHLO builder library, not an ATen
// kernel.

#ifndef TORCH_TPU_CSRC_OPS_MATMUL_DOT_PRECISION_H_
#define TORCH_TPU_CSRC_OPS_MATMUL_DOT_PRECISION_H_

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/MLIRContext.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace torch_tpu {

// Holds the per-operand precision configuration `(lhs, rhs)` for
// `stablehlo.dot_general`. Constructible from a single
// `mlir::stablehlo::Precision` (setting both `lhs` and `rhs` identically) or
// from `{lhs_precision, rhs_precision}` for asymmetric contractions (such as
// one-hot indicator rewrites where data requires `HIGHEST` while the 0.0/1.0
// indicator matrix is exact at `DEFAULT`).
struct MatmulPrecisionPair {
  mlir::stablehlo::Precision lhs =
      mlir::stablehlo::Precision::DEFAULT;  // EXPLICIT_PRECISION_OK=default
  mlir::stablehlo::Precision rhs =
      mlir::stablehlo::Precision::DEFAULT;  // EXPLICIT_PRECISION_OK=default

  constexpr MatmulPrecisionPair() = default;
  // NOLINTNEXTLINE(google-explicit-constructor)
  constexpr MatmulPrecisionPair(mlir::stablehlo::Precision precision)
      : lhs(precision), rhs(precision) {}
  constexpr MatmulPrecisionPair(mlir::stablehlo::Precision lhs_precision,
                                mlir::stablehlo::Precision rhs_precision)
      : lhs(lhs_precision), rhs(rhs_precision) {}

  friend constexpr bool operator==(const MatmulPrecisionPair&,
                                   const MatmulPrecisionPair&) = default;
};

// Creates a 2-element `PrecisionConfigAttr` (`{precision.lhs, precision.rhs}`)
// for `stablehlo.dot_general`.
[[nodiscard]] mlir::ArrayAttr MakeDotPrecisionConfig(
    mlir::MLIRContext& ctx, MatmulPrecisionPair precision);

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_OPS_MATMUL_DOT_PRECISION_H_
