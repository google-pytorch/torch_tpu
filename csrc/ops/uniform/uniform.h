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

#ifndef TORCH_TPU_CSRC_OPS_UNIFORM_UNIFORM_H_
#define TORCH_TPU_CSRC_OPS_UNIFORM_UNIFORM_H_

#include <cstdint>
#include <optional>

#include "absl/status/statusor.h"
#include "csrc/ops/op_builder_utils.h"
#include "llvm/ADT/ArrayRef.h"
#include "mlir/IR/BuiltinTypes.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"

namespace torch_tpu {

// Returns the number of random bits per element consumed by `BuildUniformShlo`
// for `output_dtype` (32 bits for `f16`/`bf16`/`f32`, 64 bits for `f64`).
absl::StatusOr<int64_t> UniformRngBitWidth(mlir::ElementType output_dtype);

// Uses the Philox algorithm and `rng_input_state` to generate random unsigned
// integers (`ui32` for `f16`/`bf16`/`f32`, `ui64` for `f64`) and convert them
// to uniformly distributed random numbers in `[from, to)` of the desired type
// and shape.
absl::StatusOr<MlirOpResults<1>> BuildUniformShlo(mlir::MlirOp rng_input_state,
                                                  double from, double to,
                                                  llvm::ArrayRef<int64_t> sizes,
                                                  mlir::ElementType mlir_type);

absl::StatusOr<MlirOpResults<1>> BuildUniformShlo(
    mlir::MlirOp rng_input_state, double from, double to,
    mlir::RankedTensorType output_tensor_type,
    std::optional<mlir::MlirOp> shape_reference = std::nullopt);

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_OPS_UNIFORM_UNIFORM_H_
