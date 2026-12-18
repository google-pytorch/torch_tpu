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

#ifndef TORCH_TPU_CSRC_OPS_GATHER_GATHER_H_
#define TORCH_TPU_CSRC_OPS_GATHER_GATHER_H_

#include <cstdint>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"

namespace torch_tpu {

// Returns error::kPythonNotImplementedError when `sparse_grad` is true.
absl::Status ValidateGatherSparseGrad(bool sparse_grad);

absl::Status ValidateGatherInputs(absl::Span<const int64_t> self, int64_t dim,
                                  absl::Span<const int64_t> index,
                                  bool sparse_grad);

absl::StatusOr<mlir::MlirOp> BuildGatherShlo(
    mlir::MlirOp self, int64_t dim, mlir::MlirOp index, bool sparse_grad,
    mlir::ElementType computation_element_type);

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_OPS_GATHER_GATHER_H_
