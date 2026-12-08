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

#ifndef TORCH_TPU_CSRC_OPS_EMBEDDING_EMBEDDING_H_
#define TORCH_TPU_CSRC_OPS_EMBEDDING_EMBEDDING_H_

#include <array>
#include <cstdint>
#include <optional>

#include "ATen/core/ATen_fwd.h"
#include "absl/status/statusor.h"
#include "csrc/ops/op_builder_utils.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"

namespace torch_tpu {

enum class EmbeddingBagMode { kSum = 0, kMean = 1, kMax = 2 };

absl::StatusOr<mlir::MlirOp> BuildEmbeddingShlo(mlir::MlirOp weight,
                                                mlir::MlirOp indices);

absl::StatusOr<MlirOpResults<4>> BuildEmbeddingBagShlo(
    mlir::MlirOp weight, mlir::MlirOp indices, mlir::MlirOp offsets,
    bool scale_grad_by_freq, int64_t mode, bool sparse,
    std::optional<mlir::MlirOp> per_sample_weights, bool include_last_offset,
    int64_t padding_idx);

absl::StatusOr<mlir::MlirOp> BuildEmbeddingBagDenseBackwardShlo(
    mlir::MlirOp grad, mlir::MlirOp indices, mlir::MlirOp offset2bag,
    mlir::MlirOp bag_size, mlir::MlirOp max_indices, int64_t num_weights,
    bool scale_grad_by_freq, int64_t mode,
    std::optional<mlir::MlirOp> per_sample_weights, int64_t padding_idx);

absl::StatusOr<mlir::MlirOp> BuildEmbeddingBagPerSampleWeightsBackwardShlo(
    mlir::MlirOp grad, mlir::MlirOp weight, mlir::MlirOp indices,
    mlir::MlirOp offsets, mlir::MlirOp offset2bag, int64_t padding_idx);

absl::StatusOr<mlir::MlirOp> BuildEmbeddingBagSparseBackwardIndexGradShlo(
    mlir::MlirOp grad, mlir::MlirOp indices, mlir::MlirOp offsets,
    mlir::MlirOp offset2bag, mlir::MlirOp bag_size, int64_t mode,
    std::optional<mlir::MlirOp> per_sample_weights, int64_t padding_idx);

absl::StatusOr<mlir::MlirOp> BuildEmbeddingDenseBackwardShlo(
    mlir::MlirOp grad_output, mlir::MlirOp indices, at::SymInt num_weights,
    at::SymInt padding_idx, bool scale_grad_by_freq);

absl::StatusOr<std::array<mlir::MlirOp, 2>>
BuildEmbeddingSparseBackwardNoPadShlo(mlir::MlirOp grad_output,
                                      mlir::MlirOp indices);

absl::StatusOr<std::array<mlir::MlirOp, 3>> BuildEmbeddingSparseBackwardPadShlo(
    mlir::MlirOp grad_output, mlir::MlirOp indices, int64_t padding_idx);

// Lowers embedding_renorm_ to wrapped gather, norm scaling, and scatter into
// `weight`.
absl::StatusOr<mlir::MlirOp> BuildEmbeddingRenormShlo(mlir::MlirOp weight,
                                                      mlir::MlirOp indices,
                                                      double max_norm,
                                                      double norm_type);

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_OPS_EMBEDDING_EMBEDDING_H_
