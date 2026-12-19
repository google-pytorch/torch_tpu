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

#ifndef TORCH_TPU_CSRC_DISTRIBUTED_ALLTOALL_H_
#define TORCH_TPU_CSRC_DISTRIBUTED_ALLTOALL_H_

#include <cstdint>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/common/cache_key.h"
#include "csrc/distributed/types.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"

namespace torch_tpu {

struct RaggedAllToAllOffsets {
  std::vector<int32_t> input_offsets;
  std::vector<int32_t> send_sizes;
  std::vector<int32_t> output_offsets;
  std::vector<int32_t> recv_sizes;
  // Greatest common divisor of all ranks' split sizes and dim-0 capacities.
  // Every replica computes the same value so all ranks make the same 1D
  // tile-factoring decision.
  int64_t group_split_gcd = 0;
};

// Populates kernel cache parameter keys for uneven `all_to_all_single`.
absl::Status SetRaggedAllToAllParamKeys(OpParamCacheKeys& param_keys,
                                        const RaggedAllToAllOffsets& offsets);

absl::StatusOr<mlir::MlirOp> BuildDistributedAllToAllBaseShlo(
    mlir::MlirOp input, const DeviceGroupList& device_groups);

// Builds StableHLO ops for `all_to_all_single` with uneven split sizes.
//
// Emits `offsets` vectors as compile-time `stablehlo.constant` tensors. When
// `input` and `output` are 1D tensors with a tile-factorable dtype and
// `offsets.group_split_gcd` aligns to a TPU tile, reshapes `[N]` to
// `[N / 1024, 8, 128]` and scales metadata by 1024 so the XLA:TPU backend
// avoids rank-1 lane padding.
absl::StatusOr<mlir::MlirOp> BuildDistributedAllToAllBaseUnevenSplitsShlo(
    mlir::MlirOp input, mlir::MlirOp output,
    const RaggedAllToAllOffsets& offsets, const DeviceGroupList& device_groups);

absl::StatusOr<mlir::SmallVector<mlir::MlirOp>> BuildDistributedAllToAllShlo(
    absl::Span<mlir::MlirOp> inputs, const DeviceGroupList& device_groups);

// Concatenates non-empty input tensors along dimension 0, or emits a zero-sized
// tensor of shape `total_input_shape` if `inputs` is empty.
absl::StatusOr<mlir::MlirOp> ConcatenateTensorsAlongDim0(
    absl::Span<mlir::MlirOp> inputs, mlir::ElementType output_dtype,
    absl::Span<const int64_t> total_input_shape, mlir::MlirBuilder& builder);

// Slices a concatenated tensor along dimension 0 into individual tensors
// matching `split_sizes`.
mlir::SmallVector<mlir::MlirOp> SliceTensorsAlongDim0(
    mlir::MlirOp tensor, absl::Span<const int32_t> split_sizes);

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_DISTRIBUTED_ALLTOALL_H_
