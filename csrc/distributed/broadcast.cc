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

#include "csrc/distributed/broadcast.h"

#include <cstdint>

#include "absl/status/statusor.h"
#include "csrc/common/error_utils.h"
#include "csrc/distributed/allgather.h"
#include "csrc/distributed/types.h"
#include "csrc/ops/op_builder_utils.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"

namespace torch_tpu {

absl::StatusOr<mlir::MlirOp> BuildDistributedBroadcastShlo(
    mlir::MlirOp input, const int64_t root_rank,
    const DeviceGroupList& device_groups) {
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=ProcessGroupTpu always populates
                 // non-empty replica_groups_.
      !device_groups.empty() && !device_groups[0].empty(), error::kInternal)
      << "expected non-empty device_groups for broadcast";
  const int64_t group_size = static_cast<int64_t>(device_groups[0].size());
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Validated by
                 // ProcessGroupTpu::broadcast.
      root_rank >= 0 && root_rank < group_size, error::kInternal)
      << "expected root_rank in [0, " << group_size << "), got " << root_rank;

  const mlir::RankedTensorType input_type = GetTensorTypeOrDie(input);
  TT_RET_CHECK(input_type.hasStaticShape(), error::kInvalidArgument)
      << "expected static tensor shape for broadcast, got dynamic shape";
  if (input_type.getNumElements() == 0) {
    return input;
  }
  const bool is_scalar = input_type.getRank() == 0;

  // Lower broadcast SPMD-symmetrically via `stablehlo.all_gather` on dim 0 +
  // static slice of `root_rank`'s slot. Using `all_gather` avoids non-manual
  // `partition_id` and side-effecting `collective_broadcast` ops rejected by
  // XLA SPMD partitioning, while supporting every dtype cleanly.
  // Fence `input` so XLA's AlgebraicSimplifier does not constant-fold
  // `all_gather` on non-root ranks that pass uniform constants such as
  // `torch.empty()` or `torch.zeros()`.
  input = mlir::stablehlo::OptimizationBarrier(input.getBuilder(), {input})[0];
  TT_ASSIGN_OR_RETURN(const mlir::SmallVector<mlir::MlirOp> gathered,
                      BuildDistributedAllGatherShlo(input, device_groups,
                                                    AllGatherOutputMode::kList,
                                                    /*gather_dim=*/0));
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=BuildDistributedAllGatherShlo with
                 // kList returns one slice per rank in the group.
      static_cast<int64_t>(gathered.size()) == group_size, error::kInternal)
      << "expected " << group_size << " gathered slices for broadcast, got "
      << gathered.size();

  mlir::MlirOp result = gathered[root_rank];
  if (is_scalar) {
    return mlir::stablehlo::Reshape(result, {});
  }
  return result;
}

}  // namespace torch_tpu
