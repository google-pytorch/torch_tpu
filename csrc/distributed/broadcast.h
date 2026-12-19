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

#ifndef TORCH_TPU_CSRC_DISTRIBUTED_BROADCAST_H_
#define TORCH_TPU_CSRC_DISTRIBUTED_BROADCAST_H_

#include <cstdint>

#include "absl/status/statusor.h"
#include "csrc/distributed/types.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"

namespace torch_tpu {

// Lowers broadcast SPMD-symmetrically via `stablehlo.all_gather` on dim 0
// followed by selecting `root_rank`'s slice.
absl::StatusOr<mlir::MlirOp> BuildDistributedBroadcastShlo(
    mlir::MlirOp input, int64_t root_rank,
    const DeviceGroupList& device_groups);

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_DISTRIBUTED_BROADCAST_H_
