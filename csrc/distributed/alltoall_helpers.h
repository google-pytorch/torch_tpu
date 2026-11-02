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

#ifndef TORCH_TPU_CSRC_DISTRIBUTED_ALLTOALL_HELPERS_H_
#define TORCH_TPU_CSRC_DISTRIBUTED_ALLTOALL_HELPERS_H_

#include <cstddef>
#include <cstdint>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "c10/util/ArrayRef.h"
#include "csrc/distributed/alltoall.h"
#include "torch/csrc/distributed/c10d/Store.hpp"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {

// Expands an optional PyTorch split list into explicit `int32_t` counts of
// length `group_size`, validating bounds against `int32_t`.
absl::StatusOr<std::vector<int32_t>> BuildAllToAllSplitSizes(
    c10::IntArrayRef split_sizes, int64_t total_dim0, size_t group_size);

// Computes local input offsets, synchronizes peer metadata over `store`,
// validates cross-rank capacities, splits, dtype, and trailing shape, and
// derives remote `output_offsets` and `group_split_gcd`.
//
// Preconditions: `input_sizes` and `output_sizes` are non-empty with equal
// trailing dimensions, `send_sizes.size() == recv_sizes.size()`, `rank` is in
// `[0, send_sizes.size())`, and `store` is non-null when
// `send_sizes.size() > 1`.
absl::StatusOr<RaggedAllToAllOffsets> ComputeRaggedAllToAllOffsets(
    c10d::Store* absl_nullable store, int rank, uint64_t seq,
    absl::Span<const int32_t> send_sizes, absl::Span<const int32_t> recv_sizes,
    c10::IntArrayRef input_sizes, c10::IntArrayRef output_sizes,
    c10::ScalarType scalar_type);

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_DISTRIBUTED_ALLTOALL_HELPERS_H_
