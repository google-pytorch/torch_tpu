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

#ifndef TORCH_TPU_CSRC_DISTRIBUTED_SLICEBUILDER_DISCOVERY_H_
#define TORCH_TPU_CSRC_DISTRIBUTED_SLICEBUILDER_DISCOVERY_H_

#include <optional>
#include <string>
#include <string_view>

#include "absl/base/attributes.h"
#include "absl/status/statusor.h"

namespace torch_tpu {

struct DistributedWorkerConfiguration {
  int rank;
  int local_rank;
  int world_size;
  std::string sb_addrs;
  // This is also contained in `sb_addrs` (at index
  // `slice_rank.value_or(rank % len(sb_addrs))`), kept here for convenience.
  std::string sb_port;
  std::string topology;
  // Explicit zero-based index into `sb_addrs` from TORCH_TPU_SLICE_RANK, if
  // set.
  std::optional<int> slice_rank;
};

// Extracts the port from `<host>:<port>` or `[<ipv6>]:<port>`, or returns
// std::nullopt if `addr` does not match either format. The returned
// `std::string_view` points into `addr`.
[[nodiscard]] std::optional<std::string_view> ParseAddressPort(
    std::string_view addr ABSL_ATTRIBUTE_LIFETIME_BOUND);

absl::StatusOr<DistributedWorkerConfiguration>
GetDistributedWorkerConfiguration();

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_DISTRIBUTED_SLICEBUILDER_DISCOVERY_H_
