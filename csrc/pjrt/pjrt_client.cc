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

#include "csrc/pjrt/pjrt_client.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/statusor.h"
#include "csrc/common/error_utils.h"
#include "xla/pjrt/c_api_client/pjrt_c_api_client.h"
#include "xla/pjrt/pjrt_client.h"

namespace torch_tpu {

absl::StatusOr<absl_nonnull std::unique_ptr<xla::PjRtClient>> GetPjRtClient(
    const std::string& device_type, int64_t tpu_premapped_buffer_size,
    std::optional<int64_t> tpu_max_inflight_computations) {
  if (device_type == "tpu") {
    absl::flat_hash_map<std::string, xla::PjRtValueType> create_options = {
        {"premapped_buffer_size", tpu_premapped_buffer_size}};
    if (tpu_max_inflight_computations.has_value()) {
      create_options["max_inflight_computations"] =
          *tpu_max_inflight_computations;
    }
    return AdaptXlaError(xla::GetCApiClient("tpu", create_options),
                         /*context=*/"failed to retrieve the PjRt client");
  }
  return TT_ERROR(error::kInvalidArgument)
         << "unable to get PJRT client for unsupported device type: "
         << device_type;
}

}  // namespace torch_tpu
