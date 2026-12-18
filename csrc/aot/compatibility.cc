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

#include "csrc/aot/compatibility.h"

#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "csrc/common/compilation_cache_utils.h"
#include "csrc/common/env_vars.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/libtpu_version.h"
#include "csrc/pjrt/pjrt_state.h"
#include "xla/pjrt/pjrt_client.h"

namespace torch_tpu::aot {

absl::StatusOr<RuntimeCompatibilityInfo> CollectRuntimeCompatibilityInfo() {
  PjrtBackend& backend = PjrtBackend::GetInstance();
  TT_ASSIGN_OR_RETURN(xla::PjRtClient* const client, backend.GetClient());
  TT_ASSIGN_OR_RETURN(std::string pjrt_version, GetPjRtVersion(*client));
  TT_ASSIGN_OR_RETURN(const PjRtDeviceAttributes attrs,
                      backend.GetDeviceAttributes());

  TT_ASSIGN_OR_RETURN(const int global_device_count,
                      backend.GetGlobalDeviceCount());

  RuntimeCompatibilityInfo info;
  info.torchtpu_binary_version = GetTorchTpuBinaryVersion();
  info.pjrt_version = std::move(pjrt_version);
  info.libtpu_version = GetLibtpuVersionString().value_or("");
  info.xla_flags = ExpandAndGetXlaFlagsEnvVarOnce().value_or("");
  info.libtpu_init_args = ExpandAndGetLibtpuInitArgsEnvVarOnce().value_or("");
  info.target_device_kind = attrs.device_kind;
  info.num_devices = global_device_count;
  return info;
}

absl::Status ValidateCompatibility(const RuntimeCompatibilityInfo& expected,
                                   const RuntimeCompatibilityInfo& actual) {
  std::vector<std::string> mismatches;
  if (expected.torchtpu_binary_version != actual.torchtpu_binary_version) {
    mismatches.push_back(absl::StrCat(
        "torchtpu_binary_version compiled=", expected.torchtpu_binary_version,
        " runtime=", actual.torchtpu_binary_version));
  }
  if (expected.pjrt_version != actual.pjrt_version) {
    mismatches.push_back(absl::StrCat("pjrt_version compiled='",
                                      expected.pjrt_version, "' runtime='",
                                      actual.pjrt_version, "'"));
  }
  if (!expected.libtpu_version.empty() && !actual.libtpu_version.empty() &&
      expected.libtpu_version != actual.libtpu_version) {
    mismatches.push_back(absl::StrCat("libtpu_version compiled='",
                                      expected.libtpu_version, "' runtime='",
                                      actual.libtpu_version, "'"));
  }
  if (expected.xla_flags != actual.xla_flags) {
    mismatches.push_back(absl::StrCat("xla_flags compiled='",
                                      expected.xla_flags, "' runtime='",
                                      actual.xla_flags, "'"));
  }
  if (expected.libtpu_init_args != actual.libtpu_init_args) {
    mismatches.push_back(absl::StrCat("libtpu_init_args compiled='",
                                      expected.libtpu_init_args, "' runtime='",
                                      actual.libtpu_init_args, "'"));
  }
  if (expected.target_device_kind != actual.target_device_kind) {
    mismatches.push_back(absl::StrCat(
        "target_device_kind compiled='", expected.target_device_kind,
        "' runtime='", actual.target_device_kind, "'"));
  }
  if (expected.num_devices != actual.num_devices) {
    mismatches.push_back(
        absl::StrCat("num_devices compiled=", expected.num_devices,
                     " runtime=", actual.num_devices));
  }

  if (!mismatches.empty()) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Covered by Python AOT tests in 3C.
               error::kFailedPrecondition)
               .SetIsUserMessage()
           << "cannot load AOT package due to runtime compatibility mismatch: "
           << absl::StrJoin(mismatches, "; ");
  }
  return absl::OkStatus();
}

}  // namespace torch_tpu::aot
