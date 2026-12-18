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

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/attributes.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/str_split.h"
#include "csrc/common/compilation_cache_utils.h"
#include "csrc/common/env_vars.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/libtpu_version.h"
#include "csrc/pjrt/pjrt_state.h"
#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/pjrt_abi_version.h"
#include "xla/pjrt/pjrt_api.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_device_description.h"
#include "xla/pjrt/pjrt_device_dimensions.h"

namespace torch_tpu::aot {
namespace {

struct PjRtVersionParts {
  std::string_view base;
  std::string_view abi_fingerprint;
  bool has_abi_line = false;
};

// Splits `version` into its base string and optional ABI fingerprint line.
// The returned `std::string_view` fields alias `version`, which must outlive
// the result.
PjRtVersionParts SplitPjRtVersion(
    const std::string_view version ABSL_ATTRIBUTE_LIFETIME_BOUND) {
  const size_t pos = version.find(kPjRtAbiFingerprintPrefix);
  if (pos == std::string_view::npos) {
    return {.base = version, .abi_fingerprint = "", .has_abi_line = false};
  }
  return {
      .base = version.substr(0, pos),
      .abi_fingerprint = version.substr(pos + kPjRtAbiFingerprintPrefix.size()),
      .has_abi_line = true,
  };
}

int ReadRankWithoutMemoizing() {
  const std::optional<std::string> raw =
      ReadEnvVarWithoutMemoizing(kRankEnvVar);
  int rank = 0;
  if (raw.has_value() && !raw->empty() && absl::SimpleAtoi(*raw, &rank)) {
    return rank;
  }
  return 0;
}

std::optional<std::string> NormalizeUndefokToken(
    const std::string_view token, const std::string_view stripped_flag_name) {
  std::string_view undefok_prefix;
  if (absl::StartsWith(token, "--undefok=")) {
    undefok_prefix = "--undefok=";
  } else if (absl::StartsWith(token, "-undefok=")) {
    undefok_prefix = "-undefok=";
  } else {
    return std::nullopt;
  }
  const std::string_view items_str = token.substr(undefok_prefix.size());
  std::vector<std::string_view> kept_items;
  for (const std::string_view item :
       absl::StrSplit(items_str, ',', absl::SkipEmpty())) {
    if (item != stripped_flag_name) {
      kept_items.push_back(item);
    }
  }
  if (kept_items.empty()) {
    return "";
  }
  return absl::StrCat("--undefok=", absl::StrJoin(kept_items, ","));
}

// LINT.IfChange(oss_libtpu_init_args)
// Strips the distributed/SliceBuilder default flags that TorchTPU's OSS
// distributed initialization injects into `LIBTPU_INIT_ARGS` at runtime so a
// package compiled offline before distributed init matches live OSS workers.
std::string NormalizeLibtpuInitArgs(const std::string_view raw_args) {
  constexpr std::string_view kEnhancedBarrierFalse =
      "--xla_tpu_use_enhanced_launch_barrier=false";
  constexpr std::string_view kSlicebuilderInsecureTrue =
      "--slicebuilder_use_insecure_grpc=true";
  constexpr std::string_view kSlicebuilderInsecureFlagName =
      "slicebuilder_use_insecure_grpc";

  std::vector<std::string> normalized;
  for (const std::string_view token :
       absl::StrSplit(raw_args, absl::ByAsciiWhitespace(), absl::SkipEmpty())) {
    if (token == kEnhancedBarrierFalse || token == kSlicebuilderInsecureTrue) {
      continue;
    }
    if (std::optional<std::string> undefok =
            NormalizeUndefokToken(token, kSlicebuilderInsecureFlagName);
        undefok.has_value()) {
      if (!undefok->empty()) {
        normalized.push_back(std::move(*undefok));
      }
      continue;
    }
    normalized.emplace_back(token);
  }
  return absl::StrJoin(normalized, " ");
}
// LINT.ThenChange(../../oss/torch_tpu/csrc/common/environment.cc:oss_libtpu_init_args)

bool IsPjRtVersionCompatible(const std::string_view expected,
                             const std::string_view actual,
                             const AbiVersionPolicy abi_policy) {
  const PjRtVersionParts expected_pjrt = SplitPjRtVersion(expected);
  const PjRtVersionParts actual_pjrt = SplitPjRtVersion(actual);
  if (expected_pjrt.base != actual_pjrt.base) {
    return false;
  }
  if (!expected_pjrt.has_abi_line || expected_pjrt.abi_fingerprint.empty() ||
      !actual_pjrt.has_abi_line || actual_pjrt.abi_fingerprint.empty()) {
    return false;
  }
  if (abi_policy == AbiVersionPolicy::kAllowUnavailableExpected &&
      expected_pjrt.abi_fingerprint == kPjRtAbiFingerprintUnavailable) {
    return true;
  }
  return expected_pjrt.abi_fingerprint == actual_pjrt.abi_fingerprint;
}

}  // namespace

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
  // Use the frozen pre-expansion values captured when the live runtime
  // initialized so compatibility reflects the effective executable/cache
  // configuration (not ambient env mutations) and preserves `${RANK}`
  // templates for shared multi-rank packages.
  info.xla_flags = GetPreExpansionXlaFlagsEnvVarOnce().value_or("");
  info.libtpu_init_args =
      GetPreExpansionLibtpuInitArgsEnvVarOnce().value_or("");
  info.target_device_kind = attrs.device_kind;
  info.num_devices = global_device_count;
  return info;
}

bool IsSingleDevice4DTensorNodeTopology(
    const xla::PjRtTopologyDescription& topology) {
  const absl::StatusOr<xla::PjRtDeviceDimensions> process_bounds =
      topology.ProcessBounds();
  return process_bounds.ok() && process_bounds->size() == 4 &&
         absl::c_all_of(*process_bounds,
                        [](const int32_t dim) { return dim == 1; });
}

absl::StatusOr<RuntimeCompatibilityInfo> CollectTopologyCompatibilityInfo(
    const xla::PjRtTopologyDescription& topology) {
  TT_ASSIGN_OR_RETURN(const PJRT_Api* const pjrt_api, pjrt::PjrtApi("tpu"));
  const std::vector<std::unique_ptr<const xla::PjRtDeviceDescription>> devices =
      topology.DeviceDescriptions();
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Valid PJRT topologies always contain
                 // devices; covered in deviceless_compiler_test.cc.
      !devices.empty(), error::kInvalidArgument)
      << "topology description contains no devices";

  absl::StatusOr<std::unique_ptr<xla::PjRtRuntimeAbiVersion>> abi_version =
      absl::UnimplementedError(  // Propagated to FormatPjRtVersion as
                                 // "unavailable" when compiler has no target
                                 // ABI version.
          "target runtime ABI version unavailable");
  if (const absl::StatusOr<xla::PjRtCompiler*> compiler =
          xla::GetPjRtCompiler(topology);
      compiler.ok() && *compiler != nullptr) {
    abi_version = (*compiler)->GetTargetRuntimeAbiVersion();
  }
  TT_ASSIGN_OR_RETURN(
      std::string pjrt_version,
      FormatPjRtVersion(topology.platform_version(),
                        pjrt_api->pjrt_api_version.major_version,
                        pjrt_api->pjrt_api_version.minor_version, abi_version));

  RuntimeCompatibilityInfo info;
  info.torchtpu_binary_version = GetTorchTpuBinaryVersion();
  info.pjrt_version = std::move(pjrt_version);
  info.libtpu_version = GetLibtpuVersionString().value_or("");
  info.xla_flags = ReadXlaFlagsWithoutMemoizing().value_or("");
  info.libtpu_init_args =
      ReadEnvVarWithoutMemoizing(kLibtpuInitArgsEnvVar).value_or("");
  info.target_device_kind = std::string(devices[0]->device_kind());
  info.num_devices = IsSingleDevice4DTensorNodeTopology(topology)
                         ? 1
                         : static_cast<int64_t>(devices.size());
  return info;
}

absl::Status ValidateCompatibility(const RuntimeCompatibilityInfo& expected,
                                   const RuntimeCompatibilityInfo& actual,
                                   const std::optional<int> rank,
                                   const AbiVersionPolicy abi_policy) {
  const int effective_rank =
      rank.has_value() ? *rank : ReadRankWithoutMemoizing();
  std::vector<std::string> mismatches;
  if (expected.torchtpu_binary_version != actual.torchtpu_binary_version) {
    mismatches.push_back(absl::StrCat(
        "torchtpu_binary_version compiled=", expected.torchtpu_binary_version,
        " runtime=", actual.torchtpu_binary_version));
  }
  if (!IsPjRtVersionCompatible(expected.pjrt_version, actual.pjrt_version,
                               abi_policy)) {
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
  if (expected.xla_flags != actual.xla_flags &&
      ExpandRankPlaceholder(expected.xla_flags, effective_rank) !=
          ExpandRankPlaceholder(actual.xla_flags, effective_rank)) {
    mismatches.push_back(absl::StrCat("xla_flags compiled='",
                                      expected.xla_flags, "' runtime='",
                                      actual.xla_flags, "'"));
  }
  const std::string normalized_expected_libtpu_args =
      NormalizeLibtpuInitArgs(expected.libtpu_init_args);
  const std::string normalized_actual_libtpu_args =
      NormalizeLibtpuInitArgs(actual.libtpu_init_args);
  if (normalized_expected_libtpu_args != normalized_actual_libtpu_args &&
      NormalizeLibtpuInitArgs(
          ExpandRankPlaceholder(expected.libtpu_init_args, effective_rank)) !=
          NormalizeLibtpuInitArgs(
              ExpandRankPlaceholder(actual.libtpu_init_args, effective_rank))) {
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
    return TT_ERROR(error::kFailedPrecondition).SetIsUserMessage()
           << "cannot load AOT package due to runtime compatibility mismatch: "
           << absl::StrJoin(mismatches, "; ");
  }
  return absl::OkStatus();
}

}  // namespace torch_tpu::aot
