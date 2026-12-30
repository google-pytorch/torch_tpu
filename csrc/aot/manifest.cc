/* Copyright 2026 Google LLC

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "csrc/aot/manifest.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "csrc/common/compilation_cache_utils.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/macro_utils.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/JSON.h"

namespace torch_tpu {
namespace {

absl::Status InvalidManifestError(const std::string_view detail) {
  return TT_ERROR(error::kInvalidArgument)
         << "failed to parse package manifest: " << detail;
}

absl::StatusOr<int64_t> GetRequiredInteger(const llvm::json::Object& object,
                                           const std::string_view field) {
  const std::optional<int64_t> value = object.getInteger(field);
  if (!value.has_value()) {
    return InvalidManifestError(
        absl::StrCat("missing or non-integer field '", field, "'"));
  }
  return *value;
}

absl::StatusOr<std::string> GetRequiredString(const llvm::json::Object& object,
                                              const std::string_view field) {
  const std::optional<llvm::StringRef> value = object.getString(field);
  if (!value.has_value()) {
    return InvalidManifestError(
        absl::StrCat("missing or non-string field '", field, "'"));
  }
  return value->str();
}

absl::StatusOr<RuntimeInfo> ParseRuntimeInfo(
    const llvm::json::Object& runtime_info) {
  RuntimeInfo info;
  TT_ASSIGN_OR_RETURN(
      info.torchtpu_binary_version,
      GetRequiredInteger(runtime_info, "torchtpu_binary_version"));
  TT_ASSIGN_OR_RETURN(info.pjrt_version,
                      GetRequiredString(runtime_info, "pjrt_version"));
  TT_ASSIGN_OR_RETURN(info.libtpu_version,
                      GetRequiredString(runtime_info, "libtpu_version"));
  TT_ASSIGN_OR_RETURN(info.xla_flags,
                      GetRequiredString(runtime_info, "xla_flags"));
  TT_ASSIGN_OR_RETURN(info.libtpu_init_args,
                      GetRequiredString(runtime_info, "libtpu_init_args"));
  TT_ASSIGN_OR_RETURN(info.target_device_kind,
                      GetRequiredString(runtime_info, "target_device_kind"));
  TT_ASSIGN_OR_RETURN(info.num_devices,
                      GetRequiredInteger(runtime_info, "num_devices"));
  return info;
}

template <typename T>
void CheckCompatibility(const std::string_view name, const T& packaged,
                        const T& runtime) {
  TT_CHECK_THROW(packaged == runtime, error::kFailedPrecondition)
          .SetIsUserMessage()
      << "the package was compiled for a different runtime: " << name << " is '"
      << packaged << "' in the package and '" << runtime << "' in this runtime";
}

}  // namespace

absl::StatusOr<TpuAotManifest> ParseManifest(const std::string_view json) {
  llvm::Expected<llvm::json::Value> parsed = llvm::json::parse(json);
  if (!parsed) {
    return TT_ERROR(error::kInvalidArgument).SetIsUserMessage()
           << "failed to parse package manifest: "
           << llvm::toString(parsed.takeError());
  }
  const llvm::json::Object* const root = parsed->getAsObject();
  if (root == nullptr) {
    return InvalidManifestError("top-level JSON value must be an object");
  }
  TT_ASSIGN_OR_RETURN(const int64_t schema_version,
                      GetRequiredInteger(*root, "schema_version"));
  if (schema_version != kAotManifestSchemaVersion) {
    return InvalidManifestError(absl::StrCat("expected schema_version ",
                                             kAotManifestSchemaVersion,
                                             ", got ", schema_version));
  }
  TT_ASSIGN_OR_RETURN(std::string model_name,
                      GetRequiredString(*root, "model_name"));
  TT_ASSIGN_OR_RETURN(std::string executable_file,
                      GetRequiredString(*root, "executable_file"));
  const llvm::json::Object* const runtime_info_obj =
      root->getObject("runtime_info");
  if (runtime_info_obj == nullptr) {
    return InvalidManifestError("missing or non-object field 'runtime_info'");
  }
  TT_ASSIGN_OR_RETURN(RuntimeInfo runtime_info,
                      ParseRuntimeInfo(*runtime_info_obj));
  TT_ASSIGN_OR_RETURN(std::string in_spec, GetRequiredString(*root, "in_spec"));
  TT_ASSIGN_OR_RETURN(std::string out_spec,
                      GetRequiredString(*root, "out_spec"));
  return TpuAotManifest(std::move(model_name), std::move(executable_file),
                        std::move(runtime_info), std::move(in_spec),
                        std::move(out_spec));
}

TpuAotManifest LoadAndValidateManifest(const std::string_view json) {
  TT_ASSIGN_OR_THROW(TpuAotManifest manifest, ParseManifest(json));

  const RuntimeInfo& packaged = manifest.runtime_info;
  TT_ASSIGN_OR_THROW(const RuntimeInfo runtime, CollectRuntimeInfo());
  CheckCompatibility("torchtpu_binary_version",
                     packaged.torchtpu_binary_version,
                     runtime.torchtpu_binary_version);
  CheckCompatibility("pjrt_version", packaged.pjrt_version,
                     runtime.pjrt_version);
  CheckCompatibility("libtpu_version", packaged.libtpu_version,
                     runtime.libtpu_version);
  CheckCompatibility("xla_flags", packaged.xla_flags, runtime.xla_flags);
  CheckCompatibility("libtpu_init_args", packaged.libtpu_init_args,
                     runtime.libtpu_init_args);
  CheckCompatibility("target_device_kind", packaged.target_device_kind,
                     runtime.target_device_kind);
  CheckCompatibility("num_devices", packaged.num_devices, runtime.num_devices);
  return manifest;
}

}  // namespace torch_tpu
