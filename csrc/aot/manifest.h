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

#ifndef TORCH_TPU_CSRC_AOT_MANIFEST_H_
#define TORCH_TPU_CSRC_AOT_MANIFEST_H_

#include <cstdint>
#include <string_view>
#include <utility>

#include "absl/status/statusor.h"
#include "csrc/common/compilation_cache_utils.h"

namespace torch_tpu {

// Current `schema_version` of `tpu_manifest.json`. Packaged executables require
// an exact runtime match, so older manifest schemas are not supported; bump
// this on breaking manifest layout or semantic changes.
inline constexpr int64_t kAotManifestSchemaVersion = 1;

// The `tpu_manifest.json` file of a package.
struct TpuAotManifest {
  TpuAotManifest() = delete;
  explicit TpuAotManifest(RuntimeInfo runtime_info)
      : runtime_info(std::move(runtime_info)) {}

  // The properties of the runtime that compiled the package.
  RuntimeInfo runtime_info;
};

// Parses `json`, the text of a package's `tpu_manifest.json`.
absl::StatusOr<TpuAotManifest> ParseManifest(std::string_view json);

// Validates `json`, the text of the `tpu_manifest.json` file of a package,
// whose "runtime_info" must match the current runtime.
void ValidateManifest(std::string_view json);

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_AOT_MANIFEST_H_
