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

#ifndef TORCH_TPU_CSRC_AOT_COMPATIBILITY_H_
#define TORCH_TPU_CSRC_AOT_COMPATIBILITY_H_

#include <cstdint>
#include <optional>
#include <string>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "xla/pjrt/pjrt_compiler.h"

namespace torch_tpu::aot {

// Environment and binary fingerprint metadata recorded when compiling an AOT
// executable and verified before loading a serialized PJRT executable.
struct RuntimeCompatibilityInfo {
  int torchtpu_binary_version = 0;
  std::string pjrt_version;
  std::string libtpu_version;
  std::string xla_flags;
  std::string libtpu_init_args;
  std::string target_device_kind;
  int64_t num_devices = 0;
};

// Collects compatibility metadata from the live PjrtBackend client and
// TorchTPU runtime. Reads the frozen pre-expansion `XLA_FLAGS` and
// `LIBTPU_INIT_ARGS` values captured at runtime initialization (matching the
// executable/cache configuration rather than later ambient env mutations, while
// preserving `${RANK}` templates for shared multi-rank packages).
absl::StatusOr<RuntimeCompatibilityInfo> CollectRuntimeCompatibilityInfo();

// Returns whether `topology` is a 4D TensorNode topology representing a single
// logical device (`ProcessBounds()` has 4 dimensions all equal to 1).
[[nodiscard]] bool IsSingleDevice4DTensorNodeTopology(
    const xla::PjRtTopologyDescription& topology);

// Collects compatibility metadata from a deviceless PjRtTopologyDescription
// without initializing PjrtBackend, acquiring TPU hardware, or memoizing
// environment variables.
absl::StatusOr<RuntimeCompatibilityInfo> CollectTopologyCompatibilityInfo(
    const xla::PjRtTopologyDescription& topology);

// Policy for comparing PJRT runtime ABI fingerprints in
// `ValidateCompatibility`.
enum class AbiVersionPolicy {
  kRequireExactMatch,
  kAllowUnavailableExpected,
};

// Validates that `actual` matches `expected` across all security- and
// ABI-relevant fields. Reports all mismatches in a single error status.
// When `rank` is unset, `${RANK}` placeholders in `expected` and `actual`
// `xla_flags` / `libtpu_init_args` are expanded against the unmemoized `RANK`
// environment variable (defaulting to 0).
// Note: when a package uses `recompile_from_stablehlo` fallback after a
// compatibility mismatch, recompilation intentionally adopts the live runtime's
// current effective flags and custom compiler options rather than replaying
// compile-time flags from the manifest.
// Both `expected.pjrt_version` and `actual.pjrt_version` must include a
// non-empty `\nRuntime ABI fingerprint: <value>` line; `"unavailable"` in
// `expected.pjrt_version` is only accepted against a non-empty runtime ABI
// fingerprint when `abi_policy` is
// `AbiVersionPolicy::kAllowUnavailableExpected` (e.g. deviceless compilation
// against a plugin without target ABI support).
absl::Status ValidateCompatibility(
    const RuntimeCompatibilityInfo& expected,
    const RuntimeCompatibilityInfo& actual,
    std::optional<int> rank = std::nullopt,
    AbiVersionPolicy abi_policy = AbiVersionPolicy::kRequireExactMatch);

}  // namespace torch_tpu::aot

#endif  // TORCH_TPU_CSRC_AOT_COMPATIBILITY_H_
