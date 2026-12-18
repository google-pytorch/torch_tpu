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

#ifndef TORCH_TPU_CSRC_COMMON_COMPILATION_CACHE_UTILS_H_
#define TORCH_TPU_CSRC_COMMON_COMPILATION_CACHE_UTILS_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/compilation.h"
#include "csrc/common/fingerprint_utils.h"
#include "xla/pjrt/pjrt_abi_version.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_device_dimensions.h"
#include "xla/pjrt/pjrt_executable.h"

namespace torch_tpu {

// The tier of the cache where an executable comes from.
enum class CacheTier {
  kUnknown,
  kTier1,
  kTier2,
  kTier3,
};

// Formats a cache tier as a human-readable string.
std::ostream& operator<<(std::ostream& os, CacheTier tier);
template <typename Sink>
void AbslStringify(Sink& sink, const CacheTier tier) {
  absl::Format(&sink, "%s", absl::FormatStreamed(tier));
}

// Prefix preceding the runtime ABI fingerprint line in strings produced by
// `FormatPjRtVersion`.
inline constexpr std::string_view kPjRtAbiFingerprintPrefix =
    "\nRuntime ABI fingerprint: ";

// Sentinel value written after `kPjRtAbiFingerprintPrefix` when a PJRT plugin
// does not expose a runtime ABI version.
inline constexpr std::string_view kPjRtAbiFingerprintUnavailable =
    "unavailable";

// Formats a PjRt version string from platform version, C API major/minor
// version, and runtime ABI version (treating `kUnimplemented` as
// `kPjRtAbiFingerprintUnavailable`).
absl::StatusOr<std::string> FormatPjRtVersion(
    std::string_view platform_version, int c_api_major_version,
    int c_api_minor_version,
    const absl::StatusOr<std::unique_ptr<xla::PjRtRuntimeAbiVersion>>&
        abi_version);

// Returns a string that identifies the PjRt runtime behind `client`: its
// platform version, C API version, and runtime ABI version if it reports one.
absl::StatusOr<std::string> GetPjRtVersion(const xla::PjRtClient& client);

// Returns the TorchTPU binary format/behavior version integer.
[[nodiscard]] int GetTorchTpuBinaryVersion();

// Returns the fingerprint of the TorchTPU binary version. The intent is to
// detect potential change in TorchTPU's behavior: whenever this changes, we
// invalidate the tier-2 and tier-3 caches to be safe.
//
// This function is memoized so that it's cheap to call this multiple times.
[[nodiscard]] FingerprintType GetTorchTpuBinaryFingerprint();

// Creates the directory recursively as needed, and sets the permissions to
// 0777 (rwxrwxrwx).
absl::Status EnsureDirExistsRecursively(const std::string& path);

// Loads a serialized executable read from the given cache, at
// `subslice_origin` with `subslice_bounds` (see GetSubslicePlacement), or with
// no computation origin if nullopt.
absl::StatusOr<SharedLoadedExecutableWithMetadata> LoadSerializedExecutable(
    CacheTier tier, const CompilationCacheKey& key, std::string_view data,
    const std::optional<xla::PjRtDeviceDimensions>& subslice_origin,
    const std::optional<xla::PjRtDeviceDimensions>& subslice_bounds,
    const std::optional<std::vector<int64_t>>&  // INT_VEC_OK
        resolved_device_assignment = std::nullopt);

// Writes serialized bytes to the given tier-2 or tier-3 cache file. This is
// best effort.
//
// Calling this concurrently with the same path is safe (i.e. won't produce a
// corrupted file) - the function first writes to a unique temp file in the same
// directory, and then atomically renames it to the final cache file path.
absl::Status AtomicWriteToCacheFile(const std::string& cache_entry_path,
                                    std::string_view serialized_data);

// Writes a compiled executable to the given tier-2 or tier-3 cache file. This
// is best effort.
//
// Calling this concurrently with the same key is safe (i.e. won't produce a
// corrupted file) - the function first writes to a unique temp file in the same
// directory, and then atomically renames it to the final cache file path.
absl::Status AtomicWriteToCacheFile(
    const std::string& cache_entry_path,
    const SharedLoadedExecutableWithMetadata& executable);

// Returns the root directory of the tier-3 compilation cache, as set by the
// TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT environment variable.
//
// This function is memoized so that it's cheap to call this multiple times.
[[nodiscard]] const std::string& GetTier3CacheRootDir();

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_COMMON_COMPILATION_CACHE_UTILS_H_
