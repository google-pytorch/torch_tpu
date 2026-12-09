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

#ifndef TORCH_TPU_CSRC_COMMON_TIER2_COMPILATION_CACHE_H_
#define TORCH_TPU_CSRC_COMMON_TIER2_COMPILATION_CACHE_H_

#include <optional>
#include <string>
#include <string_view>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/compilation.h"
#include "csrc/common/unique_file_descriptor.h"
#include "xla/pjrt/pjrt_device_dimensions.h"
#include "xla/pjrt/pjrt_executable.h"

namespace torch_tpu {

// Returns true if the tier-2 compilation cache is enabled for this process.
[[nodiscard]] bool UsesTier2CompilationCache();

// Returns the name of the tier-2 compilation cache as set by the
// TORCH_TPU_TIER2_COMPILATION_CACHE environment variable.
//
// This function is memoized so that it's cheap to call this multiple times.
[[nodiscard]] const std::string& GetTier2CacheName();

// Returns the path to the tier-2 compilation cache directory for this process.
// Precondition: `UsesTier2CompilationCache()` is true.
[[nodiscard]] const std::string& GetTier2CompilationCachePath();

// Statistics for a tier-2 cache entry.
struct Tier2CacheEntryStats {
  // When the entry's cache file was last read.
  absl::Time last_read = absl::Now();

  // These two fields are set only when the entry is read from the tier-2 cache
  // by this process. Otherwise they are zero.
  //
  // How long it took to wait for the lock before the read started.
  absl::Duration pre_read_duration;
  // How long it took to read the entry, deserialize it, and load it into a
  // PjRtLoadedExecutable.
  absl::Duration read_duration;

  // These two fields are set only when the entry is compiled and written to the
  // tier-2 cache by this process. Otherwise they are zero.
  //
  // How long it took to wait for the lock before the compilation started.
  absl::Duration pre_compile_duration;
  // How long it took to serialize and write the executable to the tier-2 cache.
  absl::Duration write_duration;
};

// Fetches a compiled executable from the tier-2 cache, where `request_start`
// is when the request for getting the executable from the tier-2 cache was
// made. Populates the output parameter `stats` with the cache entry
// statistics.
//
// `subslice_origin` is passed when loading (see GetSubsliceOrigin); nullopt
// loads with no computation origin.
absl::StatusOr<SharedLoadedExecutableWithMetadata> GetFromTier2Cache(
    const CompilationCacheKey& key, absl::Time request_start,
    Tier2CacheEntryStats& stats,
    const std::optional<xla::PjRtDeviceDimensions>& subslice_origin =
        std::nullopt);

// Returns the path to the tier-2 cache file for the given key.
[[nodiscard]] std::string GetTier2CacheEntryPath(
    const CompilationCacheKey& key);

namespace internal {

// Creates `path` with mode 0700 if absent and verifies it is a real directory
// owned by the effective UID and not group/world writable.
[[nodiscard]] bool EnsureSecureTier2CacheDirForTesting(const std::string& path);

// Ensures the configured tier-2 cache directory hierarchy exists with mode
// 0700 and passes ownership and permission checks.
[[nodiscard]] bool EnsureTier2CacheDirExistsForTesting();

// Returns true iff `name` is a valid single path component for a tier-2 cache.
[[nodiscard]] bool IsValidTier2CacheNameForTesting(std::string_view name);

}  // namespace internal

// RAII class for locking and unlocking a tier-2 cache entry.
class Tier2CacheEntryLock {
 public:
  // Acquires the lock for the given key. This is a blocking call.
  explicit Tier2CacheEntryLock(const CompilationCacheKey& key);

  // Releases the lock for the key specified in the constructor.
  ~Tier2CacheEntryLock();

  // Not copyable or movable.
  Tier2CacheEntryLock(const Tier2CacheEntryLock&) = delete;
  Tier2CacheEntryLock& operator=(const Tier2CacheEntryLock&) = delete;
  Tier2CacheEntryLock(Tier2CacheEntryLock&&) = delete;
  Tier2CacheEntryLock& operator=(Tier2CacheEntryLock&&) = delete;

  // Returns true iff the directory and lock file passed trust checks and the
  // exclusive flock is currently held.
  [[nodiscard]] bool is_locked() const { return lock_fd_.valid(); }

  // Releases the lock for the key specified in the constructor.
  void Release();

 private:
  const CompilationCacheKey key_;
  UniqueFileDescriptor lock_fd_;  // Descriptor of the lock file.
};

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_COMMON_TIER2_COMPILATION_CACHE_H_
