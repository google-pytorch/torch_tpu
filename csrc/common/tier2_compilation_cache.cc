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

#include "csrc/common/tier2_compilation_cache.h"

#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>

#include "absl/base/no_destructor.h"
#include "absl/log/absl_check.h"
#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/compilation.h"
#include "csrc/common/compilation_cache_utils.h"
#include "csrc/common/env_vars.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/unique_file_descriptor.h"
#include "xla/pjrt/pjrt_device_dimensions.h"

namespace torch_tpu {

constexpr std::string_view kShmRootDir = "/dev/shm";
constexpr std::string_view kTier2CacheRootName = "torch_tpu_cache";
constexpr std::string_view kTier2CacheRootDir = "/dev/shm/torch_tpu_cache";
constexpr std::string_view kDefaultTier2CacheRootNamePrefix =
    "torch_tpu_cache_";
constexpr std::string_view kDefaultTier2CacheRootDirPrefix =
    "/dev/shm/torch_tpu_cache_";
constexpr std::string_view kLockFileExtension = ".lock";
constexpr std::string_view kTier2CacheFileExtension = ".bin";

// The value of the TORCH_TPU_TIER2_COMPILATION_CACHE environment variable that
// indicates that the tier-2 cache is disabled.
constexpr std::string_view kDisabledCacheNameInEnvVar = "disabled";

// The default name of the tier-2 compilation cache, used when
// TORCH_TPU_TIER2_COMPILATION_CACHE is unset or empty.
constexpr std::string_view kDefaultCacheName = "default";

namespace {

[[nodiscard]] std::string GetDefaultTier2CacheRootName() {
  return absl::StrCat(kDefaultTier2CacheRootNamePrefix, geteuid());
}

[[nodiscard]] std::string GetDefaultTier2CacheRootDir() {
  return absl::StrCat(kDefaultTier2CacheRootDirPrefix, geteuid());
}

[[nodiscard]] bool IsTrustedPermissions(mode_t mode) {
  return (mode & (S_IWGRP | S_IWOTH)) == 0;
}

// Opens `name` relative to `parent_fd` without following symlinks, optionally
// creating it with mode 0700, and verifies via fstat that it is a real
// directory owned by the effective UID without group/world write bits (or root
// with the sticky bit when `allow_root_sticky` is true).
[[nodiscard]] UniqueFileDescriptor OpenSecureSubdir(
    const int parent_fd, const std::string& name,
    const std::string_view log_path, const bool create_if_missing,
    const bool allow_root_sticky = false) {
  if (create_if_missing && mkdirat(parent_fd, name.c_str(), 0700) != 0 &&
      errno != EEXIST) {
    ABSL_LOG(WARNING) << "Failed to create tier-2 cache directory " << log_path
                      << ": " << strerror(errno);
    return UniqueFileDescriptor();
  }
  UniqueFileDescriptor dir_fd(
      openat(parent_fd, name.c_str(),
             O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
  if (!dir_fd.valid()) {
    if (create_if_missing || errno != ENOENT) {
      ABSL_LOG(WARNING) << "Failed to open tier-2 cache directory " << log_path
                        << ": " << strerror(errno);
    }
    return UniqueFileDescriptor();
  }
  struct stat sb;
  if (fstat(dir_fd.get(), &sb) != 0) {
    ABSL_LOG(WARNING) << "Failed to stat tier-2 cache directory " << log_path
                      << ": " << strerror(errno);
    return UniqueFileDescriptor();
  }
  const bool trusted_owner = S_ISDIR(sb.st_mode) && sb.st_uid == geteuid() &&
                             IsTrustedPermissions(sb.st_mode);
  const bool trusted_root_sticky = allow_root_sticky && S_ISDIR(sb.st_mode) &&
                                   sb.st_uid == 0 &&
                                   (sb.st_mode & S_ISVTX) != 0;
  if (!trusted_owner && !trusted_root_sticky) {
    ABSL_LOG(WARNING) << "Refusing to use untrusted tier-2 cache directory "
                      << log_path;
    return UniqueFileDescriptor();
  }
  return dir_fd;
}

// Creates `path` with mode 0700 if absent and verifies it is a real directory
// owned by the effective UID and not group/world writable.
[[nodiscard]] bool EnsureSecureDir(const std::string& path) {
  return OpenSecureSubdir(AT_FDCWD, path, path, /*create_if_missing=*/true)
      .valid();
}

[[nodiscard]] bool IsValidTier2CacheName(std::string_view name) {
  return !name.empty() && name != "." && name != ".." &&
         !absl::StrContains(name, '/') && !absl::StrContains(name, '\\');
}

[[nodiscard]] bool IsDefaultTier2Cache() {
  const auto& tier2_cache = GetEnvOnce<kTorchTpuTier2CompilationCacheEnvVar>();
  return !tier2_cache.has_value() || tier2_cache->empty();
}

[[nodiscard]] std::string GetTier2CacheRootNameForCurrentConfig() {
  return IsDefaultTier2Cache() ? GetDefaultTier2CacheRootName()
                               : std::string(kTier2CacheRootName);
}

[[nodiscard]] std::string GetTier2CacheRootDirForCurrentConfig() {
  return IsDefaultTier2Cache() ? GetDefaultTier2CacheRootDir()
                               : std::string(kTier2CacheRootDir);
}

// Opens and verifies the `/dev/shm/<root>/<name>` hierarchy step by step via
// openat(O_NOFOLLOW | O_DIRECTORY) + fstat so no intermediate symlink can
// redirect subsequent file operations.
[[nodiscard]] UniqueFileDescriptor OpenVerifiedTier2NameDirFd(
    const std::string& root_name, const std::string& cache_name,
    const bool create_if_missing, const bool allow_root_sticky) {
  UniqueFileDescriptor shm_fd(
      open(kShmRootDir.data(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
  if (!shm_fd.valid()) {
    ABSL_LOG(WARNING) << "Failed to open " << kShmRootDir << ": "
                      << strerror(errno);
    return UniqueFileDescriptor();
  }
  const std::string root_path = absl::StrCat(kShmRootDir, "/", root_name);
  UniqueFileDescriptor root_fd = OpenSecureSubdir(
      shm_fd.get(), root_name, root_path, create_if_missing, allow_root_sticky);
  if (!root_fd.valid()) {
    return UniqueFileDescriptor();
  }
  const std::string name_path = absl::StrCat(root_path, "/", cache_name);
  return OpenSecureSubdir(root_fd.get(), cache_name, name_path,
                          create_if_missing);
}

// Opens and verifies the leaf `<root>/<name>/<binary_fp>` directory FD.
[[nodiscard]] UniqueFileDescriptor OpenVerifiedTier2CacheDirFd(
    const bool create_if_missing) {
  const bool is_default = IsDefaultTier2Cache();
  UniqueFileDescriptor name_fd = OpenVerifiedTier2NameDirFd(
      GetTier2CacheRootNameForCurrentConfig(), GetTier2CacheName(),
      create_if_missing, /*allow_root_sticky=*/!is_default);
  if (!name_fd.valid()) {
    return UniqueFileDescriptor();
  }
  const std::string fp_dir =
      absl::StrCat(absl::Hex(GetTorchTpuBinaryFingerprint(), absl::kZeroPad16));
  return OpenSecureSubdir(name_fd.get(), fp_dir, GetTier2CompilationCachePath(),
                          create_if_missing);
}

}  // namespace

namespace internal {

bool EnsureSecureTier2CacheDirForTesting(const std::string& path) {
  return EnsureSecureDir(path);
}

bool EnsureTier2CacheDirExistsForTesting() {
  return OpenVerifiedTier2CacheDirFd(/*create_if_missing=*/true).valid();
}

bool IsValidTier2CacheNameForTesting(std::string_view name) {
  return IsValidTier2CacheName(name);
}

}  // namespace internal

const std::string& GetTier2CacheName() {
  static const absl::NoDestructor<std::string> cache_name([]() {
    const auto& tier2_cache =
        GetEnvOnce<kTorchTpuTier2CompilationCacheEnvVar>();
    if (!tier2_cache.has_value() || tier2_cache->empty()) {
      const std::string default_root = GetDefaultTier2CacheRootName();
      if (!OpenVerifiedTier2NameDirFd(default_root,
                                      std::string(kDefaultCacheName),
                                      /*create_if_missing=*/true,
                                      /*allow_root_sticky=*/false)
               .valid()) {
        ABSL_LOG(WARNING) << "Disabling default tier-2 compilation cache "
                             "because secure cache directory setup failed.";
        return std::string();
      }
      ABSL_LOG(INFO) << "Tier-2 compilation cache is enabled by default with "
                        "name '"
                     << kDefaultCacheName << "' under "
                     << GetDefaultTier2CacheRootDir() << ".";
      return std::string(kDefaultCacheName);
    }
    if (*tier2_cache == kDisabledCacheNameInEnvVar) {
      ABSL_LOG(INFO) << "Tier-2 compilation cache is disabled as requested by "
                        "the "
                     << kTorchTpuTier2CompilationCacheEnvVar
                     << " environment variable.";
      return std::string();
    }
    if (!IsValidTier2CacheName(*tier2_cache)) {
      ABSL_LOG(WARNING) << "Disabling tier-2 compilation cache because "
                        << kTorchTpuTier2CompilationCacheEnvVar
                        << " contains an invalid cache name: '" << *tier2_cache
                        << "'.";
      return std::string();
    }
    if (!OpenVerifiedTier2NameDirFd(std::string(kTier2CacheRootName),
                                    *tier2_cache, /*create_if_missing=*/true,
                                    /*allow_root_sticky=*/true)
             .valid()) {
      ABSL_LOG(WARNING) << "Disabling tier-2 compilation cache '"
                        << *tier2_cache
                        << "' because secure cache directory setup failed.";
      return std::string();
    }
    ABSL_LOG(INFO) << "Tier-2 compilation cache is enabled with name '"
                   << *tier2_cache << "' as requested by the "
                   << kTorchTpuTier2CompilationCacheEnvVar
                   << " environment variable.";
    return *tier2_cache;
  }());
  return *cache_name;
}

bool UsesTier2CompilationCache() { return !GetTier2CacheName().empty(); }

const std::string& GetTier2CompilationCachePath() {
  static const absl::NoDestructor<std::string> cache_path([]() {
    ABSL_CHECK(UsesTier2CompilationCache())  // CRASH_OK
        << "Tier-2 compilation cache is not enabled.";
    return absl::StrCat(
        GetTier2CacheRootDirForCurrentConfig(), "/", GetTier2CacheName(), "/",
        absl::Hex(GetTorchTpuBinaryFingerprint(), absl::kZeroPad16));
  }());
  return *cache_path;
}

std::string GetTier2CacheEntryPath(const CompilationCacheKey& key) {
  return absl::StrCat(GetTier2CompilationCachePath(), "/", key.CompactFormat(),
                      kTier2CacheFileExtension);
}

// RAII class for mapping a cache file into memory.
// The mapping is created in the Make() factory and destroyed in the destructor.
// This guarantees that the mapping is destroyed even if an error/exception
// occurs.
class MappedCacheEntry {
 public:
  // Creates a MappedCacheEntry for the given key.
  // Returns an error if the cache file cannot be opened or mapped.
  //
  // The caller does not need to hold the lock for the key: cache files are
  // published atomically by AtomicWriteToCacheFile() (write to a temp file,
  // then rename()) and are never modified in place. Opening the path therefore
  // yields either ENOENT or a complete file, and a later replacement or unlink
  // does not affect an existing mapping.
  static absl::StatusOr<MappedCacheEntry> Make(const CompilationCacheKey& key) {
    // Open the verified cache directory FD first so no intermediate symlink can
    // redirect the read, then open the file without following symlinks or
    // blocking on FIFOs before the S_ISREG check.
    const UniqueFileDescriptor dir_fd =
        OpenVerifiedTier2CacheDirFd(/*create_if_missing=*/false);
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=GetFromTier2Cache errors are
                   // swallowed by CompilationCache as cache misses; covered in
                   // C++ tier2_compilation_cache_test.
        dir_fd.valid(), error::kNotFound)
        << "not found";
    const std::string filename =
        absl::StrCat(key.CompactFormat(), kTier2CacheFileExtension);
    const std::string path = GetTier2CacheEntryPath(key);
    UniqueFileDescriptor fd(
        openat(dir_fd.get(), filename.c_str(),
               O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC));
    // It's normal for the cache file to be missing, in which case the mapped
    // entry will be empty. We don't want to slow down this hot path, so we
    // don't construct a detailed error message here - the error will be
    // swallowed by the caller anyway.
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=GetFromTier2Cache errors are
                   // swallowed by CompilationCache as cache misses; covered in
                   // C++ tier2_compilation_cache_test.
        fd.valid(), error::kNotFound)
        << "not found";  // Deliberately trivial message.

    // Get the cache file size and verify ownership and permissions.
    struct stat sb;
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=GetFromTier2Cache errors are
                   // swallowed by CompilationCache as cache misses.
        fstat(fd.get(), &sb) != -1, error::kInternal)
        << "failed to get the size of cache file " << path;
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=GetFromTier2Cache errors are
                   // swallowed by CompilationCache as cache misses; covered in
                   // C++ tier2_compilation_cache_test.
        S_ISREG(sb.st_mode) && sb.st_uid == geteuid() &&
            IsTrustedPermissions(sb.st_mode),
        error::kInternal)
        << "refusing to map untrusted cache file " << path;

    // Map the cache file into memory.
    auto* const data = static_cast<const char*>(  //
        mmap(nullptr,  // Let the OS pick the buffer address.
             sb.st_size,
             PROT_READ,  // Read-only.
             // MAP_POPULATE: Prefault pages since they are in RAM (tmpfs).
             MAP_SHARED | MAP_POPULATE, fd.get(), 0));
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=GetFromTier2Cache errors are
                   // swallowed by CompilationCache as cache misses.
        data != MAP_FAILED, error::kInternal)
        << "failed to map cache file " << path << " into memory";

    // st_atime is when the file was last read.
    return MappedCacheEntry(data, sb.st_size, absl::FromTimeT(sb.st_atime));
  }

  // Unmaps the cache file from memory.
  ~MappedCacheEntry() {
    if (data_ != nullptr) {
      munmap(const_cast<void*>(static_cast<const void*>(data_)), size_);
    }
  }

  // The class is movable but not copyable.
  MappedCacheEntry(const MappedCacheEntry&) = delete;
  MappedCacheEntry& operator=(const MappedCacheEntry&) = delete;
  MappedCacheEntry(MappedCacheEntry&& other)
      : data_(other.data_), size_(other.size_), last_read_(other.last_read_) {
    other.data_ = nullptr;
    other.size_ = 0;
  }
  // We have no need for move assignment for now.
  MappedCacheEntry& operator=(MappedCacheEntry&& other) = delete;

  // Returns the mapped data, or an empty string_view if mapping failed.
  [[nodiscard]] std::string_view data() const {
    return data_ == nullptr ? "" : std::string_view(data_, size_);
  }

  // Returns the last read time of the cache file.
  [[nodiscard]] absl::Time last_read() const { return last_read_; }

 private:
  // Creates a MappedCacheEntry with the given information.
  MappedCacheEntry(const char* const data, const size_t size,
                   const absl::Time last_read)
      : data_(data), size_(size), last_read_(last_read) {}

  const char* data_ = nullptr;
  size_t size_ = 0;
  absl::Time last_read_;
};

absl::StatusOr<SharedLoadedExecutableWithMetadata> GetFromTier2Cache(
    const CompilationCacheKey& key, absl::Time request_start,
    Tier2CacheEntryStats& stats,
    const std::optional<xla::PjRtDeviceDimensions>& subslice_origin) {
  const absl::Time read_start = absl::Now();

  // Use mmap() to load the cache file into memory. This avoids making a copy of
  // the serialized executable.
  TT_ASSIGN_OR_RETURN(MappedCacheEntry mapped_entry,
                      MappedCacheEntry::Make(key));

  // Create a SharedLoadedExecutableWithMetadata from the mapped data.
  TT_ASSIGN_OR_RETURN(
      SharedLoadedExecutableWithMetadata executable,
      LoadSerializedExecutable(CacheTier::kTier2, key, mapped_entry.data(),
                               subslice_origin));

  stats.pre_read_duration = read_start - request_start;
  stats.read_duration = absl::Now() - read_start;
  stats.last_read = mapped_entry.last_read();

  ABSL_VLOG(2) << "Tier-2 cache HIT for key: " << key
               << "\n  Pre-read duration: " << stats.pre_read_duration
               << "\n  Read duration: " << stats.read_duration
               << "\n  Last read: " << stats.last_read;
  return executable;
  // The dtor of mapped_entry unmaps the file here.
}

// Returns the lock filename for the given key.
[[nodiscard]] static std::string GetTier2CacheEntryLockFilename(
    const CompilationCacheKey& key) {
  return absl::StrCat(key.CompactFormat(), kLockFileExtension);
}

Tier2CacheEntryLock::Tier2CacheEntryLock(const CompilationCacheKey& key)
    : key_(key) {
  ABSL_VLOG(1) << "Acquiring tier-2 cache lock for key: " << key_;

  const UniqueFileDescriptor dir_fd =
      OpenVerifiedTier2CacheDirFd(/*create_if_missing=*/true);
  if (!dir_fd.valid()) {
    return;
  }
  const std::string lock_filename = GetTier2CacheEntryLockFilename(key_);
  const std::string lock_path =
      absl::StrCat(GetTier2CompilationCachePath(), "/", lock_filename);

  // Open the lock file relative to the verified directory FD without following
  // symlinks or blocking on FIFOs, creating it with mode 0600 if absent.
  lock_fd_.reset(openat(dir_fd.get(), lock_filename.c_str(),
                        O_CREAT | O_RDWR | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC,
                        0600));
  if (!lock_fd_.valid()) {
    ABSL_LOG(WARNING) << "Failed to open tier-2 cache entry lock file: "
                      << lock_path << " with error: " << strerror(errno);
    return;
  }
  struct stat sb;
  if (fstat(lock_fd_.get(), &sb) != 0 || !S_ISREG(sb.st_mode) ||
      sb.st_uid != geteuid() || !IsTrustedPermissions(sb.st_mode)) {
    ABSL_LOG(WARNING) << "Refusing to lock untrusted tier-2 cache lock file: "
                      << lock_path;
    lock_fd_.reset();
    return;
  }
  ABSL_VLOG(1) << "Created tier-2 cache entry lock file: " << lock_path;

  // Acquire an exclusive lock on the file, retrying if interrupted by a signal.
  int flock_res = -1;
  do {
    flock_res = flock(lock_fd_.get(), LOCK_EX);
  } while (flock_res != 0 && errno == EINTR);
  if (flock_res != 0) {
    ABSL_LOG(WARNING) << "Failed to flock tier-2 cache entry lock file: "
                      << lock_path << " with error: " << strerror(errno);
    lock_fd_.reset();
    return;
  }
  ABSL_VLOG(1) << "Acquired tier-2 cache entry lock: " << lock_path;
}

Tier2CacheEntryLock::~Tier2CacheEntryLock() { Release(); }

void Tier2CacheEntryLock::Release() {
  if (lock_fd_.valid()) {
    ABSL_VLOG(1) << "Releasing tier-2 cache lock for key: " << key_;
    flock(lock_fd_.get(), LOCK_UN);
    lock_fd_.reset();
  }
}

}  // namespace torch_tpu
