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

#include "csrc/common/compilation_cache_utils.h"

#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/base/no_destructor.h"
#include "absl/cleanup/cleanup.h"
#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_split.h"
#include "absl/strings/strip.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/compilation.h"
#include "csrc/common/env_vars.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/fingerprint_utils.h"
#include "csrc/common/tpu_subslice_utils.h"
#include "csrc/common/unique_file_descriptor.h"
#include "csrc/pjrt/pjrt_state.h"
#include "xla/pjrt/pjrt_abi_version.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_device_dimensions.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/proto/pjrt_abi_version.pb.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/file_system.h"

namespace torch_tpu {

// Remember to increment this whenever TorchTPU's behavior changes enough to
// invalidate the tier-2 cache.
constexpr int kTorchTpuBinaryVersion = 6;

std::ostream& operator<<(std::ostream& os, const CacheTier tier) {
  switch (tier) {
    case CacheTier::kUnknown:
      return os << "unknown";
    case CacheTier::kTier1:
      return os << "tier-1";
    case CacheTier::kTier2:
      return os << "tier-2";
    case CacheTier::kTier3:
      return os << "tier-3";
      // Deliberately omitting the default case to catch any new cache tiers as
      // a compiler error.
  }
}

absl::StatusOr<std::string> GetPjRtVersion(const xla::PjRtClient& client) {
  // Get the PjRt C API version.
  const auto attrib_opt = client.plugin_attributes();
  const auto attrib = attrib_opt.has_value()
                          ? *attrib_opt
                          : xla::PjRtPluginAttributes{
                                .pjrt_c_api_major_version = 0,
                                .pjrt_c_api_minor_version = 0,
                            };

  // Get the runtime ABI fingerprint. Only a plugin without the ABI-version
  // extension has none.
  std::string abi_fingerprint = "unavailable";
  const absl::StatusOr<std::unique_ptr<xla::PjRtRuntimeAbiVersion>>
      abi_version = client.RuntimeAbiVersion();
  if (abi_version.ok()) {
    TT_ASSIGN_OR_RETURN(const xla::PjRtRuntimeAbiVersionProto abi_proto,
                        (*abi_version)->ToProto());
    abi_fingerprint = absl::StrCat(
        absl::Hex(FingerprintCat(abi_proto.platform(), abi_proto.version()),
                  absl::kZeroPad16));
  } else if (!absl::IsUnimplemented(abi_version.status())) {
    TT_RETURN_IF_ERROR(abi_version.status());
  }

  // Get the full version string.
  return absl::StrCat(client.platform_version(),
                      "\nC API version: ", attrib.pjrt_c_api_major_version, ".",
                      attrib.pjrt_c_api_minor_version,
                      "\nRuntime ABI fingerprint: ", abi_fingerprint);
}

FingerprintType GetTorchTpuBinaryFingerprint() {
  static const FingerprintType fingerprint = []() {
    TT_ASSIGN_OR_CRASH(  // CRASH_OK
        xla::PjRtClient* const client, PjrtBackend::GetInstance().GetClient(),
        _ << "PjRtClient must be initialized before accessing the tier-2 "
             "cache");
    TT_ASSIGN_OR_CRASH(  // CRASH_OK=the cache key must not miss the runtime ABI
        const std::string pjrt_version, GetPjRtVersion(*client));
    // The fingerprint has two components: the TorchTPU binary version and the
    // PjRt version.  Whenever either changes, we invalidate the tier-2 cache
    // to be safe.
    const FingerprintType fingerprint =
        FingerprintCat(kTorchTpuBinaryVersion, pjrt_version);
    ABSL_LOG(INFO) << "Tier-2 cache uses TorchTPU binary fingerprint: "
                   << absl::Hex(fingerprint, absl::kZeroPad16)
                   << "\n  based on TorchTPU binary version "
                   << kTorchTpuBinaryVersion << " and PjRt version:\n"
                   << pjrt_version;
    return fingerprint;
  }();
  return fingerprint;
}

absl::StatusOr<SharedLoadedExecutableWithMetadata> LoadSerializedExecutable(
    CacheTier tier, const CompilationCacheKey& key, const std::string_view data,
    const std::optional<xla::PjRtDeviceDimensions>& subslice_origin) {
  TT_ASSIGN_OR_RETURN(
      xla::PjRtClient* const client, PjrtBackend::GetInstance().GetClient(),
      _ << "PjRtClient must be initialized before accessing the " << tier
        << " cache");
  TT_ASSIGN_OR_RETURN(
      std::unique_ptr<xla::PjRtLoadedExecutable> pjrt_executable,
      WrapXlaError(
          LoadSerializedExecutableAtOrigin(*client, data, subslice_origin),
          /* context =*/absl::StrCat(
              "failed to load serialized executable from the ", tier,
              " cache for key ", key, ", where the serialized data has ",
              data.size(), " bytes")));
  return LoadedExecutableWithMetadata::MakeShared(
      std::move(pjrt_executable), /*argument_indices=*/{},
      /*unbounded_dynamic_execution_metadata=*/std::nullopt, subslice_origin);
}

namespace {

// Atomically writes `data` to `cache_entry_path` under `/dev/shm/` by opening
// and verifying every parent directory component with openat(O_NOFOLLOW |
// O_DIRECTORY) + fstat, writing to an owner-only (0600) O_EXCL temp file in
// that directory FD, and publishing via renameat.
absl::Status AtomicWriteLocalShmFileOwnerOnly(
    const std::string& cache_entry_path, std::string_view data) {
  std::string_view rel = cache_entry_path;
  if (!absl::ConsumePrefix(&rel, "/dev/shm/")) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=guarded by StartsWith("/dev/shm/")
               error::kInternal)
           << "expected /dev/shm/ path, got " << cache_entry_path;
  }
  const std::vector<std::string_view> parts =
      absl::StrSplit(rel, '/', absl::SkipEmpty());
  if (parts.empty()) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Best-effort tier-2 cache write
                      // error logged and swallowed by CompilationCache.
               error::kInternal)
           << "invalid /dev/shm/ cache path " << cache_entry_path;
  }
  const std::string leaf_name(parts.back());
  if (leaf_name == "." || leaf_name == "..") {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Best-effort tier-2 cache write
                      // error logged and swallowed by CompilationCache.
               error::kInternal)
           << "invalid /dev/shm/ cache filename in " << cache_entry_path;
  }

  UniqueFileDescriptor dir_fd(
      open("/dev/shm", O_RDONLY | O_DIRECTORY | O_CLOEXEC));
  if (!dir_fd.valid()) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Best-effort tier-2 cache write
                      // error logged and swallowed by CompilationCache.
               error::kInternal)
           << "failed to open /dev/shm: " << std::strerror(errno);
  }
  for (size_t i = 0; i + 1 < parts.size(); ++i) {
    const std::string comp(parts[i]);
    if (comp == "." || comp == "..") {
      return TT_ERROR(  // ERROR_COV_INFEASIBLE=Best-effort tier-2 cache write
                        // error logged and swallowed by CompilationCache.
                 error::kInternal)
             << "invalid directory component in " << cache_entry_path;
    }
    UniqueFileDescriptor next_fd(
        openat(dir_fd.get(), comp.c_str(),
               O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
    if (!next_fd.valid()) {
      return TT_ERROR(  // ERROR_COV_INFEASIBLE=Best-effort tier-2 cache write
                        // error logged and swallowed by CompilationCache.
                 error::kInternal)
             << "failed to open tier-2 cache directory for " << cache_entry_path
             << ": " << std::strerror(errno);
    }
    struct stat sb;
    const bool allow_root_sticky = (i == 0 && comp == "torch_tpu_cache");
    const bool trusted =
        fstat(next_fd.get(), &sb) == 0 && S_ISDIR(sb.st_mode) &&
        ((sb.st_uid == geteuid() && (sb.st_mode & (S_IWGRP | S_IWOTH)) == 0) ||
         (allow_root_sticky && sb.st_uid == 0 && (sb.st_mode & S_ISVTX) != 0));
    if (!trusted) {
      return TT_ERROR(  // ERROR_COV_INFEASIBLE=Best-effort tier-2 cache write
                        // error logged and swallowed by CompilationCache.
                 error::kInternal)
             << "refusing to write into untrusted tier-2 cache directory for "
             << cache_entry_path;
    }
    dir_fd = std::move(next_fd);
  }

  static std::atomic<int> counter = 0;
  const std::string temp_name =
      absl::StrCat(leaf_name, ".", getpid(), ".",
                   counter.fetch_add(1, std::memory_order_relaxed), ".tmp");
  UniqueFileDescriptor fd(
      openat(dir_fd.get(), temp_name.c_str(),
             O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600));
  if (!fd.valid()) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Best-effort tier-2 cache write
                      // error logged and swallowed by CompilationCache.
               error::kInternal)
           << "failed to create owner-only temp file " << temp_name << " for "
           << cache_entry_path << ": " << std::strerror(errno);
  }

  bool success = false;
  auto cleanup = absl::MakeCleanup([&]() {  // REF_CAPTURE_OK=called locally
    if (!success) {
      fd.reset();
      unlinkat(dir_fd.get(), temp_name.c_str(), 0);
    }
  });

  if (fchmod(fd.get(), 0600) != 0) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Best-effort tier-2 cache write
                      // error logged and swallowed by CompilationCache.
               error::kInternal)
           << "failed to restrict permissions on " << temp_name << ": "
           << std::strerror(errno);
  }
  size_t written = 0;
  while (written < data.size()) {
    const ssize_t n =
        ::write(fd.get(), data.data() + written, data.size() - written);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      return TT_ERROR(  // ERROR_COV_INFEASIBLE=Best-effort tier-2 cache write
                        // error logged and swallowed by CompilationCache.
                 error::kInternal)
             << "failed to write to file " << temp_name << ": "
             << std::strerror(errno);
    }
    written += static_cast<size_t>(n);
  }
  if (::close(fd.release()) != 0) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Best-effort tier-2 cache write
                      // error logged and swallowed by CompilationCache.
               error::kInternal)
           << "failed to close file " << temp_name << ": "
           << std::strerror(errno);
  }
  if (renameat(dir_fd.get(), temp_name.c_str(), dir_fd.get(),
               leaf_name.c_str()) != 0) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Best-effort tier-2 cache write
                      // error logged and swallowed by CompilationCache.
               error::kInternal)
           << "failed to rename " << temp_name << " to " << cache_entry_path
           << ": " << std::strerror(errno);
  }
  success = true;
  ABSL_VLOG(1) << "Successfully wrote serialized executable to "
               << cache_entry_path;
  return absl::OkStatus();
}

}  // namespace

absl::Status AtomicWriteToCacheFile(const std::string& cache_entry_path,
                                    const std::string& serialized_data) {
  ABSL_VLOG(1) << "Writing serialized executable to " << cache_entry_path;

  if (absl::StartsWith(cache_entry_path, "/dev/shm/")) {
    return AtomicWriteLocalShmFileOwnerOnly(cache_entry_path, serialized_data);
  }

  // Use tsl::Env so that we can support writing to remote files as well as
  // local files.
  tsl::Env* const env = tsl::Env::Default();

  // Create a unique temp file in the same directory as the cache file.
  // We don't use mkstemp() because it's not compatible with Colossus.
  // We must put the temp file in the same directory as the final cache file
  // so that we can atomically rename it later.
  std::string temp_file_path = absl::StrCat(cache_entry_path, ".");

  // CreateUniqueFileName appends "Hostname-ThreadID-PID-TimestampMicroseconds"
  // to the prefix. We add a suffix ".<counter>.tmp" in the unlikely event that
  // AtomicWriteToCacheFile() is called in rapid succession with the same
  // host/pid/thread/timestamp combination.
  static std::atomic<int> counter = 0;
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Only reachable on a non-deterministic
                 // microsecond+tid+pid+counter temp filename collision.
      env->CreateUniqueFileName(
          &temp_file_path,  // prefix
          absl::StrCat(".", counter.fetch_add(1, std::memory_order_relaxed),
                       ".tmp")  // suffix
          ),
      error::kInternal)
      << "failed to create unique temp file for " << cache_entry_path;

  {
    bool success = false;

    // Automatically clean up the temp file and the final cache file if
    // something goes wrong.
    auto cleanup = absl::MakeCleanup([&]() {  // REF_CAPTURE_OK=called locally
      if (!success) {
        ABSL_LOG(ERROR) << "Failed to write cache file " << cache_entry_path
                        << ". Cleaning up.";
        env->DeleteFile(temp_file_path)
            .IgnoreError();  // IGNORE_ERROR_OK=best effort
        env->DeleteFile(cache_entry_path)
            .IgnoreError();  // IGNORE_ERROR_OK=best effort
      }
    });

    std::unique_ptr<tsl::WritableFile> file;
    TT_RETURN_IF_ERROR(env->NewWritableFile(temp_file_path, &file)).SetPrepend()
        << "failed to create writable file " << temp_file_path << ": ";
    TT_RETURN_IF_ERROR(file->Append(serialized_data)).SetPrepend()
        << "failed to write to file " << temp_file_path << ": ";
    TT_RETURN_IF_ERROR(file->Close()).SetPrepend()
        << "failed to close file " << temp_file_path << ": ";

    // Atomically rename the temp file to the final cache file path.
    // If the target file already exists, RenameFile() will replace it,
    // which is what we want (last writer wins).
    TT_RETURN_IF_ERROR(env->RenameFile(temp_file_path, cache_entry_path))
            .SetPrepend()
        << "failed to rename file " << temp_file_path << " to "
        << cache_entry_path << ": ";

    success = true;
  }

  ABSL_VLOG(1) << "Successfully wrote serialized executable to "
               << cache_entry_path;
  return absl::OkStatus();
}

absl::Status AtomicWriteToCacheFile(
    const std::string& cache_entry_path,
    const SharedLoadedExecutableWithMetadata& executable) {
  ABSL_VLOG(1) << "Serializing and writing executable to file "
               << cache_entry_path;
  TT_ASSIGN_OR_RETURN(const std::string serialized,
                      executable->GetExecutable()->SerializeExecutable(),
                      _.SetPrepend()
                          << "failed to serialize executable for cache file "
                          << cache_entry_path << ": ");
  return AtomicWriteToCacheFile(cache_entry_path, serialized);
}

absl::Status EnsureDirExistsRecursively(const std::string& path) {
  tsl::Env* const env = tsl::Env::Default();
  return env->RecursivelyCreateDir(path);
}

const std::string& GetTier3CacheRootDir() {
  static const absl::NoDestructor<std::string> root_dir([]() {
    const auto& tier3_cache =
        GetEnvOnce<kTorchTpuTier3CompilationCacheRootEnvVar>();
    const std::string root_dir = tier3_cache.value_or("");
    ABSL_LOG(INFO) << "Tier-3 compilation cache root directory: " << root_dir;
    return root_dir;
  }());
  return *root_dir;
}

}  // namespace torch_tpu
