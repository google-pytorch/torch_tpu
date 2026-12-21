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

// Real-TPU live host-heap tests for tpu_subslice_utils.
//
// Kept in a standalone test binary/file (separate from the CPU-only
// `tpu_subslice_utils_test` and other TPU test suites like `compilation_test`)
// and runs each path in an isolated sequential child process via posix_spawn so
// live-heap measurements have no cross-phase allocator or compiler-cache
// interference.

#include <malloc.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/attributes.h"
#include "absl/status/statusor.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/mlir_test_modules.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/common/tpu_subslice_utils.h"
#include "csrc/common/utils.h"
#include "csrc/pjrt/pjrt_state.h"
#include "gtest/gtest.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_executable.h"

extern char** environ;

// Weak hook into tcmalloc's live allocated-bytes counter (resolved when linked
// with tcmalloc in Google3 and OSS via `use_tcmalloc = True`; falls back to
// glibc `mallinfo2()` otherwise).
extern "C" ABSL_ATTRIBUTE_WEAK bool MallocExtension_Internal_GetNumericProperty(
    const char* name_data, size_t name_size, size_t* value);

namespace torch_tpu {
namespace {

// Env vars used to dispatch the isolated measurement child process without
// relying on Google3-only `--gunit_*` CLI flags.
constexpr char kWorkerModeEnvVar[] = "TORCH_TPU_TEST_MEMORY_WORKER_MODE";
constexpr char kWorkerOutEnvVar[] = "TORCH_TPU_TEST_MEMORY_WORKER_OUT";
constexpr std::string_view kModeMaybeSubslice = "maybe_subslice";
constexpr std::string_view kModeDirectCompileAndLoad =
    "direct_compile_and_load";
constexpr std::string_view kTestFilterName =
    "TpuSubsliceUtilsMemoryTest."
    "CompileAndLoadMaybeSubsliceRetainsLessHostDramThanDirectCompileAndLoad";
constexpr std::string_view kStripMetadataFlag =
    "--xla_tpu_compiler_metadata_on_load=strip_and_compress";

// Returns current live heap allocations in KiB. Uses allocator live-bytes
// counters rather than `/proc/self/smaps_rollup` (`Pss_Anon`) because tcmalloc
// retains freed temporary serialization buffers in its free list and releases
// them back to the OS slowly.
int64_t ReadLiveHeapKib() {
  if (MallocExtension_Internal_GetNumericProperty != nullptr) {
    constexpr std::string_view kProp = "generic.current_allocated_bytes";
    size_t bytes = 0;
    if (MallocExtension_Internal_GetNumericProperty(kProp.data(), kProp.size(),
                                                    &bytes)) {
      return static_cast<int64_t>(bytes / 1024);
    }
  }
#if defined(__GLIBC__) && \
    (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 33))
  return static_cast<int64_t>(mallinfo2().uordblks / 1024);
#else
  return static_cast<int64_t>(static_cast<unsigned int>(mallinfo().uordblks) /
                              1024);
#endif
}

absl::StatusOr<int64_t> RunWorkerMeasurement(const bool use_maybe_subslice) {
  PjrtBackend::GetInstance().SetPjRtInitializationOptions(
      {.device_type = "tpu"});
  TT_RETURN_IF_ERROR(PjrtBackend::GetInstance().EnsureInitialized());
  TT_ASSIGN_OR_RETURN(xla::PjRtClient* const client,
                      PjrtBackend::GetInstance().GetClient());

  // Multi-layer dot chains with distinct weight args avoid single-kernel fusion
  // so each executable carries realistic TPU compiler metadata.
  constexpr int kNumExecutables = 8;
  constexpr int kNumLayers = 64;
  constexpr int kDim = 256;

  auto compile_one = [use_maybe_subslice, client](const int num_layers)
      -> absl::StatusOr<std::unique_ptr<xla::PjRtLoadedExecutable>> {
    if (use_maybe_subslice) {
      return CompileAndLoadMaybeSubslice(
          *client, MakeDotChainModule(num_layers, kDim), xla::CompileOptions());
    }
    return client->CompileAndLoad(MakeDotChainModule(num_layers, kDim),
                                  xla::CompileOptions());
  };

  // Warm up one compilation so one-time compiler/runtime allocations are
  // excluded.
  {
    TT_ASSIGN_OR_RETURN(std::unique_ptr<xla::PjRtLoadedExecutable> warmup,
                        compile_one(kNumLayers + kNumExecutables));
    if (warmup == nullptr) {
      return TT_ERROR(error::kInternal) << "Warmup executable is null.";
    }
  }

  std::vector<std::unique_ptr<xla::PjRtLoadedExecutable>> executables;
  executables.reserve(kNumExecutables);
  for (int i = 0; i < kNumExecutables; ++i) {
    TT_ASSIGN_OR_RETURN(std::unique_ptr<xla::PjRtLoadedExecutable> exec,
                        compile_one(kNumLayers + i));
    if (exec == nullptr) {
      return TT_ERROR(error::kInternal) << "Compiled executable is null.";
    }
    executables.push_back(std::move(exec));
  }

  // Measure how much live host heap is retained by `executables` by comparing
  // allocated bytes immediately before vs. after destroying them. This cancels
  // out one-time/global XLA and libtpu caches.
  const int64_t before_clear_kib = ReadLiveHeapKib();
  executables.clear();
  const int64_t after_clear_kib = ReadLiveHeapKib();
  return before_clear_kib - after_clear_kib;
}

bool ShouldStripEnvVar(const std::string_view key) {
  static constexpr std::string_view kStrippedVars[] = {
      "GTEST_FILTER",
      "GTEST_OUTPUT",
      "GTEST_SHARD_INDEX",
      "GTEST_SHARD_STATUS_FILE",
      "GTEST_TOTAL_SHARDS",
      "GUNIT_OUTPUT",
      "TEST_INFRASTRUCTURE_FAILURE_FILE",
      "TEST_LOGSPLITTER_OUTPUT_FILE",
      "TEST_PREMATURE_EXIT_FILE",
      "TEST_SHARD_INDEX",
      "TEST_SHARD_STATUS_FILE",
      "TEST_TOTAL_SHARDS",
      "TEST_UNUSED_RUNFILES_LOG_FILE",
      "TEST_WARNINGS_OUTPUT_FILE",
      "TESTBRIDGE_TEST_ONLY",
      "XML_OUTPUT_FILE",
      kWorkerModeEnvVar,
      kWorkerOutEnvVar,
  };
  return absl::c_linear_search(kStrippedVars, key);
}

absl::StatusOr<int64_t> ReadInt64FromFile(const std::string& path) {
  std::ifstream in(path);
  if (!in.is_open()) {
    return TT_ERROR(error::kInternal) << "Failed to open output file: " << path;
  }
  std::string contents;
  std::getline(in, contents);
  int64_t value = 0;
  if (!absl::SimpleAtoi(contents, &value)) {
    return TT_ERROR(error::kInternal)
           << "Failed to parse retained_kib from " << path << ": " << contents;
  }
  return value;
}

// Runs a single measurement mode in a fresh sequential child process via
// `posix_spawn` (rather than bare `fork()`, which aborts when background
// logging/streamz threads are already running) so the two paths cannot share
// allocator arenas or compiler caches.
absl::StatusOr<int64_t> RunWorkerInSubprocess(
    const std::string_view mode, const std::string_view out_filename) {
  const std::string out_path =
      absl::StrCat(testing::TempDir(), "/", out_filename);

  std::vector<std::string> env_storage;
  std::string existing_libtpu_args;
  if (environ != nullptr) {
    for (char** env = environ; *env != nullptr; ++env) {
      const std::string_view entry(*env);
      const size_t eq = entry.find('=');
      if (eq == std::string_view::npos) {
        continue;
      }
      const std::string_view key = entry.substr(0, eq);
      if (ShouldStripEnvVar(key)) {
        continue;
      }
      if (!TT_IS_INTERNAL_TORCH_TPU && key == "LIBTPU_INIT_ARGS") {
        existing_libtpu_args = std::string(entry.substr(eq + 1));
        continue;
      }
      env_storage.emplace_back(entry);
    }
  }
  env_storage.push_back(absl::StrCat("TESTBRIDGE_TEST_ONLY=", kTestFilterName));
  env_storage.push_back(absl::StrCat(kWorkerModeEnvVar, "=", mode));
  env_storage.push_back(absl::StrCat(kWorkerOutEnvVar, "=", out_path));
  // Enable metadata stripping on deserialization so the test measures the
  // Host DRAM savings from loading via LoadSerializedExecutable() vs.
  // retaining compile-time metadata in CompileAndLoad().
  if (!TT_IS_INTERNAL_TORCH_TPU) {
    const std::string libtpu_args =
        existing_libtpu_args.empty()
            ? std::string(kStripMetadataFlag)
            : absl::StrCat(existing_libtpu_args, " ", kStripMetadataFlag);
    env_storage.push_back(absl::StrCat("LIBTPU_INIT_ARGS=", libtpu_args));
  }

  std::vector<char*> envp;
  envp.reserve(env_storage.size() + 1);
  for (std::string& entry : env_storage) {
    envp.push_back(entry.data());
  }
  envp.push_back(nullptr);

  std::string exe = "/proc/self/exe";
  std::string strip_flag(kStripMetadataFlag);
  std::vector<char*> argv;
  argv.push_back(exe.data());
  if (TT_IS_INTERNAL_TORCH_TPU) {
    argv.push_back(strip_flag.data());
  }
  argv.push_back(nullptr);

  pid_t pid = 0;
  const int spawn_rc = posix_spawn(&pid, exe.c_str(), /*file_actions=*/nullptr,
                                   /*attrp=*/nullptr, argv.data(), envp.data());
  if (spawn_rc != 0) {
    return TT_ERROR(error::kInternal)
           << "posix_spawn failed with rc=" << spawn_rc;
  }

  int status = 0;
  pid_t waited = -1;
  do {
    waited = waitpid(pid, &status, 0);
  } while (waited < 0 && errno == EINTR);
  if (waited < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    return TT_ERROR(error::kInternal) << "Worker subprocess " << mode
                                      << " failed (status=" << status << ").";
  }
  return ReadInt64FromFile(out_path);
}

TEST(TpuSubsliceUtilsMemoryTest,
     CompileAndLoadMaybeSubsliceRetainsLessHostDramThanDirectCompileAndLoad) {
  const char* const worker_mode = std::getenv(kWorkerModeEnvVar);
  const char* const worker_out = std::getenv(kWorkerOutEnvVar);
  if (worker_mode != nullptr && worker_out != nullptr) {
    const std::string_view mode(worker_mode);
    ASSERT_TRUE(mode == kModeMaybeSubslice || mode == kModeDirectCompileAndLoad)
        << "Unknown worker mode: " << mode;
    TT_ASSERT_OK_AND_ASSIGN(
        const int64_t retained_kib,
        RunWorkerMeasurement(
            /*use_maybe_subslice=*/mode == kModeMaybeSubslice));
    std::ofstream out(worker_out);
    ASSERT_TRUE(out.is_open()) << "Failed to open " << worker_out;
    out << retained_kib << "\n";
    ASSERT_TRUE(out.good()) << "Failed writing to " << worker_out;
    return;
  }

#if defined(ADDRESS_SANITIZER) || defined(MEMORY_SANITIZER) || \
    defined(THREAD_SANITIZER)
  GTEST_SKIP() << "Host DRAM measurement is distorted under sanitizers.";
#endif
  TT_ASSERT_OK_AND_ASSIGN(
      const int64_t maybe_subslice_retained_kib,
      RunWorkerInSubprocess(kModeMaybeSubslice, "maybe_subslice.txt"));
  TT_ASSERT_OK_AND_ASSIGN(const int64_t direct_compile_and_load_retained_kib,
                          RunWorkerInSubprocess(kModeDirectCompileAndLoad,
                                                "direct_compile_and_load.txt"));

  RecordProperty("maybe_subslice_retained_kib", maybe_subslice_retained_kib);
  RecordProperty("direct_compile_and_load_retained_kib",
                 direct_compile_and_load_retained_kib);
  EXPECT_GT(direct_compile_and_load_retained_kib, 0);
  EXPECT_GT(maybe_subslice_retained_kib, 0);
  // Relative threshold (at least 25% savings; ~62% observed on TPU v5e)
  // avoids brittle hard-coded MiB limits across libtpu/XLA updates.
  EXPECT_LT(maybe_subslice_retained_kib,
            direct_compile_and_load_retained_kib * 3 / 4)
      << "Expected CompileAndLoadMaybeSubslice (" << maybe_subslice_retained_kib
      << " KiB) to retain at least 25% less Host DRAM than direct "
      << "CompileAndLoad (" << direct_compile_and_load_retained_kib << " KiB).";
}

}  // namespace
}  // namespace torch_tpu
