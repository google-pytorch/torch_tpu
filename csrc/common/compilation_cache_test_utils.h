/*
 * Copyright 2025 Google LLC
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

#ifndef TORCH_TPU_CSRC_COMMON_COMPILATION_CACHE_TEST_UTILS_H_
#define TORCH_TPU_CSRC_COMMON_COMPILATION_CACHE_TEST_UTILS_H_

#include <memory>
#include <optional>

#include "absl/base/nullability.h"
#include "absl/status/statusor.h"
#include "absl/time/time.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/compilation.h"
#include "csrc/common/compilation_cache.h"
#include "csrc/common/compilation_spec.h"
#include "csrc/common/unbounded_dynamic_kernel_registry.h"
#include "csrc/ops/op_names.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_executable.h"

namespace torch_tpu {

// Friend class of `CompilationCache` that gives tests access to its private
// members.
class CompilationCacheTestHelper {
 public:
  // Replaces the `CompilationCache` singleton with a new instance that looks up
  // unbounded dynamic kernels in `*registry` instead of
  // `UnboundedDynamicKernelRegistry::GetInstance()`. `*registry` must outlive
  // the new instance; call `CompilationCache::Restart()` or
  // `CompilationCache::ShutDown()` before destroying `*registry`.
  static void RestartWithRegistry(
      const UnboundedDynamicKernelRegistry* absl_nonnull registry);

  // Returns the stats of the unbounded dynamic cache entry for `key` in
  // `cache`, or nullopt if there is no such entry.
  static std::optional<CacheEntryStats> GetUnboundedDynamicCacheEntryStats(
      CompilationCache& cache, const CompilationCacheKey& key);

  // Overrides the value read from
  // TORCH_TPU_INTERNAL_USE_UNBOUNDED_DYNAMIC_KERNELS, which is memoized and
  // thus cannot be toggled per test.
  static void SetUnboundedDynamicKernelMode(CompilationCache& cache,
                                            UnboundedDynamicKernelMode mode);

  // Overrides `kDefaultTier3ReadGraceTimeout` for tier-3 timeout tests.
  static void SetTier3ReadGraceTimeout(CompilationCache& cache,
                                       absl::Duration timeout);

  // Overrides `ReadFromTier3Cache` for tier-3 tests.
  static void SetTier3Reader(CompilationCache& cache,
                             CompilationCache::Tier3Reader reader);

  // Installs a callback invoked when `Tier3ReadState::RunRead` finishes.
  static void SetTier3ReadDoneCallback(
      CompilationCache& cache,
      CompilationCache::Tier3ReadDoneCallback callback);

  // Returns whether `cache` has started its backup compilation pool.
  static bool HasBackupCompilationPool(const CompilationCache& cache);

  // Enqueues a static compilation directly for tier-3 tests.
  static SharedLoadedExecutableWithMetadataFuture EnqueueStaticCompilation(
      CompilationCache& cache, const CompilationCacheKey& key,
      LoadedExecutableBuilder builder);
};

// Returns dummy unbounded dynamic execution metadata.
UnboundedDynamicExecutionMetadata MakeDummyDynamicMetadata();

// Compiles a trivial identity computation with `client`.
absl::StatusOr<std::unique_ptr<xla::PjRtLoadedExecutable>>
CreateDummyExecutable(xla::PjRtClient& client,
                      UniqueCompileOptions compile_options);

// Always fails, for tests that need a registered kernel whose build fails.
absl::StatusOr<std::unique_ptr<xla::PjRtLoadedExecutable>>
CreateFailingExecutable(xla::PjRtClient& client,
                        UniqueCompileOptions compile_options);

// How the compilation cache treats a dummy kernel, as recorded in
// `UnboundedDynamicKernel::enabled_by_default`.
enum class DummyKernelLoading {
  kEnabledByDefault,  // Loaded unless the mode is `kNone`.
  kOptIn,             // Loaded only in mode `kAll`.
};

// Registers a dummy kernel builder in `registry` for `op_name` that accepts
// exactly one rank-2 input and one rank-2 output, builds a kernel with
// `storage_key` and `build`, and increments `*make_metadata_count` (if
// non-null) whenever `make_metadata` is invoked.
void RegisterDummyKernel(
    UnboundedDynamicKernelRegistry& registry, OpName op_name,
    const CompilationCacheKey& storage_key,
    absl::StatusOr<std::unique_ptr<xla::PjRtLoadedExecutable>> (*build)(
        xla::PjRtClient&, UniqueCompileOptions) = CreateDummyExecutable,
    DummyKernelLoading loading = DummyKernelLoading::kEnabledByDefault,
    int* absl_nullable make_metadata_count = nullptr);

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_COMMON_COMPILATION_CACHE_TEST_UTILS_H_
