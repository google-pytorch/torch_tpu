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

#include "csrc/common/compilation_cache_test_utils.h"

#include <memory>
#include <optional>
#include <utility>

#include "absl/base/nullability.h"
#include "absl/log/absl_check.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/compilation.h"
#include "csrc/common/compilation_cache.h"
#include "csrc/common/compilation_spec.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/shape.h"
#include "csrc/common/unbounded_dynamic_kernel_registry.h"
#include "csrc/ops/op_names.h"
#include "xla/hlo/builder/xla_builder.h"
#include "xla/hlo/builder/xla_computation.h"
#include "xla/layout_util.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace torch_tpu {

void CompilationCacheTestHelper::RestartWithRegistry(
    const UnboundedDynamicKernelRegistry* absl_nonnull const registry) {
  absl::MutexLock lock(CompilationCache::cache_instance_mutex_);
  // Cannot call std::make_unique here as the ctor is private.
  CompilationCache::GetInstanceNoLock().reset(new CompilationCache(registry));
}

std::optional<CacheEntryStats>
CompilationCacheTestHelper::GetUnboundedDynamicCacheEntryStats(
    CompilationCache& cache, const CompilationCacheKey& key) {
  absl::MutexLock lock(cache.cache_mutex_);
  auto it = cache.unbounded_dynamic_cache_.find(key);
  if (it == cache.unbounded_dynamic_cache_.end()) {
    return std::nullopt;
  }
  return it->second.stats();
}

void CompilationCacheTestHelper::SetUnboundedDynamicKernelMode(
    CompilationCache& cache, const UnboundedDynamicKernelMode mode) {
  absl::MutexLock lock(cache.cache_mutex_);
  cache.unbounded_dynamic_kernel_mode_ = mode;
}

void CompilationCacheTestHelper::SetTier3ReadGraceTimeout(
    CompilationCache& cache, const absl::Duration timeout) {
  absl::MutexLock lock(cache.cache_mutex_);
  cache.tier3_read_grace_timeout_for_testing_ = timeout;
}

void CompilationCacheTestHelper::SetTier3Reader(
    CompilationCache& cache, CompilationCache::Tier3Reader reader) {
  absl::MutexLock lock(cache.cache_mutex_);
  cache.tier3_reader_for_testing_ =
      reader != nullptr ? std::make_shared<const CompilationCache::Tier3Reader>(
                              std::move(reader))
                        : nullptr;
}

void CompilationCacheTestHelper::SetTier3ReadDoneCallback(
    CompilationCache& cache, CompilationCache::Tier3ReadDoneCallback callback) {
  absl::MutexLock lock(cache.cache_mutex_);
  cache.tier3_read_done_for_testing_ =
      callback != nullptr
          ? std::make_shared<const CompilationCache::Tier3ReadDoneCallback>(
                std::move(callback))
          : nullptr;
}

bool CompilationCacheTestHelper::HasBackupCompilationPool(
    const CompilationCache& cache) {
  absl::MutexLock lock(cache.cache_mutex_);
  return cache.backup_compilation_pool_ != nullptr;
}

SharedLoadedExecutableWithMetadataFuture
CompilationCacheTestHelper::EnqueueStaticCompilation(
    CompilationCache& cache, const CompilationCacheKey& key,
    LoadedExecutableBuilder builder) {
  SharedLoadedExecutableWithMetadataFuture future;
  {
    absl::MutexLock lock(cache.cache_mutex_);
    future = cache.AddCacheEntry(key).executable_future;
  }
  cache.EnqueueCompilation(key, CompilationCache::CacheEntryKind::kStatic,
                           std::move(builder),
                           std::make_unique<xla::CompileOptions>());
  return future;
}

UnboundedDynamicExecutionMetadata MakeDummyDynamicMetadata() {
  return UnboundedDynamicExecutionMetadata{};
}

absl::StatusOr<std::unique_ptr<xla::PjRtLoadedExecutable>>
CreateDummyExecutable(xla::PjRtClient& client,
                      UniqueCompileOptions compile_options) {
  xla::XlaBuilder builder("dynamic_metadata_test");
  xla::Shape data_shape =
      xla::ShapeUtil::MakeShape(xla::F32, /*dimensions=*/{1});
  xla::LayoutUtil::SetToDefaultLayout(&data_shape);

  xla::XlaOp p0 = xla::Parameter(&builder, 0, data_shape, "input_0");

  TT_ASSIGN_OR_RETURN(xla::XlaComputation computation, builder.Build(p0));
  return client.CompileAndLoad(computation, std::move(*compile_options));
}

absl::StatusOr<std::unique_ptr<xla::PjRtLoadedExecutable>>
CreateFailingExecutable(xla::PjRtClient& client,
                        UniqueCompileOptions compile_options) {
  return TT_ERROR(  // ERROR_COV_INFEASIBLE=test utility function
             error::kInternal)
         << "Kernel build failed.";
}

void RegisterDummyKernel(
    UnboundedDynamicKernelRegistry& registry, const OpName op_name,
    const CompilationCacheKey& storage_key,
    absl::StatusOr<std::unique_ptr<xla::PjRtLoadedExecutable>> (*const build)(
        xla::PjRtClient&, UniqueCompileOptions),
    const DummyKernelLoading loading,
    int* absl_nullable const make_metadata_count) {
  const bool enabled_by_default =
      loading == DummyKernelLoading::kEnabledByDefault;
  ABSL_CHECK_OK(  // CRASH_OK=test setup bug
      registry.RegisterKernel(KernelBuilderRegistration{
          .op_name = op_name,
          .is_compatible = [](const UnboundedDynamicKernelRequest& request) {
            return request.input_shapes.size() == 1 &&
                   request.input_shapes[0].dimensions().size() == 2 &&
                   request.output_shapes.size() == 1 &&
                   request.output_shapes[0].dimensions().size() == 2;
          },
          .builder = [storage_key, build, enabled_by_default,
                      make_metadata_count](const UnboundedDynamicKernelRequest&)
              -> std::optional<UnboundedDynamicKernel> {
            return UnboundedDynamicKernel{
                .key = storage_key,
                .build = build,
                .make_metadata = [make_metadata_count]() {
                  if (make_metadata_count != nullptr) {
                    ++(*make_metadata_count);
                  }
                  return MakeDummyDynamicMetadata();
                },
                .enabled_by_default = enabled_by_default,
            };
          },
      }));
}

}  // namespace torch_tpu
