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

// Tests for the CompilationCache that enable the tier-2 and tier-3 caches.
// Their env vars are read once per process, so these tests live in their own
// test target instead of compilation_cache_test.

#include <unistd.h>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include "absl/cleanup/cleanup.h"
#include "absl/log/absl_check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/mutex.h"
#include "absl/synchronization/notification.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/compilation.h"
#include "csrc/common/compilation_cache.h"
#include "csrc/common/compilation_cache_test_utils.h"
#include "csrc/common/compilation_cache_utils.h"
#include "csrc/common/compilation_spec.h"
#include "csrc/common/compile_options_key.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/env_vars.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/shape.h"
#include "csrc/common/tier2_compilation_cache.h"
#include "csrc/common/tier3_compilation_cache.h"
#include "csrc/common/unbounded_dynamic_kernel_registry.h"
#include "csrc/ops/op_names.h"
#include "csrc/pjrt/pjrt_state.h"
#include "gtest/gtest.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_executable.h"

namespace torch_tpu {

class CompilationCacheTestHelper {
 public:
  static void SetTier3ReadGraceTimeout(CompilationCache& cache,
                                       const absl::Duration timeout) {
    absl::MutexLock lock(cache.cache_mutex_);
    cache.tier3_read_grace_timeout_for_testing_ = timeout;
  }

  static void SetTier3Reader(CompilationCache& cache,
                             CompilationCache::Tier3Reader reader) {
    absl::MutexLock lock(cache.cache_mutex_);
    cache.tier3_reader_for_testing_ =
        reader != nullptr
            ? std::make_shared<const CompilationCache::Tier3Reader>(
                  std::move(reader))
            : nullptr;
  }

  static void SetTier3ReadDoneCallback(
      CompilationCache& cache,
      CompilationCache::Tier3ReadDoneCallback callback) {
    absl::MutexLock lock(cache.cache_mutex_);
    cache.tier3_read_done_for_testing_ =
        callback != nullptr
            ? std::make_shared<const CompilationCache::Tier3ReadDoneCallback>(
                  std::move(callback))
            : nullptr;
  }

  static bool HasBackupCompilationPool(const CompilationCache& cache) {
    absl::MutexLock lock(cache.cache_mutex_);
    return cache.backup_compilation_pool_ != nullptr;
  }

  static SharedLoadedExecutableWithMetadataFuture EnqueueStaticCompilation(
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
};

namespace {

CompilationCacheKey MakeStaticKey(const uint64_t extentless_key) {
  return CompilationCacheKey(
      GraphKey(ExtentlessKey(extentless_key), DimensionsKey({1})),
      CompileOptionsKey({}));
}

LoadedExecutableBuilder MakeUnexpectedCompileBuilder() {
  return [](xla::PjRtClient&, UniqueCompileOptions)
             -> absl::StatusOr<std::unique_ptr<xla::PjRtLoadedExecutable>> {
    return absl::Status(error::kInternal,
                        "unexpected local compilation on cache hit");
  };
}

class TieredCompilationCacheTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    // Use a unique name so that entries from previous runs can't be hit.
    const std::string name = absl::StrCat("compilation_cache_tiered_test_",
                                          absl::ToUnixNanos(absl::Now()));
    SafeSetEnv<kTorchTpuTier2CompilationCacheEnvVar>(name);
    SafeSetEnv<kTorchTpuTier3CompilationCacheRootEnvVar>(
        absl::StrCat(testing::TempDir(), "/", name));
    // Unbounded dynamic kernels are loaded from the registry by default
    // (TORCH_TPU_INTERNAL_USE_UNBOUNDED_DYNAMIC_KERNELS is unset), which these
    // tests rely on.
  }

  TieredCompilationCacheTest() {
    PjrtBackend::GetInstance().SetPjRtInitializationOptions(
        {.device_type = "tpu"});
    ABSL_CHECK_OK(PjrtBackend::GetInstance().EnsureInitialized());
    CompilationCache::Restart();
  }

  // Registers a dummy kernel under `key` and returns the lookup key that
  // resolves to it (same extentless key, different dimensions).
  static CompilationCacheKey RegisterAndMakeLookupKey(
      const CompilationCacheKey& key) {
    RegisterDummyKernel(key);
    return CompilationCacheKey(
        GraphKey(key.graph_key().extentless_key(), DimensionsKey({128, 128})),
        key.compile_options_key());
  }

  // Looks `lookup_key` up with shapes the dummy kernel accepts. The traced
  // computation must never be built: the registered kernel is used instead.
  static absl::Status GetOrCompileDummy(CompilationCache& cache,
                                        const CompilationCacheKey& lookup_key) {
    TT_ASSIGN_OR_RETURN(
        CompiledKernel kernel,
        cache.GetOrCompile(
            lookup_key, {Shape(Dimensions({128, 128}), mlir::ElementType::F32)},
            {Shape(Dimensions({128, 128}), mlir::ElementType::F32)},
            [](mlir::MLIRContext&)
                -> absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> {
              return TT_ERROR(error::kInternal)
                     << "The traced computation must not be built when a "
                        "compatible unbounded dynamic kernel is registered.";
            },
            std::make_unique<xla::CompileOptions>(),
            UnboundedDynamicOpInfo{.op_name = OpName::kNonzero}));
    return kernel.fixed_shape_kernel.get().status();
  }
};

TEST_F(TieredCompilationCacheTest, UnboundedDynamicCacheTier2Hit) {
  CompilationCache& cache = CompilationCache::GetInstance();
  const CompilationCacheKey key(GraphKey(ExtentlessKey(2), DimensionsKey({})),
                                CompileOptionsKey({}), /*id_key=*/2);
  const CompilationCacheKey lookup_key = RegisterAndMakeLookupKey(key);
  EXPECT_TRUE(GetOrCompileDummy(cache, lookup_key).ok());
  EXPECT_EQ(cache.GetCacheStats().num_compilations, 1);

  // Evict the in-memory cache, and remove the tier-3 entry so that only a
  // tier-2 hit can avoid recompilation.
  cache.EvictAll();
  ASSERT_EQ(unlink(GetTier3CacheEntryPath(key).c_str()), 0);

  EXPECT_TRUE(GetOrCompileDummy(cache, lookup_key).ok());
  EXPECT_EQ(cache.GetCacheStats().num_compilations, 1);
}

TEST_F(TieredCompilationCacheTest, UnboundedDynamicCacheTier3Hit) {
  const CompilationCacheKey key(GraphKey(ExtentlessKey(3), DimensionsKey({})),
                                CompileOptionsKey({}), /*id_key=*/3);
  const CompilationCacheKey lookup_key = RegisterAndMakeLookupKey(key);
  {
    CompilationCache& cache = CompilationCache::GetInstance();
    EXPECT_TRUE(GetOrCompileDummy(cache, lookup_key).ok());
    EXPECT_EQ(cache.GetCacheStats().num_compilations, 1);
  }

  // Drain the compilation pool so the async tier-3 write finishes before
  // removing tier-2 and forcing a tier-3 lookup.
  CompilationCache::Restart();
  ASSERT_EQ(unlink(GetTier2CacheEntryPath(key).c_str()), 0);

  CompilationCache& cache = CompilationCache::GetInstance();
  EXPECT_TRUE(GetOrCompileDummy(cache, lookup_key).ok());
  // Tier-3 read-first completes without scheduling a backup compilation.
  EXPECT_EQ(cache.GetCacheStats().num_compilations, 0);

  // Wait for tier-2 backfill to finish and release the entry lock, then evict
  // tier-1 and remove tier-3 so only the backfilled tier-2 entry avoids
  // recompilation.
  {
    Tier2CacheEntryLock barrier(key);
  }
  cache.EvictAll();
  ASSERT_EQ(unlink(GetTier3CacheEntryPath(key).c_str()), 0);

  EXPECT_TRUE(GetOrCompileDummy(cache, lookup_key).ok());
  EXPECT_EQ(cache.GetCacheStats().num_compilations, 0);
}

TEST_F(TieredCompilationCacheTest, Tier3FastHitSkipsBackupCompile) {
  const CompilationCacheKey key = MakeStaticKey(10);
  {
    CompilationCache& cache = CompilationCache::GetInstance();
    const SharedLoadedExecutableWithMetadataFuture future =
        CompilationCacheTestHelper::EnqueueStaticCompilation(
            cache, key, CreateDummyExecutable);
    ASSERT_TRUE(future.get().ok());
    EXPECT_EQ(cache.GetCacheStats().num_compilations, 1);
    EXPECT_FALSE(CompilationCacheTestHelper::HasBackupCompilationPool(cache));
  }
  // Restart joins the compilation pool so tier-3 write finishes before lookup.
  CompilationCache::Restart();
  ASSERT_EQ(unlink(GetTier2CacheEntryPath(key).c_str()), 0);

  CompilationCache& cache = CompilationCache::GetInstance();
  const SharedLoadedExecutableWithMetadataFuture hit_future =
      CompilationCacheTestHelper::EnqueueStaticCompilation(
          cache, key, MakeUnexpectedCompileBuilder());
  ASSERT_TRUE(hit_future.get().ok());
  // Wait for tier-2 backfill to finish and release the entry lock.
  {
    Tier2CacheEntryLock barrier(key);
  }
  EXPECT_EQ(cache.GetCacheStats().num_compilations, 0);
  EXPECT_FALSE(CompilationCacheTestHelper::HasBackupCompilationPool(cache));
  EXPECT_EQ(access(GetTier2CacheEntryPath(key).c_str(), F_OK), 0);

  // Verify the backfilled tier-2 bytes load cleanly without tier-3.
  cache.EvictAll();
  ASSERT_EQ(unlink(GetTier3CacheEntryPath(key).c_str()), 0);
  const SharedLoadedExecutableWithMetadataFuture tier2_future =
      CompilationCacheTestHelper::EnqueueStaticCompilation(
          cache, key, MakeUnexpectedCompileBuilder());
  EXPECT_TRUE(tier2_future.get().ok());
  EXPECT_EQ(cache.GetCacheStats().num_compilations, 0);
}

TEST_F(TieredCompilationCacheTest,
       Tier3FastMissCompilesDirectlyWithoutWaitingTimeout) {
  const CompilationCacheKey key = MakeStaticKey(11);
  {
    CompilationCache& cache = CompilationCache::GetInstance();
    CompilationCacheTestHelper::SetTier3ReadGraceTimeout(cache,
                                                         absl::Minutes(5));
    const SharedLoadedExecutableWithMetadataFuture future =
        CompilationCacheTestHelper::EnqueueStaticCompilation(
            cache, key, CreateDummyExecutable);
    ASSERT_TRUE(future.get().ok());
    EXPECT_EQ(cache.GetCacheStats().num_compilations, 1);
    EXPECT_FALSE(CompilationCacheTestHelper::HasBackupCompilationPool(cache));
  }
  CompilationCache::Restart();
  EXPECT_EQ(access(GetTier2CacheEntryPath(key).c_str(), F_OK), 0);
  EXPECT_EQ(access(GetTier3CacheEntryPath(key).c_str(), F_OK), 0);
}

TEST_F(TieredCompilationCacheTest,
       Tier3CorruptEntryFallsBackToCompileAndRepairs) {
  const CompilationCacheKey key = MakeStaticKey(12);
  ASSERT_EQ(
      AtomicWriteToCacheFile(GetTier3CacheEntryPath(key), "corrupt_tier3_data"),
      absl::OkStatus());

  {
    CompilationCache& cache = CompilationCache::GetInstance();
    const SharedLoadedExecutableWithMetadataFuture future =
        CompilationCacheTestHelper::EnqueueStaticCompilation(
            cache, key, CreateDummyExecutable);
    ASSERT_TRUE(future.get().ok());
    EXPECT_EQ(cache.GetCacheStats().num_compilations, 1);
    EXPECT_FALSE(CompilationCacheTestHelper::HasBackupCompilationPool(cache));
  }
  // Restart joins the compilation pool so the repaired tier-3 file is on disk.
  CompilationCache::Restart();
  ASSERT_EQ(unlink(GetTier2CacheEntryPath(key).c_str()), 0);

  CompilationCache& cache = CompilationCache::GetInstance();
  const SharedLoadedExecutableWithMetadataFuture repaired_future =
      CompilationCacheTestHelper::EnqueueStaticCompilation(
          cache, key, MakeUnexpectedCompileBuilder());
  EXPECT_TRUE(repaired_future.get().ok());
  EXPECT_EQ(cache.GetCacheStats().num_compilations, 0);
}

TEST_F(TieredCompilationCacheTest,
       Tier3SlowHitWithinTimeoutSkipsBackupCompile) {
  const CompilationCacheKey key = MakeStaticKey(13);
  {
    CompilationCache& cache = CompilationCache::GetInstance();
    ASSERT_TRUE(CompilationCacheTestHelper::EnqueueStaticCompilation(
                    cache, key, CreateDummyExecutable)
                    .get()
                    .ok());
  }
  CompilationCache::Restart();
  const absl::StatusOr<std::string> valid_bytes = ReadFromTier3Cache(key);
  ASSERT_TRUE(valid_bytes.ok()) << valid_bytes.status();
  ASSERT_EQ(unlink(GetTier2CacheEntryPath(key).c_str()), 0);

  absl::Notification reader_started;
  absl::Notification release_reader;
  const absl::Cleanup cleanup = [&]() {
    if (!release_reader.HasBeenNotified()) {
      release_reader.Notify();
    }
    CompilationCache::Restart();
  };

  CompilationCache& cache = CompilationCache::GetInstance();
  CompilationCacheTestHelper::SetTier3ReadGraceTimeout(cache,
                                                       absl::Seconds(30));
  CompilationCacheTestHelper::SetTier3Reader(
      cache,
      [&reader_started, &release_reader, bytes = *valid_bytes](
          const CompilationCacheKey&) -> absl::StatusOr<std::string> {
        reader_started.Notify();
        release_reader.WaitForNotification();
        return bytes;
      });

  const SharedLoadedExecutableWithMetadataFuture future =
      CompilationCacheTestHelper::EnqueueStaticCompilation(
          cache, key, MakeUnexpectedCompileBuilder());
  reader_started.WaitForNotification();
  release_reader.Notify();
  ASSERT_TRUE(future.get().ok());
  {
    Tier2CacheEntryLock barrier(key);
  }
  EXPECT_EQ(cache.GetCacheStats().num_compilations, 0);
  EXPECT_FALSE(CompilationCacheTestHelper::HasBackupCompilationPool(cache));
  EXPECT_EQ(access(GetTier2CacheEntryPath(key).c_str(), F_OK), 0);
}

TEST_F(TieredCompilationCacheTest, Tier3ReadTimeoutTriggersBackupCompile) {
  const CompilationCacheKey key = MakeStaticKey(14);
  absl::Notification reader_started;
  absl::Notification unblock_reader;
  const absl::Cleanup release_reader = [&]() {
    if (!unblock_reader.HasBeenNotified()) {
      unblock_reader.Notify();
    }
    CompilationCache::Restart();
  };

  CompilationCache& cache = CompilationCache::GetInstance();
  CompilationCacheTestHelper::SetTier3ReadGraceTimeout(cache,
                                                       absl::Milliseconds(50));
  CompilationCacheTestHelper::SetTier3Reader(
      cache,
      [&reader_started, &unblock_reader](
          const CompilationCacheKey&) -> absl::StatusOr<std::string> {
        reader_started.Notify();
        unblock_reader.WaitForNotification();
        return absl::Status(error::kNotFound, "late miss");
      });

  // Gate the backup compile on `reader_started` so a delayed reader thread
  // wakeup cannot race ahead and bail out before recording `reader_started`.
  const SharedLoadedExecutableWithMetadataFuture future =
      CompilationCacheTestHelper::EnqueueStaticCompilation(
          cache, key,
          [&reader_started](xla::PjRtClient& client,
                            UniqueCompileOptions options) {
            reader_started.WaitForNotification();
            return CreateDummyExecutable(client, std::move(options));
          });
  ASSERT_TRUE(future.get().ok());
  {
    Tier2CacheEntryLock barrier(key);
  }
  EXPECT_TRUE(reader_started.HasBeenNotified());
  EXPECT_FALSE(unblock_reader.HasBeenNotified());
  EXPECT_EQ(cache.GetCacheStats().num_compilations, 1);
  EXPECT_TRUE(CompilationCacheTestHelper::HasBackupCompilationPool(cache));
  EXPECT_EQ(access(GetTier2CacheEntryPath(key).c_str(), F_OK), 0);

  // Drain the compilation pool before verifying tier-3 write was skipped.
  unblock_reader.Notify();
  CompilationCache::Restart();
  EXPECT_NE(access(GetTier3CacheEntryPath(key).c_str(), F_OK), 0);
}

TEST_F(TieredCompilationCacheTest, Tier3LateHitBeatsSlowBackupCompile) {
  const CompilationCacheKey key = MakeStaticKey(15);
  {
    CompilationCache& cache = CompilationCache::GetInstance();
    ASSERT_TRUE(CompilationCacheTestHelper::EnqueueStaticCompilation(
                    cache, key, CreateDummyExecutable)
                    .get()
                    .ok());
  }
  CompilationCache::Restart();
  const absl::StatusOr<std::string> valid_bytes = ReadFromTier3Cache(key);
  ASSERT_TRUE(valid_bytes.ok()) << valid_bytes.status();
  ASSERT_EQ(unlink(GetTier2CacheEntryPath(key).c_str()), 0);
  ASSERT_EQ(unlink(GetTier3CacheEntryPath(key).c_str()), 0);

  absl::Notification tier3_go;
  absl::Notification backup_started;
  absl::Notification backup_go;
  const absl::Cleanup release_all = [&]() {
    if (!tier3_go.HasBeenNotified()) {
      tier3_go.Notify();
    }
    if (!backup_go.HasBeenNotified()) {
      backup_go.Notify();
    }
    CompilationCache::Restart();
  };

  CompilationCache& cache = CompilationCache::GetInstance();
  CompilationCacheTestHelper::SetTier3ReadGraceTimeout(cache,
                                                       absl::Milliseconds(20));
  CompilationCacheTestHelper::SetTier3Reader(
      cache,
      [&tier3_go, bytes = *valid_bytes](
          const CompilationCacheKey&) -> absl::StatusOr<std::string> {
        tier3_go.WaitForNotification();
        return bytes;
      });

  const SharedLoadedExecutableWithMetadataFuture future =
      CompilationCacheTestHelper::EnqueueStaticCompilation(
          cache, key,
          [&backup_started, &backup_go](xla::PjRtClient& client,
                                        UniqueCompileOptions options) {
            backup_started.Notify();
            backup_go.WaitForNotification();
            return CreateDummyExecutable(client, std::move(options));
          });

  // Wait until the grace timeout fires and backup compilation begins, then let
  // the late tier-3 read win while backup compilation is still blocked.
  backup_started.WaitForNotification();
  tier3_go.Notify();

  ASSERT_TRUE(future.get().ok());
  {
    Tier2CacheEntryLock barrier(key);
  }
  EXPECT_FALSE(backup_go.HasBeenNotified());
  EXPECT_TRUE(CompilationCacheTestHelper::HasBackupCompilationPool(cache));
  EXPECT_EQ(access(GetTier2CacheEntryPath(key).c_str(), F_OK), 0);

  // Drain pools and verify tier-3 was not rewritten after a late tier-3 hit.
  backup_go.Notify();
  CompilationCache::Restart();
  EXPECT_NE(access(GetTier3CacheEntryPath(key).c_str(), F_OK), 0);
}

TEST_F(TieredCompilationCacheTest,
       Tier3LateCorruptEntryAfterTimeoutRepairsTier3) {
  const CompilationCacheKey key = MakeStaticKey(17);
  ASSERT_EQ(
      AtomicWriteToCacheFile(GetTier3CacheEntryPath(key), "corrupt_tier3_data"),
      absl::OkStatus());

  absl::Notification reader_go;
  absl::Notification read_done;
  absl::Notification backup_started;
  absl::Notification backup_go;
  const absl::Cleanup release_all = [&]() {
    if (!reader_go.HasBeenNotified()) {
      reader_go.Notify();
    }
    if (!backup_go.HasBeenNotified()) {
      backup_go.Notify();
    }
    CompilationCache::Restart();
  };

  {
    CompilationCache& cache = CompilationCache::GetInstance();
    CompilationCacheTestHelper::SetTier3ReadGraceTimeout(
        cache, absl::Milliseconds(20));
    CompilationCacheTestHelper::SetTier3Reader(
        cache,
        [&reader_go](
            const CompilationCacheKey&) -> absl::StatusOr<std::string> {
          reader_go.WaitForNotification();
          return std::string("corrupt_tier3_data");
        });
    CompilationCacheTestHelper::SetTier3ReadDoneCallback(
        cache, [&read_done]() { read_done.Notify(); });

    const SharedLoadedExecutableWithMetadataFuture future =
        CompilationCacheTestHelper::EnqueueStaticCompilation(
            cache, key,
            [&backup_started, &backup_go](xla::PjRtClient& client,
                                          UniqueCompileOptions options) {
              backup_started.Notify();
              backup_go.WaitForNotification();
              return CreateDummyExecutable(client, std::move(options));
            });

    // Wait for the timeout to start backup compilation, then let the late
    // tier-3 read return corrupt bytes and fail deserialization before
    // unblocking backup compilation so tier-3 is repaired.
    backup_started.WaitForNotification();
    reader_go.Notify();
    read_done.WaitForNotification();
    backup_go.Notify();

    ASSERT_TRUE(future.get().ok());
    EXPECT_EQ(cache.GetCacheStats().num_compilations, 1);
    EXPECT_TRUE(CompilationCacheTestHelper::HasBackupCompilationPool(cache));
  }

  // Drain pools so the repaired tier-3 file is on disk, then verify a pure
  // tier-3 hit succeeds without recompiling.
  CompilationCache::Restart();
  ASSERT_EQ(access(GetTier3CacheEntryPath(key).c_str(), F_OK), 0);
  ASSERT_EQ(unlink(GetTier2CacheEntryPath(key).c_str()), 0);

  CompilationCache& cache = CompilationCache::GetInstance();
  const SharedLoadedExecutableWithMetadataFuture repaired_future =
      CompilationCacheTestHelper::EnqueueStaticCompilation(
          cache, key, MakeUnexpectedCompileBuilder());
  EXPECT_TRUE(repaired_future.get().ok());
  EXPECT_EQ(cache.GetCacheStats().num_compilations, 0);
}

TEST_F(TieredCompilationCacheTest,
       Tier3FirstTimeoutDuringShutdownDoesNotCrash) {
  const CompilationCacheKey key = MakeStaticKey(18);
  absl::Notification read_started;
  absl::Notification read_release;
  absl::Notification backup_ran;
  const absl::Cleanup release_all = [&]() {
    if (!read_release.HasBeenNotified()) {
      read_release.Notify();
    }
    CompilationCache::Restart();
  };

  SharedLoadedExecutableWithMetadataFuture future;
  {
    CompilationCache& cache = CompilationCache::GetInstance();
    CompilationCacheTestHelper::SetTier3ReadGraceTimeout(
        cache, absl::Milliseconds(100));
    CompilationCacheTestHelper::SetTier3Reader(
        cache,
        [&read_started, &read_release](
            const CompilationCacheKey&) -> absl::StatusOr<std::string> {
          read_started.Notify();
          read_release.WaitForNotification();
          return absl::Status(error::kNotFound, "stalled");
        });

    // Gate backup compilation on `read_started` so a delayed reader thread
    // wakeup cannot race behind backup completion and skip notifying
    // `read_started`.
    future = CompilationCacheTestHelper::EnqueueStaticCompilation(
        cache, key,
        [&read_started, &backup_ran, &read_release](
            xla::PjRtClient& client, UniqueCompileOptions options) {
          read_started.WaitForNotification();
          backup_ran.Notify();
          read_release.Notify();
          return CreateDummyExecutable(client, std::move(options));
        });

    // Wait until the tier-3 read is in flight, then destroy the cache so the
    // first grace timeout fires while `~CompilationCache()` is joining
    // `compilation_pool_`.
    read_started.WaitForNotification();
  }
  CompilationCache::Restart();
  EXPECT_TRUE(future.get().ok());
  EXPECT_TRUE(backup_ran.HasBeenNotified());
}

TEST_F(TieredCompilationCacheTest, Tier3LateFailureAfterTimeoutPopulatesTier3) {
  const CompilationCacheKey key = MakeStaticKey(16);
  absl::Notification reader_go;
  absl::Notification read_done;
  absl::Notification backup_started;
  absl::Notification backup_go;
  const absl::Cleanup release_all = [&]() {
    if (!reader_go.HasBeenNotified()) {
      reader_go.Notify();
    }
    if (!backup_go.HasBeenNotified()) {
      backup_go.Notify();
    }
    CompilationCache::Restart();
  };

  {
    CompilationCache& cache = CompilationCache::GetInstance();
    CompilationCacheTestHelper::SetTier3ReadGraceTimeout(
        cache, absl::Milliseconds(20));
    CompilationCacheTestHelper::SetTier3Reader(
        cache,
        [&reader_go](
            const CompilationCacheKey&) -> absl::StatusOr<std::string> {
          reader_go.WaitForNotification();
          return absl::Status(error::kNotFound, "late miss");
        });
    CompilationCacheTestHelper::SetTier3ReadDoneCallback(
        cache, [&read_done]() { read_done.Notify(); });

    const SharedLoadedExecutableWithMetadataFuture future =
        CompilationCacheTestHelper::EnqueueStaticCompilation(
            cache, key,
            [&backup_started, &backup_go](xla::PjRtClient& client,
                                          UniqueCompileOptions options) {
              backup_started.Notify();
              backup_go.WaitForNotification();
              return CreateDummyExecutable(client, std::move(options));
            });

    // Wait for the timeout to start backup compilation, then fail the late
    // tier-3 read and wait for `Tier3ReadState::RunRead` to record the failure
    // before unblocking backup compilation so `should_write_tier3` is set.
    backup_started.WaitForNotification();
    reader_go.Notify();
    read_done.WaitForNotification();
    backup_go.Notify();

    ASSERT_TRUE(future.get().ok());
    EXPECT_EQ(cache.GetCacheStats().num_compilations, 1);
  }

  // Drain pools so the post-backup tier-3 write is on disk, then verify a pure
  // tier-3 hit succeeds without recompiling.
  CompilationCache::Restart();
  ASSERT_EQ(access(GetTier3CacheEntryPath(key).c_str(), F_OK), 0);
  ASSERT_EQ(unlink(GetTier2CacheEntryPath(key).c_str()), 0);

  CompilationCache& cache = CompilationCache::GetInstance();
  const SharedLoadedExecutableWithMetadataFuture hit_future =
      CompilationCacheTestHelper::EnqueueStaticCompilation(
          cache, key, MakeUnexpectedCompileBuilder());
  EXPECT_TRUE(hit_future.get().ok());
  EXPECT_EQ(cache.GetCacheStats().num_compilations, 0);
}

}  // namespace
}  // namespace torch_tpu
