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

#include "csrc/common/compilation_cache.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/base/log_severity.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/inlined_vector.h"
#include "absl/flags/declare.h"
#include "absl/flags/flag.h"
#include "absl/log/absl_check.h"
#include "absl/log/absl_log.h"
#include "absl/log/scoped_mock_log.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/compilation.h"
#include "csrc/common/compilation_cache_test_utils.h"
#include "csrc/common/compilation_spec.h"
#include "csrc/common/compile_options_key.h"
#include "csrc/common/contain.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/fingerprint_utils.h"
#include "csrc/common/flags.h"
#include "csrc/common/shape.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/common/unbounded_dynamic_kernel_registry.h"
#include "csrc/common/utils.h"
#include "csrc/experimental/precompiled_kernels/kernel_utils.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/pjrt/pjrt_state.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_executable.h"

ABSL_DECLARE_FLAG(bool, torch_tpu_internal_enable_compilation_container);

namespace torch_tpu {
namespace {

using testing::MatchesRegex;

CompilationCacheKey DummyKey(int key = 0) {
  return CompilationCacheKey(GraphKey(ExtentlessKey(key), DimensionsKey({})),
                             CompileOptionsKey(0));
}

TEST(PerfStatsPrinterTest, EmptyPerEntry) {
  PerfStats stats;
  stats.num_cache_reqs = 10;
  stats.num_cache_hits = 5;
  stats.num_compilations = 3;
  stats.num_unbounded_dynamic_hits = 4;
  EXPECT_EQ(absl::StrCat(stats),
            "num_cache_reqs=10\nnum_cache_hits=5 "
            "{50.0%}\nnum_compilations=3\n"
            "num_unbounded_dynamic_hits=4\n"
            "peak_compilation_memory_bytes=unknown\n");
}

TEST(PerfStatsPrinterTest, WithPerEntry) {
  PerfStats stats;
  stats.num_cache_reqs = 10;
  stats.num_cache_hits = 5;
  stats.num_compilations = 2;
  stats.per_entry_stats.push_back({
      {.compilation_duration = absl::Milliseconds(100),
       .last_read = absl::FromUnixMillis(1000),
       .read_count = 10},
      DummyKey(),
  });
  stats.per_entry_stats.push_back({
      {.compilation_duration = absl::Milliseconds(50),
       .last_read = absl::FromUnixMillis(2000),
       .read_count = 5},
      DummyKey(),
  });
  // NOLINTBEGIN
  static constexpr std::string_view kExpected = R"(num_cache_reqs=10
num_cache_hits=5 {50.0%}
num_compilations=2
num_unbounded_dynamic_hits=0
peak_compilation_memory_bytes=unknown
num_compilation_events=2
sum_compilation_time=150ms
)";
  // NOLINTEND
  EXPECT_EQ(absl::StrCat(stats), kExpected);
}

TEST(CacheEntryStatsPrinterTest, Works) {
  CacheEntryStats stats;
  stats.compilation_duration = absl::Milliseconds(100);
  stats.last_read = absl::FromUnixMillis(1000);
  stats.read_count = 10;
  EXPECT_THAT(absl::StrCat(stats),
              MatchesRegex(
                  // The timestamp print-out depends on the system time zone, so
                  // we can't match it exactly.
                  "compilation_duration=100ms, last_read=.+, read_count=10"));
}

class CompilationCacheTest : public testing::Test {
 protected:
  void SetUp() override {
    PjrtBackend::GetInstance().SetPjRtInitializationOptions(
        {.device_type = "tpu"});
    ABSL_CHECK_OK(PjrtBackend::GetInstance().EnsureInitialized());
    CompilationCacheTestHelper::RestartWithRegistry(&registry_);
  }

  void TearDown() override { CompilationCache::Restart(); }

  // Declared before `registry_` so captured counter pointers outlive the
  // registered lambdas.
  int make_metadata_count_ = 0;
  UnboundedDynamicKernelRegistry registry_;
};

TEST_F(CompilationCacheTest, DumpOnMissMode) {
  CompilationCache& cache = CompilationCache::GetInstance();
  bool initial_mode = cache.GetDumpOnCacheMissMode();
  cache.SetDumpOnCacheMissMode(!initial_mode);
  EXPECT_EQ(cache.GetDumpOnCacheMissMode(), !initial_mode);
  cache.SetDumpOnCacheMissMode(initial_mode);
  EXPECT_EQ(cache.GetDumpOnCacheMissMode(), initial_mode);
}

TEST_F(CompilationCacheTest, GetOrCompileLogsOnMiss) {
  CompilationCache& cache = CompilationCache::GetInstance();
  bool initial_mode = cache.GetDumpOnCacheMissMode();
  cache.SetDumpOnCacheMissMode(true);

  // Trigger a miss with a unique key.
  auto key = DummyKey(12345);
  std::vector<Shape> input_shapes;

  MlirComputationBuilder builder = [](mlir::MLIRContext& context) {
    return mlir::ModuleOp::create(mlir::UnknownLoc::get(&context));
  };

  UniqueCompileOptions compile_options =
      GetCompilationSpec(CompilationMode::kFastCompile).xla_compile_options;

  absl::ScopedMockLog log;
  EXPECT_CALL(
      log,
      Log(absl::LogSeverity::kInfo, testing::_,
          testing::HasSubstr("Dumping StableHLO module due to cache miss")));

  log.StartCapturingLogs();
  auto result =
      cache.GetOrCompile(key, input_shapes, /*output_shapes=*/{},
                         std::move(builder), std::move(compile_options));

  // Clean up.
  cache.SetDumpOnCacheMissMode(initial_mode);
}

class CompilationCacheInitTest : public CompilationCacheTest {};

TEST_F(CompilationCacheInitTest, LazyInitialization) {
  CompilationCache::Restart();
  EXPECT_FALSE(CompilationCache::GetInstance().IsInitialized());

  CompilationCache::GetInstance().SetOptions({.cache_only = true});
  // SetOptions now triggers GetInstance(), which creates the object but NOT
  // the heavy initialization (threads).
  EXPECT_FALSE(CompilationCache::GetInstance().IsInitialized());

  CompilationCache& cache = CompilationCache::GetInstance();
  // GetInstance alone does not trigger heavy initialization anymore.
  EXPECT_FALSE(CompilationCache::GetInstance().IsInitialized());
  EXPECT_EQ(&cache, &CompilationCache::GetInstance());

  // Trigger lazy initialization via EnqueueCompilation.
  auto key = DummyKey();
  TT_ASSERT_OK_AND_ASSIGN(
      ContextedModule contexted_module,
      ContextedModule::Make([](mlir::MLIRContext& ctx) {
        return mlir::OwningOpRef<mlir::ModuleOp>(
            mlir::ModuleOp::create(mlir::UnknownLoc::get(&ctx)));
      }));
  cache.EnqueueCompilation(key, std::move(contexted_module),
                           std::make_unique<xla::CompileOptions>());
  EXPECT_TRUE(CompilationCache::GetInstance().IsInitialized());

  CompilationCache::ShutDown();
}

TEST_F(CompilationCacheInitTest, OptionsApplied) {
  CompilationCache::Restart();

  CompilationCache::GetInstance().SetOptions({.cache_only = true});
  CompilationCache& cache = CompilationCache::GetInstance();

  // Trigger a cache miss. In cache_only mode, this should return
  // FAILED_PRECONDITION.
  auto key = DummyKey();
  auto status_or = cache.GetOrCompile(
      key, /*input_shapes=*/{}, /*output_shapes=*/{},
      /*computation_builder=*/
      [](mlir::MLIRContext&) { return mlir::OwningOpRef<mlir::ModuleOp>(); },
      /*compile_options=*/std::make_unique<xla::CompileOptions>());

  ASSERT_FALSE(status_or.ok());
  EXPECT_EQ(status_or.status().code(), error::kFailedPrecondition);
  EXPECT_THAT(status_or.status().message(),
              testing::HasSubstr("no more compilation should happen"));

  CompilationCache::ShutDown();
}

TEST_F(CompilationCacheTest, AllowCacheModeDisabled) {
  CompilationCache& cache = CompilationCache::GetInstance();
  cache.SetAllowCacheMode(false);

  auto key = DummyKey(9999);
  std::vector<Shape> input_shapes;

  auto make_builder = []() {
    return [](mlir::MLIRContext& context)
               -> absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> {
      auto module = mlir::ModuleOp::create(mlir::UnknownLoc::get(&context));
      mlir::OpBuilder builder(&context);
      builder.setInsertionPointToEnd(module.getBody());

      auto tensor_type = mlir::RankedTensorType::get({4}, builder.getF32Type());
      auto func_type = builder.getFunctionType({tensor_type}, {tensor_type});
      auto func = builder.create<mlir::func::FuncOp>(
          mlir::UnknownLoc::get(&context), "main", func_type);

      auto* entry_block = func.addEntryBlock();
      builder.setInsertionPointToStart(entry_block);

      // Identity operation
      builder.create<mlir::func::ReturnOp>(mlir::UnknownLoc::get(&context),
                                           entry_block->getArgument(0));

      return mlir::OwningOpRef<mlir::ModuleOp>(module);
    };
  };

  auto builder1 = make_builder();
  auto builder2 = make_builder();

  // First compilation.
  TT_ASSERT_OK_AND_ASSIGN(
      auto result1,
      cache.GetOrCompile(key, input_shapes, /*output_shapes=*/{},
                         std::move(builder1),
                         GetCompilationSpec(CompilationMode::kFastCompile)
                             .xla_compile_options));
  TT_ASSERT_OK_AND_ASSIGN(auto exec1, result1.fixed_shape_kernel.get());

  TT_ASSERT_OK_AND_ASSIGN(
      auto result2,
      cache.GetOrCompile(key, input_shapes, /*output_shapes=*/{},
                         std::move(builder2),
                         GetCompilationSpec(CompilationMode::kFastCompile)
                             .xla_compile_options));
  TT_ASSERT_OK_AND_ASSIGN(auto exec2, result2.fixed_shape_kernel.get());

  // Verify they are different executables.
  EXPECT_NE(exec1.get(), exec2.get())
      << "Executables should be different when cache is disabled";

  // Verify cache stats.
  // If cache is disabled, we shouldn't have any hits.
  PerfStats stats = cache.GetCacheStats();
  EXPECT_EQ(stats.num_cache_hits, 0);
  EXPECT_EQ(stats.num_compilations, 2);

  // Clean up.
  cache.SetAllowCacheMode(true);
  CompilationCache::ShutDown();
}

// Must be done before running any tests.
static const bool kSetFlagDone = [] {
  absl::SetFlag(&FLAGS_torch_tpu_internal_enable_compilation_container, true);
  return true;
}();

TEST_F(CompilationCacheTest, PeakMemoryReported) {
  ASSERT_TRUE(
      (GetFlagOnce<bool,
                   &FLAGS_torch_tpu_internal_enable_compilation_container>()));
  torch_tpu::CleanUpContainer();

  CompilationCache& cache = CompilationCache::GetInstance();

  // Request compilation a few times.
  std::vector<SharedLoadedExecutableWithMetadataFuture> futures;
  for (int i = 0; i < 1; ++i) {
    MlirComputationBuilder builder = [](mlir::MLIRContext& context)
        -> absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> {
      auto module = mlir::ModuleOp::create(mlir::UnknownLoc::get(&context));
      mlir::OpBuilder builder(&context);
      builder.setInsertionPointToEnd(module.getBody());

      auto tensor_type = mlir::RankedTensorType::get({4}, builder.getF32Type());
      auto func_type = builder.getFunctionType({tensor_type}, {tensor_type});
      auto func = builder.create<mlir::func::FuncOp>(
          mlir::UnknownLoc::get(&context), "main", func_type);

      auto* entry_block = func.addEntryBlock();
      builder.setInsertionPointToStart(entry_block);

      // Identity operation
      builder.create<mlir::func::ReturnOp>(mlir::UnknownLoc::get(&context),
                                           entry_block->getArgument(0));

      return mlir::OwningOpRef<mlir::ModuleOp>(module);
    };

    UniqueCompileOptions compile_options =
        GetCompilationSpec(CompilationMode::kFastCompile).xla_compile_options;

    auto key = DummyKey(i + 100);
    TT_ASSERT_OK_AND_ASSIGN(auto result,
                            cache.GetOrCompile(key, {}, {}, std::move(builder),
                                               std::move(compile_options)));
    futures.push_back(std::move(result.fixed_shape_kernel));
  }

  // Wait for the compilation just to make sure we get some signal, but
  // it's OK to get metrics without waiting for the compilation to finish.
  for (auto& future : futures) {
    TT_ASSERT_OK_AND_ASSIGN(auto exec, future.get());
    (void)exec;
  }

  PerfStats stats = cache.GetCacheStats();
  ASSERT_TRUE(stats.peak_compilation_memory_bytes.has_value());
#if TT_IS_INTERNAL_TORCH_TPU
  EXPECT_GT(*stats.peak_compilation_memory_bytes, 0);
#else
  // TODO(b/538117859): fix peak compilation memory reported as 0 in OSS.
  EXPECT_GE(*stats.peak_compilation_memory_bytes, 0);
#endif
  ABSL_LOG(INFO) << "Peak compilation memory: "
                 << *stats.peak_compilation_memory_bytes;

  CompilationCache::ShutDown();
}

TEST_F(CompilationCacheTest, DynamicCacheLayoutMismatch) {
  CompilationCache& cache = CompilationCache::GetInstance();

  mlir::MLIRContext context;
  mlir::Builder builder(&context);
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::ElementType f32_type,
      torch_tpu::ConvertTo<mlir::ElementType>(builder.getF32Type()));

  Shape dynamic_shape(
      {4}, f32_type,
      absl::InlinedVector<BoundedDynamicDimension, 1>{BoundedDynamicDimension{
          .dimension = 0, .lower_bound = 1, .upper_bound = 4}});

  std::vector<Shape> input_shapes = {dynamic_shape};
  std::vector<Shape> output_shapes = {dynamic_shape};

  ExtentlessKey extentless_key(111);
  ShapeDynamismMetadata dynamism_metadata(input_shapes, output_shapes);
  DimensionsKey dimensions_key(dynamism_metadata);
  GraphKey graph_key(extentless_key, dimensions_key);

  CompilationCacheKey key1(graph_key, CompileOptionsKey(1));
  CompilationCacheKey key2(graph_key, CompileOptionsKey(2));

  auto make_builder = []() {
    return [](mlir::MLIRContext& context)
               -> absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> {
      auto module = mlir::ModuleOp::create(mlir::UnknownLoc::get(&context));
      mlir::OpBuilder builder(&context);
      builder.setInsertionPointToEnd(module.getBody());

      auto tensor_type = mlir::RankedTensorType::get({4}, builder.getF32Type());
      auto func_type = builder.getFunctionType({tensor_type}, {tensor_type});
      auto func = builder.create<mlir::func::FuncOp>(
          mlir::UnknownLoc::get(&context), "main", func_type);

      auto* entry_block = func.addEntryBlock();
      builder.setInsertionPointToStart(entry_block);

      builder.create<mlir::func::ReturnOp>(mlir::UnknownLoc::get(&context),
                                           entry_block->getArgument(0));

      return mlir::OwningOpRef<mlir::ModuleOp>(module);
    };
  };

  TT_ASSERT_OK_AND_ASSIGN(
      auto result1,
      cache.GetOrCompile(key1, input_shapes, output_shapes, make_builder(),
                         GetCompilationSpec(CompilationMode::kFastCompile)
                             .xla_compile_options));
  TT_ASSERT_OK_AND_ASSIGN(auto exec1, result1.fixed_shape_kernel.get());

  TT_ASSERT_OK_AND_ASSIGN(
      auto result2,
      cache.GetOrCompile(key2, input_shapes, output_shapes, make_builder(),
                         GetCompilationSpec(CompilationMode::kFastCompile)
                             .xla_compile_options));
  TT_ASSERT_OK_AND_ASSIGN(auto exec2, result2.fixed_shape_kernel.get());

  EXPECT_NE(exec1, exec2);

  CompilationCache::ShutDown();
}

// Returns a static lookup key derived from `name` (concrete dimensions).
CompilationCacheKey LookupKey(std::string_view name) {
  return CompilationCacheKey(
      GraphKey(ExtentlessKey(Fingerprint(name)), DimensionsKey({1, 2, 3})),
      CompileOptionsKey({}));
}

// Builder for the traced computation when the lookup is expected to be served
// by a registered kernel instead.
absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> MustNotBeCalled(
    mlir::MLIRContext&) {
  return TT_ERROR(error::kInternal)
         << "The traced computation must not be built when a compatible "
            "unbounded dynamic kernel is registered.";
}

// Builder for the traced computation when the lookup is expected to fall back
// to the static path; the empty module fails to compile.
absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> EmptyModule(
    mlir::MLIRContext& context) {
  return mlir::ModuleOp::create(mlir::UnknownLoc::get(&context));
}

TEST_F(CompilationCacheTest, ReportsStaticCacheHit) {
  CompilationCache& cache = CompilationCache::GetInstance();
  const CompilationCacheKey key = DummyKey(4242);

  // The first lookup creates the entry, so it is a miss even though the
  // module later fails to compile.
  TT_ASSERT_OK_AND_ASSIGN(
      CompiledKernel miss,
      cache.GetOrCompile(key, {}, {}, EmptyModule,
                         std::make_unique<xla::CompileOptions>()));
  EXPECT_FALSE(miss.cache_hit);

  // The second lookup is served by that entry without building the module.
  TT_ASSERT_OK_AND_ASSIGN(
      CompiledKernel hit,
      cache.GetOrCompile(key, {}, {}, MustNotBeCalled,
                         std::make_unique<xla::CompileOptions>()));
  EXPECT_TRUE(hit.cache_hit);
  EXPECT_FALSE(hit.is_unbounded_dynamic);
  CompilationCache::ShutDown();
}

TEST_F(CompilationCacheTest, UnboundedDynamicCache) {
  CompilationCache& cache = CompilationCache::GetInstance();
  const CompilationCacheKey storage_key = MakeUnboundedDynamicKernelCacheKey(
      ExtentlessKey(FingerprintCat(OpName::kNonzero, 1)), /*id_key=*/1);
  RegisterDummyKernel(
      registry_, OpName::kNonzero, storage_key, CreateDummyExecutable,
      DummyKernelLoading::kEnabledByDefault, &make_metadata_count_);

  // The first compatible lookup misses tier-1, resolves the storage key,
  // materializes metadata once, and compiles the kernel instead of the traced
  // computation.
  TT_ASSERT_OK_AND_ASSIGN(
      CompiledKernel first,
      cache.GetOrCompile(
          LookupKey("first_shape"),
          {Shape(Dimensions({128, 128}), mlir::ElementType::F32)},
          {Shape(Dimensions({128, 128}), mlir::ElementType::F32)},
          MustNotBeCalled, std::make_unique<xla::CompileOptions>(),
          UnboundedDynamicOpInfo{.op_name = OpName::kNonzero}));
  TT_ASSERT_OK_AND_ASSIGN(auto first_exec, first.fixed_shape_kernel.get());
  EXPECT_FALSE(first.cache_hit);
  EXPECT_TRUE(first.is_unbounded_dynamic);
  EXPECT_EQ(make_metadata_count_, 1);
  EXPECT_EQ(cache.GetCacheHits(), 0);
  EXPECT_EQ(cache.GetCacheMisses(), 1);
  EXPECT_EQ(cache.GetCacheStats().num_compilations, 1);
  EXPECT_EQ(cache.GetCacheStats().num_unbounded_dynamic_hits, 1);
  EXPECT_TRUE(cache.IsExecutableReady(
      storage_key, CompilationCache::CacheEntryKind::kUnboundedDynamic));
  EXPECT_TRUE(first_exec->unbounded_dynamic_execution_metadata().has_value());

  auto initial_stats =
      CompilationCacheTestHelper::GetUnboundedDynamicCacheEntryStats(
          cache, storage_key);
  ASSERT_TRUE(initial_stats.has_value());
  EXPECT_EQ(initial_stats->read_count, 1);
  const absl::Time before_hit = absl::Now();

  // A second compatible lookup with different shapes hits the entry created
  // above without re-running `make_metadata` or recompiling the kernel.
  TT_ASSERT_OK_AND_ASSIGN(
      CompiledKernel second,
      cache.GetOrCompile(
          LookupKey("second_shape"),
          {Shape(Dimensions({256, 256}), mlir::ElementType::F32)},
          {Shape(Dimensions({256, 256}), mlir::ElementType::F32)},
          MustNotBeCalled, std::make_unique<xla::CompileOptions>(),
          UnboundedDynamicOpInfo{.op_name = OpName::kNonzero}));
  TT_ASSERT_OK_AND_ASSIGN(auto second_exec, second.fixed_shape_kernel.get());
  EXPECT_TRUE(second.cache_hit);
  EXPECT_TRUE(second.is_unbounded_dynamic);
  EXPECT_EQ(make_metadata_count_, 1);
  EXPECT_EQ(second_exec->GetLoadedExecutable(),
            first_exec->GetLoadedExecutable());
  EXPECT_EQ(cache.GetCacheHits(), 1);
  EXPECT_EQ(cache.GetCacheMisses(), 1);
  EXPECT_EQ(cache.GetCacheStats().num_compilations, 1);
  EXPECT_EQ(cache.GetCacheStats().num_unbounded_dynamic_hits, 2);

  auto updated_stats =
      CompilationCacheTestHelper::GetUnboundedDynamicCacheEntryStats(
          cache, storage_key);
  ASSERT_TRUE(updated_stats.has_value());
  EXPECT_EQ(updated_stats->read_count, 2);
  EXPECT_GE(updated_stats->last_read, before_hit);

  CompilationCache::ShutDown();
}

TEST_F(CompilationCacheTest,
       UnboundedDynamicKernelSharesExecutableAcrossCanonicalizedParams) {
  CompilationCache& cache = CompilationCache::GetInstance();
  const CompilationCacheKey storage_key = MakeUnboundedDynamicKernelCacheKey(
      ExtentlessKey(FingerprintCat(OpName::kSortValuesStable, 0)),
      /*id_key=*/1);
  RegisterDummyKernel(
      registry_, OpName::kSortValuesStable, storage_key, CreateDummyExecutable,
      DummyKernelLoading::kEnabledByDefault, &make_metadata_count_);

  TT_ASSERT_OK_AND_ASSIGN(
      OpParamCacheKeys params_a,
      *OpParamCacheKeysBuilder().SetParam("stable_opt", true));
  TT_ASSERT_OK_AND_ASSIGN(
      OpParamCacheKeys params_b,
      *OpParamCacheKeysBuilder().SetParam("stable_opt", false));

  // The first lookup builds the kernel's executable.
  TT_ASSERT_OK_AND_ASSIGN(
      CompiledKernel first,
      cache.GetOrCompile(
          LookupKey("sort_stable"),
          {Shape(Dimensions({128, 128}), mlir::ElementType::F32)},
          {Shape(Dimensions({128, 128}), mlir::ElementType::F32)},
          MustNotBeCalled, std::make_unique<xla::CompileOptions>(),
          UnboundedDynamicOpInfo{.op_name = OpName::kSortValuesStable,
                                 .op_param_cache_keys = &params_a}));
  TT_ASSERT_OK_AND_ASSIGN(auto first_exec, first.fixed_shape_kernel.get());
  EXPECT_EQ(make_metadata_count_, 1);
  EXPECT_TRUE(cache.IsExecutableReady(
      storage_key, CompilationCache::CacheEntryKind::kUnboundedDynamic));

  // A lookup with different op params that resolves to the same canonical
  // storage key shares the executable without re-running `make_metadata`.
  TT_ASSERT_OK_AND_ASSIGN(
      CompiledKernel second,
      cache.GetOrCompile(
          LookupKey("sort_unstable"),
          {Shape(Dimensions({128, 128}), mlir::ElementType::F32)},
          {Shape(Dimensions({128, 128}), mlir::ElementType::F32)},
          MustNotBeCalled, std::make_unique<xla::CompileOptions>(),
          UnboundedDynamicOpInfo{.op_name = OpName::kSortValuesStable,
                                 .op_param_cache_keys = &params_b}));
  TT_ASSERT_OK_AND_ASSIGN(auto second_exec, second.fixed_shape_kernel.get());
  EXPECT_TRUE(second.cache_hit);
  EXPECT_TRUE(second.is_unbounded_dynamic);
  EXPECT_EQ(make_metadata_count_, 1);
  EXPECT_EQ(second_exec->GetLoadedExecutable(),
            first_exec->GetLoadedExecutable());
  EXPECT_EQ(cache.GetCacheStats().num_compilations, 1);

  CompilationCache::ShutDown();
}

struct UnboundedDynamicCacheMissTestCase {
  std::string test_name;
  bool pass_op_info = true;
  OpName lookup_op = OpName::kNonzero;
  Dimensions input_dims = Dimensions({128, 128});
  Dimensions output_dims = Dimensions({128, 128});
};

class UnboundedDynamicCacheMissTest
    : public CompilationCacheTest,
      public testing::WithParamInterface<UnboundedDynamicCacheMissTestCase> {};

TEST_P(UnboundedDynamicCacheMissTest, FallsBackToStaticPath) {
  const UnboundedDynamicCacheMissTestCase& param = GetParam();
  CompilationCache& cache = CompilationCache::GetInstance();
  const CompilationCacheKey storage_key = MakeUnboundedDynamicKernelCacheKey(
      ExtentlessKey(FingerprintCat(OpName::kNonzero, 1)), /*id_key=*/1);
  RegisterDummyKernel(
      registry_, OpName::kNonzero, storage_key, CreateDummyExecutable,
      DummyKernelLoading::kEnabledByDefault, &make_metadata_count_);
  const std::optional<UnboundedDynamicOpInfo> op_info =
      param.pass_op_info
          ? std::optional<UnboundedDynamicOpInfo>(
                UnboundedDynamicOpInfo{.op_name = param.lookup_op})
          : std::nullopt;

  TT_ASSERT_OK_AND_ASSIGN(
      CompiledKernel result,
      cache.GetOrCompile(LookupKey(param.test_name),
                         {Shape(param.input_dims, mlir::ElementType::F32)},
                         {Shape(param.output_dims, mlir::ElementType::F32)},
                         EmptyModule, std::make_unique<xla::CompileOptions>(),
                         op_info));

  EXPECT_FALSE(result.fixed_shape_kernel.get().ok());
  EXPECT_FALSE(result.is_unbounded_dynamic);
  EXPECT_EQ(make_metadata_count_, 0);
  EXPECT_EQ(cache.GetCacheHits(), 0);
  EXPECT_EQ(cache.GetCacheMisses(), 1);
  EXPECT_EQ(cache.GetCacheStats().num_unbounded_dynamic_hits, 0);
  EXPECT_FALSE(CompilationCacheTestHelper::GetUnboundedDynamicCacheEntryStats(
                   cache, storage_key)
                   .has_value());
  CompilationCache::ShutDown();
}

INSTANTIATE_TEST_SUITE_P(
    UnboundedDynamicCacheMissTests, UnboundedDynamicCacheMissTest,
    testing::ValuesIn<UnboundedDynamicCacheMissTestCase>({
        {
            .test_name = "DisallowedByPolicy",
            .pass_op_info = false,
        },
        {
            .test_name = "UnregisteredOp",
            .lookup_op = OpName::kMmOut,
        },
        {
            .test_name = "InputShapeMismatch",
            .input_dims = Dimensions({128, 128, 256}),
        },
        {
            .test_name = "OutputShapeMismatch",
            .output_dims = Dimensions({128, 128, 256}),
        },
    }),
    [](const testing::TestParamInfo<UnboundedDynamicCacheMissTest::ParamType>&
           info) { return info.param.test_name; });

TEST_F(CompilationCacheTest,
       UnboundedDynamicBuilderNulloptFallsBackToStaticPath) {
  CompilationCache& cache = CompilationCache::GetInstance();
  int builder_calls = 0;
  ASSERT_THAT(
      registry_.RegisterKernel(KernelBuilderRegistration{
          .op_name = OpName::kNonzero,
          .is_compatible = [](const UnboundedDynamicKernelRequest&) {
            return true;
          },
          .builder = [&builder_calls](const UnboundedDynamicKernelRequest&)
              -> std::optional<UnboundedDynamicKernel> {
            builder_calls++;
            return std::nullopt;
          },
      }),
      absl_testing::IsOk());

  TT_ASSERT_OK_AND_ASSIGN(
      CompiledKernel result,
      cache.GetOrCompile(
          LookupKey("builder_nullopt"),
          {Shape(Dimensions({128, 128}), mlir::ElementType::F32)},
          {Shape(Dimensions({128, 128}), mlir::ElementType::F32)}, EmptyModule,
          std::make_unique<xla::CompileOptions>(),
          UnboundedDynamicOpInfo{.op_name = OpName::kNonzero}));

  EXPECT_EQ(builder_calls, 1);
  EXPECT_FALSE(result.fixed_shape_kernel.get().ok());
  EXPECT_FALSE(result.is_unbounded_dynamic);
  EXPECT_EQ(cache.GetCacheHits(), 0);
  EXPECT_EQ(cache.GetCacheMisses(), 1);
  EXPECT_EQ(cache.GetCacheStats().num_unbounded_dynamic_hits, 0);
  CompilationCache::ShutDown();
}

struct UnboundedDynamicKernelModeTestCase {
  std::string test_name;
  UnboundedDynamicKernelMode mode;
  DummyKernelLoading loading;
  bool creates_entry = false;
  bool serves_existing_entry = false;
};

class UnboundedDynamicKernelModeTest
    : public CompilationCacheTest,
      public testing::WithParamInterface<UnboundedDynamicKernelModeTestCase> {
 protected:
  void RegisterKernel(int* make_metadata_count = nullptr) {
    const CompilationCacheKey storage_key = MakeUnboundedDynamicKernelCacheKey(
        ExtentlessKey(FingerprintCat(OpName::kNonzero,
                                     Fingerprint(GetParam().test_name))),
        /*id_key=*/1);
    RegisterDummyKernel(registry_, OpName::kNonzero, storage_key,
                        CreateDummyExecutable, GetParam().loading,
                        make_metadata_count);
  }

  static absl::StatusOr<CompiledKernel> GetOrCompile(
      const CompilationCacheKey& key, const UnboundedDynamicKernelMode mode) {
    CompilationCache& cache = CompilationCache::GetInstance();
    CompilationCacheTestHelper::SetUnboundedDynamicKernelMode(cache, mode);
    return cache.GetOrCompile(
        key, {Shape(Dimensions({128, 128}), mlir::ElementType::F32)},
        {Shape(Dimensions({128, 128}), mlir::ElementType::F32)}, EmptyModule,
        std::make_unique<xla::CompileOptions>(),
        UnboundedDynamicOpInfo{.op_name = OpName::kNonzero});
  }

  static int64_t UnboundedDynamicHits() {
    return CompilationCache::GetInstance()
        .GetCacheStats()
        .num_unbounded_dynamic_hits;
  }
};

TEST_P(UnboundedDynamicKernelModeTest, CreatesEntry) {
  const bool expected = GetParam().creates_entry;
  RegisterKernel(&make_metadata_count_);
  TT_ASSERT_OK_AND_ASSIGN(
      CompiledKernel kernel,
      GetOrCompile(LookupKey(GetParam().test_name), GetParam().mode));
  EXPECT_EQ(kernel.is_unbounded_dynamic, expected);
  EXPECT_EQ(kernel.fixed_shape_kernel.get().ok(), expected);
  EXPECT_EQ(make_metadata_count_, expected ? 1 : 0);
  EXPECT_EQ(UnboundedDynamicHits(), expected ? 1 : 0);
  CompilationCache::ShutDown();
}

TEST_P(UnboundedDynamicKernelModeTest, ServesExistingEntry) {
  const bool expected = GetParam().serves_existing_entry;
  RegisterKernel(&make_metadata_count_);
  const CompilationCacheKey lookup_key = LookupKey(GetParam().test_name);
  ASSERT_THAT(
      GetOrCompile(lookup_key, UnboundedDynamicKernelMode::kAll).status(),
      absl_testing::IsOk());
  EXPECT_EQ(make_metadata_count_, 1);
  TT_ASSERT_OK_AND_ASSIGN(CompiledKernel kernel,
                          GetOrCompile(lookup_key, GetParam().mode));
  EXPECT_EQ(kernel.is_unbounded_dynamic, expected);
  EXPECT_EQ(kernel.fixed_shape_kernel.get().ok(), expected);
  EXPECT_EQ(make_metadata_count_, 1);
  EXPECT_EQ(UnboundedDynamicHits(), expected ? 2 : 1);
  CompilationCache::ShutDown();
}

INSTANTIATE_TEST_SUITE_P(
    UnboundedDynamicKernelModeTests, UnboundedDynamicKernelModeTest,
    testing::ValuesIn<UnboundedDynamicKernelModeTestCase>({
        {
            .test_name = "NoneEnabledByDefault",
            .mode = UnboundedDynamicKernelMode::kNone,
            .loading = DummyKernelLoading::kEnabledByDefault,
        },
        {
            .test_name = "NoneOptIn",
            .mode = UnboundedDynamicKernelMode::kNone,
            .loading = DummyKernelLoading::kOptIn,
        },
        {
            .test_name = "DefaultEnabledByDefault",
            .mode = UnboundedDynamicKernelMode::kDefault,
            .loading = DummyKernelLoading::kEnabledByDefault,
            .creates_entry = true,
            .serves_existing_entry = true,
        },
        {
            .test_name = "DefaultOptIn",
            .mode = UnboundedDynamicKernelMode::kDefault,
            .loading = DummyKernelLoading::kOptIn,
            .serves_existing_entry = true,
        },
        {
            .test_name = "AllEnabledByDefault",
            .mode = UnboundedDynamicKernelMode::kAll,
            .loading = DummyKernelLoading::kEnabledByDefault,
            .creates_entry = true,
            .serves_existing_entry = true,
        },
        {
            .test_name = "AllOptIn",
            .mode = UnboundedDynamicKernelMode::kAll,
            .loading = DummyKernelLoading::kOptIn,
            .creates_entry = true,
            .serves_existing_entry = true,
        },
    }),
    [](const testing::TestParamInfo<UnboundedDynamicKernelModeTest::ParamType>&
           info) { return info.param.test_name; });

TEST_F(CompilationCacheTest, UnboundedDynamicKernelDisallowedByDefault) {
  CompilationCache& cache = CompilationCache::GetInstance();
  const CompilationCacheKey storage_key = MakeUnboundedDynamicKernelCacheKey(
      ExtentlessKey(FingerprintCat(OpName::kNonzero, 1)), /*id_key=*/1);
  RegisterDummyKernel(registry_, OpName::kNonzero, storage_key);

  // Callers that don't pass an UnboundedDynamicOpInfo (e.g. torch.compile)
  // compile the traced computation even if a compatible kernel builder is
  // registered.
  bool builder_called = false;
  TT_ASSERT_OK_AND_ASSIGN(
      CompiledKernel result,
      cache.GetOrCompile(
          LookupKey("defaultpolicykey"),
          {Shape(Dimensions({128, 128}), mlir::ElementType::F32)},
          {Shape(Dimensions({128, 128}), mlir::ElementType::F32)},
          [&builder_called](mlir::MLIRContext& context) {
            builder_called = true;
            return EmptyModule(context);
          },
          std::make_unique<xla::CompileOptions>()));

  EXPECT_TRUE(builder_called);
  EXPECT_FALSE(result.fixed_shape_kernel.get().ok());
  EXPECT_EQ(cache.GetCacheStats().num_unbounded_dynamic_hits, 0);
  EXPECT_FALSE(CompilationCacheTestHelper::GetUnboundedDynamicCacheEntryStats(
                   cache, storage_key)
                   .has_value());
  CompilationCache::ShutDown();
}

TEST_F(CompilationCacheTest, UnboundedDynamicCacheEvictAll) {
  CompilationCache& cache = CompilationCache::GetInstance();
  const CompilationCacheKey storage_key = MakeUnboundedDynamicKernelCacheKey(
      ExtentlessKey(FingerprintCat(OpName::kNonzero, 1)), /*id_key=*/1);
  RegisterDummyKernel(
      registry_, OpName::kNonzero, storage_key, CreateDummyExecutable,
      DummyKernelLoading::kEnabledByDefault, &make_metadata_count_);
  const CompilationCacheKey lookup_key = LookupKey("evictall");

  // First lookup creates the unbounded dynamic entry and builds the kernel.
  TT_ASSERT_OK_AND_ASSIGN(
      CompiledKernel result_first,
      cache.GetOrCompile(
          lookup_key, {Shape(Dimensions({128, 128}), mlir::ElementType::F32)},
          {Shape(Dimensions({128, 128}), mlir::ElementType::F32)},
          MustNotBeCalled, std::make_unique<xla::CompileOptions>(),
          UnboundedDynamicOpInfo{.op_name = OpName::kNonzero}));
  TT_ASSERT_OK_AND_ASSIGN(auto first_exec,
                          result_first.fixed_shape_kernel.get());
  EXPECT_EQ(make_metadata_count_, 1);
  EXPECT_EQ(cache.GetCacheMisses(), 1);
  EXPECT_EQ(cache.GetCacheStats().num_compilations, 1);
  EXPECT_TRUE(CompilationCacheTestHelper::GetUnboundedDynamicCacheEntryStats(
                  cache, storage_key)
                  .has_value());

  // Evict all cache entries (including the unbounded dynamic cache).
  cache.EvictAll();
  EXPECT_FALSE(CompilationCacheTestHelper::GetUnboundedDynamicCacheEntryStats(
                   cache, storage_key)
                   .has_value());

  // The kernel builder is still registered, so a subsequent lookup misses the
  // cache, re-runs `make_metadata`, and rebuilds rather than hitting the
  // evicted entry.
  TT_ASSERT_OK_AND_ASSIGN(
      CompiledKernel result_rebuilt,
      cache.GetOrCompile(
          lookup_key, {Shape(Dimensions({128, 128}), mlir::ElementType::F32)},
          {Shape(Dimensions({128, 128}), mlir::ElementType::F32)},
          MustNotBeCalled, std::make_unique<xla::CompileOptions>(),
          UnboundedDynamicOpInfo{.op_name = OpName::kNonzero}));
  TT_ASSERT_OK_AND_ASSIGN(auto rebuilt_exec,
                          result_rebuilt.fixed_shape_kernel.get());
  EXPECT_NE(rebuilt_exec->GetLoadedExecutable(),
            first_exec->GetLoadedExecutable());
  EXPECT_EQ(make_metadata_count_, 2);
  EXPECT_EQ(cache.GetCacheHits(), 0);
  EXPECT_EQ(cache.GetCacheMisses(), 2);
  EXPECT_EQ(cache.GetCacheStats().num_compilations, 2);
  auto stats = CompilationCacheTestHelper::GetUnboundedDynamicCacheEntryStats(
      cache, storage_key);
  ASSERT_TRUE(stats.has_value());
  EXPECT_EQ(stats->read_count, 1);
  CompilationCache::ShutDown();
}

TEST_F(CompilationCacheTest,
       UnboundedDynamicKernelFailedEntryFallsBackToStaticPath) {
  CompilationCache& cache = CompilationCache::GetInstance();
  const CompilationCacheKey storage_key = MakeUnboundedDynamicKernelCacheKey(
      ExtentlessKey(FingerprintCat(OpName::kNonzero, 1)), /*id_key=*/1);
  RegisterDummyKernel(
      registry_, OpName::kNonzero, storage_key, CreateFailingExecutable,
      DummyKernelLoading::kEnabledByDefault, &make_metadata_count_);
  const CompilationCacheKey lookup_key = LookupKey("failingkey");

  // The first compatible lookup creates the kernel's entry; its build fails and
  // the failed entry stays in the cache.
  TT_ASSERT_OK_AND_ASSIGN(
      CompiledKernel failed,
      cache.GetOrCompile(
          lookup_key, {Shape(Dimensions({128, 128}), mlir::ElementType::F32)},
          {Shape(Dimensions({128, 128}), mlir::ElementType::F32)},
          MustNotBeCalled, std::make_unique<xla::CompileOptions>(),
          UnboundedDynamicOpInfo{.op_name = OpName::kNonzero}));
  EXPECT_FALSE(failed.fixed_shape_kernel.get().ok());
  EXPECT_EQ(make_metadata_count_, 1);
  EXPECT_EQ(cache.GetCacheHits(), 0);
  EXPECT_EQ(cache.GetCacheMisses(), 1);
  auto failed_stats =
      CompilationCacheTestHelper::GetUnboundedDynamicCacheEntryStats(
          cache, storage_key);
  ASSERT_TRUE(failed_stats.has_value());

  // A second compatible lookup must neither serve the failed entry nor
  // re-run `make_metadata`; it falls through to the static path.
  TT_ASSERT_OK_AND_ASSIGN(
      CompiledKernel result,
      cache.GetOrCompile(
          lookup_key, {Shape(Dimensions({128, 128}), mlir::ElementType::F32)},
          {Shape(Dimensions({128, 128}), mlir::ElementType::F32)}, EmptyModule,
          std::make_unique<xla::CompileOptions>(),
          UnboundedDynamicOpInfo{.op_name = OpName::kNonzero}));

  EXPECT_FALSE(result.fixed_shape_kernel.get().ok());
  EXPECT_FALSE(result.is_unbounded_dynamic);
  EXPECT_EQ(make_metadata_count_, 1);
  EXPECT_EQ(cache.GetCacheHits(), 0);
  EXPECT_EQ(cache.GetCacheMisses(), 2);
  auto stats_after =
      CompilationCacheTestHelper::GetUnboundedDynamicCacheEntryStats(
          cache, storage_key);
  ASSERT_TRUE(stats_after.has_value());
  EXPECT_EQ(stats_after->read_count, failed_stats->read_count);

  CompilationCache::ShutDown();
}

bool IsCompatibleMustNotBeCalled(const UnboundedDynamicKernelRequest&) {
  ADD_FAILURE() << "CompilationCache must not query "
                   "UnboundedDynamicKernelRegistry with bounded-dynamic shapes";
  return true;
}

struct BoundedDynamicSkipTestCase {
  std::string test_name;
  bool input_on_device_dynamic = false;
  bool input_has_dynamic_dims = false;
  bool output_on_device_dynamic = false;
  bool output_has_dynamic_dims = false;
};

class UnboundedDynamicBoundedDynamicSkipTest
    : public CompilationCacheTest,
      public testing::WithParamInterface<BoundedDynamicSkipTestCase> {};

TEST_P(UnboundedDynamicBoundedDynamicSkipTest, SkipsRegistryQuery) {
  const BoundedDynamicSkipTestCase& param = GetParam();
  CompilationCache& cache = CompilationCache::GetInstance();
  const CompilationCacheKey storage_key = MakeUnboundedDynamicKernelCacheKey(
      ExtentlessKey(FingerprintCat(
          OpName::kNonzero,
          Fingerprint(absl::StrCat("bounded_dynamic_skips_registry_",
                                   param.test_name)))),
      /*id_key=*/1);
  ASSERT_THAT(registry_.RegisterKernel(KernelBuilderRegistration{
                  .op_name = OpName::kNonzero,
                  .is_compatible = IsCompatibleMustNotBeCalled,
                  .builder = [](const UnboundedDynamicKernelRequest&)
                      -> std::optional<UnboundedDynamicKernel> {
                    ADD_FAILURE()
                        << "CompilationCache must not build unbounded "
                           "dynamic kernels with bounded-dynamic shapes";
                    return std::nullopt;
                  },
              }),
              absl_testing::IsOk());
  const CompilationCacheKey lookup_key = LookupKey(
      absl::StrCat("bounded_dynamic_skips_registry_", param.test_name));

  Shape input_shape(Dimensions({128, 128}), mlir::ElementType::F32);
  if (param.input_on_device_dynamic) {
    input_shape.set_on_device_shape_is_dynamic(true);
  }
  if (param.input_has_dynamic_dims) {
    input_shape.dynamic_dimensions().push_back(
        {.dimension = 0, .lower_bound = 2, .upper_bound = 256});
  }
  Shape output_shape(Dimensions({128, 128}), mlir::ElementType::F32);
  if (param.output_on_device_dynamic) {
    output_shape.set_on_device_shape_is_dynamic(true);
  }
  if (param.output_has_dynamic_dims) {
    output_shape.dynamic_dimensions().push_back(
        {.dimension = 0, .lower_bound = 2, .upper_bound = 256});
  }

  TT_ASSERT_OK_AND_ASSIGN(
      CompiledKernel result,
      cache.GetOrCompile(lookup_key, {input_shape}, {output_shape}, EmptyModule,
                         std::make_unique<xla::CompileOptions>(),
                         UnboundedDynamicOpInfo{.op_name = OpName::kNonzero},
                         /*use_dynamic_adapters=*/false));

  EXPECT_FALSE(result.fixed_shape_kernel.get().ok());
  EXPECT_FALSE(result.is_unbounded_dynamic);
  EXPECT_EQ(cache.GetCacheHits(), 0);
  EXPECT_EQ(cache.GetCacheMisses(), 1);
  EXPECT_EQ(cache.GetCacheStats().num_unbounded_dynamic_hits, 0);
  EXPECT_FALSE(CompilationCacheTestHelper::GetUnboundedDynamicCacheEntryStats(
                   cache, storage_key)
                   .has_value());
  CompilationCache::ShutDown();
}

INSTANTIATE_TEST_SUITE_P(
    UnboundedDynamicBoundedDynamicSkipTests,
    UnboundedDynamicBoundedDynamicSkipTest,
    testing::ValuesIn<BoundedDynamicSkipTestCase>({
        {.test_name = "InputOnDeviceShapeDynamic",
         .input_on_device_dynamic = true},
        {.test_name = "InputDynamicDimensions", .input_has_dynamic_dims = true},
        {.test_name = "OutputOnDeviceShapeDynamic",
         .output_on_device_dynamic = true},
        {.test_name = "OutputDynamicDimensions",
         .output_has_dynamic_dims = true},
    }),
    [](const testing::TestParamInfo<
        UnboundedDynamicBoundedDynamicSkipTest::ParamType>& info) {
      return info.param.test_name;
    });

TEST(CompilationCacheDeathTest, UnboundedDynamicKernelNullCallbacksCrash) {
  auto expect_null_callback_death = [](const std::string_view tag,
                                       const bool null_build) -> absl::Status {
    UnboundedDynamicKernelRegistry registry;
    CompilationCacheTestHelper::RestartWithRegistry(&registry);
    const absl::Cleanup reset_cache = [] { CompilationCache::Restart(); };
    CompilationCache& cache = CompilationCache::GetInstance();
    const CompilationCacheKey storage_key = MakeUnboundedDynamicKernelCacheKey(
        ExtentlessKey(FingerprintCat(OpName::kNonzero, Fingerprint(tag))),
        /*id_key=*/1);
    TT_RETURN_IF_ERROR(registry.RegisterKernel(KernelBuilderRegistration{
        .op_name = OpName::kNonzero,
        .is_compatible = [](const UnboundedDynamicKernelRequest&) {
          return true;
        },
        .builder = [storage_key,
                    null_build](const UnboundedDynamicKernelRequest&)
            -> std::optional<UnboundedDynamicKernel> {
          UnboundedDynamicKernel kernel{
              .key = storage_key,
              .build = CreateDummyExecutable,
              .make_metadata = [] { return MakeDummyDynamicMetadata(); },
              .enabled_by_default = true,
          };
          if (null_build) {
            kernel.build = nullptr;
          } else {
            kernel.make_metadata = nullptr;
          }
          return kernel;
        },
    }));
    const CompilationCacheKey lookup_key = LookupKey(tag);

    EXPECT_DEATH(
        static_cast<void>(cache.GetOrCompile(
            lookup_key, {Shape(Dimensions({128, 128}), mlir::ElementType::F32)},
            {Shape(Dimensions({128, 128}), mlir::ElementType::F32)},
            MustNotBeCalled, std::make_unique<xla::CompileOptions>(),
            UnboundedDynamicOpInfo{.op_name = OpName::kNonzero})),
        "must provide non-null build and make_metadata callbacks");
    return absl::OkStatus();
  };

  ASSERT_THAT(
      expect_null_callback_death("null_build_test", /*null_build=*/true),
      absl_testing::IsOk());
  ASSERT_THAT(expect_null_callback_death("null_make_metadata_test",
                                         /*null_build=*/false),
              absl_testing::IsOk());
}

TEST(CompilationCacheDeathTest, UnboundedDynamicKernelNegativeIdKeyCrashes) {
  UnboundedDynamicKernelRegistry registry;
  CompilationCacheTestHelper::RestartWithRegistry(&registry);
  const absl::Cleanup reset_cache = [] { CompilationCache::Restart(); };
  CompilationCache& cache = CompilationCache::GetInstance();
  const CompilationCacheKey negative_id_key(
      GraphKey(ExtentlessKey(Fingerprint("negative_id_key_test")),
               DimensionsKey({})),
      CompileOptionsKey({}));  // Default id_key is -1.
  RegisterDummyKernel(registry, OpName::kNonzero, negative_id_key);
  const CompilationCacheKey lookup_key = LookupKey("negative_id_key_test");

  EXPECT_DEATH(
      static_cast<void>(cache.GetOrCompile(
          lookup_key, {Shape(Dimensions({128, 128}), mlir::ElementType::F32)},
          {Shape(Dimensions({128, 128}), mlir::ElementType::F32)},
          MustNotBeCalled, std::make_unique<xla::CompileOptions>(),
          UnboundedDynamicOpInfo{.op_name = OpName::kNonzero})),
      "Unbounded dynamic cache key must have non-negative id_key");
}

}  // namespace
}  // namespace torch_tpu
