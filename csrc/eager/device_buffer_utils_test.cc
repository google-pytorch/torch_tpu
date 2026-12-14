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

#include "csrc/eager/device_buffer_utils.h"

#include <algorithm>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/cleanup/cleanup.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/compilation_cache.h"
#include "csrc/common/compilation_spec.h"
#include "csrc/common/compile_options_key.h"
#include "csrc/common/context_manager.h"
#include "csrc/common/context_states.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/fingerprint_utils.h"
#include "csrc/common/shape.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/eager/current_stream.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/eager_mode.h"
#include "csrc/eager/events_queue.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/python_context.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "xla/future.h"
#include "xla/pjrt/pjrt_executable.h"

namespace torch_tpu {
namespace {

using testing::ElementsAre;
using testing::HasSubstr;
using testing::Pair;

// A dummy MLIR op builder for testing purposes that will fail to compile.
absl::StatusOr<DynamicMlirOpResults> FailsToCompileBuilder(
    mlir::MlirBuilder& builder, absl::Span<mlir::MlirOp> inputs) {
  return TT_ERROR(error::kInternal) << "Intentional compilation failure";
}

// Creates a deferred op that explicitly cannot compile or execute, returning an
// 8-element F32 tensor.
absl::StatusOr<DeviceBufferRef> CreateFailsToCompileOp(
    const bool allow_materialization, const OpName op_name = OpName::kAdd) {
  internal::DeferredOpParams params{
      .op_name = op_name,
      .op_builder = FailsToCompileBuilder,
      .op_param_cache_keys = OpParamCacheKeys::Empty(),
      .output_shapes = {Shape(Dimensions{8}, mlir::ElementType::F32)},
      .allow_materialization = allow_materialization,
  };
  TT_ASSIGN_OR_RETURN(
      std::vector<DeviceBufferRef> refs,
      internal::CreateDeferredDeviceBufferList(std::move(params)));
  TT_RET_CHECK(refs.size() == 1, error::kInternal)
      << "expected 1 output, got " << refs.size();
  return std::move(refs[0]);
}

// Pushes a synthetic CompilationContext onto the current thread so that
// EagerlyExecuteStream() -> MaterializationSettings -> GetCompilationContext()
// never falls back to GetDefaultCompilationContext() ->
// PjrtBackend::GetInstance().EnsureInitialized().
auto PushSyntheticCompilationContext() {
  CompilationSpecsByMode specs;
  for (const CompilationMode mode : kCompilationModeValues) {
    specs.try_emplace(mode, std::make_unique<xla::CompileOptions>(),
                      CompileOptionsKey(static_cast<FingerprintType>(mode)));
  }
  PushContextState<CustomCompilerOptionsContextState>(
      std::make_shared<const CompilationContext>(std::move(specs),
                                                 CompilerOptionOverrides{}));
  return absl::MakeCleanup(
      []() { PopContextState<CustomCompilerOptionsContextState>(); });
}

TEST(DeviceBufferUtilsTest,
     ComputeConstantDeviceBufferRefOpParamCacheKeysMatchesGoldenMap) {
  const std::vector<char> data = {'a', 'b', 'c', 'd'};
  const Dimensions dims = {2, 3};
  const auto dtype = mlir::ElementType::F32;

  TT_ASSERT_OK_AND_ASSIGN(
      const OpParamCacheKeys keys,
      internal::ComputeConstantDeviceBufferRefOpParamCacheKeys(data, dims,
                                                               dtype));

  const std::map<std::string, FingerprintType> actual_map(keys.begin(),
                                                          keys.end());

  EXPECT_THAT(actual_map, ElementsAre(
                              // go/keep-sorted start
                              Pair("data", 1897425971756105985ULL),
                              Pair("dimensions", FingerprintCat("", 2, 3)),
                              Pair("element_type",
                                   Fingerprint("f32"))  //
                                                        // go/keep-sorted end
                              ));
}

TEST(DeviceBufferUtilsTest, DisallowMaterializationInDeferNever) {
  ClearAllStreams();
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  Shape shape(Dimensions{8}, mlir::ElementType::F32);
  // Make sure we're in kDeferNever mode.
  EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kDeferNever);
  auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });

  // Dispatch an op that explicitly cannot compile or execute. If this tries
  // to execute, the test will fail.
  internal::DeferredOpParams params{
      .op_name = OpName::kAdd,
      .op_builder = FailsToCompileBuilder,
      .op_param_cache_keys = OpParamCacheKeys::Empty(),
      .output_shapes = {shape},
      .allow_materialization = false,
  };

  // Create the deferred device buffer list. This should be successful because
  // it will not attempt to materialize.
  TT_ASSERT_OK_AND_ASSIGN(
      auto refs, internal::CreateDeferredDeviceBufferList(std::move(params)));
  ASSERT_EQ(refs.size(), 1);
  EXPECT_TRUE(refs[0].is_deferred());

  // Sleep for 100ms. This is enough that a background materialization should
  // have started if there was a materialization attempt.
  absl::SleepFor(absl::Milliseconds(100));

  // Make sure the ref is still deferred.
  EXPECT_TRUE(refs[0].is_deferred());
  // Drop the invalid ref from the stream.
  ClearAllStreams();
}

TEST(DeviceBufferUtilsTest, DisallowMaterializationInDeferAndFuse) {
  ClearAllStreams();
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  Shape shape(Dimensions{8}, mlir::ElementType::F32);
  // Make sure we're in kDeferAndFuse mode.
  EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kDeferAndFuse);
  auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });

  // Create 10 copies of an op that explicitly cannot compile or execute.
  // This would be enough to start a repeated op materialization.
  std::vector<DeviceBufferRef> ten_refs;
  ten_refs.reserve(10);
  for (int i = 0; i < 10; ++i) {
    internal::DeferredOpParams params{
        .op_name = OpName::kAdd,
        .op_builder = FailsToCompileBuilder,
        .op_param_cache_keys = OpParamCacheKeys::Empty(),
        .output_shapes = {shape},
        .allow_materialization = false,
    };
    TT_ASSERT_OK_AND_ASSIGN(
        auto refs, internal::CreateDeferredDeviceBufferList(std::move(params)));
    ASSERT_EQ(refs.size(), 1);
    EXPECT_TRUE(refs[0].is_deferred());
    ten_refs.push_back(std::move(refs[0]));
  }

  // Sleep for 100ms. This is enough that a background materialization should
  // have started if there was a materialization attempt.
  absl::SleepFor(absl::Milliseconds(100));

  // Make sure all refs are still deferred.
  EXPECT_TRUE(std::all_of(
      ten_refs.begin(), ten_refs.end(),
      [](const DeviceBufferRef& ref) { return ref.is_deferred(); }));
  // Drop the invalid refs from the stream.
  ClearAllStreams();
}

TEST(DeviceBufferUtilsTest,
     DisallowMaterializationSuspendsRepeatedOpsGraphBreaksInDeferAndFuse) {
  ClearAllStreams();
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kDeferAndFuse);
  auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });

  // Create four copies of an op that explicitly cannot compile or execute: the
  // repeated ops heuristic requests a graph break on the fourth one. Only the
  // first op disallows materialization, but that suspends the heuristic's graph
  // breaks for the later ops too. If an op tries to execute, the test will
  // fail.
  std::vector<DeviceBufferRef> refs;
  refs.reserve(4);
  for (int i = 0; i < 4; ++i) {
    TT_ASSERT_OK_AND_ASSIGN(
        DeviceBufferRef ref,
        CreateFailsToCompileOp(/*allow_materialization=*/i > 0));
    refs.push_back(std::move(ref));
  }

  // Sleep for 100ms. This is enough that a background materialization should
  // have started if there was a materialization attempt.
  absl::SleepFor(absl::Milliseconds(100));

  // Make sure all refs are still deferred.
  EXPECT_TRUE(std::all_of(
      refs.begin(), refs.end(),
      [](const DeviceBufferRef& ref) { return ref.is_deferred(); }));
  // The requested graph break is kept for RunPostponedMaterialization().
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();
  EXPECT_TRUE(ResumeRepeatedOpsGraphBreaks(device_index, stream_id));
  // Drop the invalid refs from the stream.
  ClearAllStreams();
}

TEST(DeviceBufferUtilsTest,
     RunPostponedMaterializationInDeferAndFuseKeepsOpsDeferred) {
  ClearAllStreams();
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kDeferAndFuse);
  auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });

  // A single op does not complete a repeated sequence, so the repeated ops
  // heuristic requests no graph break. If the op tries to execute, the test
  // will fail.
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef ref,
      CreateFailsToCompileOp(/*allow_materialization=*/false));
  const absl::Status status = internal::RunPostponedMaterialization();
  ASSERT_TRUE(status.ok()) << status;

  // Sleep for 100ms. This is enough that a background materialization should
  // have started if there was a materialization attempt.
  absl::SleepFor(absl::Milliseconds(100));

  // Make sure the ref is still deferred, so that it can be fused with later
  // ops.
  EXPECT_TRUE(ref.is_deferred());
  // Drop the invalid ref from the stream.
  ClearAllStreams();
}

TEST(DeviceBufferUtilsTest,
     RunPostponedMaterializationSkipsMetadataOnlyInDeferNever) {
  for (const EagerMode mode :
       {EagerMode::kDeferNever, EagerMode::kDeferNeverAndLaunchBlocking}) {
    SCOPED_TRACE(mode == EagerMode::kDeferNever
                     ? "kDeferNever"
                     : "kDeferNeverAndLaunchBlocking");
    ClearAllStreams();
    auto cleanup_streams = absl::MakeCleanup([]() { ClearAllStreams(); });
    ScopedPythonContextCapturer capturer(OpName::kAsStrided);
    const EagerMode prev_mode = GetEagerMode();
    SetEagerMode(mode);
    auto cleanup_mode =
        absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });

    // Create a deferred op that fails compilation if executed, with
    // materialization disallowed. Finishing a kMetadataOnly scope must not
    // flush the stream in kDeferNever modes.
    internal::PostponedMaterializationScope scope(
        /*active=*/true, internal::PostponedOpKind::kMetadataOnly);
    TT_ASSERT_OK_AND_ASSIGN(
        const DeviceBufferRef ref,
        CreateFailsToCompileOp(/*allow_materialization=*/false,
                               OpName::kAsStrided));
    const absl::Status status = scope.Finish();
    ASSERT_TRUE(status.ok()) << status;

    if (mode == EagerMode::kDeferNever) {
      absl::SleepFor(absl::Milliseconds(100));
    }
    EXPECT_TRUE(ref.is_deferred());
  }
}

TEST(DeviceBufferUtilsTest,
     PostponedMaterializationScopeExecutesComputeOpInDeferNever) {
  CompilationCache::GetInstance().EvictAll();
  auto cleanup_cache =
      absl::MakeCleanup([]() { CompilationCache::GetInstance().EvictAll(); });
  ClearAllStreams();
  auto cleanup_streams = absl::MakeCleanup([]() { ClearAllStreams(); });
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kDeferNever);
  auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });
  auto cleanup_compilation_context = PushSyntheticCompilationContext();

  internal::PostponedMaterializationScope scope(/*active=*/true);
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef ref,
      CreateFailsToCompileOp(/*allow_materialization=*/false, OpName::kAdd));
  EXPECT_TRUE(ref.is_deferred());

  const absl::Status status = scope.Finish();
  ASSERT_TRUE(status.ok()) << status;

  xla::Future<void> materialization_future = ref.GetMaterializationFuture();
  const absl::Time deadline = absl::Now() + absl::Seconds(5);
  while (!materialization_future.IsReady() && absl::Now() < deadline) {
    absl::SleepFor(absl::Milliseconds(10));
  }
  ASSERT_TRUE(materialization_future.IsReady())
      << "PostponedMaterializationScope::Finish() did not flush the "
         "postponed compute op in kDeferNever";
  EXPECT_FALSE(ref.is_deferred());
  EXPECT_THAT(
      materialization_future.Await(),
      absl_testing::StatusIs(error::kInternal,
                             HasSubstr("Intentional compilation failure")));
}

TEST(DeviceBufferUtilsTest,
     PostponedMaterializationScopeDestructorSkipsExecutionInDeferNever) {
  ClearAllStreams();
  auto cleanup_streams = absl::MakeCleanup([]() { ClearAllStreams(); });
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kDeferNever);
  auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });

  std::optional<DeviceBufferRef> ref;
  {
    internal::PostponedMaterializationScope scope(/*active=*/true);
    TT_ASSERT_OK_AND_ASSIGN(
        ref, CreateFailsToCompileOp(/*allow_materialization=*/false));
    // Exit without calling Finish(), simulating an early error return.
  }

  absl::SleepFor(absl::Milliseconds(100));
  EXPECT_TRUE(ref->is_deferred());
}

TEST(DeviceBufferUtilsTest,
     PostponedMaterializationScopeDestructorDiscardsInDeferAndFuse) {
  ClearAllStreams();
  ResetRepeatedOpsHeuristicState();
  auto cleanup_streams = absl::MakeCleanup([]() {
    ResetRepeatedOpsHeuristicState();
    ClearAllStreams();
  });
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kDeferAndFuse);
  auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });

  // Create four identical ops with the first disallowing materialization so the
  // repeated ops heuristic requests a graph break while suspended, then exit
  // the scope without calling Finish().
  std::vector<DeviceBufferRef> refs;
  refs.reserve(4);
  {
    internal::PostponedMaterializationScope scope(/*active=*/true);
    for (int i = 0; i < 4; ++i) {
      TT_ASSERT_OK_AND_ASSIGN(
          DeviceBufferRef ref,
          CreateFailsToCompileOp(/*allow_materialization=*/i > 0));
      refs.push_back(std::move(ref));
    }
  }

  absl::SleepFor(absl::Milliseconds(100));
  EXPECT_TRUE(std::all_of(
      refs.begin(), refs.end(),
      [](const DeviceBufferRef& ref) { return ref.is_deferred(); }));

  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();
  EXPECT_FALSE(ResumeRepeatedOpsGraphBreaks(device_index, stream_id));

  // Verify subsequent repetition detection fires normally (suspension was not
  // left active).
  const Shape shape(Dimensions{8}, mlir::ElementType::F32);
  bool repetition_detected = false;
  std::vector<DeviceBufferRef> probe_refs;
  probe_refs.reserve(4);
  for (int i = 0; i < 4; ++i) {
    TT_ASSERT_OK_AND_ASSIGN(
        std::vector<DeviceBufferRef> created,
        DeviceBufferList::CreateDeferred(OpName::kAdd, FailsToCompileBuilder,
                                         /*inputs=*/{},
                                         OpParamCacheKeys::Empty(), {shape}));
    ASSERT_EQ(created.size(), 1);
    if (RecordDeferredOpAndDetectRepetition(created[0].device_buffer_list())) {
      repetition_detected = true;
    }
    probe_refs.push_back(std::move(created[0]));
  }
  EXPECT_TRUE(repetition_detected);
}

TEST(DeviceBufferUtilsTest,
     PostponedMaterializationScopeFinishExecutesInDeferAndFuse) {
  CompilationCache::GetInstance().EvictAll();
  auto cleanup_cache =
      absl::MakeCleanup([]() { CompilationCache::GetInstance().EvictAll(); });
  ClearAllStreams();
  ResetRepeatedOpsHeuristicState();
  auto cleanup_streams = absl::MakeCleanup([]() {
    ResetRepeatedOpsHeuristicState();
    ClearAllStreams();
  });
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kDeferAndFuse);
  auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });
  auto cleanup_compilation_context = PushSyntheticCompilationContext();

  // Create four identical ops with the first disallowing materialization so
  // the repeated-ops heuristic requests a graph break while suspended.
  internal::PostponedMaterializationScope scope(/*active=*/true);
  std::vector<DeviceBufferRef> refs;
  refs.reserve(4);
  for (int i = 0; i < 4; ++i) {
    TT_ASSERT_OK_AND_ASSIGN(
        DeviceBufferRef ref,
        CreateFailsToCompileOp(/*allow_materialization=*/i > 0));
    refs.push_back(std::move(ref));
  }

  absl::SleepFor(absl::Milliseconds(100));
  EXPECT_TRUE(std::all_of(
      refs.begin(), refs.end(),
      [](const DeviceBufferRef& ref) { return ref.is_deferred(); }));

  // Finishing the scope must execute the postponed graph break via
  // EagerlyExecuteStream(), which reaches FailsToCompileBuilder inside
  // BuildMlirModule without touching PJRT.
  const absl::Status status = scope.Finish();
  ASSERT_TRUE(status.ok()) << status;

  xla::Future<void> materialization_future =
      refs.back().GetMaterializationFuture();
  const absl::Time deadline = absl::Now() + absl::Seconds(5);
  while (!materialization_future.IsReady() && absl::Now() < deadline) {
    absl::SleepFor(absl::Milliseconds(10));
  }
  ASSERT_TRUE(materialization_future.IsReady())
      << "PostponedMaterializationScope::Finish() did not execute the "
         "postponed repeated-ops graph break";
  EXPECT_FALSE(refs.back().is_deferred());
  EXPECT_THAT(
      materialization_future.Await(),
      absl_testing::StatusIs(error::kInternal,
                             HasSubstr("Intentional compilation failure")));

  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();
  EXPECT_FALSE(ResumeRepeatedOpsGraphBreaks(device_index, stream_id));
}

}  // namespace
}  // namespace torch_tpu
