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

#include "csrc/eager/materialize.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "ATen/core/TensorBody.h"
#include "absl/base/nullability.h"
#include "absl/cleanup/cleanup.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/notification.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "c10/core/Device.h"
#include "c10/core/Stream.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/compilation.h"
#include "csrc/common/compilation_cache.h"
#include "csrc/common/compilation_spec.h"
#include "csrc/common/compile_options_key.h"
#include "csrc/common/context_states.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/shape.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/common/thread_pool.h"
#include "csrc/eager/current_stream.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/device_buffer_utils.h"
#include "csrc/eager/eager_mode.h"
#include "csrc/eager/events_queue.h"
#include "csrc/eager/execution_task.h"
#include "csrc/eager/graph_capture_state.h"
#include "csrc/eager/split_traversal.h"
#include "csrc/eager/structured_log_buffer.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/eager/tpu_hooks.h"
#include "csrc/eager/traversal.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/python_context.h"
#include "csrc/pjrt/counting_pjrt_buffer_test_util.h"
#include "csrc/pjrt/pjrt_execute.h"
#include "csrc/pjrt/pjrt_state.h"
#include "csrc/pjrt/pjrt_transfer.h"
#include "csrc/pjrt/pjrt_utils.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/MLIRContext.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "xla/future.h"
#include "xla/layout.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace torch_tpu {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::SizeIs;

class MaterializeTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    const std::string device_type = "tpu";
    PjrtBackend::GetInstance().SetPjRtInitializationOptions(
        {.device_type = device_type});
    ASSERT_EQ(AddTpuHooks(), absl::OkStatus());
    RegisterTpuAllocator();
    CompilationCache::GetInstance().SetOptions({});
  }

  static void TearDownTestSuite() {
    // Shuts down the runtime in the correct order to mimic the python bindings
    // runtime shutdown sequence (_shutdown_runtime):
    // 1. Terminate materialization worker threads so no new compilation or
    //    execution tasks are processed.
    // 2. Clear the compilation cache.
    // 3. Shut down the PjRtBackend (destroying client & devices).
    ShutDownMaterializationState();
    CompilationCache::ShutDown();
    PjrtBackend::GetInstance().Shutdown();
  }

  void SetUp() override { ClearAllStreams(); }
  void TearDown() override { ClearAllStreams(); }

  absl::StatusOr<DeviceBufferRef> MakeIota2d(const Dimensions& dims) {
    const ScopedPythonContextCapturer capturer(OpName::kAdd);
    TT_ASSIGN_OR_RETURN(
        std::vector<DeviceBufferRef> refs,
        DeviceBufferList::CreateDeferred(
            OpName::kAdd,
            [dims](mlir::MlirBuilder& builder, absl::Span<mlir::MlirOp>)
                -> absl::StatusOr<DynamicMlirOpResults> {
              const auto out_type = mlir::makeTensorType(
                  builder.getContext(), dims, mlir::ElementType::F32);
              return DynamicMlirOpResults{mlir::stablehlo::Iota(
                  builder, out_type, /*iota_dimension=*/0)};
            },
            /*inputs=*/{}, OpParamCacheKeys::Empty(),
            {Shape(dims, mlir::ElementType::F32)}));
    return std::move(refs[0]);
  }

  absl::StatusOr<SharedLoadedExecutableWithMetadata> CompileCounting(
      const Traversal& traversal,
      const std::shared_ptr<std::atomic<int>>& on_device_shape_calls,
      const xla::CompileOptions& compile_options = xla::CompileOptions()) {
    TT_ASSIGN_OR_RETURN(xla::PjRtClient* const client,
                        PjrtBackend::GetInstance().GetClient());
    TT_ASSIGN_OR_RETURN(ContextedModule contexted_module,
                        ContextedModule::Make([&](mlir::MLIRContext& ctx) {
                          return traversal.BuildMlirModule(ctx);
                        }));
    TT_ASSIGN_OR_RETURN(
        std::unique_ptr<xla::PjRtLoadedExecutable> raw_executable,
        CompileAndLoadMlirModule(
            *client, std::move(contexted_module).ToMaybeOwningMlirModule(),
            compile_options));
    auto counting_executable = std::make_unique<CountingPjRtLoadedExecutable>(
        std::move(raw_executable), on_device_shape_calls);
    return LoadedExecutableWithMetadata::MakeShared(
        std::move(counting_executable));
  }

  absl::StatusOr<SharedLoadedExecutableWithMetadata> CompileTwoOutputProducer(
      const std::shared_ptr<std::atomic<int>>& on_device_shape_calls) {
    TT_ASSIGN_OR_RETURN(const DeviceBufferRef op0,
                        MakeIota2d(Dimensions{8, 8}));
    TT_ASSIGN_OR_RETURN(const DeviceBufferRef op1,
                        MakeIota2d(Dimensions{16, 8}));
    TT_ASSIGN_OR_RETURN(
        const std::unique_ptr<Traversal> traversal,
        Traversal::Create(std::vector<DeviceBufferRef>{op0, op1}));
    return CompileCounting(*traversal, on_device_shape_calls);
  }

  absl::StatusOr<SharedLoadedExecutableWithMetadata> CompileMatchingConsumer(
      const std::shared_ptr<std::atomic<int>>& on_device_shape_calls) {
    const ScopedPythonContextCapturer capturer(OpName::kAdd);
    TT_ASSIGN_OR_RETURN(const DeviceBufferRef arg0,
                        DeviceBufferList::CreatePlaceholder(
                            Dimensions{8, 8}, mlir::ElementType::F32));
    TT_ASSIGN_OR_RETURN(const DeviceBufferRef arg1,
                        DeviceBufferList::CreatePlaceholder(
                            Dimensions{16, 8}, mlir::ElementType::F32));
    TT_ASSIGN_OR_RETURN(
        const std::vector<DeviceBufferRef> consumer_ops,
        DeviceBufferList::CreateDeferred(
            OpName::kAdd,
            [](mlir::MlirBuilder&, absl::Span<mlir::MlirOp> operands)
                -> absl::StatusOr<DynamicMlirOpResults> {
              return DynamicMlirOpResults{
                  mlir::stablehlo::Add(operands[0], operands[0])};
            },
            {arg0, arg1}, OpParamCacheKeys::Empty(), {out_shape0_}));
    TT_ASSIGN_OR_RETURN(
        const std::unique_ptr<Traversal> traversal,
        Traversal::Create(std::vector<DeviceBufferRef>{consumer_ops[0]}));
    return CompileCounting(*traversal, on_device_shape_calls);
  }

  const Shape out_shape0_{Dimensions{8, 8}, mlir::ElementType::F32};
  const Shape out_shape1_{Dimensions{16, 8}, mlir::ElementType::F32};
};

TEST_F(MaterializeTest, EmptyListNoOpSuccess) {
  EXPECT_EQ(Materialize(absl::Span<const SharedDeviceBufferList>(),
                        MaterializationReason::kExplicitSync),
            absl::OkStatus());
  EXPECT_EQ(Materialize(absl::Span<const DeviceBufferRef>(),
                        MaterializationReason::kExplicitSync),
            absl::OkStatus());
}

TEST_F(MaterializeTest, MaterializedZeroSizeBufferSuccess) {
  const mlir::ElementType dtype = mlir::ElementType::F32;
  TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef ref,
                          CreateZeroSizeDeviceBufferRef({0}, dtype));
  EXPECT_TRUE(ref.is_deferred());
  EXPECT_EQ(Materialize(ref, MaterializationReason::kExplicitSync),
            absl::OkStatus());
  EXPECT_TRUE(ref.AwaitBuffer().ok());
}

TEST_F(MaterializeTest, CompilerOptionsPropagateToMaterializeThread) {
  const ScopedPythonContextCapturer capturer(OpName::kEmpty);

  const Shape shape(Dimensions{1}, mlir::ElementType::F32);
  const auto builder = [shape](mlir::MlirBuilder& builder,
                               absl::Span<mlir::MlirOp>) {
    return DynamicMlirOpResults{
        BuildFillUninitialized(builder, shape.dtype(), shape.dimensions())};
  };

  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> refs,
      DeviceBufferList::CreateDeferred(OpName::kEmpty, builder,
                                       /*inputs=*/{}, OpParamCacheKeys::Empty(),
                                       {shape}));
  const DeviceBufferRef ref = refs[0];
  const at::Tensor t = MakeTensor(ref);

  // 1. Clear all cache entries to verify we trigger a fresh compilation.
  CompilationCache::GetInstance().EvictAll();

  // 2. Set compiler overrides on the main thread and calculate its expected
  // cache fingerprint.
  CompilerOptionOverrides overrides;
  overrides["xla_tpu_autofdo"] = "false";
  ASSERT_EQ(PushCompilerOptionOverrides(overrides), absl::OkStatus());
  const CompileOptionsKey expected_key =
      GetCompilationSpec(CompilationMode::kFastCompile).compile_options_key;

  absl::Cleanup cleanup = [] { PopCompilerOptionOverrides(); };

  // 3. Synchronously materialize/compile the buffer.
  ASSERT_EQ(Materialize(ref, MaterializationReason::kExplicitSync),
            absl::OkStatus());
  EXPECT_TRUE(ref.AwaitBuffer().ok());

  // 4. Verify the compiled executable fingerprint in cache matches our
  // overridden key.
  const PerfStats stats = CompilationCache::GetInstance().GetCacheStats();
  ASSERT_EQ(stats.per_entry_stats.size(), 1);
  EXPECT_EQ(stats.per_entry_stats[0].key.compile_options_key(), expected_key);
}

TEST_F(MaterializeTest, OutOfOrderUnexecutedDeferred) {
  OpName op_name = OpName::kAdd;
  ScopedPythonContextCapturer capturer(op_name);

  // Create a deferred, non-constant buffer but do not register it with the
  // events queue.
  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<DeviceBufferRef> refs,
      DeviceBufferList::CreateDeferred(
          op_name,
          [](mlir::MlirBuilder& builder, absl::Span<mlir::MlirOp> inputs)
              -> absl::StatusOr<DynamicMlirOpResults> {
            return DynamicMlirOpResults{};
          },
          {}, OpParamCacheKeys::Empty(),
          {Shape{Dimensions{10}, mlir::ElementType::F32}}));
  auto never_executed_deferred = refs[0];

  // Create an op which depends on the deferred buffer and register it with the
  // events queue.
  TT_ASSERT_OK_AND_ASSIGN(
      refs, DeviceBufferList::CreateDeferred(
                op_name,
                [](mlir::MlirBuilder& builder, absl::Span<mlir::MlirOp> inputs)
                    -> absl::StatusOr<DynamicMlirOpResults> {
                  auto ranked_tensor_type = mlir::makeTensorType(
                      builder.getContext(), {0}, mlir::ElementType::F32);
                  auto dense_elements_attr =
                      mlir::DenseElementsAttr::getFromRawBuffer(
                          ranked_tensor_type, {});
                  return DynamicMlirOpResults{
                      mlir::stablehlo::Constant(builder, dense_elements_attr)};
                },
                {never_executed_deferred}, OpParamCacheKeys::Empty(),
                {Shape{Dimensions{0}, mlir::ElementType::F32}}));
  auto depends_on_deferred = refs[0];
  RecordDeferredOpCreated(depends_on_deferred.device_buffer_list());

  // Try to materialize the dependent buffer in the background.
  // This will fail on synchronization when the execution thread detects that
  // the deferred buffer wasn't materialized first.
  Materialize(depends_on_deferred, MaterializationReason::kExplicitSync)
      .IgnoreError();
  auto finished_status = depends_on_deferred.Synchronize();
  EXPECT_EQ(finished_status.code(), error::kFailedPrecondition);
  EXPECT_NE(
      finished_status.message().find("detected an out of order execution"),
      std::string::npos);
}

TEST_F(MaterializeTest, OutOfOrderUnexecutedPending) {
  // Create a buffer in the pending state.
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();
  TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef pending_buffer,
                          DeviceBufferList::CreatePendingExecution(
                              Shape{Dimensions{10}, mlir::ElementType::F32},
                              device_index, stream_id));

  // Create an op which depends on the pending buffer and register it with the
  // events queue.
  OpName op_name = OpName::kAdd;
  ScopedPythonContextCapturer capturer(op_name);
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> refs,
      DeviceBufferList::CreateDeferred(
          op_name,
          [](mlir::MlirBuilder& builder, absl::Span<mlir::MlirOp> inputs)
              -> absl::StatusOr<DynamicMlirOpResults> {
            auto ranked_tensor_type = mlir::makeTensorType(
                builder.getContext(), {0}, mlir::ElementType::F32);
            auto dense_elements_attr =
                mlir::DenseElementsAttr::getFromRawBuffer(ranked_tensor_type,
                                                          {});
            return DynamicMlirOpResults{
                mlir::stablehlo::Constant(builder, dense_elements_attr)};
          },
          {pending_buffer}, OpParamCacheKeys::Empty(),
          {Shape{Dimensions{0}, mlir::ElementType::F32}}));
  auto depends_on_pending = refs[0];
  RecordDeferredOpCreated(depends_on_pending.device_buffer_list());

  // Try to materialize the dependent buffer. This will fail on synchronization
  // when the execution thread detects that the pending buffer wasn't
  // materialized first.
  Materialize(depends_on_pending, MaterializationReason::kExplicitSync)
      .IgnoreError();
  auto finished_status = depends_on_pending.Synchronize();
  EXPECT_EQ(finished_status.code(), error::kFailedPrecondition);
  EXPECT_NE(
      finished_status.message().find("detected an out of order execution"),
      std::string::npos);
}

// Creates a deferred op that fills an 8-element F32 tensor, handling its
// creation as dictated by the current eager mode.
absl::StatusOr<DeviceBufferRef> CreateFillOp(const bool allow_materialization) {
  internal::DeferredOpParams params{
      .op_name = OpName::kAdd,
      .op_builder = [](mlir::MlirBuilder& builder, absl::Span<mlir::MlirOp>)
          -> absl::StatusOr<DynamicMlirOpResults> {
        return DynamicMlirOpResults{
            BuildFillUninitialized(builder, mlir::ElementType::F32, {8})};
      },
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

// Waits until `ref` is no longer deferred, i.e. until its materialization has
// started. Returns false if it is still deferred after `timeout`.
bool WaitUntilNotDeferred(const DeviceBufferRef& ref,
                          const absl::Duration timeout) {
  const absl::Time deadline = absl::Now() + timeout;
  while (ref.is_deferred()) {
    if (absl::Now() > deadline) {
      return false;
    }
    absl::SleepFor(absl::Milliseconds(1));
  }
  return true;
}

TEST_F(MaterializeTest, RunPostponedMaterializationExecutesOpsInDeferNever) {
  ClearAllStreams();
  const ScopedPythonContextCapturer capturer(OpName::kAdd);
  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kDeferNever);
  absl::Cleanup cleanup_mode = [prev_mode] { SetEagerMode(prev_mode); };

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef ref,
                          CreateFillOp(/*allow_materialization=*/false));
  EXPECT_TRUE(ref.is_deferred());

  // Running the postponed materialization executes the op.
  ASSERT_EQ(internal::RunPostponedMaterialization(), absl::OkStatus());
  ASSERT_TRUE(WaitUntilNotDeferred(ref, absl::Minutes(1)));
  EXPECT_EQ(ref.Synchronize(), absl::OkStatus());
}

TEST_F(MaterializeTest,
       RunPostponedMaterializationInsertsRepeatedOpsGraphBreakInDeferAndFuse) {
  ClearAllStreams();
  const ScopedPythonContextCapturer capturer(OpName::kAdd);
  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kDeferAndFuse);
  absl::Cleanup cleanup_mode = [prev_mode] { SetEagerMode(prev_mode); };

  // Create four copies of an op with materialization disallowed: the repeated
  // ops heuristic requests a graph break on the fourth one, which must be
  // postponed.
  std::vector<DeviceBufferRef> refs;
  refs.reserve(4);
  for (int i = 0; i < 4; ++i) {
    TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef ref,
                            CreateFillOp(/*allow_materialization=*/false));
    refs.push_back(std::move(ref));
  }

  // Sleep for 100ms. This is enough that a background materialization should
  // have started if there was a materialization attempt.
  absl::SleepFor(absl::Milliseconds(100));
  for (const DeviceBufferRef& ref : refs) {
    EXPECT_TRUE(ref.is_deferred());
  }

  // Running the postponed materialization inserts the requested graph break,
  // which executes all the ops.
  ASSERT_EQ(internal::RunPostponedMaterialization(), absl::OkStatus());
  for (const DeviceBufferRef& ref : refs) {
    ASSERT_TRUE(WaitUntilNotDeferred(ref, absl::Minutes(1)));
    EXPECT_EQ(ref.Synchronize(), absl::OkStatus());
  }
}

absl::StatusOr<DeviceBufferRef> CreateIotaOp(const bool record_on_stream = true,
                                             const int64_t size = 8) {
  const ScopedPythonContextCapturer capturer(OpName::kAdd);
  TT_ASSIGN_OR_RETURN(
      std::vector<DeviceBufferRef> refs,
      DeviceBufferList::CreateDeferred(
          OpName::kAdd,
          [size](mlir::MlirBuilder& builder, absl::Span<mlir::MlirOp>)
              -> absl::StatusOr<DynamicMlirOpResults> {
            const auto out_type = mlir::makeTensorType(
                builder.getContext(), {size}, mlir::ElementType::F32);
            return DynamicMlirOpResults{
                mlir::stablehlo::Iota(builder, out_type, /*iota_dimension=*/0)};
          },
          /*inputs=*/{}, OpParamCacheKeys::Empty(),
          {Shape(Dimensions{size}, mlir::ElementType::F32)}));
  if (record_on_stream) {
    RecordDeferredOpCreated(refs[0].device_buffer_list());
  }
  return std::move(refs[0]);
}

TEST_F(MaterializeTest, SnapshotAwaitsPriorTensorCoreOutputs) {
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();
  std::vector<DeviceBufferRef> refs;
  for (const int64_t size : {8, 64, 65536}) {
    TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef ref,
                            CreateIotaOp(/*record_on_stream=*/true, size));
    ASSERT_TRUE(InsertGraphBreak(device_index, stream_id,
                                 {ref.device_buffer_list()},
                                 MaterializationReason::kExplicitSync,
                                 GraphSplitMode::kSplitGraph)
                    .ok());
    refs.push_back(std::move(ref));
  }

  TT_ASSERT_OK_AND_ASSIGN(
      EventSnapshot snapshot,
      MaterializeCurrentStream(MaterializationReason::kExplicitSync,
                               GraphSplitMode::kSplitGraph));
  ASSERT_EQ(snapshot.Synchronize(), absl::OkStatus());
  TT_ASSERT_OK_AND_ASSIGN(const bool completed, snapshot.Query());
  EXPECT_TRUE(completed);

  for (const DeviceBufferRef& ref : refs) {
    TT_ASSERT_OK_AND_ASSIGN(xla::PjRtBuffer* const pjrt_buf, ref.AwaitBuffer());
    xla::Future<void> ready = pjrt_buf->GetReadyFuture();
    EXPECT_TRUE(ready.IsKnownReady());
    EXPECT_EQ(ready.Await(), absl::OkStatus());
  }
}

TEST_F(MaterializeTest,
       SnapshotAwaitsLastDeviceOutputAcrossBatchesAndClearAllStreams) {
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef ref1,
                          CreateIotaOp(/*record_on_stream=*/true, 65536));
  ASSERT_EQ(Materialize(ref1, MaterializationReason::kExplicitSync),
            absl::OkStatus());

  TT_ASSERT_OK_AND_ASSIGN(
      EventSnapshot snapshot,
      MaterializeCurrentStream(MaterializationReason::kExplicitSync,
                               GraphSplitMode::kSplitGraph));
  ASSERT_EQ(snapshot.Synchronize(), absl::OkStatus());
  TT_ASSERT_OK_AND_ASSIGN(xla::PjRtBuffer* const pjrt_buf1, ref1.AwaitBuffer());
  EXPECT_TRUE(pjrt_buf1->GetReadyFuture().IsKnownReady());
  EXPECT_EQ(pjrt_buf1->GetReadyFuture().Await(), absl::OkStatus());

  // Verify ClearAllStreams() drops StreamState's cached output ref.
  TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef tmp_ref, CreateIotaOp());
  std::optional<DeviceBufferRef> ref2 = std::move(tmp_ref);
  const DeviceBufferRef::Weak weak_ref2 = ref2->weak();
  ASSERT_EQ(Materialize(*ref2, MaterializationReason::kExplicitSync),
            absl::OkStatus());
  ASSERT_EQ(ref2->Synchronize(), absl::OkStatus());
  ref2.reset();
  EXPECT_FALSE(weak_ref2.expired());

  ClearAllStreams();
  // `execute_thread_` may still briefly hold its ExecutionTask copy of `ref2`.
  const absl::Time deadline = absl::Now() + absl::Seconds(10);
  while (!weak_ref2.expired() && absl::Now() < deadline) {
    absl::SleepFor(absl::Milliseconds(1));
  }
  EXPECT_TRUE(weak_ref2.expired());
  TT_ASSERT_OK_AND_ASSIGN(
      EventSnapshot post_clear_snapshot,
      MaterializeCurrentStream(MaterializationReason::kExplicitSync,
                               GraphSplitMode::kSplitGraph));
  ASSERT_EQ(post_clear_snapshot.Synchronize(), absl::OkStatus());
}

TEST_F(MaterializeTest, DeletedLastDeviceOutputResolvesSnapshotOk) {
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef ref, CreateIotaOp());
  ASSERT_EQ(Materialize(ref, MaterializationReason::kExplicitSync),
            absl::OkStatus());
  TT_ASSERT_OK_AND_ASSIGN(xla::PjRtBuffer* const pjrt_buf, ref.AwaitBuffer());
  ASSERT_EQ(pjrt_buf->GetReadyFuture().Await(), absl::OkStatus());
  pjrt_buf->Delete();
  ASSERT_FALSE(pjrt_buf->GetReadyFuture().Await().ok());

  TT_ASSERT_OK_AND_ASSIGN(
      EventSnapshot snapshot,
      MaterializeCurrentStream(MaterializationReason::kExplicitSync,
                               GraphSplitMode::kSplitGraph));
  EXPECT_EQ(snapshot.Synchronize(), absl::OkStatus());
}

TEST_F(MaterializeTest, CompiledExecutionPreservesPriorLastDeviceOutput) {
  TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef tmp_tc, CreateIotaOp());
  std::optional<DeviceBufferRef> ref_tc = std::move(tmp_tc);
  const DeviceBufferRef::Weak weak_tc = ref_tc->weak();
  ASSERT_EQ(Materialize(*ref_tc, MaterializationReason::kExplicitSync),
            absl::OkStatus());
  ASSERT_EQ(ref_tc->Synchronize(), absl::OkStatus());
  ref_tc.reset();
  ASSERT_FALSE(weak_tc.expired());

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef unrecorded_op,
                          CreateIotaOp(/*record_on_stream=*/false));
  TT_ASSERT_OK_AND_ASSIGN(
      const auto traversal,
      Traversal::Create(std::vector<DeviceBufferRef>{unrecorded_op}));
  TT_ASSERT_OK_AND_ASSIGN(
      CompiledKernel kernel,
      traversal->Compile(GetCompilationSpec(CompilationMode::kFastCompile),
                         UnboundedKernelPolicy::kDisallow));
  TT_ASSERT_OK_AND_ASSIGN(SharedLoadedExecutableWithMetadata executable,
                          kernel.fixed_shape_kernel.get());
  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<DeviceBufferRef> compiled_outputs,
      EnqueueExecutable(std::move(executable), /*arguments=*/{},
                        {Shape(Dimensions{8}, mlir::ElementType::F32)},
                        "test_compiled"));
  ASSERT_EQ(compiled_outputs[0].Synchronize(), absl::OkStatus());
  EXPECT_FALSE(weak_tc.expired());

  TT_ASSERT_OK_AND_ASSIGN(
      EventSnapshot snapshot,
      MaterializeCurrentStream(MaterializationReason::kExplicitSync,
                               GraphSplitMode::kSplitGraph));
  ASSERT_EQ(snapshot.Synchronize(), absl::OkStatus());
  EXPECT_TRUE(weak_tc.expired());
}

TEST_F(MaterializeTest, ExecutionTaskPreservesTraversalCorePinningMode) {
  const auto mlir_context = MakeMlirContext();
  const CompilationSpec spec =
      GetCompilationSpec(CompilationMode::kFastCompile);

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef unpinned_op,
                          CreateIotaOp(/*record_on_stream=*/false));
  TT_ASSERT_OK_AND_ASSIGN(
      auto unpinned_traversal,
      Traversal::Create(std::vector<DeviceBufferRef>{unpinned_op}));
  TT_ASSERT_OK_AND_ASSIGN(
      ExecutionTask unpinned_task,
      ExecutionTask::FromTraversal(std::move(unpinned_traversal), *mlir_context,
                                   spec));
  EXPECT_EQ(unpinned_task.core_pinning_mode(), CorePinningMode::kUnpinned);
  ASSERT_EQ(unpinned_task.Run(), absl::OkStatus());
  ASSERT_EQ(unpinned_op.Synchronize(), absl::OkStatus());

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef pinned_op,
                          CreateIotaOp(/*record_on_stream=*/false));
  TT_ASSERT_OK_AND_ASSIGN(
      auto pinned_traversal,
      Traversal::Create(std::vector<DeviceBufferRef>{pinned_op}));
  pinned_traversal->SetCorePinningMode(CorePinningMode::kTensorCore);
  TT_ASSERT_OK_AND_ASSIGN(
      ExecutionTask pinned_task,
      ExecutionTask::FromTraversal(std::move(pinned_traversal), *mlir_context,
                                   spec));
  EXPECT_EQ(pinned_task.core_pinning_mode(), CorePinningMode::kTensorCore);
  ASSERT_EQ(pinned_task.Run(), absl::OkStatus());
  ASSERT_EQ(pinned_op.Synchronize(), absl::OkStatus());
}

TEST_F(MaterializeTest, PropagatesStaticTupleAndBoundedDynamicOutputShapes) {
  const ScopedPythonContextCapturer capturer(OpName::kAdd);
  const auto on_device_shape_calls = std::make_shared<std::atomic<int>>(0);

  TT_ASSERT_OK_AND_ASSIGN(
      const SharedLoadedExecutableWithMetadata producer_executable,
      CompileTwoOutputProducer(on_device_shape_calls));
  TT_ASSERT_OK_AND_ASSIGN(
      const SharedLoadedExecutableWithMetadata consumer_executable,
      CompileMatchingConsumer(on_device_shape_calls));

  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();
  TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef out0,
                          DeviceBufferList::CreatePendingExecution(
                              out_shape0_, device_index, stream_id));
  TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef out1,
                          DeviceBufferList::CreatePendingExecution(
                              out_shape1_, device_index, stream_id));
  TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef consumed_out,
                          DeviceBufferList::CreatePendingExecution(
                              out_shape0_, device_index, stream_id));

  TT_ASSERT_OK_AND_ASSIGN(
      ExecutionTask producer_task,
      ExecutionTask::FromExecutable(producer_executable, /*arguments=*/{},
                                    {out0, out1}, "test_producer"));
  ASSERT_EQ(producer_task.Run(), absl::OkStatus());
  ASSERT_EQ(producer_executable->output_device_shapes().size(), 2);
  EXPECT_EQ(out0.known_device_shape(),
            &producer_executable->output_device_shapes()[0]);
  EXPECT_EQ(out1.known_device_shape(),
            &producer_executable->output_device_shapes()[1]);
  ASSERT_NE(out0.known_device_shape(), nullptr);
  ASSERT_NE(out1.known_device_shape(), nullptr);

  TT_ASSERT_OK_AND_ASSIGN(xla::PjRtBuffer* const raw_out0, out0.AwaitBuffer());
  TT_ASSERT_OK_AND_ASSIGN(xla::PjRtBuffer* const raw_out1, out1.AwaitBuffer());
  EXPECT_EQ(*out0.known_device_shape(),
            UnwrapCountingPjRtBuffer(raw_out0)->on_device_shape());
  EXPECT_EQ(*out1.known_device_shape(),
            UnwrapCountingPjRtBuffer(raw_out1)->on_device_shape());

  TT_ASSERT_OK_AND_ASSIGN(
      ExecutionTask consumer_task,
      ExecutionTask::FromExecutable(consumer_executable, {out0, out1},
                                    {consumed_out}, "test_consumer"));
  ASSERT_EQ(consumer_task.Run(), absl::OkStatus());
  ASSERT_EQ(consumed_out.Synchronize(), absl::OkStatus());
  EXPECT_EQ(on_device_shape_calls->load(std::memory_order_relaxed), 0);

  // A bounded-dynamic output (produced via runtime `SetDimensionSize`) must
  // preserve its dynamic-dimension flags in both `output_device_shapes()` and
  // `known_device_shape()` rather than turning into a static upper-bound shape.
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> size_ops,
      DeviceBufferList::CreateDeferred(
          OpName::kAdd,
          [](mlir::MlirBuilder& builder,
             absl::Span<mlir::MlirOp>) -> absl::StatusOr<DynamicMlirOpResults> {
            const auto scalar_i32 = mlir::makeTensorType(
                builder.getContext(), {}, mlir::ElementType::I32);
            return DynamicMlirOpResults{mlir::stablehlo::Constant(
                builder, mlir::DenseElementsAttr::get(scalar_i32, int32_t{4}))};
          },
          /*inputs=*/{}, OpParamCacheKeys::Empty(),
          {Shape(Dimensions{}, mlir::ElementType::I32)}));
  TT_ASSERT_OK_AND_ASSIGN(
      const std::unique_ptr<Traversal> size_traversal,
      Traversal::Create(std::vector<DeviceBufferRef>{size_ops[0]}));
  TT_ASSERT_OK_AND_ASSIGN(
      const SharedLoadedExecutableWithMetadata size_executable,
      CompileCounting(*size_traversal, on_device_shape_calls));
  TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef size_buf,
                          DeviceBufferList::CreatePendingExecution(
                              Shape(Dimensions{}, mlir::ElementType::I32),
                              device_index, stream_id));
  TT_ASSERT_OK_AND_ASSIGN(
      ExecutionTask size_task,
      ExecutionTask::FromExecutable(size_executable, /*arguments=*/{},
                                    {size_buf}, "test_size"));
  ASSERT_EQ(size_task.Run(), absl::OkStatus());

  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef size_placeholder,
      DeviceBufferList::CreatePlaceholder({}, mlir::ElementType::I32));
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> bounded_dyn_ops,
      DeviceBufferList::CreateDeferred(
          OpName::kSetDimensionLogicalSize,
          [](mlir::MlirBuilder& builder, absl::Span<mlir::MlirOp> operands)
              -> absl::StatusOr<DynamicMlirOpResults> {
            const auto iota_type = mlir::makeTensorType(
                builder.getContext(), {8, 8}, mlir::ElementType::F32);
            mlir::MlirOp iota = mlir::stablehlo::Iota(builder, iota_type,
                                                      /*iota_dimension=*/0);
            return DynamicMlirOpResults{mlir::stablehlo::SetDimensionSize(
                iota, operands[0], /*dimension=*/0)};
          },
          {size_placeholder}, OpParamCacheKeys::Empty(), {out_shape0_}));
  TT_ASSERT_OK_AND_ASSIGN(
      const std::unique_ptr<Traversal> bounded_dyn_traversal,
      Traversal::Create(std::vector<DeviceBufferRef>{bounded_dyn_ops[0]}));
  TT_ASSERT_OK_AND_ASSIGN(
      const SharedLoadedExecutableWithMetadata bounded_dyn_executable,
      CompileCounting(*bounded_dyn_traversal, on_device_shape_calls));
  ASSERT_EQ(bounded_dyn_executable->output_device_shapes().size(), 1);
  EXPECT_TRUE(bounded_dyn_executable->output_device_shapes()[0].is_dynamic());

  TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef bounded_dyn_out,
                          DeviceBufferList::CreatePendingExecution(
                              out_shape0_, device_index, stream_id));
  TT_ASSERT_OK_AND_ASSIGN(
      ExecutionTask bounded_dyn_task,
      ExecutionTask::FromExecutable(bounded_dyn_executable, {size_buf},
                                    {bounded_dyn_out}, "test_bounded_dyn"));
  ASSERT_EQ(bounded_dyn_task.Run(), absl::OkStatus());
  ASSERT_NE(bounded_dyn_out.known_device_shape(), nullptr);
  EXPECT_TRUE(bounded_dyn_out.known_device_shape()->is_dynamic());
  TT_ASSERT_OK_AND_ASSIGN(xla::PjRtBuffer* const raw_dyn_out,
                          bounded_dyn_out.AwaitBuffer());
  EXPECT_EQ(*bounded_dyn_out.known_device_shape(),
            UnwrapCountingPjRtBuffer(raw_dyn_out)->on_device_shape());
  EXPECT_EQ(on_device_shape_calls->load(std::memory_order_relaxed), 0);
}

TEST_F(MaterializeTest,
       AssignsSlicesAcrossMultiBufferNodesAndHandlesEmptyOutputShapes) {
  const ScopedPythonContextCapturer capturer(OpName::kAdd);
  const auto on_device_shape_calls = std::make_shared<std::atomic<int>>(0);

  const Shape out_shape2(Dimensions{4, 8}, mlir::ElementType::F32);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef op0,
                          MakeIota2d(Dimensions{8, 8}));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef op1,
                          MakeIota2d(Dimensions{16, 8}));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef op2,
                          MakeIota2d(Dimensions{4, 8}));
  TT_ASSERT_OK_AND_ASSIGN(
      const std::unique_ptr<Traversal> producer3_traversal,
      Traversal::Create(std::vector<DeviceBufferRef>{op0, op1, op2}));
  TT_ASSERT_OK_AND_ASSIGN(
      const SharedLoadedExecutableWithMetadata producer3_executable,
      CompileCounting(*producer3_traversal, on_device_shape_calls));
  ASSERT_EQ(producer3_executable->output_device_shapes().size(), 3);

  // Node 0 has 1 buffer (`i = 0, node_size = 1`); node 1 has 2 buffers
  // (`i = 1, node_size = 2`), exercising `device_shapes_offset > 0`.
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();
  TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef node0_ref,
                          DeviceBufferList::CreatePendingExecution(
                              out_shape0_, device_index, stream_id));
  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<DeviceBufferRef> node1_refs,
      DeviceBufferList::CreateDeferred(
          OpName::kAdd,
          [](mlir::MlirBuilder&,
             absl::Span<mlir::MlirOp>) -> absl::StatusOr<DynamicMlirOpResults> {
            return DynamicMlirOpResults{};
          },
          /*inputs=*/{}, OpParamCacheKeys::Empty(), {out_shape1_, out_shape2}));
  ASSERT_EQ(node1_refs.size(), 2);
  ASSERT_EQ(node1_refs[0].device_buffer_list()->SetAsPendingMaterialization(),
            absl::OkStatus());

  TT_ASSERT_OK_AND_ASSIGN(
      ExecutionTask multi_node_task,
      ExecutionTask::FromExecutable(producer3_executable, /*arguments=*/{},
                                    {node0_ref, node1_refs[0], node1_refs[1]},
                                    "test_multi_buffer_nodes"));
  ASSERT_EQ(multi_node_task.Run(), absl::OkStatus());
  EXPECT_EQ(node0_ref.known_device_shape(),
            &producer3_executable->output_device_shapes()[0]);
  EXPECT_EQ(node0_ref.device_buffer_list()->known_device_shape(-1), nullptr);
  EXPECT_EQ(node0_ref.device_buffer_list()->known_device_shape(1), nullptr);
  EXPECT_EQ(node1_refs[0].known_device_shape(),
            &producer3_executable->output_device_shapes()[1]);
  EXPECT_EQ(node1_refs[1].known_device_shape(),
            &producer3_executable->output_device_shapes()[2]);
  EXPECT_EQ(node1_refs[0].device_buffer_list()->known_device_shape(2), nullptr);
  for (const DeviceBufferRef& ref : {node0_ref, node1_refs[0], node1_refs[1]}) {
    ASSERT_NE(ref.known_device_shape(), nullptr);
    TT_ASSERT_OK_AND_ASSIGN(xla::PjRtBuffer* const raw_buf, ref.AwaitBuffer());
    EXPECT_EQ(*ref.known_device_shape(),
              UnwrapCountingPjRtBuffer(raw_buf)->on_device_shape());
  }
  EXPECT_EQ(on_device_shape_calls->load(std::memory_order_relaxed), 0);

  // When an executable's `output_device_shapes()` is empty (e.g. gated on an
  // `output_transform`), `SetOutputNodesAsMaterialized` falls back to `{}`
  // rather than indexing out of bounds.
  const SharedLoadedExecutableWithMetadata transformed_executable =
      LoadedExecutableWithMetadata::WithDynamicExecutionMetadata(
          producer3_executable,
          UnboundedDynamicExecutionMetadata{
              .output_transform = [](PjRtBufferPointers outputs,
                                     absl::Span<const Shape>)
                  -> absl::StatusOr<PjRtBufferPointers> { return outputs; }});
  ASSERT_TRUE(transformed_executable->output_device_shapes().empty());

  TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef fallback_out0,
                          DeviceBufferList::CreatePendingExecution(
                              out_shape0_, device_index, stream_id));
  TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef fallback_out1,
                          DeviceBufferList::CreatePendingExecution(
                              out_shape1_, device_index, stream_id));
  TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef fallback_out2,
                          DeviceBufferList::CreatePendingExecution(
                              out_shape2, device_index, stream_id));
  TT_ASSERT_OK_AND_ASSIGN(ExecutionTask fallback_task,
                          ExecutionTask::FromExecutable(
                              transformed_executable, /*arguments=*/{},
                              {fallback_out0, fallback_out1, fallback_out2},
                              "test_empty_output_shapes"));
  ASSERT_EQ(fallback_task.Run(), absl::OkStatus());
  EXPECT_EQ(fallback_out0.known_device_shape(), nullptr);
  EXPECT_EQ(fallback_out1.known_device_shape(), nullptr);
  EXPECT_EQ(fallback_out2.known_device_shape(), nullptr);
}

TEST_F(MaterializeTest,
       PendingPlaceholderAndErroredBuffersReportNullKnownDeviceShape) {
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();
  TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef pending,
                          DeviceBufferList::CreatePendingExecution(
                              out_shape0_, device_index, stream_id));
  EXPECT_EQ(pending.known_device_shape(), nullptr);
  EXPECT_EQ(pending.device_buffer_list()->known_device_shape(-1), nullptr);
  EXPECT_EQ(pending.device_buffer_list()->known_device_shape(1), nullptr);

  pending.device_buffer_list()->SetAsError(TT_ERROR(error::kInternal)
                                           << "boom");
  EXPECT_EQ(pending.known_device_shape(), nullptr);

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef placeholder,
                          DeviceBufferList::CreatePlaceholder(
                              Dimensions{8, 8}, mlir::ElementType::F32));
  EXPECT_EQ(placeholder.known_device_shape(), nullptr);
}

TEST_F(MaterializeTest,
       RejectsMismatchedArgumentLayoutWithoutQueryingPjRtBuffer) {
  const ScopedPythonContextCapturer capturer(OpName::kAdd);
  const auto on_device_shape_calls = std::make_shared<std::atomic<int>>(0);

  TT_ASSERT_OK_AND_ASSIGN(
      const SharedLoadedExecutableWithMetadata producer_executable,
      CompileTwoOutputProducer(on_device_shape_calls));

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef transposed_placeholder,
                          DeviceBufferList::CreatePlaceholder(
                              Dimensions{8, 8}, mlir::ElementType::F32));
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> mismatched_consumer_ops,
      DeviceBufferList::CreateDeferred(
          OpName::kAdd,
          [](mlir::MlirBuilder&, absl::Span<mlir::MlirOp> operands)
              -> absl::StatusOr<DynamicMlirOpResults> {
            return DynamicMlirOpResults{
                mlir::stablehlo::Add(operands[0], operands[0])};
          },
          {transposed_placeholder}, OpParamCacheKeys::Empty(), {out_shape0_}));
  TT_ASSERT_OK_AND_ASSIGN(
      const std::unique_ptr<Traversal> mismatched_consumer_traversal,
      Traversal::Create(
          std::vector<DeviceBufferRef>{mismatched_consumer_ops[0]}));
  xla::CompileOptions transposed_compile_options;
  transposed_compile_options.argument_layouts = {
      xla::ShapeUtil::MakeShapeWithDenseLayout(xla::F32, /*dimensions=*/{8, 8},
                                               /*minor_to_major=*/{0, 1})};
  TT_ASSERT_OK_AND_ASSIGN(
      const SharedLoadedExecutableWithMetadata mismatched_consumer_executable,
      CompileCounting(*mismatched_consumer_traversal, on_device_shape_calls,
                      transposed_compile_options));

  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();
  TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef out0,
                          DeviceBufferList::CreatePendingExecution(
                              out_shape0_, device_index, stream_id));
  TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef out1,
                          DeviceBufferList::CreatePendingExecution(
                              out_shape1_, device_index, stream_id));
  TT_ASSERT_OK_AND_ASSIGN(
      ExecutionTask producer_task,
      ExecutionTask::FromExecutable(producer_executable, /*arguments=*/{},
                                    {out0, out1}, "test_producer"));
  ASSERT_EQ(producer_task.Run(), absl::OkStatus());

  TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef mismatched_out,
                          DeviceBufferList::CreatePendingExecution(
                              out_shape0_, device_index, stream_id));
  TT_ASSERT_OK_AND_ASSIGN(ExecutionTask mismatched_task,
                          ExecutionTask::FromExecutable(
                              mismatched_consumer_executable, {out0},
                              {mismatched_out}, "test_mismatched_consumer"));
  EXPECT_THAT(
      mismatched_task.Run(),
      absl_testing::StatusIs(
          error::kInvalidArgument,
          testing::HasSubstr("expected argument 0 to have on-device layout")));
  EXPECT_EQ(mismatched_out.known_device_shape(), nullptr);
  EXPECT_EQ(on_device_shape_calls->load(std::memory_order_relaxed), 0);
}

TEST_F(MaterializeTest,
       MultiStepBoundedDynamicTraversalPropagatesFinalOutputShapes) {
  const ScopedPythonContextCapturer capturer(OpName::kAdd);
  const auto mlir_context = MakeMlirContext();
  const CompilationSpec spec =
      GetCompilationSpec(CompilationMode::kFastCompile);

  // Materialize a bounded-dynamic input (`f32[4, 8]` with upper bound 8 on dim
  // 0) and a static input (`f32[8, 8]`). Bounded-dynamic compilation runs
  // `preamble` -> `fixed_shape_kernel` -> `postamble`, exercising multi-step
  // sequential execution and verifying that `SetOutputNodesAsMaterialized`
  // records `cached_executables.back()`'s (`postamble`'s) static `[4, 8]`
  // output shape rather than an earlier step's shape.
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef dyn_input,
                          MakeIota2d(Dimensions{4, 8}));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef static_input,
                          MakeIota2d(Dimensions{8, 8}));
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Traversal> inputs_traversal,
      Traversal::Create(std::vector<DeviceBufferRef>{dyn_input, static_input}));
  TT_ASSERT_OK_AND_ASSIGN(
      ExecutionTask inputs_task,
      ExecutionTask::FromTraversal(std::move(inputs_traversal), *mlir_context,
                                   spec));
  ASSERT_EQ(inputs_task.Run(), absl::OkStatus());
  ASSERT_NE(static_input.known_device_shape(), nullptr);
  ASSERT_EQ(dyn_input.MarkDynamic(/*dimension=*/0, /*lower_bound=*/2,
                                  /*upper_bound=*/8),
            absl::OkStatus());

  const Shape dyn_shape(Dimensions{4, 8}, mlir::ElementType::F32);
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> step_outputs,
      DeviceBufferList::CreateDeferred(
          OpName::kAdd,
          [](mlir::MlirBuilder&, absl::Span<mlir::MlirOp> operands)
              -> absl::StatusOr<DynamicMlirOpResults> {
            return DynamicMlirOpResults{
                mlir::stablehlo::Add(operands[0], operands[0]),
                mlir::stablehlo::Add(operands[1], operands[1]),
            };
          },
          {dyn_input, static_input}, OpParamCacheKeys::Empty(),
          {dyn_shape, out_shape0_}));
  ASSERT_EQ(step_outputs.size(), 2);

  TT_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Traversal> multi_step_traversal,
                          Traversal::Create(std::vector<DeviceBufferRef>{
                              step_outputs[0], step_outputs[1]}));
  TT_ASSERT_OK_AND_ASSIGN(
      ExecutionTask multi_step_task,
      ExecutionTask::FromTraversal(std::move(multi_step_traversal),
                                   *mlir_context, spec));
  ASSERT_EQ(multi_step_task.Run(), absl::OkStatus());
  ASSERT_EQ(step_outputs[0].Synchronize(), absl::OkStatus());
  ASSERT_EQ(step_outputs[1].Synchronize(), absl::OkStatus());

  ASSERT_NE(step_outputs[0].known_device_shape(), nullptr);
  TT_ASSERT_OK_AND_ASSIGN(xla::PjRtBuffer* const raw_sliced_out,
                          step_outputs[0].AwaitBuffer());
  EXPECT_THAT(step_outputs[0].known_device_shape()->dimensions(),
              testing::ElementsAre(4, 8));
  EXPECT_EQ(*step_outputs[0].known_device_shape(),
            raw_sliced_out->on_device_shape());

  ASSERT_NE(step_outputs[1].known_device_shape(), nullptr);
  TT_ASSERT_OK_AND_ASSIGN(xla::PjRtBuffer* const raw_static_out,
                          step_outputs[1].AwaitBuffer());
  EXPECT_EQ(*step_outputs[1].known_device_shape(),
            raw_static_out->on_device_shape());
}

TEST_F(MaterializeTest,
       EnqueueExecutablePropagatesKnownDeviceShapesAsynchronously) {
  const auto on_device_shape_calls = std::make_shared<std::atomic<int>>(0);

  TT_ASSERT_OK_AND_ASSIGN(
      const SharedLoadedExecutableWithMetadata producer_executable,
      CompileTwoOutputProducer(on_device_shape_calls));
  TT_ASSERT_OK_AND_ASSIGN(
      const SharedLoadedExecutableWithMetadata consumer_executable,
      CompileMatchingConsumer(on_device_shape_calls));

  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> enqueued_prod_outputs,
      EnqueueExecutable(producer_executable, /*arguments=*/{},
                        "test_enqueued_producer"));
  ASSERT_EQ(enqueued_prod_outputs.size(), 2);
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> enqueued_cons_outputs,
      EnqueueExecutable(consumer_executable, enqueued_prod_outputs,
                        {out_shape0_}, "test_enqueued_consumer"));
  ASSERT_EQ(enqueued_cons_outputs.size(), 1);
  ASSERT_EQ(enqueued_cons_outputs[0].Synchronize(), absl::OkStatus());

  for (int i = 0; i < 2; ++i) {
    EXPECT_EQ(enqueued_prod_outputs[i].known_device_shape(),
              &producer_executable->output_device_shapes()[i]);
    ASSERT_NE(enqueued_prod_outputs[i].known_device_shape(), nullptr);
    TT_ASSERT_OK_AND_ASSIGN(xla::PjRtBuffer* const raw_buf,
                            enqueued_prod_outputs[i].AwaitBuffer());
    EXPECT_EQ(*enqueued_prod_outputs[i].known_device_shape(),
              UnwrapCountingPjRtBuffer(raw_buf)->on_device_shape());
  }
  EXPECT_EQ(on_device_shape_calls->load(std::memory_order_relaxed), 0);
}

class PinnedHostPropagationTest : public testing::Test {
 protected:
  absl::StatusOr<DeviceBufferRef> CreateRoot() {
    return CreateOp(OpName::kEmpty);
  }

  absl::StatusOr<DeviceBufferRef> CreateView(const DeviceBufferRef& input) {
    return CreateOp(OpName::kView, {input});
  }

  absl::StatusOr<DeviceBufferRef> CreateComputeOp(
      std::vector<DeviceBufferRef> inputs) {
    return CreateOp(OpName::kAdd, std::move(inputs));
  }

 private:
  absl::StatusOr<DeviceBufferRef> CreateOp(
      OpName op_name, std::vector<DeviceBufferRef> inputs = {}) {
    ScopedPythonContextCapturer capturer(op_name);
    TT_ASSIGN_OR_RETURN(
        const std::vector<DeviceBufferRef> refs,
        DeviceBufferList::CreateDeferred(
            op_name,
            [](mlir::MlirBuilder&, absl::Span<mlir::MlirOp>) {
              return DynamicMlirOpResults{};
            },
            std::move(inputs), OpParamCacheKeys::Empty(), {shape_}));
    return refs[0];
  }

  const Shape shape_{Dimensions{10}, mlir::ElementType::F32};
};

// Connectivity graph:
//
//                 root (kEmpty)
//               /      \
//         (view)        (view)
//           /              \
//       view1              view2
//          |               |
//        (view)          (view)
//          |               |
//     view1_child     view2_child
TEST_F(PinnedHostPropagationTest, TreeOfViews) {
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef root, CreateRoot());
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef view1, CreateView(root));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef view1_child, CreateView(view1));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef view2, CreateView(root));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef view2_child, CreateView(view2));

  EXPECT_FALSE(root.is_pinned_host());
  EXPECT_FALSE(view1.is_pinned_host());
  EXPECT_FALSE(view1_child.is_pinned_host());
  EXPECT_FALSE(view2.is_pinned_host());
  EXPECT_FALSE(view2_child.is_pinned_host());

  // 1. Marking leaf view view1_child as pinned host propagates upstream to
  // ancestors (view1, root) and dynamically to sibling views (view2,
  // view2_child).
  view1_child.set_is_pinned_host();

  EXPECT_TRUE(view1_child.is_pinned_host());
  EXPECT_TRUE(view1.is_pinned_host());
  EXPECT_TRUE(root.is_pinned_host());
  EXPECT_TRUE(view2.is_pinned_host());
  EXPECT_TRUE(view2_child.is_pinned_host());

  // 2. New views created from pinned buffers (root or sibling view) inherit the
  // flag at creation.
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef new_view_from_root,
                          CreateView(root));
  EXPECT_TRUE(new_view_from_root.is_pinned_host());
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef new_view_from_view2,
                          CreateView(view2));
  EXPECT_TRUE(new_view_from_view2.is_pinned_host());
}

// Connectivity graph:
//
//                               root (kEmpty)
//                             /   |    \       \
//                       (view)  (view)  |     (kAdd)
//                         /       |     |        \
//                     view1     view2   |   root_compute_op
//                       |         \     |
//                     (kAdd)       \   /
//                       |         (kAdd)
//              view1_compute_op     |
//                         multi_input_compute_op
TEST_F(PinnedHostPropagationTest, ComputeOpIsolation) {
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef root, CreateRoot());
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef view1, CreateView(root));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef view1_compute_op,
                          CreateComputeOp({view1}));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef view2, CreateView(root));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef root_compute_op,
                          CreateComputeOp({root}));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef multi_input_compute_op,
                          CreateComputeOp({root, view2}));

  EXPECT_FALSE(root.is_pinned_host());
  EXPECT_FALSE(view1.is_pinned_host());
  EXPECT_FALSE(view1_compute_op.is_pinned_host());
  EXPECT_FALSE(view2.is_pinned_host());
  EXPECT_FALSE(root_compute_op.is_pinned_host());
  EXPECT_FALSE(multi_input_compute_op.is_pinned_host());

  // 1. Marking a non-metadata compute op (view1_compute_op) as pinned host
  // marks itself, but does NOT propagate upstream to its parent view (view1) or
  // root.
  view1_compute_op.set_is_pinned_host();
  EXPECT_TRUE(view1_compute_op.is_pinned_host());
  EXPECT_FALSE(view1.is_pinned_host());
  EXPECT_FALSE(root.is_pinned_host());

  // 2. Marking view view1 as pinned host propagates upstream to root and
  // sibling view view2, but does NOT propagate downstream to non-metadata
  // compute ops (root_compute_op, multi_input_compute_op).
  view1.set_is_pinned_host();
  EXPECT_TRUE(view1.is_pinned_host());
  EXPECT_TRUE(root.is_pinned_host());
  EXPECT_TRUE(view2.is_pinned_host());
  EXPECT_FALSE(root_compute_op.is_pinned_host());
  EXPECT_FALSE(multi_input_compute_op.is_pinned_host());

  // 3. New compute ops created from pinned buffers do not inherit the flag.
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef new_compute_op,
                          CreateComputeOp({root}));
  EXPECT_FALSE(new_compute_op.is_pinned_host());
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef new_multi_input_compute_op,
                          CreateComputeOp({root, view2}));
  EXPECT_FALSE(new_multi_input_compute_op.is_pinned_host());
}

TEST_F(MaterializeTest, EnqueueExecutableLatchesBoundedDynamicProducerFlag) {
  const auto on_device_shape_calls = std::make_shared<std::atomic<int>>(0);
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();

  // Materialize a scalar size buffer for SetDimensionSize.
  const ScopedPythonContextCapturer capturer(OpName::kAdd);
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> size_ops,
      DeviceBufferList::CreateDeferred(
          OpName::kAdd,
          [](mlir::MlirBuilder& builder,
             absl::Span<mlir::MlirOp>) -> absl::StatusOr<DynamicMlirOpResults> {
            const auto scalar_i32 = mlir::makeTensorType(
                builder.getContext(), {}, mlir::ElementType::I32);
            return DynamicMlirOpResults{mlir::stablehlo::Constant(
                builder, mlir::DenseElementsAttr::get(scalar_i32, int32_t{4}))};
          },
          /*inputs=*/{}, OpParamCacheKeys::Empty(),
          {Shape(Dimensions{}, mlir::ElementType::I32)}));
  TT_ASSERT_OK_AND_ASSIGN(
      const std::unique_ptr<Traversal> size_traversal,
      Traversal::Create(std::vector<DeviceBufferRef>{size_ops[0]}));
  TT_ASSERT_OK_AND_ASSIGN(
      const SharedLoadedExecutableWithMetadata size_executable,
      CompileCounting(*size_traversal, on_device_shape_calls));
  TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef size_buf,
                          DeviceBufferList::CreatePendingExecution(
                              Shape(Dimensions{}, mlir::ElementType::I32),
                              device_index, stream_id));
  TT_ASSERT_OK_AND_ASSIGN(
      ExecutionTask size_task,
      ExecutionTask::FromExecutable(size_executable, /*arguments=*/{},
                                    {size_buf}, "test_size"));
  ASSERT_EQ(size_task.Run(), absl::OkStatus());

  // Build a 2-output executable: static output 0, bounded-dynamic output 1.
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef size_placeholder,
      DeviceBufferList::CreatePlaceholder({}, mlir::ElementType::I32));
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> static_ops,
      DeviceBufferList::CreateDeferred(
          OpName::kAdd,
          [](mlir::MlirBuilder& builder,
             absl::Span<mlir::MlirOp>) -> absl::StatusOr<DynamicMlirOpResults> {
            const auto iota_type = mlir::makeTensorType(
                builder.getContext(), {8, 8}, mlir::ElementType::F32);
            return DynamicMlirOpResults{mlir::stablehlo::Iota(
                builder, iota_type, /*iota_dimension=*/0)};
          },
          /*inputs=*/{}, OpParamCacheKeys::Empty(), {out_shape0_}));
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> bounded_dyn_ops,
      DeviceBufferList::CreateDeferred(
          OpName::kSetDimensionLogicalSize,
          [](mlir::MlirBuilder& builder, absl::Span<mlir::MlirOp> operands)
              -> absl::StatusOr<DynamicMlirOpResults> {
            const auto iota_type = mlir::makeTensorType(
                builder.getContext(), {8, 8}, mlir::ElementType::F32);
            mlir::MlirOp iota = mlir::stablehlo::Iota(builder, iota_type,
                                                      /*iota_dimension=*/0);
            return DynamicMlirOpResults{mlir::stablehlo::SetDimensionSize(
                iota, operands[0], /*dimension=*/0)};
          },
          {size_placeholder}, OpParamCacheKeys::Empty(), {out_shape0_}));
  TT_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Traversal> mixed_traversal,
                          Traversal::Create(std::vector<DeviceBufferRef>{
                              static_ops[0], bounded_dyn_ops[0]}));
  TT_ASSERT_OK_AND_ASSIGN(
      const SharedLoadedExecutableWithMetadata mixed_executable,
      CompileCounting(*mixed_traversal, on_device_shape_calls));
  ASSERT_EQ(mixed_executable->output_shapes().size(), 2);
  EXPECT_FALSE(mixed_executable->output_shapes()[0].is_dynamic());
  EXPECT_TRUE(mixed_executable->output_shapes()[1].is_dynamic());

  // Overload 1 (inferred output shapes).
  TT_ASSERT_OK_AND_ASSIGN(const std::vector<DeviceBufferRef> inferred_outputs,
                          EnqueueExecutable(mixed_executable, {size_buf},
                                            "test_enqueue_dyn_inferred"));
  ASSERT_EQ(inferred_outputs.size(), 2);
  EXPECT_FALSE(
      inferred_outputs[0].device_buffer_list()->has_bounded_dynamic_producer());
  EXPECT_FALSE(inferred_outputs[0].on_device_shape_is_dynamic());
  EXPECT_FALSE(MayHaveDynamicShapeInDeferredGraph(inferred_outputs[0]));
  EXPECT_TRUE(
      inferred_outputs[1].device_buffer_list()->has_bounded_dynamic_producer());
  EXPECT_TRUE(inferred_outputs[1].may_have_dynamic_on_device_shape());
  EXPECT_FALSE(inferred_outputs[1].on_device_shape_is_dynamic());
  EXPECT_TRUE(MayHaveDynamicShapeInDeferredGraph(inferred_outputs[1]));

  // Overload 2 (explicit static output shapes, matching compiled Export path).
  TT_ASSERT_OK_AND_ASSIGN(const std::vector<DeviceBufferRef> explicit_outputs,
                          EnqueueExecutable(mixed_executable, {size_buf},
                                            {out_shape0_, out_shape0_},
                                            "test_enqueue_dyn_explicit"));
  ASSERT_EQ(explicit_outputs.size(), 2);
  EXPECT_FALSE(
      explicit_outputs[0].device_buffer_list()->has_bounded_dynamic_producer());
  EXPECT_FALSE(explicit_outputs[0].on_device_shape_is_dynamic());
  EXPECT_FALSE(MayHaveDynamicShapeInDeferredGraph(explicit_outputs[0]));
  EXPECT_TRUE(
      explicit_outputs[1].device_buffer_list()->has_bounded_dynamic_producer());
  EXPECT_TRUE(explicit_outputs[1].may_have_dynamic_on_device_shape());
  EXPECT_FALSE(explicit_outputs[1].on_device_shape_is_dynamic());
  EXPECT_TRUE(MayHaveDynamicShapeInDeferredGraph(explicit_outputs[1]));

  ASSERT_EQ(inferred_outputs[0].Synchronize(), absl::OkStatus());
  ASSERT_EQ(inferred_outputs[1].Synchronize(), absl::OkStatus());
  ASSERT_EQ(explicit_outputs[0].Synchronize(), absl::OkStatus());
  ASSERT_EQ(explicit_outputs[1].Synchronize(), absl::OkStatus());
}

struct ManualEventGate {
  ManualEventGate(const c10::DeviceIndex device_index,
                  const c10::StreamId stream_id)
      : snapshot(device_index, stream_id) {
    auto [p, f] = xla::MakePromise<void>();
    promise = std::move(p);
    snapshot.Start(std::move(f));
  }

  void Fulfill() {
    if (!fulfilled.exchange(true, std::memory_order_acq_rel)) {
      promise.Set(absl::OkStatus());
    }
  }

  xla::Promise<void> promise;
  EventSnapshot snapshot;
  std::atomic<bool> fulfilled{false};
};

TEST_F(MaterializeTest,
       FlushStreamForGraphReplayDoesNotWaitForOtherBlockedStream) {
  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kDeferAndFuse);
  const absl::Cleanup restore_mode = [prev_mode] { SetEagerMode(prev_mode); };

  const auto [device_index, stream_a] = GetCurrentDeviceStreamId();
  const c10::StreamId stream_b = NextStreamId(device_index);

  ManualEventGate gate(device_index, stream_a);
  ManualEventGate blocker(device_index, stream_a);
  const absl::Cleanup unblock_streams = [&gate, &blocker]() {
    gate.Fulfill();
    blocker.Fulfill();
  };

  std::optional<DeviceBufferRef> blocked_ref;
  std::optional<EventSnapshot> pre_snapshot;
  {
    ExchangeCurrentStreamId(device_index, stream_b);
    const absl::Cleanup restore_stream = [device_index, stream_a] {
      ExchangeCurrentStreamId(device_index, stream_a);
    };
    InsertStreamWait(device_index, stream_b, gate.snapshot);
    TT_ASSERT_OK_AND_ASSIGN(
        const DeviceBufferRef pre_ref,
        CreateIotaOp(/*record_on_stream=*/true, /*size=*/8));
    TT_ASSERT_OK_AND_ASSIGN(
        pre_snapshot,
        EventSnapshot::Record(
            device_index, stream_b, {pre_ref.device_buffer_list()},
            MaterializationReason::kExplicitSync, GraphSplitMode::kSplitGraph));
    InsertStreamWait(device_index, stream_b, blocker.snapshot);
    TT_ASSERT_OK_AND_ASSIGN(
        blocked_ref, CreateIotaOp(/*record_on_stream=*/true, /*size=*/8));
    ASSERT_THAT(EagerlyExecuteStream(device_index, stream_b,
                                     MaterializationReason::kExplicitSync,
                                     GraphSplitMode::kSplitGraph,
                                     {blocked_ref->device_buffer_list()}),
                IsOk());
  }

  // Releasing `gate` lets `stream_b` materialize `pre_ref` and enqueue
  // `PushBlocked(..., blocker.snapshot)` before `pre_snapshot` completes.
  gate.Fulfill();
  ASSERT_THAT(pre_snapshot->Synchronize(), IsOk());

  // Flush `stream_a` while `stream_b` remains blocked on `blocker`.
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef ref_a,
                          CreateIotaOp(/*record_on_stream=*/true, /*size=*/8));
  ASSERT_THAT(FlushStreamForGraphReplay(device_index, stream_a), IsOk());
  EXPECT_TRUE(ref_a.GetMaterializationFuture().IsKnownReady());
  TT_ASSERT_OK_AND_ASSIGN(xla::PjRtBuffer* const pjrt_buf_a,
                          ref_a.AwaitBuffer());
  ASSERT_THAT(pjrt_buf_a->GetReadyFuture().Await(), IsOk());

  // Unblock `stream_b` and verify its queued op completes cleanly.
  blocker.Fulfill();
  EXPECT_THAT(blocked_ref->AwaitBuffer(), IsOk());
}

TEST_F(MaterializeTest,
       FlushStreamForGraphReplayWaitOnlyStreamBlocksUntilEventFulfilled) {
  const auto [device_index, prev_stream] = GetCurrentDeviceStreamId();
  const c10::StreamId stream_a = NextStreamId(device_index);

  ManualEventGate gate(device_index, prev_stream);
  InsertStreamWait(device_index, stream_a, gate.snapshot);

  const StreamDirectExecutionBarrier barrier =
      PrepareStreamForDirectExecution(device_index, stream_a);
  EXPECT_TRUE(barrier.needs_worker_flush);
  EXPECT_THAT(barrier.wait_futures, testing::IsEmpty());

  absl::Notification flush_started;
  absl::Notification flush_done;
  absl::Status flush_status;
  bool saw_gate_fulfilled = false;
  torch_tpu::ThreadPool pool("mat_test", /*num_threads=*/1);
  const absl::Cleanup unblock_gate = [&gate] { gate.Fulfill(); };
  pool.Schedule([device_index, stream_a, &gate, &flush_started, &flush_done,
                 &flush_status, &saw_gate_fulfilled]() {
    flush_started.Notify();
    flush_status = FlushStreamForGraphReplay(device_index, stream_a);
    saw_gate_fulfilled = gate.fulfilled.load(std::memory_order_acquire);
    flush_done.Notify();
  });

  flush_started.WaitForNotification();
  EXPECT_FALSE(
      flush_done.WaitForNotificationWithTimeout(absl::Milliseconds(50)));

  gate.Fulfill();
  flush_done.WaitForNotification();
  EXPECT_TRUE(saw_gate_fulfilled);
  EXPECT_THAT(flush_status, IsOk());
}

TEST_F(MaterializeTest,
       FlushStreamForGraphReplayAwaitsDeferredDeviceToHostTransferSubmission) {
  const c10::DeviceIndex device_index = 0;
  const c10::StreamId stream_a = NextStreamId(device_index);

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef pending_buf,
                          DeviceBufferList::CreatePendingExecution(
                              Shape(Dimensions{1}, mlir::ElementType::F32),
                              device_index, stream_a));

  float dst = 0.0f;
  {
    const auto [prev_device, prev_stream] = GetCurrentDeviceStreamId();
    ExchangeCurrentStreamId(device_index, stream_a);
    const absl::Cleanup restore_stream = [prev_device, prev_stream] {
      ExchangeCurrentStreamId(prev_device, prev_stream);
    };
    ScheduleDeviceToHostTransfer(
        DeviceToHostTransfer::IntoBytes(pending_buf, &dst));
  }

  // `stream_a` has no `work_queue_` items (`needs_worker_flush == false`), so
  // `FlushStreamForGraphReplay` must block directly on `barrier.wait_futures`.
  const StreamDirectExecutionBarrier barrier =
      PrepareStreamForDirectExecution(device_index, stream_a);
  EXPECT_FALSE(barrier.needs_worker_flush);
  EXPECT_THAT(barrier.wait_futures, SizeIs(1));

  absl::Notification flush_started;
  absl::Notification flush_done;
  absl::Status flush_status;
  std::atomic<bool> materialized_set{false};
  bool saw_materialized_at_flush_return = false;
  torch_tpu::ThreadPool pool("mat_test", /*num_threads=*/1);
  absl::Cleanup fail_pending_buf = [&pending_buf] {
    pending_buf.device_buffer_list()->SetAsError(
        TT_ERROR(error::kCancelled) << "test aborted before materializing");
  };
  pool.Schedule([stream_a, &flush_started, &flush_done, &flush_status,
                 &materialized_set, &saw_materialized_at_flush_return]() {
    flush_started.Notify();
    flush_status = FlushStreamForGraphReplay(device_index, stream_a);
    saw_materialized_at_flush_return =
        materialized_set.load(std::memory_order_acquire);
    flush_done.Notify();
  });

  flush_started.WaitForNotification();
  EXPECT_FALSE(
      flush_done.WaitForNotificationWithTimeout(absl::Milliseconds(50)));

  TT_ASSERT_OK_AND_ASSIGN(xla::PjRtClient* const client,
                          PjrtBackend::GetInstance().GetClient());
  TT_ASSERT_OK_AND_ASSIGN(xla::PjRtDevice* const device,
                          PjrtBackend::GetInstance().GetDevice());
  TT_ASSERT_OK_AND_ASSIGN(xla::PjRtMemorySpace* const memory_space,
                          GetDefaultMemorySpace(device));
  const float src = 42.0f;
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> pjrt_buf,
      client->BufferFromHostBuffer(
          &src, xla::PrimitiveType::F32, /*dims=*/{1},
          /*byte_strides=*/std::nullopt,
          xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          nullptr, memory_space, /*device_layout=*/nullptr));
  std::vector<std::unique_ptr<xla::PjRtBuffer>> buffers;
  buffers.push_back(std::move(pjrt_buf));
  materialized_set.store(true, std::memory_order_release);
  ASSERT_THAT(
      pending_buf.device_buffer_list()->SetAsMaterialized(std::move(buffers)),
      IsOk());
  std::move(fail_pending_buf).Cancel();

  flush_done.WaitForNotification();
  EXPECT_TRUE(saw_materialized_at_flush_return);
  EXPECT_THAT(flush_status, IsOk());

  TT_ASSERT_OK_AND_ASSIGN(
      const EventSnapshot snapshot,
      MaterializeStream(device_index, stream_a,
                        MaterializationReason::kExplicitSync));
  ASSERT_THAT(snapshot.Synchronize(), IsOk());
  EXPECT_EQ(dst, 42.0f);
}

TEST_F(MaterializeTest, FlushStreamForGraphReplayUnknownStreamReturnsOk) {
  const auto [device_index, stream_a] = GetCurrentDeviceStreamId();
  const c10::StreamId unknown_stream = NextStreamId(device_index);
  EXPECT_THAT(FlushStreamForGraphReplay(device_index, unknown_stream), IsOk());

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef ref_a,
                          CreateIotaOp(/*record_on_stream=*/true, /*size=*/8));
  ASSERT_THAT(FlushStreamForGraphReplay(device_index, stream_a), IsOk());
  EXPECT_TRUE(ref_a.GetMaterializationFuture().IsKnownReady());
  EXPECT_THAT(FlushStreamForGraphReplay(device_index, stream_a), IsOk());
  ASSERT_THAT(ref_a.Synchronize(), IsOk());
}

TEST_F(MaterializeTest,
       FlushStreamForGraphReplayCompletesOnZeroByteDeviceToHostTransfer) {
  const auto [device_index, prev_stream] = GetCurrentDeviceStreamId();
  const c10::StreamId stream_a = NextStreamId(device_index);

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef zero_pending_buf,
                          DeviceBufferList::CreatePendingExecution(
                              Shape(Dimensions{0}, mlir::ElementType::F32),
                              device_index, stream_a));
  uint8_t dummy = 0;
  {
    ExchangeCurrentStreamId(device_index, stream_a);
    const absl::Cleanup restore_stream = [device_index, prev_stream] {
      ExchangeCurrentStreamId(device_index, prev_stream);
    };
    ScheduleDeviceToHostTransfer(
        DeviceToHostTransfer::IntoBytes(zero_pending_buf, &dummy));
  }

  // Zero-byte D2H is an immediate no-op and must settle `submission_future_`
  // so `FlushStreamForGraphReplay` returns promptly even while the source
  // buffer has not been materialized.
  const StreamDirectExecutionBarrier barrier =
      PrepareStreamForDirectExecution(device_index, stream_a);
  EXPECT_FALSE(barrier.needs_worker_flush);
  EXPECT_THAT(barrier.wait_futures, testing::IsEmpty());
  EXPECT_THAT(FlushStreamForGraphReplay(device_index, stream_a), IsOk());

  TT_ASSERT_OK_AND_ASSIGN(
      const EventSnapshot snapshot,
      MaterializeStream(device_index, stream_a,
                        MaterializationReason::kExplicitSync));
  EXPECT_THAT(snapshot.Synchronize(), IsOk());

  zero_pending_buf.device_buffer_list()->SetAsError(TT_ERROR(error::kCancelled)
                                                    << "test cleanup");
}

TEST_F(MaterializeTest,
       FlushStreamForGraphReplayRejectsAndInvalidatesActiveGraphCapture) {
  const DeviceStreamId capture_stream{
      .device_index = 0,
      .stream_id = NextStreamId(/*device_index=*/0),
  };
  ASSERT_TRUE(TryBeginActiveGraphCapture(capture_stream).has_value());
  const absl::Cleanup cleanup_capture = [capture_stream] {
    EndStreamGraphCapture(capture_stream.device_index,
                          capture_stream.stream_id);
    EndActiveGraphCapture();
  };

  EXPECT_THAT(FlushStreamForGraphReplay(capture_stream.device_index,
                                        capture_stream.stream_id),
              StatusIs(error::kFailedPrecondition));
  EXPECT_THAT(GetActiveGraphCaptureError(),
              StatusIs(error::kFailedPrecondition));
}

TEST_F(MaterializeTest, FlushStreamForGraphReplayRejectsFxGraphMode) {
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef ref_a,
                          CreateIotaOp(/*record_on_stream=*/true, /*size=*/8));
  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalCompileFxGraph);
  {
    const absl::Cleanup restore_mode = [prev_mode] { SetEagerMode(prev_mode); };
    EXPECT_THAT(FlushStreamForGraphReplay(device_index, stream_id),
                StatusIs(error::kFailedPrecondition));
    EXPECT_TRUE(ref_a.is_deferred());
  }
  ASSERT_THAT(FlushStreamForGraphReplay(device_index, stream_id), IsOk());
  EXPECT_TRUE(ref_a.GetMaterializationFuture().IsKnownReady());
  EXPECT_THAT(ref_a.Synchronize(), IsOk());
}

TEST_F(
    MaterializeTest,
    FlushStreamForGraphReplayAwaitsPostWaitDeferredOpAndAdvancesPastBlockedFlush) {
  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kDeferAndFuse);
  const absl::Cleanup restore_mode = [prev_mode] { SetEagerMode(prev_mode); };

  const auto [device_index, stream_a] = GetCurrentDeviceStreamId();
  const c10::StreamId stream_b = NextStreamId(device_index);

  ManualEventGate blocker(device_index, stream_a);
  std::optional<DeviceBufferRef> post_wait_ref;
  {
    ExchangeCurrentStreamId(device_index, stream_b);
    const absl::Cleanup restore_stream = [device_index, stream_a] {
      ExchangeCurrentStreamId(device_index, stream_a);
    };
    InsertStreamWait(device_index, stream_b, blocker.snapshot);
    TT_ASSERT_OK_AND_ASSIGN(
        post_wait_ref, CreateIotaOp(/*record_on_stream=*/true, /*size=*/8));
  }

  absl::Notification flush_b_started;
  absl::Notification flush_b_done;
  absl::Status flush_b_status;
  bool saw_blocker_fulfilled = false;
  bool saw_post_wait_ready = false;
  torch_tpu::ThreadPool pool("mat_test", /*num_threads=*/1);
  const absl::Cleanup unblock_blocker = [&blocker] { blocker.Fulfill(); };
  pool.Schedule([device_index, stream_b, &blocker, &post_wait_ref,
                 &flush_b_started, &flush_b_done, &flush_b_status,
                 &saw_blocker_fulfilled, &saw_post_wait_ready]() {
    flush_b_started.Notify();
    flush_b_status = FlushStreamForGraphReplay(device_index, stream_b);
    saw_blocker_fulfilled = blocker.fulfilled.load(std::memory_order_acquire);
    saw_post_wait_ready =
        post_wait_ref->GetMaterializationFuture().IsKnownReady();
    flush_b_done.Notify();
  });

  flush_b_started.WaitForNotification();
  EXPECT_FALSE(
      flush_b_done.WaitForNotificationWithTimeout(absl::Milliseconds(50)));

  // Flushing an unblocked stream completes promptly even while `stream_b`'s
  // flush barrier stays queued in `flush_tasks_`.
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef ref_a,
                          CreateIotaOp(/*record_on_stream=*/true, /*size=*/8));
  ASSERT_THAT(FlushStreamForGraphReplay(device_index, stream_a), IsOk());
  EXPECT_TRUE(ref_a.GetMaterializationFuture().IsKnownReady());
  EXPECT_THAT(ref_a.AwaitBuffer(), IsOk());

  // Unblocking `stream_b` lets its flush barrier finish only after
  // `post_wait_ref` has been submitted to PJRT.
  blocker.Fulfill();
  flush_b_done.WaitForNotification();
  EXPECT_TRUE(saw_blocker_fulfilled);
  EXPECT_TRUE(saw_post_wait_ready);
  EXPECT_THAT(flush_b_status, IsOk());
  EXPECT_TRUE(post_wait_ref->GetMaterializationFuture().IsKnownReady());
  EXPECT_THAT(post_wait_ref->AwaitBuffer(), IsOk());
}

TEST_F(MaterializeTest,
       FlushStreamForGraphReplayAwaitsAndIgnoresAsyncHostToDeviceFailure) {
  const auto [device_index, prev_stream] = GetCurrentDeviceStreamId();
  const c10::StreamId stream_a = NextStreamId(device_index);

  ManualEventGate gate(device_index, prev_stream);
  std::optional<DeviceBufferRef> ok_h2d_ref;
  std::optional<DeviceBufferRef> failed_h2d_ref;
  {
    ExchangeCurrentStreamId(device_index, stream_a);
    const absl::Cleanup restore_stream = [device_index, prev_stream] {
      ExchangeCurrentStreamId(device_index, prev_stream);
    };
    InsertStreamWait(device_index, stream_a, gate.snapshot);
    TT_ASSERT_OK_AND_ASSIGN(
        ok_h2d_ref,
        ScheduleHostToDeviceTransfer(HostToDeviceTransfer::FromZeroes(
            mlir::ElementType::F32, Dimensions{2})));
    // TODO: Replace this with a TorchTPU-controlled async H2D failure; it
    // currently relies on PJRT/libtpu rejecting `kCombineDimension` with
    // `InvalidArgument` rather than indexing `shape.dimensions()` out of
    // bounds.
    TT_ASSERT_OK_AND_ASSIGN(
        failed_h2d_ref,
        ScheduleHostToDeviceTransfer(
            HostToDeviceTransfer::FromBytesVectorWithLayout(
                std::vector<uint8_t>(4, 0), mlir::ElementType::F32,
                Dimensions{1},
                std::make_shared<const xla::Layout>(xla::Layout(
                    {0}, {xla::Tile({xla::Tile::kCombineDimension})})))));
  }
  EXPECT_TRUE(ok_h2d_ref->is_transferring());
  EXPECT_TRUE(failed_h2d_ref->is_transferring());
  EXPECT_THAT(
      PrepareStreamForDirectExecution(device_index, stream_a).wait_futures,
      SizeIs(2));

  absl::Notification flush_started;
  absl::Notification flush_done;
  absl::Status flush_status;
  bool saw_gate_fulfilled = false;
  bool saw_ok_h2d_ready = false;
  torch_tpu::ThreadPool pool("mat_test", /*num_threads=*/1);
  const absl::Cleanup unblock_gate = [&gate] { gate.Fulfill(); };
  pool.Schedule([device_index, stream_a, &gate, &ok_h2d_ref, &flush_started,
                 &flush_done, &flush_status, &saw_gate_fulfilled,
                 &saw_ok_h2d_ready]() {
    flush_started.Notify();
    flush_status = FlushStreamForGraphReplay(device_index, stream_a);
    saw_gate_fulfilled = gate.fulfilled.load(std::memory_order_acquire);
    saw_ok_h2d_ready = ok_h2d_ref->GetMaterializationFuture().IsKnownReady();
    flush_done.Notify();
  });

  flush_started.WaitForNotification();
  EXPECT_FALSE(
      flush_done.WaitForNotificationWithTimeout(absl::Milliseconds(50)));

  gate.Fulfill();
  flush_done.WaitForNotification();
  EXPECT_TRUE(saw_gate_fulfilled);
  EXPECT_TRUE(saw_ok_h2d_ready);
  // The enqueue barrier waits for readiness only; transfer errors surface via
  // stream futures (`MaterializeStream` / `Synchronize`) rather than
  // timing-dependently from `FlushStreamForGraphReplay`.
  EXPECT_THAT(flush_status, IsOk());
  EXPECT_TRUE(ok_h2d_ref->GetMaterializationFuture().IsKnownReady());
  EXPECT_THAT(ok_h2d_ref->AwaitBuffer(), IsOk());

  // Subsequent flushes also succeed while `MaterializeStream` surfaces the
  // async H2D transfer error.
  EXPECT_THAT(FlushStreamForGraphReplay(device_index, stream_a), IsOk());
  TT_ASSERT_OK_AND_ASSIGN(
      const EventSnapshot snapshot,
      MaterializeStream(device_index, stream_a,
                        MaterializationReason::kExplicitSync));
  EXPECT_THAT(snapshot.Synchronize(), StatusIs(error::kInvalidArgument));
}
TEST_F(MaterializeTest,
       MaterializeStreamSkipsStreamCheckForMaterializedInPlaceUpdatedBuffer) {
#ifdef NDEBUG
  GTEST_SKIP() << "The stream_id() consistency check in MaterializeStream() "
                  "only runs in debug builds (#ifndef NDEBUG).";
#endif
  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kDeferAndFuse);
  const absl::Cleanup restore_mode = [prev_mode] { SetEagerMode(prev_mode); };

  const c10::DeviceIndex device_index = GetCurrentDeviceStreamId().device_index;
  const c10::StreamId stream_a = NextStreamId(device_index);
  const c10::StreamId stream_b = NextStreamId(device_index);
  const c10::StreamId prev_stream =
      ExchangeCurrentStreamId(device_index, stream_a);
  const absl::Cleanup restore_stream = [device_index, prev_stream] {
    ExchangeCurrentStreamId(device_index, prev_stream);
  };

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef ref,
                          CreateIotaOp(/*record_on_stream=*/true, /*size=*/8));
  ASSERT_THAT(FlushStreamForGraphReplay(device_index, stream_a), IsOk());
  ASSERT_THAT(ref.AwaitBuffer(), IsOk());
  ASSERT_FALSE(ref.is_deferred());

  ref.RecordInPlaceWrite(xla::Future<void>(absl::OkStatus()), stream_b);
  EXPECT_EQ(ref.stream_id(), stream_b);

  TT_ASSERT_OK_AND_ASSIGN(
      const EventSnapshot snapshot,
      MaterializeStream(
          device_index, stream_a, MaterializationReason::kExplicitSync,
          GraphSplitMode::kSplitGraph, {ref.device_buffer_list()}));
  EXPECT_THAT(snapshot.Synchronize(), IsOk());
}

TEST_F(MaterializeTest,
       EventSnapshotIsolatesLastDeviceOutputFromCrossStreamInPlaceWrite) {
  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kDeferAndFuse);
  const absl::Cleanup restore_mode = [prev_mode] { SetEagerMode(prev_mode); };

  const c10::DeviceIndex device_index = GetCurrentDeviceStreamId().device_index;
  const c10::StreamId stream_a = NextStreamId(device_index);
  const c10::StreamId stream_b = NextStreamId(device_index);
  const c10::StreamId prev_stream =
      ExchangeCurrentStreamId(device_index, stream_a);
  const absl::Cleanup restore_stream = [device_index, prev_stream] {
    ExchangeCurrentStreamId(device_index, prev_stream);
  };

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef ref,
                          CreateIotaOp(/*record_on_stream=*/true, /*size=*/8));
  ASSERT_THAT(FlushStreamForGraphReplay(device_index, stream_a), IsOk());

  // Hold `stream_a` open with a pending future so `EventSnapshot::Record` does
  // not retire `last_device_output_` in `QueryLastDeviceOutput()`, exercising
  // `GetSnapshotDeviceReadyFuture` in `ProcessSnapshotRequest`.
  auto [gate_promise, gate_future] = xla::MakePromise<void>();
  bool gate_fulfilled = false;
  const absl::Cleanup cleanup_gate = [&]() {
    if (!gate_fulfilled) {
      gate_fulfilled = true;
      gate_promise.Set(absl::OkStatus());
    }
  };
  internal::MarkStreamActive(device_index, stream_a, std::move(gate_future));

  ref.RecordInPlaceWrite(
      xla::Future<void>(TT_ERROR(error::kInternal) << "stream_b write failed"),
      stream_b);
  TT_ASSERT_OK_AND_ASSIGN(
      const EventSnapshot snapshot,
      MaterializeStream(device_index, stream_a,
                        MaterializationReason::kExplicitSync,
                        GraphSplitMode::kSplitGraph));
  gate_fulfilled = true;
  gate_promise.Set(absl::OkStatus());
  EXPECT_THAT(snapshot.Synchronize(), IsOk());
}

TEST_F(MaterializeTest,
       SnapshotDeviceReadyFutureRespectsUnderlyingPjRtBufferAndDeletion) {
  TT_ASSERT_OK_AND_ASSIGN(const std::shared_ptr<xla::PjRtClient> client,
                          PjrtBackend::GetInstance().GetSharedClient());
  TT_ASSERT_OK_AND_ASSIGN(xla::PjRtDevice* const device,
                          PjrtBackend::GetInstance().GetDevice());
  TT_ASSERT_OK_AND_ASSIGN(xla::PjRtMemorySpace* const memory_space,
                          device->default_memory_space());
  const xla::Shape xla_shape = xla::ShapeUtil::MakeShape(xla::F32, {4});
  const c10::StreamId stream_a = NextStreamId(/*device_index=*/0);
  const c10::StreamId stream_b = NextStreamId(/*device_index=*/0);

  // `RecordInPlaceWrite(OkStatus)` must not bypass an underlying PJRT buffer
  // ready error synchronously.
  TT_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtBuffer> sync_err_buf,
                          client->CreateErrorBuffer(TT_ERROR(error::kInternal)
                                                        << "original op failed",
                                                    xla_shape, memory_space));
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef sync_err_ref,
      DeviceBufferList::CreateMaterialized(std::move(sync_err_buf)));
  sync_err_ref.RecordInPlaceWrite(xla::Future<void>(absl::OkStatus()),
                                  stream_b);
  EXPECT_THAT(
      internal::GetSnapshotDeviceReadyFuture(sync_err_ref).Await(),
      StatusIs(error::kInternal,
               testing::AllOf(testing::HasSubstr("buffer failed to execute"),
                              testing::HasSubstr("original op failed"))));

  // A buffer deleted after a failing cross-stream `RecordInPlaceWrite()` is
  // treated as complete on device (matching `QueryLastDeviceOutput()`).
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> deleted_err_buf,
      client->CreateErrorBuffer(TT_ERROR(error::kInternal) << "donated buffer",
                                xla_shape, memory_space));
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef deleted_ref,
      DeviceBufferList::CreateMaterialized(std::move(deleted_err_buf)));
  deleted_ref.RecordInPlaceWrite(
      xla::Future<void>(TT_ERROR(error::kInternal) << "stream_b write failed"),
      stream_b);
  TT_ASSERT_OK_AND_ASSIGN(xla::PjRtBuffer* const deleted_pjrt_buf,
                          deleted_ref.AwaitBuffer());
  deleted_pjrt_buf->Delete();
  EXPECT_THAT(internal::GetSnapshotDeviceReadyFuture(deleted_ref).Await(),
              IsOk());

  // Async `GetMaterializationFuture()` path must wait for materialization and
  // query the underlying `PjRtBuffer::GetReadyFuture()`, without being masked
  // by `RecordInPlaceWrite(OkStatus)`.
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef async_ref,
                          DeviceBufferList::CreatePendingExecution(
                              Shape(Dimensions({4}), mlir::ElementType::F32),
                              /*device_index=*/0, stream_a));
  const xla::Future<void> async_snapshot_ready =
      internal::GetSnapshotDeviceReadyFuture(async_ref);
  EXPECT_FALSE(async_snapshot_ready.IsKnownReady());

  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> async_err_buf,
      client->CreateErrorBuffer(
          TT_ERROR(error::kInternal) << "async original failed", xla_shape,
          memory_space));
  std::vector<absl_nonnull std::unique_ptr<xla::PjRtBuffer>> async_buffers;
  async_buffers.push_back(std::move(async_err_buf));
  ASSERT_THAT(async_ref.device_buffer_list()->SetAsMaterialized(
                  std::move(async_buffers)),
              IsOk());
  EXPECT_THAT(
      async_snapshot_ready.Await(),
      StatusIs(error::kInternal,
               testing::AllOf(testing::HasSubstr("buffer failed to execute"),
                              testing::HasSubstr("async original failed"))));

  // Async materialization error on `GetMaterializationFuture()` also
  // propagates.
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef async_mat_err_ref,
                          DeviceBufferList::CreatePendingExecution(
                              Shape(Dimensions({4}), mlir::ElementType::F32),
                              /*device_index=*/0, stream_a));
  const xla::Future<void> async_mat_err_ready =
      internal::GetSnapshotDeviceReadyFuture(async_mat_err_ref);
  async_mat_err_ref.device_buffer_list()->SetAsError(
      TT_ERROR(error::kInternal) << "async materialize failed");
  EXPECT_THAT(async_mat_err_ready.Await(),
              StatusIs(error::kInternal,
                       testing::HasSubstr("async materialize failed")));
}
}  // namespace
}  // namespace torch_tpu
