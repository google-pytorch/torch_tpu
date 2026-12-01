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

#include "csrc/eager/events_queue.h"

#include <memory>
#include <optional>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <variant>
#include <vector>

#include "absl/cleanup/cleanup.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "c10/core/Device.h"
#include "c10/core/Stream.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/compilation.h"
#include "csrc/common/compilation_spec.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/macro_utils.h"
#include "csrc/common/shape.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/eager/current_stream.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/device_buffer_utils.h"
#include "csrc/eager/eager_mode.h"
#include "csrc/eager/execution_task.h"
#include "csrc/eager/materialize.h"
#include "csrc/eager/split_traversal.h"
#include "csrc/eager/structured_log_buffer.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/eager/tpu_hooks.h"
#include "csrc/eager/traversal.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/python_context.h"
#include "csrc/pjrt/pjrt_state.h"
#include "csrc/pjrt/pjrt_transfer.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "torch/headeronly/core/DeviceType.h"
#include "xla/future.h"
#include "xla/tsl/platform/env.h"

namespace torch_tpu {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;

class EventsQueueTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    const std::string device_type = "tpu";
    PjrtBackend::GetInstance().SetPjRtInitializationOptions(
        {.device_type = device_type});
    RegisterTpuAllocator();
  }
};

// A dummy MLIR op builder for testing purposes.
absl::StatusOr<DynamicMlirOpResults> DummyBuilder(
    mlir::MlirBuilder& builder, absl::Span<mlir::MlirOp> inputs) {
  return DynamicMlirOpResults{};
}

TEST_F(EventsQueueTest, GetsLiveDeferredBuffers) {
  ClearAllStreams();
  ScopedPythonContextCapturer capturer(OpName::kEmpty);
  Shape shape(Dimensions{8}, mlir::ElementType::F32);

  // Record creation of two new DataPtrs, one for buffer "a" and one for "b".
  TT_ASSERT_OK_AND_ASSIGN(auto refs_a, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto ref_a = refs_a[0];
  ASSERT_THAT(RecordDeferredOpCreated(ref_a.device_buffer_list()), IsOk());
  ref_a.device_buffer_list()->IncrementLiveDataPtrs(ref_a.index());

  TT_ASSERT_OK_AND_ASSIGN(auto refs_b, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto ref_b = refs_b[0];
  ASSERT_THAT(RecordDeferredOpCreated(ref_b.device_buffer_list()), IsOk());
  ref_b.device_buffer_list()->IncrementLiveDataPtrs(ref_b.index());

  // Both a and b are live and unsynced and will be materialized on the next
  // stream materialization or device materialization.
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();
  ASSERT_TRUE(InsertGraphBreak(device_index, stream_id, {},
                               MaterializationReason::kUnknown,
                               GraphSplitMode::kSplitGraph)
                  .ok());
  auto ready_work = GetReadyWork(device_index, stream_id);

  ASSERT_EQ(ready_work.ready_work_items.size(), 1);
  ASSERT_TRUE(
      std::holds_alternative<EagerExecution>(ready_work.ready_work_items[0]));
  const auto& eager_execution =
      std::get<EagerExecution>(ready_work.ready_work_items[0]);
  EXPECT_THAT(eager_execution.must_execute,
              testing::ElementsAre(ref_a.device_buffer_list(),
                                   ref_b.device_buffer_list()));
}

TEST_F(EventsQueueTest, IgnoresPlaceholderBuffers) {
  ClearAllStreams();
  ScopedPythonContextCapturer capturer(OpName::kEmpty);
  Shape shape(Dimensions{8}, mlir::ElementType::F32);

  // Create a placeholder and record its DataPtr creation.
  TT_ASSERT_OK_AND_ASSIGN(auto ref, DeviceBufferList::CreatePlaceholder(
                                        shape.dimensions(), shape.dtype()));
  ref.device_buffer_list()->IncrementLiveDataPtrs(ref.index());

  // The placeholder does not need to be synced.
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();
  ASSERT_TRUE(InsertGraphBreak(device_index, stream_id, {},
                               MaterializationReason::kUnknown,
                               GraphSplitMode::kSplitGraph)
                  .ok());
  auto ready_work = GetReadyWork(device_index, stream_id);
  EXPECT_TRUE(ready_work.ready_work_items.empty());
}

TEST_F(EventsQueueTest, IgnoresEmptyBuffers) {
  ClearAllStreams();
  ScopedPythonContextCapturer capturer(OpName::kEmpty);
  Shape shape(Dimensions{8}, mlir::ElementType::F32);

  // Create an empty buffer and record its DataPtr creation.
  TT_ASSERT_OK_AND_ASSIGN(
      auto ref, CreateEmptyDeviceBufferRef(shape.dimensions(), shape.dtype()));
  ref.device_buffer_list()->IncrementLiveDataPtrs(ref.index());

  // The empty buffer does not need to be synced.
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();
  ASSERT_TRUE(InsertGraphBreak(device_index, stream_id, {},
                               MaterializationReason::kUnknown,
                               GraphSplitMode::kSplitGraph)
                  .ok());
  auto ready_work = GetReadyWork(device_index, stream_id);

  EXPECT_TRUE(ready_work.ready_work_items.empty());
}

TEST_F(EventsQueueTest, IgnoresAlreadyMaterializedBuffers) {
  ClearAllStreams();
  ScopedPythonContextCapturer capturer(OpName::kEmpty);

  // Create a fully-materialized buffer (filled with zeros) and record its
  // DataPtr creation.
  TT_ASSERT_OK_AND_ASSIGN(
      auto ref,
      HostToDeviceTransfer::FromZeroes(mlir::ElementType::UI8, {1}).Run());
  ASSERT_TRUE(ref.Synchronize().ok()) << ref.Synchronize();
  ref.device_buffer_list()->IncrementLiveDataPtrs(ref.index());

  // The placeholder does not need to be synced.
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();
  ASSERT_TRUE(InsertGraphBreak(device_index, stream_id, {},
                               MaterializationReason::kUnknown,
                               GraphSplitMode::kSplitGraph)
                  .ok());
  auto ready_work = GetReadyWork(device_index, stream_id);

  EXPECT_TRUE(ready_work.ready_work_items.empty());
}

TEST_F(EventsQueueTest, ClearsBuffersAfterMaterialization) {
  ClearAllStreams();
  ScopedPythonContextCapturer capturer(OpName::kEmpty);
  Shape shape(Dimensions{1}, mlir::ElementType::UI8);

  TT_ASSERT_OK_AND_ASSIGN(
      auto input_ref,
      HostToDeviceTransfer::FromZeroes(mlir::ElementType::UI8, {1}).Run());
  ASSERT_TRUE(input_ref.Synchronize().ok()) << input_ref.Synchronize();
  input_ref.device_buffer_list()->IncrementLiveDataPtrs(input_ref.index());

  // Record creation a deferred buffer (with a real op builder).
  auto op_builder = [](mlir::MlirBuilder& builder,
                       absl::Span<mlir::MlirOp> inputs)
      -> absl::StatusOr<DynamicMlirOpResults> {
    return DynamicMlirOpResults{inputs[0]};
  };

  TT_ASSERT_OK_AND_ASSIGN(auto refs,
                          DeviceBufferList::CreateDeferred(
                              OpName::kAdd, std::move(op_builder), {input_ref},
                              OpParamCacheKeys::Empty(), {shape}));
  auto ref = refs[0];
  ASSERT_TRUE(ref.is_deferred());
  ASSERT_THAT(RecordDeferredOpCreated(ref.device_buffer_list()), IsOk());

  // The deferred buffer needs to be synced.
  // Materialize the buffer and wait for it to finish.
  auto materialization_status =
      Materialize(ref, MaterializationReason::kExplicitSync);
  ASSERT_TRUE(materialization_status.ok());
  auto await_status = ref.AwaitBuffer();
  ASSERT_TRUE(await_status.ok());
  ASSERT_TRUE(ref.is_materialized());

  // We don't need to sync the buffer anymore.
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();
  ASSERT_TRUE(InsertGraphBreak(device_index, stream_id, {},
                               MaterializationReason::kUnknown,
                               GraphSplitMode::kSplitGraph)
                  .ok());
  auto ready_work = GetReadyWork(device_index, stream_id);

  EXPECT_TRUE(ready_work.ready_work_items.empty());
}

TEST_F(EventsQueueTest, StopsTrackingAfterClearEventsQueue) {
  ClearAllStreams();
  ScopedPythonContextCapturer capturer(OpName::kEmpty);
  Shape shape(Dimensions{8}, mlir::ElementType::F32);
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();

  // Record creation of a deferred buffer.
  TT_ASSERT_OK_AND_ASSIGN(auto refs, DeviceBufferList::CreateDeferred(
                                         OpName::kAdd, DummyBuilder, {},
                                         OpParamCacheKeys::Empty(), {shape}));
  auto ref = refs[0];
  ref.device_buffer_list()->IncrementLiveDataPtrs(ref.index());

  // Clear the events queue.
  ClearAllStreams();

  // The buffer is no longer tracked.
  ASSERT_TRUE(InsertGraphBreak(device_index, stream_id, {},
                               MaterializationReason::kUnknown,
                               GraphSplitMode::kSplitGraph)
                  .ok());
  auto ready_work1 = GetReadyWork(device_index, stream_id);

  EXPECT_TRUE(ready_work1.ready_work_items.empty());

  // Create a second data pointer to the same buffer.
  ref.device_buffer_list()->IncrementLiveDataPtrs(ref.index());

  ASSERT_TRUE(InsertGraphBreak(device_index, stream_id, {},
                               MaterializationReason::kUnknown,
                               GraphSplitMode::kSplitGraph)
                  .ok());
  // The buffer is live, but the DeferredOp was cleared and so does not need
  // to be materialized.
  auto ready_work2 = GetReadyWork(device_index, stream_id);
  EXPECT_TRUE(ready_work2.ready_work_items.empty());
}

TEST_F(EventsQueueTest, DeadCodeEliminated) {
  ClearAllStreams();
  ScopedPythonContextCapturer capturer(OpName::kEmpty);
  Shape shape(Dimensions{8}, mlir::ElementType::F32);

  // Add three deferred ops to the queue, but drop all references to them.
  {
    TT_ASSERT_OK_AND_ASSIGN(
        auto refs_a,
        DeviceBufferList::CreateDeferred(OpName::kAdd, DummyBuilder, {},
                                         OpParamCacheKeys::Empty(), {shape}));
    auto list_a = refs_a[0].device_buffer_list();
    ASSERT_THAT(RecordDeferredOpCreated(list_a), IsOk());

    TT_ASSERT_OK_AND_ASSIGN(
        auto refs_b,
        DeviceBufferList::CreateDeferred(OpName::kAdd, DummyBuilder, {},
                                         OpParamCacheKeys::Empty(), {shape}));
    auto list_b = refs_b[0].device_buffer_list();
    ASSERT_THAT(RecordDeferredOpCreated(list_b), IsOk());

    TT_ASSERT_OK_AND_ASSIGN(
        auto refs_c,
        DeviceBufferList::CreateDeferred(OpName::kAdd, DummyBuilder, {},
                                         OpParamCacheKeys::Empty(), {shape}));
    auto list_c = refs_c[0].device_buffer_list();
    ASSERT_THAT(RecordDeferredOpCreated(list_c), IsOk());
  }

  // Create a fourth, non-dead node and request a traversal plan for it.
  TT_ASSERT_OK_AND_ASSIGN(auto refs_d, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto ref_d = refs_d[0];
  auto list_d = ref_d.device_buffer_list();
  ASSERT_THAT(RecordDeferredOpCreated(list_d), IsOk());

  const auto device_index = list_d->device_index();
  const auto stream_id = list_d->stream_id();
  ASSERT_TRUE(InsertGraphBreak(device_index, stream_id, {list_d},
                               MaterializationReason::kUnknown,
                               GraphSplitMode::kSplitGraph)
                  .ok());
  auto ready_work = GetReadyWork(device_index, stream_id);

  ASSERT_EQ(ready_work.ready_work_items.size(), 1);
  ASSERT_TRUE(
      std::holds_alternative<EagerExecution>(ready_work.ready_work_items[0]));
  const auto& eager_execution =
      std::get<EagerExecution>(ready_work.ready_work_items[0]);
  // The dead ops should be stripped.
  EXPECT_THAT(eager_execution.must_execute, testing::ElementsAre(list_d));
}

TEST_F(EventsQueueTest, DeadSideEffectsRetained) {
  ClearAllStreams();
  ScopedPythonContextCapturer capturer(OpName::kEmpty);
  Shape shape(Dimensions{8}, mlir::ElementType::F32);

  // Add three deferred ops to the queue, but drop all references to them.
  // Create a dependency chain of a -> b -> c, where c is a side-effect op.
  const DeviceBufferList* dead_a_ptr = nullptr;
  const DeviceBufferList* dead_b_ptr = nullptr;
  const DeviceBufferList* dead_c_ptr = nullptr;
  {
    TT_ASSERT_OK_AND_ASSIGN(
        auto refs_a,
        DeviceBufferList::CreateDeferred(OpName::kAdd, DummyBuilder, {},
                                         OpParamCacheKeys::Empty(), {shape}));
    auto ref_a = refs_a[0];
    auto list_a = refs_a[0].device_buffer_list();
    ASSERT_THAT(RecordDeferredOpCreated(list_a), IsOk());
    dead_a_ptr = list_a.get();

    TT_ASSERT_OK_AND_ASSIGN(
        auto refs_b,
        DeviceBufferList::CreateDeferred(OpName::kAdd, DummyBuilder, {ref_a},
                                         OpParamCacheKeys::Empty(), {shape}));
    auto ref_b = refs_b[0];
    auto list_b = refs_b[0].device_buffer_list();
    ASSERT_THAT(RecordDeferredOpCreated(list_b), IsOk());
    dead_b_ptr = list_b.get();

    TT_ASSERT_OK_AND_ASSIGN(
        auto refs_c, DeviceBufferList::CreateDeferred(
                         OpName::kDistributedAllReduce, DummyBuilder, {ref_b},
                         OpParamCacheKeys::Empty(), {shape}));
    auto list_c = refs_c[0].device_buffer_list();
    ASSERT_THAT(RecordDeferredOpCreated(list_c), IsOk());
    dead_c_ptr = list_c.get();
  }

  // Create a fourth, non-dead node and request a snapshot for it.
  TT_ASSERT_OK_AND_ASSIGN(auto refs_d, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto ref_d = refs_d[0];
  auto list_d = ref_d.device_buffer_list();
  ASSERT_THAT(RecordDeferredOpCreated(list_d), IsOk());

  const auto device_index = list_d->device_index();
  const auto stream_id = list_d->stream_id();
  ASSERT_TRUE(InsertGraphBreak(device_index, stream_id, {list_d},
                               MaterializationReason::kUnknown,
                               GraphSplitMode::kSplitGraph)
                  .ok());
  auto ready_work = GetReadyWork(device_index, stream_id);
  ASSERT_EQ(ready_work.ready_work_items.size(), 1);
  ASSERT_TRUE(
      std::holds_alternative<EagerExecution>(ready_work.ready_work_items[0]));
  const auto& eager_execution =
      std::get<EagerExecution>(ready_work.ready_work_items[0]);

  // We must still execute the dead ops.
  ASSERT_EQ(eager_execution.must_execute.size(), 4);
  EXPECT_EQ(eager_execution.must_execute[0].get(), dead_a_ptr);
  EXPECT_EQ(eager_execution.must_execute[1].get(), dead_b_ptr);
  EXPECT_EQ(eager_execution.must_execute[2].get(), dead_c_ptr);
  EXPECT_EQ(eager_execution.must_execute[3], list_d);
}

TEST_F(EventsQueueTest, MaterializationIgnoresUnusedEmptyOps) {
  ClearAllStreams();
  ScopedPythonContextCapturer capturer(OpName::kEmpty);
  Shape shape(Dimensions{8}, mlir::ElementType::F32);

  // Create a deferred, empty tensor.
  TT_ASSERT_OK_AND_ASSIGN(auto empty_refs, DeviceBufferList::CreateDeferred(
                                               OpName::kEmpty, DummyBuilder, {},
                                               OpParamCacheKeys::Empty(),
                                               /*output_shapes=*/{shape}));
  auto empty_ref = empty_refs[0];
  auto empty_list = empty_ref.device_buffer_list();
  ASSERT_THAT(RecordDeferredOpCreated(empty_list), IsOk());
  empty_list->IncrementLiveDataPtrs(empty_ref.index());

  // Create a non-empty deferred tensor that does not rely on the empty tensor.
  TT_ASSERT_OK_AND_ASSIGN(
      auto non_empty_refs,
      DeviceBufferList::CreateDeferred(OpName::kAdd, DummyBuilder, {},
                                       OpParamCacheKeys::Empty(), {shape}));
  auto non_empty_ref = non_empty_refs[0];
  auto non_empty_list = non_empty_ref.device_buffer_list();
  ASSERT_THAT(RecordDeferredOpCreated(non_empty_list), IsOk());
  non_empty_list->IncrementLiveDataPtrs(non_empty_ref.index());

  const auto device_index = non_empty_list->device_index();
  const auto stream_id = non_empty_list->stream_id();
  ASSERT_TRUE(InsertGraphBreak(device_index, stream_id, {non_empty_list},
                               MaterializationReason::kUnknown,
                               GraphSplitMode::kSplitGraph)
                  .ok());
  auto ready_work = GetReadyWork(device_index, stream_id);
  ASSERT_EQ(ready_work.ready_work_items.size(), 1);
  ASSERT_TRUE(
      std::holds_alternative<EagerExecution>(ready_work.ready_work_items[0]));
  const auto& eager_execution =
      std::get<EagerExecution>(ready_work.ready_work_items[0]);
  EXPECT_THAT(eager_execution.must_execute,
              testing::ElementsAre(non_empty_list));
}

TEST_F(EventsQueueTest, PrepareDeviceTraversals) {
  ClearAllStreams();
  ScopedPythonContextCapturer capturer(OpName::kEmpty);
  Shape shape(Dimensions{8}, mlir::ElementType::F32);

  const auto device_index = GetCurrentDeviceIndex();

  // Put three deferred ops in the queue;
  // a -> b are on device 0, with b having a live DataPtr.
  // c is on device 1.
  TT_ASSERT_OK_AND_ASSIGN(auto refs_a, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto ref_a = refs_a[0];
  auto list_a = ref_a.device_buffer_list();
  ASSERT_THAT(RecordDeferredOpCreated(list_a), IsOk());

  TT_ASSERT_OK_AND_ASSIGN(auto refs_b, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {ref_a},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto ref_b = refs_b[0];
  auto list_b = ref_b.device_buffer_list();
  ASSERT_THAT(RecordDeferredOpCreated(list_b), IsOk());
  list_b->IncrementLiveDataPtrs(ref_b.index());

  ExchangeCurrentDeviceIndex(device_index + 1);

  TT_ASSERT_OK_AND_ASSIGN(auto refs_c, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto ref_c = refs_c[0];
  auto list_c = ref_c.device_buffer_list();
  ASSERT_THAT(RecordDeferredOpCreated(list_c), IsOk());
  list_c->IncrementLiveDataPtrs(ref_c.index());

  ExchangeCurrentDeviceIndex(device_index);

  // Ask for a plan to materialize the device for a and b (but not c).
  auto pending_stream_snapshots = RecordDeviceSnapshots(device_index);
  ASSERT_EQ(pending_stream_snapshots.size(), 1);

  auto ready_work =
      GetReadyWork(device_index, pending_stream_snapshots[0].stream_id());
  ASSERT_EQ(ready_work.ready_work_items.size(), 2);
  ASSERT_TRUE(
      std::holds_alternative<EagerExecution>(ready_work.ready_work_items[0]));
  const auto& eager_execution =
      std::get<EagerExecution>(ready_work.ready_work_items[0]);
  // The execution will contain a and b but not c, as it is on a different
  // device.
  EXPECT_THAT(eager_execution.must_execute,
              testing::ElementsAre(list_a, list_b));
  // There will be a snapshot request for the stream after the eager execution.
  EXPECT_TRUE(
      std::holds_alternative<SnapshotRequest>(ready_work.ready_work_items[1]));
}

TEST_F(EventsQueueTest, PrepareStreamTraversals) {
  ClearAllStreams();
  ScopedPythonContextCapturer capturer(OpName::kEmpty);
  Shape shape(Dimensions{8}, mlir::ElementType::F32);

  const auto device_index = GetCurrentDeviceIndex();

  // Put three deferred ops in the queue;
  // a -> b are on the default stream, with b having a live DataPtr.
  // c is on a non-default stream.
  TT_ASSERT_OK_AND_ASSIGN(auto refs_a, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto ref_a = refs_a[0];
  auto list_a = ref_a.device_buffer_list();
  ASSERT_THAT(RecordDeferredOpCreated(list_a), IsOk());

  TT_ASSERT_OK_AND_ASSIGN(auto refs_b, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {ref_a},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto ref_b = refs_b[0];
  auto list_b = ref_b.device_buffer_list();
  ASSERT_THAT(RecordDeferredOpCreated(list_b), IsOk());
  list_b->IncrementLiveDataPtrs(ref_b.index());

  const auto non_default_stream_id = NextStreamId(device_index);
  const auto default_stream_id =
      ExchangeCurrentStreamId(device_index, non_default_stream_id);

  TT_ASSERT_OK_AND_ASSIGN(auto refs_c, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto ref_c = refs_c[0];
  auto list_c = ref_c.device_buffer_list();
  ASSERT_THAT(RecordDeferredOpCreated(list_c), IsOk());
  list_c->IncrementLiveDataPtrs(ref_c.index());

  ExchangeCurrentStreamId(device_index, default_stream_id);

  // Ask for a plan to materialize the stream for a and b (but not c).
  (void)EventSnapshot::Record(device_index, default_stream_id, {});
  auto ready_work = GetReadyWork(device_index, default_stream_id);
  ASSERT_EQ(ready_work.ready_work_items.size(), 2);
  ASSERT_TRUE(
      std::holds_alternative<EagerExecution>(ready_work.ready_work_items[0]));
  const auto& eager_execution =
      std::get<EagerExecution>(ready_work.ready_work_items[0]);

  // c is not included as it is on a different stream.
  EXPECT_THAT(eager_execution.must_execute,
              testing::ElementsAre(list_a, list_b));
  // There will be a snapshot request for the stream after the eager execution.
  EXPECT_TRUE(
      std::holds_alternative<SnapshotRequest>(ready_work.ready_work_items[1]));
}

TEST_F(EventsQueueTest, StreamsMaterializeSeparately) {
  ClearAllStreams();
  ScopedPythonContextCapturer capturer(OpName::kEmpty);
  Shape shape(Dimensions{8}, mlir::ElementType::F32);

  const auto device_index = GetCurrentDeviceIndex();

  // Put three deferred ops in the queue;
  // a -> b are on the default stream, with b having a live DataPtr.
  // c is on a non-default stream.
  TT_ASSERT_OK_AND_ASSIGN(auto refs_a, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto ref_a = refs_a[0];
  auto list_a = ref_a.device_buffer_list();
  ASSERT_THAT(RecordDeferredOpCreated(list_a), IsOk());

  TT_ASSERT_OK_AND_ASSIGN(auto refs_b, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {ref_a},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto ref_b = refs_b[0];
  auto list_b = ref_b.device_buffer_list();
  ASSERT_THAT(RecordDeferredOpCreated(list_b), IsOk());
  list_b->IncrementLiveDataPtrs(ref_b.index());

  const auto non_default_stream_id = NextStreamId(device_index);
  const auto default_stream_id =
      ExchangeCurrentStreamId(device_index, non_default_stream_id);

  TT_ASSERT_OK_AND_ASSIGN(auto refs_c, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto ref_c = refs_c[0];
  auto list_c = ref_c.device_buffer_list();
  ASSERT_THAT(RecordDeferredOpCreated(list_c), IsOk());
  list_c->IncrementLiveDataPtrs(ref_c.index());

  ExchangeCurrentStreamId(device_index, default_stream_id);

  // Ask for a plan to materialize the stream for c (but not a or b)
  ASSERT_TRUE(InsertGraphBreak(device_index, non_default_stream_id, {},
                               MaterializationReason::kUnknown,
                               GraphSplitMode::kSplitGraph)
                  .ok());
  auto ready_work = GetReadyWork(device_index, non_default_stream_id);
  ASSERT_EQ(ready_work.ready_work_items.size(), 1);
  ASSERT_TRUE(
      std::holds_alternative<EagerExecution>(ready_work.ready_work_items[0]));
  const auto& eager_execution =
      std::get<EagerExecution>(ready_work.ready_work_items[0]);

  // Only c is included as it is on a different stream from a and b.
  EXPECT_THAT(eager_execution.must_execute, testing::ElementsAre(list_c));
}

TEST_F(EventsQueueTest, RetainsFailedCompletedFutures) {
  ClearAllStreams();
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();

  xla::Future<void> failed_future(TT_ERROR(error::kInvalidArgument)
                                  << "Fake error");
  ASSERT_TRUE(failed_future.IsReady());

  ASSERT_THAT(internal::MarkStreamActive(device_index, stream_id,
                                         std::move(failed_future)),
              IsOk());

  (void)EventSnapshot::Record(device_index, stream_id);
  auto ready_work = GetReadyWork(device_index, stream_id);
  ASSERT_EQ(ready_work.ready_work_items.size(), 1);
  ASSERT_TRUE(
      std::holds_alternative<SnapshotRequest>(ready_work.ready_work_items[0]));
  const auto& snapshot_request =
      std::get<SnapshotRequest>(ready_work.ready_work_items[0]);
  ASSERT_EQ(snapshot_request.futures.size(), 1);

  auto status = snapshot_request.futures[0].Await();
  EXPECT_EQ(status.code(), error::kInvalidArgument);
}

TEST_F(EventsQueueTest, PrunesSuccessfulCompletedFutures) {
  ClearAllStreams();
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();

  xla::Future<void> ok_future(absl::OkStatus());
  ASSERT_TRUE(ok_future.IsReady());

  ASSERT_THAT(
      internal::MarkStreamActive(device_index, stream_id, std::move(ok_future)),
      IsOk());

  (void)EventSnapshot::Record(device_index, stream_id);
  auto ready_work = GetReadyWork(device_index, stream_id);
  ASSERT_EQ(ready_work.ready_work_items.size(), 1);
  ASSERT_TRUE(
      std::holds_alternative<SnapshotRequest>(ready_work.ready_work_items[0]));
  const auto& snapshot_request =
      std::get<SnapshotRequest>(ready_work.ready_work_items[0]);
  EXPECT_TRUE(snapshot_request.futures.empty());
}

TEST_F(EventsQueueTest, StreamMustMaterializeEmptyTensors) {
  ClearAllStreams();
  ScopedPythonContextCapturer capturer(OpName::kEmpty);
  Shape shape(Dimensions{8}, mlir::ElementType::F32);

  // Create a tensor simulating a torch.empty() call.
  TT_ASSERT_OK_AND_ASSIGN(
      auto empty_refs,
      DeviceBufferList::CreateDeferred(OpName::kEmptyMemoryFormat, DummyBuilder,
                                       {}, OpParamCacheKeys::Empty(), {shape}));
  auto empty_ref = empty_refs[0];
  auto empty_list = empty_ref.device_buffer_list();
  ASSERT_THAT(RecordDeferredOpCreated(empty_list), IsOk());
  empty_list->IncrementLiveDataPtrs(empty_ref.index());
  const auto device_index = empty_list->device_index();
  const auto stream_id = empty_list->stream_id();

  // A normal stream materialization does not materialize the empty tensor.
  ASSERT_TRUE(InsertGraphBreak(device_index, stream_id, {},
                               MaterializationReason::kUnknown,
                               GraphSplitMode::kSplitGraph)
                  .ok());
  auto ready_work = GetReadyWork(device_index, stream_id);

  EXPECT_TRUE(ready_work.ready_work_items.empty());

  // A stream materialization that must materialize the empty tensor does so.
  (void)EventSnapshot::Record(device_index, stream_id, {empty_list});
  ready_work = GetReadyWork(device_index, stream_id);
  ASSERT_EQ(ready_work.ready_work_items.size(), 2);
  ASSERT_TRUE(
      std::holds_alternative<EagerExecution>(ready_work.ready_work_items[0]));
  const auto& eager_execution =
      std::get<EagerExecution>(ready_work.ready_work_items[0]);
  // Constant ops are listed only in must_materialize, but not must_execute.
  EXPECT_EQ(eager_execution.must_execute.size(), 0);
  EXPECT_THAT(eager_execution.must_materialize,
              testing::ElementsAre(empty_list));
  EXPECT_TRUE(
      std::holds_alternative<SnapshotRequest>(ready_work.ready_work_items[1]));
}

TEST_F(EventsQueueTest, DeviceMustMaterializeEmptyTensors) {
  ClearAllStreams();
  ScopedPythonContextCapturer capturer(OpName::kEmpty);
  Shape shape(Dimensions{8}, mlir::ElementType::F32);

  // Create a tensor simulating a torch.empty() call.
  TT_ASSERT_OK_AND_ASSIGN(
      auto empty_refs,
      DeviceBufferList::CreateDeferred(OpName::kEmptyMemoryFormat, DummyBuilder,
                                       {}, OpParamCacheKeys::Empty(), {shape}));
  auto empty_ref = empty_refs[0];
  auto empty_list = empty_ref.device_buffer_list();
  ASSERT_THAT(RecordDeferredOpCreated(empty_list), IsOk());
  empty_list->IncrementLiveDataPtrs(empty_ref.index());
  const auto device_index = empty_list->device_index();
  const auto stream_id = empty_list->stream_id();

  // A normal device materialization does not materialize the empty tensor.
  RecordDeviceSnapshots(device_index);
  auto ready_work = GetReadyWork(device_index, stream_id);
  ASSERT_EQ(ready_work.ready_work_items.size(), 1);
  EXPECT_TRUE(
      std::holds_alternative<SnapshotRequest>(ready_work.ready_work_items[0]));

  // A device materialization that must materialize the empty tensor does so.
  RecordDeviceSnapshots(device_index, {empty_list});
  ready_work = GetReadyWork(device_index, stream_id);
  ASSERT_EQ(ready_work.ready_work_items.size(), 2);
  ASSERT_TRUE(
      std::holds_alternative<EagerExecution>(ready_work.ready_work_items[0]));
  const auto& eager_execution =
      std::get<EagerExecution>(ready_work.ready_work_items[0]);
  // Constant ops are listed only in must_materialize, but not must_execute.
  EXPECT_TRUE(eager_execution.must_execute.empty());
  EXPECT_THAT(eager_execution.must_materialize,
              testing::ElementsAre(empty_list));
  EXPECT_TRUE(
      std::holds_alternative<SnapshotRequest>(ready_work.ready_work_items[1]));
}

TEST_F(EventsQueueTest, MultipleSnapshotsPulled) {
  ClearAllStreams();
  ScopedPythonContextCapturer capturer(OpName::kEmpty);
  Shape shape(Dimensions{8}, mlir::ElementType::F32);

  // Enqueue two snapshots after single ops: [a, snapshot, b, snapshot]
  TT_ASSERT_OK_AND_ASSIGN(auto refs_a, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto ref_a = refs_a[0];
  auto list_a = ref_a.device_buffer_list();
  ASSERT_THAT(RecordDeferredOpCreated(list_a), IsOk());

  (void)EventSnapshot::Record(list_a->device_index(), list_a->stream_id(), {});

  TT_ASSERT_OK_AND_ASSIGN(auto refs_b, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto ref_b = refs_b[0];
  auto list_b = ref_b.device_buffer_list();
  ASSERT_THAT(RecordDeferredOpCreated(list_b), IsOk());

  (void)EventSnapshot::Record(list_b->device_index(), list_b->stream_id(), {});

  // Get the pending snapshots.
  auto ready_work = GetReadyWork(list_a->device_index(), list_a->stream_id());

  // Each snapshot request results in one pending execution and one pending
  // snapshot.
  ASSERT_EQ(ready_work.ready_work_items.size(), 4);

  // The first pending snapshot will materialize a (only).
  ASSERT_TRUE(
      std::holds_alternative<EagerExecution>(ready_work.ready_work_items[0]));
  const auto& first_eager_execution =
      std::get<EagerExecution>(ready_work.ready_work_items[0]);
  EXPECT_THAT(first_eager_execution.must_execute, testing::ElementsAre(list_a));
  EXPECT_TRUE(
      std::holds_alternative<SnapshotRequest>(ready_work.ready_work_items[1]));

  // The second pending snapshot will materialize b (only).
  ASSERT_TRUE(
      std::holds_alternative<EagerExecution>(ready_work.ready_work_items[2]));
  const auto& second_eager_execution =
      std::get<EagerExecution>(ready_work.ready_work_items[2]);
  EXPECT_THAT(second_eager_execution.must_execute,
              testing::ElementsAre(list_b));
  EXPECT_TRUE(
      std::holds_alternative<SnapshotRequest>(ready_work.ready_work_items[3]));
}

TEST_F(EventsQueueTest, MultipleEagerExecutionsPulled) {
  ClearAllStreams();
  ScopedPythonContextCapturer capturer(OpName::kEmpty);
  Shape shape(Dimensions{8}, mlir::ElementType::F32);

  // Enqueue a graph break and a snapshot after single ops:
  // [a, graph_break, b, snapshot]
  TT_ASSERT_OK_AND_ASSIGN(auto refs_a, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto ref_a = refs_a[0];
  auto list_a = ref_a.device_buffer_list();
  ASSERT_THAT(RecordDeferredOpCreated(list_a), IsOk());

  ASSERT_TRUE(InsertGraphBreak(list_a->device_index(), list_a->stream_id(),
                               {list_a}, MaterializationReason::kUnknown,
                               GraphSplitMode::kSplitGraph)
                  .ok());

  TT_ASSERT_OK_AND_ASSIGN(auto refs_b, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto ref_b = refs_b[0];
  auto list_b = ref_b.device_buffer_list();
  ASSERT_THAT(RecordDeferredOpCreated(list_b), IsOk());

  (void)EventSnapshot::Record(list_b->device_index(), list_b->stream_id(), {});

  // Get the pending snapshots.
  auto ready_work = GetReadyWork(list_a->device_index(), list_a->stream_id());

  // The graph break results in separate work items for a and b, and the
  // snapshot request is a third work item.
  ASSERT_EQ(ready_work.ready_work_items.size(), 3);

  // The first eager execution will materialize a (only).
  ASSERT_TRUE(
      std::holds_alternative<EagerExecution>(ready_work.ready_work_items[0]));
  const auto& first_eager_execution =
      std::get<EagerExecution>(ready_work.ready_work_items[0]);
  EXPECT_THAT(first_eager_execution.must_execute, testing::ElementsAre(list_a));

  // The second eager execution will materialize b (only).
  ASSERT_TRUE(
      std::holds_alternative<EagerExecution>(ready_work.ready_work_items[1]));
  const auto& second_eager_execution =
      std::get<EagerExecution>(ready_work.ready_work_items[1]);
  EXPECT_THAT(second_eager_execution.must_execute,
              testing::ElementsAre(list_b));

  // The third work item is the snapshot request.
  EXPECT_TRUE(
      std::holds_alternative<SnapshotRequest>(ready_work.ready_work_items[2]));
}

TEST_F(EventsQueueTest, NotPulledAfterLastSnapshot) {
  ClearAllStreams();
  ScopedPythonContextCapturer capturer(OpName::kEmpty);
  Shape shape(Dimensions{8}, mlir::ElementType::F32);

  // Enqueue one snapshots after a single op: [a, snapshot]
  TT_ASSERT_OK_AND_ASSIGN(auto refs_a, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto ref_a = refs_a[0];
  auto list_a = ref_a.device_buffer_list();
  ASSERT_THAT(RecordDeferredOpCreated(list_a), IsOk());

  (void)EventSnapshot::Record(list_a->device_index(), list_a->stream_id(), {});

  // Enqueue an op after the snapshot, but don't request a second snapshot.
  TT_ASSERT_OK_AND_ASSIGN(auto refs_b, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto ref_b = refs_b[0];
  auto list_b = ref_b.device_buffer_list();
  ASSERT_THAT(RecordDeferredOpCreated(list_b), IsOk());

  // Get the pending snapshots.
  auto ready_work = GetReadyWork(list_a->device_index(), list_a->stream_id());

  // List b is left in the queue.
  ASSERT_EQ(ready_work.ready_work_items.size(), 2);
  ASSERT_TRUE(
      std::holds_alternative<EagerExecution>(ready_work.ready_work_items[0]));
  const auto& eager_execution =
      std::get<EagerExecution>(ready_work.ready_work_items[0]);
  EXPECT_THAT(eager_execution.must_execute, testing::ElementsAre(list_a));
  EXPECT_TRUE(
      std::holds_alternative<SnapshotRequest>(ready_work.ready_work_items[1]));
}

TEST_F(EventsQueueTest, SingleOpFastPathAndExtraConstantFallback) {
  ClearAllStreams();
  ScopedPythonContextCapturer capturer(OpName::kEmpty);
  Shape shape(Dimensions{8}, mlir::ElementType::F32);
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();

  // 1. Single deferred op with no deferred inputs (exercises the single-op
  // fast path).
  TT_ASSERT_OK_AND_ASSIGN(
      auto refs_single,
      DeviceBufferList::CreateDeferred(OpName::kAdd, DummyBuilder, {},
                                       OpParamCacheKeys::Empty(), {shape}));
  auto ref_single = refs_single[0];
  auto list_single = ref_single.device_buffer_list();
  ASSERT_THAT(RecordDeferredOpCreated(list_single), IsOk());

  ASSERT_TRUE(InsertGraphBreak(device_index, stream_id, {list_single},
                               MaterializationReason::kUnknown,
                               GraphSplitMode::kSplitGraph)
                  .ok());
  auto ready_work = GetReadyWork(device_index, stream_id);
  ASSERT_EQ(ready_work.ready_work_items.size(), 1);
  ASSERT_TRUE(
      std::holds_alternative<EagerExecution>(ready_work.ready_work_items[0]));
  const auto& eager_execution =
      std::get<EagerExecution>(ready_work.ready_work_items[0]);
  EXPECT_THAT(eager_execution.must_execute, testing::ElementsAre(list_single));
  EXPECT_THAT(eager_execution.must_materialize,
              testing::ElementsAre(list_single));

  // 2. Single deferred op plus an explicit deferred constant in
  // must_materialize (must bypass the single-op fast path so the constant is
  // also materialized).
  TT_ASSERT_OK_AND_ASSIGN(
      auto refs_op,
      DeviceBufferList::CreateDeferred(OpName::kAdd, DummyBuilder, {},
                                       OpParamCacheKeys::Empty(), {shape}));
  auto ref_op = refs_op[0];
  auto list_op = ref_op.device_buffer_list();
  ASSERT_THAT(RecordDeferredOpCreated(list_op), IsOk());

  TT_ASSERT_OK_AND_ASSIGN(
      auto empty_refs,
      DeviceBufferList::CreateDeferred(OpName::kEmptyMemoryFormat, DummyBuilder,
                                       {}, OpParamCacheKeys::Empty(), {shape}));
  auto empty_ref = empty_refs[0];
  auto empty_list = empty_ref.device_buffer_list();
  ASSERT_THAT(RecordDeferredOpCreated(empty_list), IsOk());

  ASSERT_TRUE(InsertGraphBreak(device_index, stream_id, {list_op, empty_list},
                               MaterializationReason::kUnknown,
                               GraphSplitMode::kSplitGraph)
                  .ok());
  ready_work = GetReadyWork(device_index, stream_id);
  ASSERT_EQ(ready_work.ready_work_items.size(), 1);
  ASSERT_TRUE(
      std::holds_alternative<EagerExecution>(ready_work.ready_work_items[0]));
  const auto& eager_execution_2 =
      std::get<EagerExecution>(ready_work.ready_work_items[0]);
  EXPECT_THAT(eager_execution_2.must_execute, testing::ElementsAre(list_op));
  EXPECT_THAT(eager_execution_2.must_materialize,
              testing::ElementsAre(list_op, empty_list));
}

TEST_F(EventsQueueTest, NodeMatcherAcrossSmallAndLargeSpans) {
  ClearAllStreams();
  ScopedPythonContextCapturer capturer(OpName::kEmpty);
  Shape shape(Dimensions{8}, mlir::ElementType::F32);
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();

  // Test both small span (5 <= 8, InlinedVector) and large span (10 > 8,
  // flat_hash_set).
  for (int count : {5, 10}) {
    std::vector<SharedDeviceBufferList> nodes;
    for (int i = 0; i < count; ++i) {
      TT_ASSERT_OK_AND_ASSIGN(
          auto refs,
          DeviceBufferList::CreateDeferred(OpName::kAdd, DummyBuilder, {},
                                           OpParamCacheKeys::Empty(), {shape}));
      nodes.push_back(refs[0].device_buffer_list());
      ASSERT_THAT(RecordDeferredOpCreated(refs[0].device_buffer_list()),
                  IsOk());
    }
    (void)EventSnapshot::Record(device_index, stream_id, nodes);
    auto ready_work = GetReadyWork(device_index, stream_id);
    ASSERT_EQ(ready_work.ready_work_items.size(), 2);
    ASSERT_TRUE(
        std::holds_alternative<EagerExecution>(ready_work.ready_work_items[0]));
    const auto& eager_execution =
        std::get<EagerExecution>(ready_work.ready_work_items[0]);
    EXPECT_EQ(eager_execution.must_execute.size(), count);
    EXPECT_EQ(eager_execution.must_materialize.size(), count);
    EXPECT_THAT(eager_execution.must_execute, testing::ElementsAreArray(nodes));
    EXPECT_THAT(eager_execution.must_materialize,
                testing::ElementsAreArray(nodes));
    EXPECT_TRUE(std::holds_alternative<SnapshotRequest>(
        ready_work.ready_work_items[1]));
  }
}

TEST_F(EventsQueueTest, CompletesLongSnapshotChainOnSmallStack) {
  ClearAllStreams();
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();

  // Create a small amount of "work" which will complete when we choose.
  auto [promise, future] = xla::MakePromise<void>();
  ASSERT_THAT(
      internal::MarkStreamActive(device_index, stream_id, std::move(future)),
      IsOk());
  std::vector<EventSnapshot> snapshots;
  for (int i = 0; i < 20000; ++i) {
    TT_ASSERT_OK_AND_ASSIGN(
        auto snapshot,
        MaterializeCurrentStream(MaterializationReason::kExplicitSync));
    snapshots.push_back(std::move(snapshot));
  }
  TT_ASSERT_OK_AND_ASSIGN(bool completed, snapshots.back().Query());
  ASSERT_FALSE(completed);

  // The runtime completes device work on threads with 1 MiB stacks.
  std::unique_ptr<tsl::Thread> thread(tsl::Env::Default()->StartThread(
      tsl::ThreadOptions{.stack_size = 1 << 20}, "complete_transfer",
      [&promise] { promise.Set(); }));
  thread.reset();
  EXPECT_TRUE(snapshots.back().Synchronize().ok());
}

TEST_F(EventsQueueTest, OkCallbackReturnsOkAfterError) {
  ClearAllStreams();
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();

  // Create a small amount of "work" which will complete when we choose.
  auto [promise, future] = xla::MakePromise<void>();
  ASSERT_THAT(internal::MarkStreamActive(device_index, stream_id, future),
              IsOk());

  // Start an EventSnapshot with the future and get the OK callback from it.
  EventSnapshot snapshot(device_index, stream_id);
  snapshot.Start(std::move(future));
  auto ok_callback = snapshot.OkCallback();
  ASSERT_TRUE(ok_callback.IsValid());

  // The snapshot is not done, so the OK callback is not done.
  EXPECT_FALSE(ok_callback.IsReady());

  // The event snapshot fails.
  promise.Set(TT_ERROR(error::kAborted) << "test error");

  // Awaiting the snapshot gives the failure.
  auto error = snapshot.Synchronize();
  EXPECT_EQ(error.code(), error::kAborted);

  // But the OK callback is done and OK.
  ASSERT_TRUE(ok_callback.IsReady());
  EXPECT_TRUE(ok_callback.Await().ok());
}

TEST_F(EventsQueueTest, InsertedWaitBlocksHostToDeviceTransfer) {
  ClearAllStreams();
  const auto [device_index, default_stream_id] = GetCurrentDeviceStreamId();

  // Create a small amount of "work" which will complete when we choose.
  auto [promise, future] = xla::MakePromise<void>();
  ASSERT_THAT(internal::MarkStreamActive(device_index, default_stream_id,
                                         std::move(future)),
              IsOk());

  // Get an EventSnapshot for the default stream after this "work".
  TT_ASSERT_OK_AND_ASSIGN(EventSnapshot snapshot,
                          MaterializeStream(device_index, default_stream_id,
                                            MaterializationReason::kUnknown));

  // Insert a stream wait for the snapshot in a different stream.
  const auto other_stream_id = NextStreamId(device_index);
  ExchangeCurrentStreamId(device_index, other_stream_id);
  absl::Cleanup cleanup = [device_index, default_stream_id] {
    ExchangeCurrentStreamId(device_index, default_stream_id);
  };
  ASSERT_THAT(
      InsertStreamWait(device_index, other_stream_id, std::move(snapshot)),
      IsOk());

  // Schedule a transfer on the other stream.
  auto h2d_transfer =
      HostToDeviceTransfer::FromZeroes(mlir::ElementType::UI8, {});
  TT_ASSERT_OK_AND_ASSIGN(
      DeviceBufferRef transferred_ref,
      ScheduleHostToDeviceTransfer(std::move(h2d_transfer)));

  // The transfer is not yet started.
  EXPECT_TRUE(transferred_ref.is_transferring());
  EXPECT_FALSE(transferred_ref.is_materialized());

  // Complete the work for the default stream.
  promise.Set(absl::OkStatus());

  // The transfer will then start and complete.
  EXPECT_TRUE(transferred_ref.Synchronize().ok());
  EXPECT_FALSE(transferred_ref.is_transferring());
  EXPECT_TRUE(transferred_ref.is_materialized());
}

TEST_F(EventsQueueTest, InsertedWaitBlocksDeviceToHostTransfer) {
  ClearAllStreams();
  const auto [device_index, default_stream_id] = GetCurrentDeviceStreamId();

  // Create a fully-materialized DeviceBufferRef.
  std::vector<char> data = {0x01};
  TT_ASSERT_OK_AND_ASSIGN(
      DeviceBufferRef constant_ref,
      CreateConstantDeviceBufferRef(std::move(data), Dimensions(),
                                    mlir::ElementType::UI8));
  ASSERT_TRUE(Materialize(constant_ref, MaterializationReason::kUnknown).ok());
  ASSERT_TRUE(constant_ref.Synchronize().ok());

  // Create a small amount of "work" which will complete when we choose.
  auto [promise, future] = xla::MakePromise<void>();
  ASSERT_THAT(internal::MarkStreamActive(device_index, default_stream_id,
                                         std::move(future)),
              IsOk());

  // Get an EventSnapshot for the default stream after this "work".
  TT_ASSERT_OK_AND_ASSIGN(EventSnapshot snapshot,
                          MaterializeStream(device_index, default_stream_id,
                                            MaterializationReason::kUnknown));

  // Insert a stream wait for the snapshot in a different stream.
  const auto other_stream_id = NextStreamId(device_index);
  ExchangeCurrentStreamId(device_index, other_stream_id);
  absl::Cleanup cleanup = [device_index, default_stream_id] {
    ExchangeCurrentStreamId(device_index, default_stream_id);
  };
  ASSERT_THAT(
      InsertStreamWait(device_index, other_stream_id, std::move(snapshot)),
      IsOk());

  // Schedule a transfer on the other stream.
  std::vector<char> dst = {0x00};
  auto d2h_transfer = DeviceToHostTransfer::IntoBytes(constant_ref, dst.data());
  ASSERT_THAT(ScheduleDeviceToHostTransfer(std::move(d2h_transfer)), IsOk());
  TT_ASSERT_OK_AND_ASSIGN(EventSnapshot d2h_snapshot,
                          MaterializeStream(device_index, other_stream_id,
                                            MaterializationReason::kUnknown));

  // The transfer is not yet started.
  TT_ASSERT_OK_AND_ASSIGN(bool completed, d2h_snapshot.Query());
  ASSERT_FALSE(completed);
  EXPECT_EQ(dst[0], 0x00);

  // Complete the work for the default stream.
  promise.Set(absl::OkStatus());

  // The transfer will then start and complete.
  ASSERT_TRUE(d2h_snapshot.Synchronize().ok());
  EXPECT_EQ(dst[0], 0x01);
}

TEST_F(EventsQueueTest, CompletedTime) {
  ClearAllStreams();
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();

  // Create a small amount of "work" which will complete when we choose.
  auto [promise, future] = xla::MakePromise<void>();
  ASSERT_THAT(
      internal::MarkStreamActive(device_index, stream_id, std::move(future)),
      IsOk());

  // Request the snapshot.
  TT_ASSERT_OK_AND_ASSIGN(EventSnapshot snapshot,
                          EventSnapshot::Record(device_index, stream_id));

  // Start the snapshot; the completion time is still not set, as the work
  // is not yet complete.
  auto ready_work = GetReadyWork(device_index, stream_id);
  ASSERT_EQ(ready_work.ready_work_items.size(), 1);
  EXPECT_TRUE(
      std::holds_alternative<SnapshotRequest>(ready_work.ready_work_items[0]));
  auto& snapshot_request =
      std::get<SnapshotRequest>(ready_work.ready_work_items[0]);
  ASSERT_EQ(snapshot_request.futures.size(), 1);
  snapshot_request.snapshot_to_start.Start(
      std::move(snapshot_request.futures[0]));

  // Complete the work; the completion time is now set.
  promise.Set(absl::OkStatus());
  EXPECT_TRUE(snapshot.CompletionTime().ok());
}

TEST_F(EventsQueueTest, CompletedTimeOnError) {
  ClearAllStreams();
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();

  // Create a small amount of "work" which will complete when we choose.
  auto [promise, future] = xla::MakePromise<void>();
  ASSERT_THAT(
      internal::MarkStreamActive(device_index, stream_id, std::move(future)),
      IsOk());

  // Request the snapshot.
  TT_ASSERT_OK_AND_ASSIGN(EventSnapshot snapshot,
                          EventSnapshot::Record(device_index, stream_id));

  // Start the snapshot; the completion time is still not set, as the work
  // is not yet complete.
  auto ready_work = GetReadyWork(device_index, stream_id);
  ASSERT_EQ(ready_work.ready_work_items.size(), 1);
  EXPECT_TRUE(
      std::holds_alternative<SnapshotRequest>(ready_work.ready_work_items[0]));
  auto& snapshot_request =
      std::get<SnapshotRequest>(ready_work.ready_work_items[0]);
  ASSERT_EQ(snapshot_request.futures.size(), 1);
  snapshot_request.snapshot_to_start.Start(
      std::move(snapshot_request.futures[0]));

  // The work fails. The error is passed to the completion time.
  promise.Set(TT_ERROR(error::kAborted) << "test error");
  EXPECT_EQ(snapshot.CompletionTime().status().code(), error::kAborted);
}

TEST_F(EventsQueueTest, InsertGraphBreakDuringFxTrace) {
  ClearAllStreams();
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();
  const EagerMode original_eager_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalCompileFxGraph);
  absl::Cleanup cleanup = [original_eager_mode] {
    SetEagerMode(original_eager_mode);
  };
  absl::Status status = InsertGraphBreak(device_index, stream_id, {},
                                         MaterializationReason::kCpuTransfer,
                                         GraphSplitMode::kFullGraph);
  EXPECT_EQ(status.code(), error::kFailedPrecondition);
}

TEST_F(EventsQueueTest, InsertedWaitBlocksDeferredOpExecution) {
  ClearAllStreams();
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();

  // Create an op on one stream, and take a snapshot after it.
  ScopedPythonContextCapturer capturer(OpName::kEmpty);
  Shape shape(Dimensions{8}, mlir::ElementType::F32);

  TT_ASSERT_OK_AND_ASSIGN(auto refs_a, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto ref_a = refs_a[0];
  ASSERT_THAT(RecordDeferredOpCreated(ref_a.device_buffer_list()), IsOk());
  ref_a.device_buffer_list()->IncrementLiveDataPtrs(ref_a.index());

  TT_ASSERT_OK_AND_ASSIGN(EventSnapshot snapshot,
                          EventSnapshot::Record(device_index, stream_id));

  // Insert a stream wait for the snapshot in a different stream, create
  // a new op (with no data dependencies on the first op) after it, and insert
  // a graph break.
  const auto other_stream_id = NextStreamId(device_index);
  ExchangeCurrentStreamId(device_index, other_stream_id);
  absl::Cleanup cleanup = [device_index, stream_id] {
    ExchangeCurrentStreamId(device_index, stream_id);
  };
  ASSERT_THAT(
      InsertStreamWait(device_index, other_stream_id, std::move(snapshot)),
      IsOk());

  TT_ASSERT_OK_AND_ASSIGN(auto refs_b, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto ref_b = refs_b[0];
  ASSERT_THAT(RecordDeferredOpCreated(ref_b.device_buffer_list()), IsOk());
  ref_b.device_buffer_list()->IncrementLiveDataPtrs(ref_b.index());

  ASSERT_TRUE(InsertGraphBreak(device_index, other_stream_id, {},
                               MaterializationReason::kUnknown,
                               GraphSplitMode::kFullGraph)
                  .ok());

  // Get the ready work for the stream that has the inserted wait.
  auto blocked_ready_work = GetReadyWork(device_index, other_stream_id);
  // Nothing should be ready to execute yet.
  EXPECT_TRUE(blocked_ready_work.ready_work_items.empty());
  // It should be blocked on the snapshot's future.
  ASSERT_TRUE(blocked_ready_work.blocked_after.has_value());
  EXPECT_FALSE(blocked_ready_work.blocked_after->IsReady());

  // Simulate the completion of the snapshot's work.
  auto ready_work = GetReadyWork(device_index, stream_id);
  ASSERT_EQ(ready_work.ready_work_items.size(), 2);
  EXPECT_TRUE(
      std::holds_alternative<EagerExecution>(ready_work.ready_work_items[0]));
  ASSERT_TRUE(
      std::holds_alternative<SnapshotRequest>(ready_work.ready_work_items[1]));
  auto& snapshot_request =
      std::get<SnapshotRequest>(ready_work.ready_work_items[1]);
  snapshot_request.snapshot_to_start.Start(absl::OkStatus());

  // The blocked work is now ready.
  EXPECT_TRUE(blocked_ready_work.blocked_after->IsReady());

  // Re-pulling from the blocked stream should now yield the deferred op.
  auto unblocked_ready_work = GetReadyWork(device_index, other_stream_id);
  EXPECT_FALSE(unblocked_ready_work.blocked_after.has_value());
  ASSERT_EQ(unblocked_ready_work.ready_work_items.size(), 1);
  EXPECT_TRUE(std::holds_alternative<EagerExecution>(
      unblocked_ready_work.ready_work_items[0]));
}

TEST_F(EventsQueueTest, DataDependencyBlocksDeferredOpExecution) {
  ClearAllStreams();
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();

  // Create an op on one stream, and insert a graph break after it (but not
  // a snapshot).
  ScopedPythonContextCapturer capturer(OpName::kEmpty);
  Shape shape(Dimensions{8}, mlir::ElementType::F32);

  TT_ASSERT_OK_AND_ASSIGN(auto refs_a, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto ref_a = refs_a[0];
  ASSERT_THAT(RecordDeferredOpCreated(ref_a.device_buffer_list()), IsOk());
  ref_a.device_buffer_list()->IncrementLiveDataPtrs(ref_a.index());
  ASSERT_TRUE(InsertGraphBreak(device_index, stream_id, {},
                               MaterializationReason::kUnknown,
                               GraphSplitMode::kFullGraph)
                  .ok());

  // Insert an op which depends on the first op in a different stream,
  // followed by a graph break.
  const auto other_stream_id = NextStreamId(device_index);
  ExchangeCurrentStreamId(device_index, other_stream_id);
  absl::Cleanup cleanup = [device_index, stream_id] {
    ExchangeCurrentStreamId(device_index, stream_id);
  };

  TT_ASSERT_OK_AND_ASSIGN(auto refs_b, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {ref_a},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto ref_b = refs_b[0];
  ASSERT_THAT(RecordDeferredOpCreated(ref_b.device_buffer_list()), IsOk());
  ref_b.device_buffer_list()->IncrementLiveDataPtrs(ref_b.index());
  ASSERT_TRUE(InsertGraphBreak(device_index, other_stream_id, {},
                               MaterializationReason::kUnknown,
                               GraphSplitMode::kFullGraph)
                  .ok());

  // Get the ready work for the stream with the data dependency.
  auto blocked_ready_work = GetReadyWork(device_index, other_stream_id);
  // Nothing should be ready to execute yet.
  EXPECT_TRUE(blocked_ready_work.ready_work_items.empty());
  // It should be blocked on the first op's materialization.
  ASSERT_TRUE(blocked_ready_work.blocked_after.has_value());
  EXPECT_FALSE(blocked_ready_work.blocked_after->IsReady());

  // Complete the first op (with a failure).
  auto ready_work = GetReadyWork(device_index, stream_id);
  ASSERT_EQ(ready_work.ready_work_items.size(), 1);
  EXPECT_TRUE(
      std::holds_alternative<EagerExecution>(ready_work.ready_work_items[0]));
  auto& eager_execution =
      std::get<EagerExecution>(ready_work.ready_work_items[0]);
  ASSERT_EQ(eager_execution.must_execute.size(), 1);
  EXPECT_EQ(eager_execution.must_execute[0], ref_a.device_buffer_list());
  eager_execution.must_execute[0]->SetAsError(TT_ERROR(error::kAborted)
                                              << "test error");

  // The blocked work is now ready.
  EXPECT_TRUE(blocked_ready_work.blocked_after->IsReady());

  // Re-pulling from the blocked stream should now yield the deferred op.
  auto unblocked_ready_work = GetReadyWork(device_index, other_stream_id);
  ASSERT_EQ(unblocked_ready_work.ready_work_items.size(), 1);
  EXPECT_TRUE(std::holds_alternative<EagerExecution>(
      unblocked_ready_work.ready_work_items[0]));
  EXPECT_FALSE(unblocked_ready_work.blocked_after.has_value());
}

TEST_F(EventsQueueTest, CollectivesOrderBlocksDeferredOpExecution) {
  ClearAllStreams();
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();

  // Create distributed collectives on two streams, with no implied data
  // dependency and no explicit wait, with graph breaks after each.
  ScopedPythonContextCapturer capturer(OpName::kEmpty);
  Shape shape(Dimensions{8}, mlir::ElementType::F32);
  TT_ASSERT_OK_AND_ASSIGN(auto refs_a,
                          DeviceBufferList::CreateDeferred(
                              OpName::kDistributedAllReduce, DummyBuilder, {},
                              OpParamCacheKeys::Empty(), {shape}));
  auto ref_a = refs_a[0];
  ASSERT_THAT(RecordDeferredOpCreated(ref_a.device_buffer_list()), IsOk());
  ref_a.device_buffer_list()->IncrementLiveDataPtrs(ref_a.index());
  ASSERT_TRUE(InsertGraphBreak(device_index, stream_id, {},
                               MaterializationReason::kUnknown,
                               GraphSplitMode::kFullGraph)
                  .ok());

  const auto other_stream_id = NextStreamId(device_index);
  ExchangeCurrentStreamId(device_index, other_stream_id);
  absl::Cleanup cleanup = [device_index, stream_id] {
    ExchangeCurrentStreamId(device_index, stream_id);
  };
  TT_ASSERT_OK_AND_ASSIGN(auto refs_b,
                          DeviceBufferList::CreateDeferred(
                              OpName::kDistributedAllReduce, DummyBuilder, {},
                              OpParamCacheKeys::Empty(), {shape}));
  auto ref_b = refs_b[0];
  ASSERT_THAT(RecordDeferredOpCreated(ref_b.device_buffer_list()), IsOk());
  ref_b.device_buffer_list()->IncrementLiveDataPtrs(ref_b.index());
  ASSERT_TRUE(InsertGraphBreak(device_index, other_stream_id, {},
                               MaterializationReason::kUnknown,
                               GraphSplitMode::kFullGraph)
                  .ok());

  // Get the ready work for the stream with the collective that was created
  // second.
  auto blocked_ready_work = GetReadyWork(device_index, other_stream_id);
  // Nothing should be ready to execute yet.
  EXPECT_TRUE(blocked_ready_work.ready_work_items.empty());
  // It should be blocked on the first op's materialization.
  ASSERT_TRUE(blocked_ready_work.blocked_after.has_value());
  EXPECT_FALSE(blocked_ready_work.blocked_after->IsReady());

  // Complete the first op (with a failure).
  auto ready_work = GetReadyWork(device_index, stream_id);
  ASSERT_EQ(ready_work.ready_work_items.size(), 1);
  EXPECT_TRUE(
      std::holds_alternative<EagerExecution>(ready_work.ready_work_items[0]));
  auto& eager_execution =
      std::get<EagerExecution>(ready_work.ready_work_items[0]);
  ASSERT_EQ(eager_execution.must_execute.size(), 1);
  EXPECT_EQ(eager_execution.must_execute[0], ref_a.device_buffer_list());
  eager_execution.must_execute[0]->SetAsError(TT_ERROR(error::kAborted)
                                              << "test error");

  // The blocked work is now ready.
  EXPECT_TRUE(blocked_ready_work.blocked_after->IsReady());

  // Re-pulling from the blocked stream should now yield the deferred op.
  auto unblocked_ready_work = GetReadyWork(device_index, other_stream_id);
  ASSERT_EQ(unblocked_ready_work.ready_work_items.size(), 1);
  EXPECT_TRUE(std::holds_alternative<EagerExecution>(
      unblocked_ready_work.ready_work_items[0]));
  EXPECT_FALSE(unblocked_ready_work.blocked_after.has_value());
}

TEST(CompilationModeTest, GetCompilationMode) {
  EXPECT_EQ(GetCompilationMode(EagerMode::kInternalDeferAll),
            CompilationMode::kFastRuntime);
  EXPECT_EQ(GetCompilationMode(EagerMode::kDeferAndFuse),
            CompilationMode::kFastRuntime);
  EXPECT_EQ(GetCompilationMode(EagerMode::kInternalCompileFxGraph),
            CompilationMode::kFastRuntime);
  EXPECT_EQ(GetCompilationMode(EagerMode::kDeferNever),
            CompilationMode::kFastCompile);
  EXPECT_EQ(GetCompilationMode(EagerMode::kDeferNeverAndLaunchBlocking),
            CompilationMode::kFastCompile);
}

TEST(RepeatedOpsTest, DetectsRepeatdOps) {
  ClearAllStreams();
  ScopedPythonContextCapturer capturer(OpName::kEmpty);
  Shape shape(Dimensions{8}, mlir::ElementType::F32);

  // Create three lists for three different OpNames.
  TT_ASSERT_OK_AND_ASSIGN(auto refs_a, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto list_a = refs_a[0].device_buffer_list();
  TT_ASSERT_OK_AND_ASSIGN(
      auto refs_b,
      DeviceBufferList::CreateDeferred(OpName::kBaddbmmDtype, DummyBuilder, {},
                                       OpParamCacheKeys::Empty(), {shape}));
  auto list_b = refs_b[0].device_buffer_list();
  TT_ASSERT_OK_AND_ASSIGN(auto refs_c,
                          DeviceBufferList::CreateDeferred(
                              OpName::kCountNonzeroDimIntList, DummyBuilder, {},
                              OpParamCacheKeys::Empty(), {shape}));
  auto list_c = refs_c[0].device_buffer_list();

  // Push these ops into the queue three times, (abcabcabc)
  // For the first 5 ops, no repetition is detected.
  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(list_a), IsOkAndHolds(false));
  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(list_b), IsOkAndHolds(false));
  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(list_c), IsOkAndHolds(false));
  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(list_a), IsOkAndHolds(false));
  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(list_b), IsOkAndHolds(false));

  // When we push the second repetition, it is detected.
  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(list_c), IsOkAndHolds(true));

  // The third repetition is only detected when it ends.
  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(list_a), IsOkAndHolds(false));
  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(list_b), IsOkAndHolds(false));
  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(list_c), IsOkAndHolds(true));
}

TEST(RepeatedOpsTest, DoesNotDetectRepetitionsOverSnapshots) {
  ClearAllStreams();
  ScopedPythonContextCapturer capturer(OpName::kEmpty);
  Shape shape(Dimensions{8}, mlir::ElementType::F32);

  // Create three lists for three different OpNames.
  TT_ASSERT_OK_AND_ASSIGN(auto refs_a, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto list_a = refs_a[0].device_buffer_list();
  TT_ASSERT_OK_AND_ASSIGN(
      auto refs_b,
      DeviceBufferList::CreateDeferred(OpName::kBaddbmmDtype, DummyBuilder, {},
                                       OpParamCacheKeys::Empty(), {shape}));
  auto list_b = refs_b[0].device_buffer_list();
  TT_ASSERT_OK_AND_ASSIGN(auto refs_c,
                          DeviceBufferList::CreateDeferred(
                              OpName::kCountNonzeroDimIntList, DummyBuilder, {},
                              OpParamCacheKeys::Empty(), {shape}));
  auto list_c = refs_c[0].device_buffer_list();

  // Push these ops into the queue repeatedly, but interrupt with a snapshot.
  // For the first 5 ops, no repetition is detected.
  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(list_a), IsOkAndHolds(false));
  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(list_b), IsOkAndHolds(false));
  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(list_c), IsOkAndHolds(false));
  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(list_a), IsOkAndHolds(false));
  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(list_b), IsOkAndHolds(false));

  // Request an event snapshot.
  auto [device_index, stream_id] = GetCurrentDeviceStreamId();
  (void)EventSnapshot::Record(device_index, stream_id);

  // When we push the second repetition, it is not detected, as the state was
  // reset after the snapshot.
  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(list_c), IsOkAndHolds(false));

  // Pushing a third repetition also does not trigger detection yet.
  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(list_a), IsOkAndHolds(false));
  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(list_b), IsOkAndHolds(false));
  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(list_c), IsOkAndHolds(false));

  // But if the loop continues further, we do detect it starting from the
  // beginning of the loop, as (cab)x2.
  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(list_a), IsOkAndHolds(false));
  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(list_b), IsOkAndHolds(true));

  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(list_c), IsOkAndHolds(false));
  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(list_a), IsOkAndHolds(false));
  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(list_b), IsOkAndHolds(true));
}

TEST(RepeatedOpsTest, ReportsSuspendedGraphBreakOnResume) {
  ClearAllStreams();
  ScopedPythonContextCapturer capturer(OpName::kEmpty);
  Shape shape(Dimensions{8}, mlir::ElementType::F32);
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();

  // Create two lists for two different OpNames.
  TT_ASSERT_OK_AND_ASSIGN(auto refs_a, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto list_a = refs_a[0].device_buffer_list();
  TT_ASSERT_OK_AND_ASSIGN(
      auto refs_b,
      DeviceBufferList::CreateDeferred(OpName::kBaddbmmDtype, DummyBuilder, {},
                                       OpParamCacheKeys::Empty(), {shape}));
  auto list_b = refs_b[0].device_buffer_list();

  // There is nothing to report before graph breaks are ever suspended.
  EXPECT_FALSE(ResumeRepeatedOpsGraphBreaks(device_index, stream_id));

  // Push (abab), suspending graph breaks on the op that completes the second
  // repetition: the repetition is detected, but not reported.
  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(list_a), IsOkAndHolds(false));
  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(list_b), IsOkAndHolds(false));
  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(list_a), IsOkAndHolds(false));
  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(
                  list_b, RepeatedOpsBreakPolicy::kSuspend),
              IsOkAndHolds(false));

  // The requested graph break is reported once, on resume.
  EXPECT_TRUE(ResumeRepeatedOpsGraphBreaks(device_index, stream_id));
  EXPECT_FALSE(ResumeRepeatedOpsGraphBreaks(device_index, stream_id));

  // Once resumed, the next repetition is reported right away.
  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(list_a), IsOkAndHolds(false));
  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(list_b), IsOkAndHolds(true));
}

TEST(RepeatedOpsTest, GraphBreakEndsSuspension) {
  ClearAllStreams();
  ScopedPythonContextCapturer capturer(OpName::kEmpty);
  Shape shape(Dimensions{8}, mlir::ElementType::F32);
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();

  // Create two lists for two different OpNames.
  TT_ASSERT_OK_AND_ASSIGN(auto refs_a, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto list_a = refs_a[0].device_buffer_list();
  TT_ASSERT_OK_AND_ASSIGN(
      auto refs_b,
      DeviceBufferList::CreateDeferred(OpName::kBaddbmmDtype, DummyBuilder, {},
                                       OpParamCacheKeys::Empty(), {shape}));
  auto list_b = refs_b[0].device_buffer_list();

  // The suspension also covers the ops recorded after the op that started it.
  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(
                  list_a, RepeatedOpsBreakPolicy::kSuspend),
              IsOkAndHolds(false));
  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(list_b), IsOkAndHolds(false));
  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(list_a), IsOkAndHolds(false));
  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(list_b), IsOkAndHolds(false));

  // A graph break satisfies the requested graph break and ends the suspension,
  // so the next repetition is reported right away.
  ASSERT_TRUE(InsertGraphBreak(device_index, stream_id, {},
                               MaterializationReason::kUnknown,
                               GraphSplitMode::kSplitGraph)
                  .ok());
  // Take the graph break's work off the stream, as the ops cannot be executed.
  EXPECT_EQ(GetReadyWork(device_index, stream_id).ready_work_items.size(), 1);
  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(list_a), IsOkAndHolds(false));
  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(list_b), IsOkAndHolds(true));
  EXPECT_FALSE(ResumeRepeatedOpsGraphBreaks(device_index, stream_id));
}

TEST(RepeatedOpsTest, ResetDropsSuspendedGraphBreak) {
  ClearAllStreams();
  ScopedPythonContextCapturer capturer(OpName::kEmpty);
  Shape shape(Dimensions{8}, mlir::ElementType::F32);
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();

  TT_ASSERT_OK_AND_ASSIGN(auto refs, DeviceBufferList::CreateDeferred(
                                         OpName::kAdd, DummyBuilder, {},
                                         OpParamCacheKeys::Empty(), {shape}));
  auto list = refs[0].device_buffer_list();

  // Push (aaaa) while graph breaks are suspended, so that a graph break is
  // requested.
  for (int i = 0; i < 4; ++i) {
    EXPECT_THAT(RecordDeferredOpAndDetectRepetition(
                    list, i == 0 ? RepeatedOpsBreakPolicy::kSuspend
                                 : RepeatedOpsBreakPolicy::kPreserve),
                IsOkAndHolds(false));
  }
  EXPECT_TRUE(ResumeRepeatedOpsGraphBreaks(device_index, stream_id));

  // Push (aa) while graph breaks are suspended, completing another repetition.
  // Resetting the heuristic drops the requested graph break.
  for (int i = 0; i < 2; ++i) {
    EXPECT_THAT(RecordDeferredOpAndDetectRepetition(
                    list, i == 0 ? RepeatedOpsBreakPolicy::kSuspend
                                 : RepeatedOpsBreakPolicy::kPreserve),
                IsOkAndHolds(false));
  }
  ResetRepeatedOpsHeuristicState();
  EXPECT_FALSE(ResumeRepeatedOpsGraphBreaks(device_index, stream_id));

  // So does clearing the streams.
  for (int i = 0; i < 4; ++i) {
    EXPECT_THAT(RecordDeferredOpAndDetectRepetition(
                    list, i == 0 ? RepeatedOpsBreakPolicy::kSuspend
                                 : RepeatedOpsBreakPolicy::kPreserve),
                IsOkAndHolds(false));
  }
  ClearAllStreams();
  EXPECT_FALSE(ResumeRepeatedOpsGraphBreaks(device_index, stream_id));
}

// Reserves the given stream for a graph capture and begins the capture, as
// TpuGraphImpl::capture_begin() does.
bool TryBeginStreamGraphCapture(const c10::DeviceIndex device_index,
                                const c10::StreamId stream_id) {
  if (!TryReserveStreamGraphCapture(device_index, stream_id)) {
    return false;
  }
  ActivateStreamGraphCapture(device_index, stream_id);
  return true;
}

TEST(StreamGraphCaptureTest, BeginsAndEnds) {
  const c10::StreamId stream_id = NextStreamId(/*device_index=*/0);
  EXPECT_FALSE(IsStreamCapturing(/*device_index=*/0, stream_id));

  ASSERT_TRUE(TryBeginStreamGraphCapture(/*device_index=*/0, stream_id));
  EXPECT_TRUE(IsStreamCapturing(/*device_index=*/0, stream_id));

  EndStreamGraphCapture(/*device_index=*/0, stream_id);
  EXPECT_FALSE(IsStreamCapturing(/*device_index=*/0, stream_id));

  // The stream can be captured again.
  ASSERT_TRUE(TryBeginStreamGraphCapture(/*device_index=*/0, stream_id));
  EndStreamGraphCapture(/*device_index=*/0, stream_id);
  EXPECT_FALSE(IsStreamCapturing(/*device_index=*/0, stream_id));
}

TEST(StreamGraphCaptureTest, RejectsDefaultStreamAndInvalidIds) {
  EXPECT_FALSE(TryBeginStreamGraphCapture(/*device_index=*/0, /*stream_id=*/0));
  EXPECT_FALSE(
      TryBeginStreamGraphCapture(/*device_index=*/0, /*stream_id=*/-1));
  EXPECT_FALSE(
      TryBeginStreamGraphCapture(/*device_index=*/-1, /*stream_id=*/1));
  EXPECT_FALSE(
      TryBeginStreamGraphCapture(/*device_index=*/100, /*stream_id=*/1));
  EXPECT_FALSE(IsStreamCapturing(/*device_index=*/0, /*stream_id=*/0));

  // Ending a capture that is not in progress does nothing.
  EndStreamGraphCapture(/*device_index=*/0, /*stream_id=*/0);
  EndStreamGraphCapture(/*device_index=*/-1, /*stream_id=*/1);
}

TEST(StreamGraphCaptureTest, RejectsCaptureAlreadyInProgress) {
  const c10::StreamId stream_id = NextStreamId(/*device_index=*/0);
  ASSERT_TRUE(TryBeginStreamGraphCapture(/*device_index=*/0, stream_id));
  const absl::Cleanup end_capture = [stream_id] {
    EndStreamGraphCapture(/*device_index=*/0, stream_id);
  };

  EXPECT_FALSE(TryBeginStreamGraphCapture(/*device_index=*/0, stream_id));
  EXPECT_TRUE(IsStreamCapturing(/*device_index=*/0, stream_id));
}

TEST(StreamGraphCaptureTest, StreamsCaptureIndependently) {
  const c10::StreamId stream_a = NextStreamId(/*device_index=*/0);
  const c10::StreamId stream_b = NextStreamId(/*device_index=*/0);
  ASSERT_TRUE(TryBeginStreamGraphCapture(/*device_index=*/0, stream_a));
  const absl::Cleanup end_capture_a = [stream_a] {
    EndStreamGraphCapture(/*device_index=*/0, stream_a);
  };
  EXPECT_FALSE(IsStreamCapturing(/*device_index=*/0, stream_b));
  EXPECT_FALSE(IsStreamCapturing(/*device_index=*/0, /*stream_id=*/0));
  EXPECT_FALSE(IsStreamCapturing(/*device_index=*/1, stream_a));

  ASSERT_TRUE(TryBeginStreamGraphCapture(/*device_index=*/0, stream_b));
  EXPECT_TRUE(IsStreamCapturing(/*device_index=*/0, stream_b));
  EndStreamGraphCapture(/*device_index=*/0, stream_b);
  EXPECT_FALSE(IsStreamCapturing(/*device_index=*/0, stream_b));
  EXPECT_TRUE(IsStreamCapturing(/*device_index=*/0, stream_a));
}

TEST(StreamGraphCaptureTest, QueriesAboutUnknownStreamsReturnFalse) {
  // A capture in progress keeps queries from returning early.
  const c10::StreamId stream_id = NextStreamId(/*device_index=*/0);
  ASSERT_TRUE(TryBeginStreamGraphCapture(/*device_index=*/0, stream_id));
  const absl::Cleanup end_capture = [stream_id] {
    EndStreamGraphCapture(/*device_index=*/0, stream_id);
  };

  // Queries do not create the states of the streams they ask about, which
  // would allocate a state for every stream ID up to the one queried.
  EXPECT_FALSE(
      IsStreamCapturing(/*device_index=*/0, /*stream_id=*/1'000'000'000));
  EXPECT_FALSE(IsStreamCapturing(/*device_index=*/0, /*stream_id=*/-1));
  EXPECT_FALSE(IsStreamCapturing(/*device_index=*/-1, stream_id));
  EXPECT_FALSE(IsStreamCapturing(/*device_index=*/100, stream_id));
}

TEST(StreamGraphCaptureTest, ReservedStreamsAreNotCapturingYet) {
  const c10::StreamId stream_id = NextStreamId(/*device_index=*/0);
  ASSERT_TRUE(TryReserveStreamGraphCapture(/*device_index=*/0, stream_id));
  const absl::Cleanup end_capture = [stream_id] {
    EndStreamGraphCapture(/*device_index=*/0, stream_id);
  };
  EXPECT_FALSE(IsStreamCapturing(/*device_index=*/0, stream_id));
  EXPECT_FALSE(IsStreamCapturedByCurrentThread(/*device_index=*/0, stream_id));
  EXPECT_FALSE(TryReserveStreamGraphCapture(/*device_index=*/0, stream_id));

  // Other threads cannot use a reserved stream.
  EXPECT_FALSE(IsStreamCapturedByAnotherThread(/*device_index=*/0, stream_id));
  std::thread([stream_id] {
    EXPECT_TRUE(IsStreamCapturedByAnotherThread(/*device_index=*/0, stream_id));
  }).join();

  ActivateStreamGraphCapture(/*device_index=*/0, stream_id);
  EXPECT_TRUE(IsStreamCapturing(/*device_index=*/0, stream_id));
  EXPECT_TRUE(IsStreamCapturedByCurrentThread(/*device_index=*/0, stream_id));
}

TEST(StreamGraphCaptureTest, InsertGraphBreakRejectsReservedAndActiveStreams) {
  const c10::StreamId stream_id = NextStreamId(/*device_index=*/0);
  ASSERT_TRUE(TryReserveStreamGraphCapture(/*device_index=*/0, stream_id));
  const absl::Cleanup end_capture = [stream_id] {
    EndStreamGraphCapture(/*device_index=*/0, stream_id);
  };

  std::thread([stream_id] {
    EXPECT_THAT(
        InsertGraphBreak(/*device_index=*/0, stream_id, /*must_materialize=*/{},
                         MaterializationReason::kExplicitSync,
                         GraphSplitMode::kSplitGraph),
        StatusIs(error::kFailedPrecondition));
  }).join();
  EXPECT_THAT(GetStreamGraphCaptureError(/*device_index=*/0, stream_id),
              IsOk());

  ActivateStreamGraphCapture(/*device_index=*/0, stream_id);
  std::thread([stream_id] {
    EXPECT_THAT(
        InsertGraphBreak(/*device_index=*/0, stream_id, /*must_materialize=*/{},
                         MaterializationReason::kExplicitSync,
                         GraphSplitMode::kSplitGraph),
        StatusIs(error::kFailedPrecondition));
  }).join();
  EXPECT_THAT(GetStreamGraphCaptureError(/*device_index=*/0, stream_id),
              IsOk());

  const absl::Status owner_status = InsertGraphBreak(
      /*device_index=*/0, stream_id, /*must_materialize=*/{},
      MaterializationReason::kExplicitSync, GraphSplitMode::kSplitGraph);
  EXPECT_THAT(owner_status, StatusIs(error::kFailedPrecondition));
  EXPECT_EQ(GetStreamGraphCaptureError(/*device_index=*/0, stream_id),
            owner_status);
}

class CrossThreadStreamOpsTest : public EventsQueueTest,
                                 public testing::WithParamInterface<bool> {};

TEST_P(CrossThreadStreamOpsTest, RejectsReservedAndActiveStreams) {
  const bool activate_capture = GetParam();
  ClearAllStreams();
  ResetRepeatedOpsHeuristicState();
  ScopedPythonContextCapturer capturer(OpName::kEmpty);
  constexpr c10::DeviceIndex kDeviceIndex = 0;
  const c10::StreamId capture_stream_id = NextStreamId(kDeviceIndex);
  const Shape shape(Dimensions{8}, mlir::ElementType::F32);

  TT_ASSERT_OK_AND_ASSIGN(
      DeviceBufferRef materialized_src,
      HostToDeviceTransfer::FromZeroes(mlir::ElementType::UI8, {1}).Run());
  ASSERT_THAT(materialized_src.Synchronize(), IsOk());

  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<DeviceBufferRef> fill_refs,
      DeviceBufferList::CreateDeferred(
          OpName::kAdd,
          [](mlir::MlirBuilder& builder,
             absl::Span<mlir::MlirOp>) -> absl::StatusOr<DynamicMlirOpResults> {
            return DynamicMlirOpResults{
                BuildFillUninitialized(builder, mlir::ElementType::F32, {8})};
          },
          {}, OpParamCacheKeys::Empty(), {shape}));
  TT_ASSERT_OK_AND_ASSIGN(
      auto traversal,
      Traversal::Create(std::vector<DeviceBufferRef>{fill_refs[0]}));
  const auto mlir_ctx = MakeMlirContext();
  TT_ASSERT_OK_AND_ASSIGN(
      ExecutionTask task,
      ExecutionTask::FromTraversal(
          std::move(traversal), *mlir_ctx,
          GetCompilationSpec(CompilationMode::kFastCompile)));

  EventSnapshot ready_snapshot(kDeviceIndex, /*stream_id=*/0);
  ready_snapshot.Start(xla::Future<void>(absl::OkStatus()));

  // Record 4 repeated ops on `capture_stream_id` with breaks suspended before
  // starting capture so `ResumeRepeatedOpsGraphBreaks` on the worker thread can
  // be verified to preserve both `repeated_ops_graph_breaks_suspended_` and
  // `repeated_ops_graph_break_requested_`.
  {
    const c10::StreamId prev_stream_id =
        ExchangeCurrentStreamId(kDeviceIndex, capture_stream_id);
    const absl::Cleanup restore_stream = [prev_stream_id] {
      ExchangeCurrentStreamId(kDeviceIndex, prev_stream_id);
    };
    TT_ASSERT_OK_AND_ASSIGN(
        std::vector<DeviceBufferRef> cap_rep_refs,
        DeviceBufferList::CreateDeferred(OpName::kAdd, DummyBuilder, {},
                                         OpParamCacheKeys::Empty(), {shape}));
    for (int i = 0; i < 4; ++i) {
      ASSERT_THAT(
          RecordDeferredOpAndDetectRepetition(
              cap_rep_refs[0].device_buffer_list(),
              RepeatedOpsBreakPolicy::kSuspend, GraphSplitMode::kSplitGraph),
          IsOkAndHolds(false));
    }
  }

  ASSERT_TRUE(TryReserveStreamGraphCapture(kDeviceIndex, capture_stream_id));
  bool capture_ended = false;
  const absl::Cleanup end_capture = [capture_stream_id, &capture_ended] {
    if (!capture_ended) {
      EndStreamGraphCapture(kDeviceIndex, capture_stream_id);
    }
  };
  if (activate_capture) {
    ActivateStreamGraphCapture(kDeviceIndex, capture_stream_id);
  }

  struct WorkerResults {
    absl::Status h2d_status;
    absl::Status d2h_status;
    absl::Status blocking_d2h_status;
    char dst = 0;
    absl::Status record_status;
    absl::StatusOr<std::optional<EventSnapshot>> record_if_not_captured_status;
    absl::Status wait_status;
    absl::Status deferred_created_status;
    absl::Status deferred_break_status;
    absl::Status deferred_snapshot_status;
    absl::Status deferred_rep_status;
    absl::Status compiled_task_status;
    absl::StatusOr<bool> insert_break_if_not_captured_status;
    absl::Status mark_stream_active_status;
    bool resume_returned = true;
  } results;

  auto [active_promise, active_future] = xla::MakePromise<void>();
  auto [reattach_promise, reattach_future] = xla::MakePromise<void>();
  bool reattach_settled = false;
  const absl::Cleanup complete_promises = [&active_promise, &reattach_promise,
                                           &reattach_settled] {
    active_promise.Set(absl::OkStatus());
    if (!reattach_settled) {
      reattach_promise.Set(absl::OkStatus());
    }
  };

  std::thread([&, capture_stream_id, task = std::move(task),
               active_future = std::move(active_future),
               reattach_future = std::move(reattach_future)]() mutable {
    ScopedPythonContextCapturer worker_capturer(OpName::kAdd);
    const c10::StreamId prev_stream_id =
        ExchangeCurrentStreamId(kDeviceIndex, capture_stream_id);
    const absl::Cleanup restore_stream = [prev_stream_id] {
      ExchangeCurrentStreamId(kDeviceIndex, prev_stream_id);
    };

    auto h2d = HostToDeviceTransfer::FromZeroes(mlir::ElementType::UI8, {1});
    results.h2d_status = ScheduleHostToDeviceTransfer(std::move(h2d)).status();

    auto d2h = DeviceToHostTransfer::IntoBytes(materialized_src, &results.dst);
    results.d2h_status = ScheduleDeviceToHostTransfer(std::move(d2h));
    auto blocking_d2h =
        DeviceToHostTransfer::IntoBytes(materialized_src, &results.dst);
    results.blocking_d2h_status =
        ScheduleDeviceToHostTransferAndRecordSnapshot(
            std::move(blocking_d2h), /*must_materialize=*/{},
            MaterializationReason::kCpuTransfer, GraphSplitMode::kSplitGraph)
            .status();

    results.record_status =
        EventSnapshot::Record(kDeviceIndex, capture_stream_id).status();
    results.record_if_not_captured_status =
        EventSnapshot::RecordIfNotCapturedByAnotherThread(
            kDeviceIndex, capture_stream_id, /*must_materialize=*/{},
            MaterializationReason::kExplicitSync, GraphSplitMode::kSplitGraph);
    results.insert_break_if_not_captured_status =
        InsertGraphBreakIfNotCapturedByAnotherThread(
            kDeviceIndex, capture_stream_id, /*must_materialize=*/{},
            MaterializationReason::kExplicitSync, GraphSplitMode::kSplitGraph);

    results.wait_status =
        InsertStreamWait(kDeviceIndex, capture_stream_id, ready_snapshot);

    auto cap_refs = DeviceBufferList::CreateDeferred(
        OpName::kAdd, DummyBuilder, {}, OpParamCacheKeys::Empty(), {shape});
    if (cap_refs.ok()) {
      const SharedDeviceBufferList& cap_list =
          (*cap_refs)[0].device_buffer_list();
      results.deferred_created_status = RecordDeferredOpCreated(cap_list);
      results.deferred_break_status = RecordDeferredOpAndInsertGraphBreak(
          cap_list, MaterializationReason::kDebugMode,
          GraphSplitMode::kFullGraph);
      results.deferred_snapshot_status =
          RecordDeferredOpAndRequestSnapshot(cap_list,
                                             MaterializationReason::kDebugMode,
                                             GraphSplitMode::kFullGraph)
              .status();
      results.deferred_rep_status =
          RecordDeferredOpAndDetectRepetition(cap_list,
                                              RepeatedOpsBreakPolicy::kSuspend,
                                              GraphSplitMode::kSplitGraph)
              .status();
    } else {
      results.deferred_created_status = cap_refs.status();
    }
    results.resume_returned =
        ResumeRepeatedOpsGraphBreaks(kDeviceIndex, capture_stream_id);
    results.compiled_task_status = RecordCompiledExecutionTask(
        std::move(task), kDeviceIndex, capture_stream_id,
        EagerMode::kDeferAndFuse);
    results.mark_stream_active_status = internal::MarkStreamActive(
        kDeviceIndex, capture_stream_id, std::move(active_future));
    internal::ReattachStreamCompletionFuture(kDeviceIndex, capture_stream_id,
                                             std::move(reattach_future));
  }).join();

  EXPECT_THAT(results.h2d_status, StatusIs(error::kFailedPrecondition));
  EXPECT_THAT(results.d2h_status, StatusIs(error::kFailedPrecondition));
  EXPECT_THAT(results.blocking_d2h_status,
              StatusIs(error::kFailedPrecondition));
  EXPECT_EQ(results.dst, 0);
  EXPECT_THAT(results.record_status, StatusIs(error::kFailedPrecondition));
  EXPECT_THAT(results.record_if_not_captured_status,
              IsOkAndHolds(std::nullopt));
  EXPECT_THAT(results.insert_break_if_not_captured_status, IsOkAndHolds(false));
  EXPECT_THAT(results.wait_status, StatusIs(error::kFailedPrecondition));
  EXPECT_THAT(results.deferred_created_status,
              StatusIs(error::kFailedPrecondition));
  EXPECT_THAT(results.deferred_break_status,
              StatusIs(error::kFailedPrecondition));
  EXPECT_THAT(results.deferred_snapshot_status,
              StatusIs(error::kFailedPrecondition));
  EXPECT_THAT(results.deferred_rep_status,
              StatusIs(error::kFailedPrecondition));
  EXPECT_THAT(results.compiled_task_status,
              StatusIs(error::kFailedPrecondition));
  EXPECT_THAT(results.mark_stream_active_status,
              StatusIs(error::kFailedPrecondition));
  EXPECT_FALSE(results.resume_returned);
  EXPECT_TRUE(
      GetReadyWork(kDeviceIndex, capture_stream_id).ready_work_items.empty());

  EndStreamGraphCapture(kDeviceIndex, capture_stream_id);
  capture_ended = true;

  // The suspended break requested before capture must remain intact because the
  // worker thread's ResumeRepeatedOpsGraphBreaks returned early.
  EXPECT_TRUE(ResumeRepeatedOpsGraphBreaks(kDeviceIndex, capture_stream_id));
  EXPECT_FALSE(ResumeRepeatedOpsGraphBreaks(kDeviceIndex, capture_stream_id));

  // Verify the rejected MarkStreamActive call did not insert `active_future`,
  // while ReattachStreamCompletionFuture preserved `reattach_future`.
  (void)GetReadyWork(kDeviceIndex, capture_stream_id);
  EXPECT_THAT(EventSnapshot::Record(kDeviceIndex, capture_stream_id).status(),
              IsOk());
  const std::vector<ReadyWorkItem> post_capture_work =
      GetReadyWork(kDeviceIndex, capture_stream_id).ready_work_items;
  ASSERT_EQ(post_capture_work.size(), 1);
  ASSERT_TRUE(std::holds_alternative<SnapshotRequest>(post_capture_work[0]));
  const auto& snapshot_futures =
      std::get<SnapshotRequest>(post_capture_work[0]).futures;
  ASSERT_EQ(snapshot_futures.size(), 1);
  EXPECT_FALSE(snapshot_futures[0].IsReady());
  reattach_settled = true;
  reattach_promise.Set(absl::OkStatus());
  EXPECT_THAT(snapshot_futures[0].Await(), IsOk());
}

INSTANTIATE_TEST_SUITE_P(ReservedAndActive, CrossThreadStreamOpsTest,
                         testing::Bool(),
                         [](const testing::TestParamInfo<bool>& info) {
                           return info.param ? "Active" : "Reserved";
                         });

TEST_F(EventsQueueTest, AtomicRecordAndMaterializeHelpersQueueReadyWork) {
  ClearAllStreams();
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  constexpr c10::DeviceIndex kDeviceIndex = 0;
  const c10::StreamId stream_id = NextStreamId(kDeviceIndex);
  const c10::StreamId prev_stream_id =
      ExchangeCurrentStreamId(kDeviceIndex, stream_id);
  const absl::Cleanup restore_stream = [prev_stream_id] {
    ExchangeCurrentStreamId(kDeviceIndex, prev_stream_id);
  };

  const Shape shape(Dimensions{8}, mlir::ElementType::F32);
  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<DeviceBufferRef> refs_break,
      DeviceBufferList::CreateDeferred(OpName::kAdd, DummyBuilder, {},
                                       OpParamCacheKeys::Empty(), {shape}));
  const SharedDeviceBufferList list_break = refs_break[0].device_buffer_list();
  ASSERT_THAT(RecordDeferredOpAndInsertGraphBreak(
                  list_break, MaterializationReason::kDebugMode,
                  GraphSplitMode::kFullGraph),
              IsOk());
  std::vector<ReadyWorkItem> ready_work =
      GetReadyWork(kDeviceIndex, stream_id).ready_work_items;
  ASSERT_EQ(ready_work.size(), 1);
  ASSERT_TRUE(std::holds_alternative<EagerExecution>(ready_work[0]));
  EXPECT_THAT(std::get<EagerExecution>(ready_work[0]).must_execute,
              testing::ElementsAre(list_break));
  EXPECT_THAT(std::get<EagerExecution>(ready_work[0]).must_materialize,
              testing::ElementsAre(list_break));

  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<DeviceBufferRef> refs_snap,
      DeviceBufferList::CreateDeferred(OpName::kAdd, DummyBuilder, {},
                                       OpParamCacheKeys::Empty(), {shape}));
  const SharedDeviceBufferList list_snap = refs_snap[0].device_buffer_list();
  ASSERT_THAT(RecordDeferredOpAndRequestSnapshot(
                  list_snap, MaterializationReason::kDebugMode,
                  GraphSplitMode::kFullGraph)
                  .status(),
              IsOk());
  ready_work = GetReadyWork(kDeviceIndex, stream_id).ready_work_items;
  ASSERT_EQ(ready_work.size(), 2);
  EXPECT_TRUE(std::holds_alternative<EagerExecution>(ready_work[0]));
  EXPECT_TRUE(std::holds_alternative<SnapshotRequest>(ready_work[1]));

  // Atomic repeated-op break insertion (both immediate and on resume).
  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<DeviceBufferRef> refs_a,
      DeviceBufferList::CreateDeferred(OpName::kAdd, DummyBuilder, {},
                                       OpParamCacheKeys::Empty(), {shape}));
  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<DeviceBufferRef> refs_b,
      DeviceBufferList::CreateDeferred(OpName::kBaddbmmDtype, DummyBuilder, {},
                                       OpParamCacheKeys::Empty(), {shape}));
  const SharedDeviceBufferList list_a = refs_a[0].device_buffer_list();
  const SharedDeviceBufferList list_b = refs_b[0].device_buffer_list();
  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(
                  list_a, RepeatedOpsBreakPolicy::kPreserve,
                  GraphSplitMode::kSplitGraph),
              IsOkAndHolds(false));
  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(
                  list_b, RepeatedOpsBreakPolicy::kPreserve,
                  GraphSplitMode::kSplitGraph),
              IsOkAndHolds(false));
  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(
                  list_a, RepeatedOpsBreakPolicy::kPreserve,
                  GraphSplitMode::kSplitGraph),
              IsOkAndHolds(false));
  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(
                  list_b, RepeatedOpsBreakPolicy::kPreserve,
                  GraphSplitMode::kSplitGraph),
              IsOkAndHolds(true));
  ready_work = GetReadyWork(kDeviceIndex, stream_id).ready_work_items;
  ASSERT_EQ(ready_work.size(), 1);
  EXPECT_TRUE(std::holds_alternative<EagerExecution>(ready_work[0]));

  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(
                  list_a, RepeatedOpsBreakPolicy::kSuspend,
                  GraphSplitMode::kSplitGraph),
              IsOkAndHolds(false));
  EXPECT_THAT(RecordDeferredOpAndDetectRepetition(
                  list_b, RepeatedOpsBreakPolicy::kSuspend,
                  GraphSplitMode::kSplitGraph),
              IsOkAndHolds(false));
  EXPECT_TRUE(GetReadyWork(kDeviceIndex, stream_id).ready_work_items.empty());
  EXPECT_TRUE(ResumeRepeatedOpsGraphBreaks(kDeviceIndex, stream_id,
                                           GraphSplitMode::kSplitGraph));
  ready_work = GetReadyWork(kDeviceIndex, stream_id).ready_work_items;
  ASSERT_EQ(ready_work.size(), 1);
  EXPECT_TRUE(std::holds_alternative<EagerExecution>(ready_work[0]));
}

TEST_F(EventsQueueTest,
       RecordDeviceSnapshotsSyncsReservedStreamsAndSkipsActiveCaptureStreams) {
  ClearAllStreams();
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  constexpr c10::DeviceIndex kDeviceIndex = 0;
  const c10::StreamId capture_stream_id = NextStreamId(kDeviceIndex);
  const c10::StreamId other_stream_id = NextStreamId(kDeviceIndex);
  // Ensure `other_stream_id` has initialized StreamState.
  EXPECT_TRUE(
      GetReadyWork(kDeviceIndex, other_stream_id).ready_work_items.empty());

  ASSERT_TRUE(TryReserveStreamGraphCapture(kDeviceIndex, capture_stream_id));
  const absl::Cleanup end_capture = [capture_stream_id] {
    EndStreamGraphCapture(kDeviceIndex, capture_stream_id);
  };

  // While `capture_stream_id` is in `kReserved`, a cross-thread device sync
  // still snapshots it so pre-capture work flushing on `capture_stream_id` is
  // awaited.
  std::vector<c10::StreamId> reserved_snapshot_streams;
  std::thread([&reserved_snapshot_streams] {
    for (const EventSnapshot& snap : RecordDeviceSnapshots(kDeviceIndex)) {
      reserved_snapshot_streams.push_back(snap.stream_id());
    }
  }).join();
  EXPECT_THAT(reserved_snapshot_streams,
              testing::ElementsAre(0, capture_stream_id, other_stream_id));
  // Drain the snapshot requests queued above.
  for (const c10::StreamId sid : reserved_snapshot_streams) {
    EXPECT_EQ(GetReadyWork(kDeviceIndex, sid).ready_work_items.size(), 1);
  }

  // Once `capture_stream_id` is `kActive`, a cross-thread device sync skips it
  // without executing its captured deferred ops, while still snapshotting
  // stream 0 and `other_stream_id`.
  ActivateStreamGraphCapture(kDeviceIndex, capture_stream_id);
  SharedDeviceBufferList captured_list;
  {
    const c10::StreamId prev_stream_id =
        ExchangeCurrentStreamId(kDeviceIndex, capture_stream_id);
    const absl::Cleanup restore_stream = [prev_stream_id] {
      ExchangeCurrentStreamId(kDeviceIndex, prev_stream_id);
    };
    const Shape shape(Dimensions{8}, mlir::ElementType::F32);
    TT_ASSERT_OK_AND_ASSIGN(
        std::vector<DeviceBufferRef> captured_refs,
        DeviceBufferList::CreateDeferred(OpName::kAdd, DummyBuilder, {},
                                         OpParamCacheKeys::Empty(), {shape}));
    captured_list = captured_refs[0].device_buffer_list();
    ASSERT_THAT(RecordDeferredOpCreated(captured_list), IsOk());
  }

  std::vector<c10::StreamId> active_snapshot_streams;
  std::thread([&active_snapshot_streams] {
    for (const EventSnapshot& snap : RecordDeviceSnapshots(kDeviceIndex)) {
      active_snapshot_streams.push_back(snap.stream_id());
    }
  }).join();
  EXPECT_THAT(active_snapshot_streams,
              testing::ElementsAre(0, other_stream_id));
  EXPECT_TRUE(
      GetReadyWork(kDeviceIndex, capture_stream_id).ready_work_items.empty());
  const std::vector<SharedDeviceBufferList> must_materialize = {captured_list};
  EXPECT_EQ(ExtractCapturedTraversals(kDeviceIndex, capture_stream_id,
                                      must_materialize)
                .size(),
            1);
}

TEST(StreamGraphCaptureTest, RecordsWhetherTheOwnerThreadExited) {
  const c10::StreamId stream_id = NextStreamId(/*device_index=*/0);
  ASSERT_TRUE(TryBeginStreamGraphCapture(/*device_index=*/0, stream_id));
  absl::Cleanup end_capture = [stream_id] {
    EndStreamGraphCapture(/*device_index=*/0, stream_id);
  };
  // Only the owner thread records that it exits.
  std::thread([stream_id] {
    MarkStreamGraphCaptureOwnerExited(/*device_index=*/0, stream_id);
  }).join();
  EXPECT_FALSE(HasStreamGraphCaptureOwnerExited(/*device_index=*/0, stream_id));

  MarkStreamGraphCaptureOwnerExited(/*device_index=*/0, stream_id);
  EXPECT_TRUE(HasStreamGraphCaptureOwnerExited(/*device_index=*/0, stream_id));
  EXPECT_TRUE(IsStreamCapturing(/*device_index=*/0, stream_id));
  // A thread created later can get the id of the exited owner thread, like the
  // current thread here, so no thread owns the capture anymore.
  EXPECT_FALSE(IsStreamCapturedByCurrentThread(/*device_index=*/0, stream_id));
  EXPECT_TRUE(IsStreamCapturedByAnotherThread(/*device_index=*/0, stream_id));

  std::move(end_capture).Invoke();
  EXPECT_FALSE(HasStreamGraphCaptureOwnerExited(/*device_index=*/0, stream_id));
}
#if TT_TORCH_VERSION_GE(2, 12)  // PyTorch 2.12 added Stream::is_capturing().
TEST(StreamGraphCaptureTest, StreamsReportCapture) {
  // Links the TPU device guard, which c10::Stream::is_capturing() calls.
  ASSERT_THAT(AddTpuHooks(), IsOk());
  const c10::Device device(c10::DeviceType::PrivateUse1, /*index=*/0);
  const c10::StreamId stream_id = NextStreamId(/*device_index=*/0);
  const c10::Stream stream(c10::Stream::UNSAFE, device, stream_id);
  const c10::Stream default_stream(c10::Stream::DEFAULT, device);
  EXPECT_FALSE(stream.is_capturing());

  ASSERT_TRUE(TryBeginStreamGraphCapture(/*device_index=*/0, stream_id));
  EXPECT_TRUE(stream.is_capturing());
  EXPECT_FALSE(default_stream.is_capturing());

  EndStreamGraphCapture(/*device_index=*/0, stream_id);
  EXPECT_FALSE(stream.is_capturing());
}
#endif  // TT_TORCH_VERSION_GE(2, 12)

TEST(StreamGraphCaptureTest, TracksCaptureOwnerThread) {
  const c10::StreamId stream_id = NextStreamId(/*device_index=*/0);
  EXPECT_FALSE(IsStreamCapturedByCurrentThread(/*device_index=*/0, stream_id));

  ASSERT_TRUE(TryBeginStreamGraphCapture(/*device_index=*/0, stream_id));
  absl::Cleanup end_capture = [stream_id] {
    EndStreamGraphCapture(/*device_index=*/0, stream_id);
  };
  EXPECT_TRUE(IsStreamCapturedByCurrentThread(/*device_index=*/0, stream_id));
  EXPECT_FALSE(
      IsStreamCapturedByCurrentThread(/*device_index=*/0, /*stream_id=*/0));
  EXPECT_FALSE(IsStreamCapturedByCurrentThread(/*device_index=*/0,
                                               /*stream_id=*/1'000'000'000));
  EXPECT_FALSE(IsStreamCapturedByCurrentThread(/*device_index=*/1, stream_id));

  std::thread([stream_id] {
    EXPECT_FALSE(
        IsStreamCapturedByCurrentThread(/*device_index=*/0, stream_id));
  }).join();

  std::move(end_capture).Invoke();
  EXPECT_FALSE(IsStreamCapturedByCurrentThread(/*device_index=*/0, stream_id));
}

TEST(StreamGraphCaptureTest, InvalidatesAndRetainsFirstCaptureError) {
  const c10::StreamId stream_id = NextStreamId(/*device_index=*/0);
  InvalidateStreamGraphCapture(/*device_index=*/0, stream_id,
                               TT_ERROR(error::kInternal) << "ignored");
  EXPECT_THAT(GetStreamGraphCaptureError(/*device_index=*/0, stream_id),
              IsOk());
  EXPECT_TRUE(GetStreamGraphCaptureError(/*device_index=*/0,
                                         /*stream_id=*/1'000'000'000)
                  .ok());

  ASSERT_TRUE(TryBeginStreamGraphCapture(/*device_index=*/0, stream_id));
  absl::Cleanup end_capture = [stream_id] {
    EndStreamGraphCapture(/*device_index=*/0, stream_id);
  };
  const absl::Status first_error = TT_ERROR(error::kInternal) << "first";
  const absl::Status second_error = TT_ERROR(error::kInternal) << "second";
  InvalidateStreamGraphCapture(/*device_index=*/0, stream_id, first_error);
  InvalidateStreamGraphCapture(/*device_index=*/0, stream_id, second_error);

  EXPECT_TRUE(IsStreamCapturing(/*device_index=*/0, stream_id));
  EXPECT_TRUE(IsStreamCapturedByCurrentThread(/*device_index=*/0, stream_id));
  EXPECT_EQ(GetStreamGraphCaptureError(/*device_index=*/0, stream_id),
            first_error);

  std::move(end_capture).Invoke();
  EXPECT_THAT(GetStreamGraphCaptureError(/*device_index=*/0, stream_id),
              IsOk());

  // Clearing all streams also ends capture and resets its error.
  ASSERT_TRUE(TryBeginStreamGraphCapture(/*device_index=*/0, stream_id));
  InvalidateStreamGraphCapture(/*device_index=*/0, stream_id, first_error);
  ClearAllStreams();
  EXPECT_FALSE(IsStreamCapturing(/*device_index=*/0, stream_id));
  EXPECT_FALSE(IsStreamCapturedByCurrentThread(/*device_index=*/0, stream_id));
  EXPECT_THAT(GetStreamGraphCaptureError(/*device_index=*/0, stream_id),
              IsOk());
}

TEST_F(EventsQueueTest, ExtractsCapturedTraversalsAsFullGraph) {
  ClearAllStreams();
  ScopedPythonContextCapturer capturer(OpName::kEmpty);
  const c10::StreamId stream_id = NextStreamId(/*device_index=*/0);
  const StreamId prev_stream_id =
      ExchangeCurrentStreamId(/*device_index=*/0, stream_id);
  const absl::Cleanup restore_stream = [prev_stream_id] {
    ExchangeCurrentStreamId(/*device_index=*/0, prev_stream_id);
  };

  const Shape shape(Dimensions{8}, mlir::ElementType::F32);
  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<DeviceBufferRef> refs_a,
      DeviceBufferList::CreateDeferred(OpName::kAdd, DummyBuilder, {},
                                       OpParamCacheKeys::Empty(), {shape}));
  const DeviceBufferRef ref_a = refs_a[0];
  ASSERT_THAT(RecordDeferredOpCreated(ref_a.device_buffer_list()), IsOk());

  {
    TT_ASSERT_OK_AND_ASSIGN(
        std::vector<DeviceBufferRef> dead_refs,
        DeviceBufferList::CreateDeferred(OpName::kAdd, DummyBuilder, {},
                                         OpParamCacheKeys::Empty(), {shape}));
    ASSERT_THAT(RecordDeferredOpCreated(dead_refs[0].device_buffer_list()),
                IsOk());
  }

  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<DeviceBufferRef> refs_b,
      DeviceBufferList::CreateDeferred(OpName::kAdd, DummyBuilder, {ref_a},
                                       OpParamCacheKeys::Empty(), {shape}));
  const DeviceBufferRef ref_b = refs_b[0];
  ASSERT_THAT(RecordDeferredOpCreated(ref_b.device_buffer_list()), IsOk());

  const std::vector<SharedDeviceBufferList> must_materialize = {
      ref_b.device_buffer_list()};
  std::vector<std::unique_ptr<Traversal>> traversals =
      ExtractCapturedTraversals(/*device_index=*/0, stream_id,
                                must_materialize);
  ASSERT_EQ(traversals.size(), 1);
  EXPECT_THAT(traversals[0]->execution_order(),
              testing::ElementsAre(ref_a.device_buffer_list(),
                                   ref_b.device_buffer_list()));
  EXPECT_THAT(traversals[0]->outputs(), testing::ElementsAre(ref_b));
  EXPECT_TRUE(
      GetReadyWork(/*device_index=*/0, stream_id).ready_work_items.empty());
  EXPECT_TRUE(
      ExtractCapturedTraversals(/*device_index=*/0, stream_id, {}).empty());
}

TEST_F(EventsQueueTest,
       ActiveGraphCaptureRejectsWaitAndSkipsBreaksAndCollectivesOrder) {
  ClearAllStreams();
  ScopedPythonContextCapturer capturer(OpName::kDistributedAllReduce);
  constexpr c10::DeviceIndex kDeviceIndex = 0;
  const c10::StreamId capture_stream_id = NextStreamId(kDeviceIndex);
  const c10::StreamId other_stream_id = NextStreamId(kDeviceIndex);

  ASSERT_TRUE(TryReserveStreamGraphCapture(kDeviceIndex, capture_stream_id));
  const absl::Cleanup cleanup = [capture_stream_id] {
    EndStreamGraphCapture(kDeviceIndex, capture_stream_id);
    ClearAllStreams();
  };
  ActivateStreamGraphCapture(kDeviceIndex, capture_stream_id);

  const c10::StreamId prev_stream_id =
      ExchangeCurrentStreamId(kDeviceIndex, capture_stream_id);
  const absl::Cleanup restore_stream = [prev_stream_id] {
    ExchangeCurrentStreamId(kDeviceIndex, prev_stream_id);
  };

  // 1. Captured side-effecting ops (collectives) stay out of
  // GlobalCollectivesOrder and do not insert graph breaks on other streams.
  const Shape shape(Dimensions{8}, mlir::ElementType::F32);
  TT_ASSERT_OK_AND_ASSIGN(std::vector<DeviceBufferRef> collective_refs,
                          DeviceBufferList::CreateDeferred(
                              OpName::kDistributedAllReduce, DummyBuilder, {},
                              OpParamCacheKeys::Empty(), {shape}));
  ASSERT_THAT(RecordDeferredOpCreated(collective_refs[0].device_buffer_list()),
              IsOk());
  {
    ExchangeCurrentStreamId(kDeviceIndex, other_stream_id);
    const absl::Cleanup restore_capture_stream = [capture_stream_id] {
      ExchangeCurrentStreamId(kDeviceIndex, capture_stream_id);
    };
    TT_ASSERT_OK_AND_ASSIGN(
        std::vector<DeviceBufferRef> other_add_refs,
        DeviceBufferList::CreateDeferred(OpName::kAdd, DummyBuilder, {},
                                         OpParamCacheKeys::Empty(), {shape}));
    ASSERT_THAT(RecordDeferredOpCreated(other_add_refs[0].device_buffer_list()),
                IsOk());
    TT_ASSERT_OK_AND_ASSIGN(std::vector<DeviceBufferRef> other_collective_refs,
                            DeviceBufferList::CreateDeferred(
                                OpName::kDistributedAllReduce, DummyBuilder, {},
                                OpParamCacheKeys::Empty(), {shape}));
    ASSERT_THAT(
        RecordDeferredOpCreated(other_collective_refs[0].device_buffer_list()),
        IsOk());
    EXPECT_TRUE(
        GetReadyWork(kDeviceIndex, other_stream_id).ready_work_items.empty());
    ASSERT_THAT(InsertGraphBreak(kDeviceIndex, other_stream_id, {},
                                 MaterializationReason::kUnknown,
                                 GraphSplitMode::kFullGraph),
                IsOk());
    const ReadyWork other_ready_work =
        GetReadyWork(kDeviceIndex, other_stream_id);
    EXPECT_EQ(other_ready_work.ready_work_items.size(), 1);
    EXPECT_FALSE(other_ready_work.blocked_after.has_value());
  }

  // 2. Repeated-op detection and resumption return false when active capture
  // suppresses inserting a graph break.
  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<DeviceBufferRef> refs_a,
      DeviceBufferList::CreateDeferred(OpName::kAdd, DummyBuilder, {},
                                       OpParamCacheKeys::Empty(), {shape}));
  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<DeviceBufferRef> refs_b,
      DeviceBufferList::CreateDeferred(OpName::kBaddbmmDtype, DummyBuilder, {},
                                       OpParamCacheKeys::Empty(), {shape}));
  for (const RepeatedOpsBreakPolicy policy :
       {RepeatedOpsBreakPolicy::kPreserve, RepeatedOpsBreakPolicy::kSuspend}) {
    EXPECT_THAT(RecordDeferredOpAndDetectRepetition(
                    refs_a[0].device_buffer_list(), policy,
                    GraphSplitMode::kSplitGraph),
                IsOkAndHolds(false));
    EXPECT_THAT(RecordDeferredOpAndDetectRepetition(
                    refs_b[0].device_buffer_list(), policy,
                    GraphSplitMode::kSplitGraph),
                IsOkAndHolds(false));
    EXPECT_THAT(RecordDeferredOpAndDetectRepetition(
                    refs_a[0].device_buffer_list(), policy,
                    GraphSplitMode::kSplitGraph),
                IsOkAndHolds(false));
    EXPECT_THAT(RecordDeferredOpAndDetectRepetition(
                    refs_b[0].device_buffer_list(), policy,
                    GraphSplitMode::kSplitGraph),
                IsOkAndHolds(false));
  }
  EXPECT_FALSE(ResumeRepeatedOpsGraphBreaks(kDeviceIndex, capture_stream_id,
                                            GraphSplitMode::kSplitGraph));
  EXPECT_TRUE(
      GetReadyWork(kDeviceIndex, capture_stream_id).ready_work_items.empty());

  // 3. InsertStreamWait on an actively capturing stream fails closed without
  // draining captured deferred_ops_ into work_queue_.
  TT_ASSERT_OK_AND_ASSIGN(const EventSnapshot other_snap,
                          EventSnapshot::Record(kDeviceIndex, other_stream_id));
  EXPECT_THAT(InsertStreamWait(kDeviceIndex, capture_stream_id, other_snap),
              StatusIs(error::kFailedPrecondition));
  EXPECT_THAT(GetStreamGraphCaptureError(kDeviceIndex, capture_stream_id),
              StatusIs(error::kFailedPrecondition));
  EXPECT_TRUE(
      GetReadyWork(kDeviceIndex, capture_stream_id).ready_work_items.empty());
}

}  // namespace

}  // namespace torch_tpu
