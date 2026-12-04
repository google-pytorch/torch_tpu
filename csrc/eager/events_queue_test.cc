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
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/cleanup/cleanup.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "c10/core/Device.h"
#include "c10/core/Stream.h"
#include "csrc/common/cache_key.h"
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
#include "csrc/eager/materialize.h"
#include "csrc/eager/split_traversal.h"
#include "csrc/eager/structured_log_buffer.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/eager/tpu_hooks.h"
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
  RecordDeferredOpCreated(ref_a.device_buffer_list());
  ref_a.device_buffer_list()->IncrementLiveDataPtrs(ref_a.index());

  TT_ASSERT_OK_AND_ASSIGN(auto refs_b, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto ref_b = refs_b[0];
  RecordDeferredOpCreated(ref_b.device_buffer_list());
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
  RecordDeferredOpCreated(ref.device_buffer_list());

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
    RecordDeferredOpCreated(list_a);

    TT_ASSERT_OK_AND_ASSIGN(
        auto refs_b,
        DeviceBufferList::CreateDeferred(OpName::kAdd, DummyBuilder, {},
                                         OpParamCacheKeys::Empty(), {shape}));
    auto list_b = refs_b[0].device_buffer_list();
    RecordDeferredOpCreated(list_b);

    TT_ASSERT_OK_AND_ASSIGN(
        auto refs_c,
        DeviceBufferList::CreateDeferred(OpName::kAdd, DummyBuilder, {},
                                         OpParamCacheKeys::Empty(), {shape}));
    auto list_c = refs_c[0].device_buffer_list();
    RecordDeferredOpCreated(list_c);
  }

  // Create a fourth, non-dead node and request a traversal plan for it.
  TT_ASSERT_OK_AND_ASSIGN(auto refs_d, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto ref_d = refs_d[0];
  auto list_d = ref_d.device_buffer_list();
  RecordDeferredOpCreated(list_d);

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
    RecordDeferredOpCreated(list_a);
    dead_a_ptr = list_a.get();

    TT_ASSERT_OK_AND_ASSIGN(
        auto refs_b,
        DeviceBufferList::CreateDeferred(OpName::kAdd, DummyBuilder, {ref_a},
                                         OpParamCacheKeys::Empty(), {shape}));
    auto ref_b = refs_b[0];
    auto list_b = refs_b[0].device_buffer_list();
    RecordDeferredOpCreated(list_b);
    dead_b_ptr = list_b.get();

    TT_ASSERT_OK_AND_ASSIGN(
        auto refs_c, DeviceBufferList::CreateDeferred(
                         OpName::kDistributedAllReduce, DummyBuilder, {ref_b},
                         OpParamCacheKeys::Empty(), {shape}));
    auto list_c = refs_c[0].device_buffer_list();
    RecordDeferredOpCreated(list_c);
    dead_c_ptr = list_c.get();
  }

  // Create a fourth, non-dead node and request a snapshot for it.
  TT_ASSERT_OK_AND_ASSIGN(auto refs_d, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto ref_d = refs_d[0];
  auto list_d = ref_d.device_buffer_list();
  RecordDeferredOpCreated(list_d);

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
  RecordDeferredOpCreated(empty_list);
  empty_list->IncrementLiveDataPtrs(empty_ref.index());

  // Create a non-empty deferred tensor that does not rely on the empty tensor.
  TT_ASSERT_OK_AND_ASSIGN(
      auto non_empty_refs,
      DeviceBufferList::CreateDeferred(OpName::kAdd, DummyBuilder, {},
                                       OpParamCacheKeys::Empty(), {shape}));
  auto non_empty_ref = non_empty_refs[0];
  auto non_empty_list = non_empty_ref.device_buffer_list();
  RecordDeferredOpCreated(non_empty_list);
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
  RecordDeferredOpCreated(list_a);

  TT_ASSERT_OK_AND_ASSIGN(auto refs_b, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {ref_a},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto ref_b = refs_b[0];
  auto list_b = ref_b.device_buffer_list();
  RecordDeferredOpCreated(list_b);
  list_b->IncrementLiveDataPtrs(ref_b.index());

  ExchangeCurrentDeviceIndex(device_index + 1);

  TT_ASSERT_OK_AND_ASSIGN(auto refs_c, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto ref_c = refs_c[0];
  auto list_c = ref_c.device_buffer_list();
  RecordDeferredOpCreated(list_c);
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
  RecordDeferredOpCreated(list_a);

  TT_ASSERT_OK_AND_ASSIGN(auto refs_b, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {ref_a},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto ref_b = refs_b[0];
  auto list_b = ref_b.device_buffer_list();
  RecordDeferredOpCreated(list_b);
  list_b->IncrementLiveDataPtrs(ref_b.index());

  const auto non_default_stream_id = NextStreamId(device_index);
  const auto default_stream_id =
      ExchangeCurrentStreamId(device_index, non_default_stream_id);

  TT_ASSERT_OK_AND_ASSIGN(auto refs_c, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto ref_c = refs_c[0];
  auto list_c = ref_c.device_buffer_list();
  RecordDeferredOpCreated(list_c);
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
  RecordDeferredOpCreated(list_a);

  TT_ASSERT_OK_AND_ASSIGN(auto refs_b, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {ref_a},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto ref_b = refs_b[0];
  auto list_b = ref_b.device_buffer_list();
  RecordDeferredOpCreated(list_b);
  list_b->IncrementLiveDataPtrs(ref_b.index());

  const auto non_default_stream_id = NextStreamId(device_index);
  const auto default_stream_id =
      ExchangeCurrentStreamId(device_index, non_default_stream_id);

  TT_ASSERT_OK_AND_ASSIGN(auto refs_c, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto ref_c = refs_c[0];
  auto list_c = ref_c.device_buffer_list();
  RecordDeferredOpCreated(list_c);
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

  internal::MarkStreamActive(device_index, stream_id, std::move(failed_future));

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

  internal::MarkStreamActive(device_index, stream_id, std::move(ok_future));

  ASSERT_TRUE(EventSnapshot::Record(device_index, stream_id).ok());
  auto ready_work = GetReadyWork(device_index, stream_id);

  ASSERT_EQ(ready_work.ready_work_items.size(), 0);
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
  RecordDeferredOpCreated(empty_list);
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
  RecordDeferredOpCreated(empty_list);
  empty_list->IncrementLiveDataPtrs(empty_ref.index());
  const auto device_index = empty_list->device_index();
  const auto stream_id = empty_list->stream_id();

  // A normal device materialization does not materialize the empty tensor.
  RecordDeviceSnapshots(device_index);
  auto ready_work = GetReadyWork(device_index, stream_id);
  ASSERT_EQ(ready_work.ready_work_items.size(), 0);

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
  RecordDeferredOpCreated(list_a);

  (void)EventSnapshot::Record(list_a->device_index(), list_a->stream_id(), {});

  TT_ASSERT_OK_AND_ASSIGN(auto refs_b, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto ref_b = refs_b[0];
  auto list_b = ref_b.device_buffer_list();
  RecordDeferredOpCreated(list_b);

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
  RecordDeferredOpCreated(list_a);

  ASSERT_TRUE(InsertGraphBreak(list_a->device_index(), list_a->stream_id(),
                               {list_a}, MaterializationReason::kUnknown,
                               GraphSplitMode::kSplitGraph)
                  .ok());

  TT_ASSERT_OK_AND_ASSIGN(auto refs_b, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto ref_b = refs_b[0];
  auto list_b = ref_b.device_buffer_list();
  RecordDeferredOpCreated(list_b);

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
  RecordDeferredOpCreated(list_a);

  (void)EventSnapshot::Record(list_a->device_index(), list_a->stream_id(), {});

  // Enqueue an op after the snapshot, but don't request a second snapshot.
  TT_ASSERT_OK_AND_ASSIGN(auto refs_b, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto ref_b = refs_b[0];
  auto list_b = ref_b.device_buffer_list();
  RecordDeferredOpCreated(list_b);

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
  RecordDeferredOpCreated(list_single);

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
  RecordDeferredOpCreated(list_op);

  TT_ASSERT_OK_AND_ASSIGN(
      auto empty_refs,
      DeviceBufferList::CreateDeferred(OpName::kEmptyMemoryFormat, DummyBuilder,
                                       {}, OpParamCacheKeys::Empty(), {shape}));
  auto empty_ref = empty_refs[0];
  auto empty_list = empty_ref.device_buffer_list();
  RecordDeferredOpCreated(empty_list);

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
      RecordDeferredOpCreated(refs[0].device_buffer_list());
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
  internal::MarkStreamActive(device_index, stream_id, std::move(future));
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
  internal::MarkStreamActive(device_index, stream_id, future);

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
  internal::MarkStreamActive(device_index, default_stream_id,
                             std::move(future));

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
  InsertStreamWait(device_index, other_stream_id, std::move(snapshot));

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
  internal::MarkStreamActive(device_index, default_stream_id,
                             std::move(future));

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
  InsertStreamWait(device_index, other_stream_id, std::move(snapshot));

  // Schedule a transfer on the other stream.
  std::vector<char> dst = {0x00};
  auto d2h_transfer = DeviceToHostTransfer::IntoBytes(constant_ref, dst.data());
  ScheduleDeviceToHostTransfer(std::move(d2h_transfer));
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
  internal::MarkStreamActive(device_index, stream_id, std::move(future));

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
  internal::MarkStreamActive(device_index, stream_id, std::move(future));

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
  RecordDeferredOpCreated(ref_a.device_buffer_list());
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
  InsertStreamWait(device_index, other_stream_id, std::move(snapshot));

  TT_ASSERT_OK_AND_ASSIGN(auto refs_b, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto ref_b = refs_b[0];
  RecordDeferredOpCreated(ref_b.device_buffer_list());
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
  RecordDeferredOpCreated(ref_a.device_buffer_list());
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
  RecordDeferredOpCreated(ref_b.device_buffer_list());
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
  RecordDeferredOpCreated(ref_a.device_buffer_list());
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
  RecordDeferredOpCreated(ref_b.device_buffer_list());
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

TEST_F(EventsQueueTest, StreamStateQueryWhileProcessing) {
  ClearAllStreams();
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();

  // The stream is initially not active; query() returns true.
  EXPECT_EQ(QueryStreamImpl(device_index, stream_id),
            QueryStreamResult::kSuccess);

  auto [promise, future] = xla::MakePromise<void>();
  internal::MarkStreamActive(device_index, stream_id, std::move(future));

  // The stream is waiting on the injected future.
  EXPECT_EQ(QueryStreamImpl(device_index, stream_id),
            QueryStreamResult::kWaitingForCompletion);

  TT_ASSERT_OK_AND_ASSIGN(auto snapshot,
                          EventSnapshot::Record(device_index, stream_id));
  auto ready_work = GetReadyWork(device_index, stream_id);
  ASSERT_EQ(ready_work.ready_work_items.size(), 1);
  ASSERT_TRUE(
      std::holds_alternative<SnapshotRequest>(ready_work.ready_work_items[0]));
  auto& snapshot_request =
      std::get<SnapshotRequest>(ready_work.ready_work_items[0]);
  EXPECT_EQ(snapshot_request.snapshot_to_start, snapshot);
  ASSERT_EQ(snapshot_request.futures.size(), 1);

  // The stream is still being processed so it is still not active.
  EXPECT_EQ(QueryStreamImpl(device_index, stream_id),
            QueryStreamResult::kWaitingForCompletion);

  // Starting the snapshot does not complete it, query is still false.
  snapshot_request.snapshot_to_start.Start(
      std::move(snapshot_request.futures[0]));
  EXPECT_EQ(QueryStreamImpl(device_index, stream_id),
            QueryStreamResult::kWaitingForCompletion);

  // Finishing the processing does not complete the snapshot.
  WriteBackMaterializationFutures(device_index, stream_id, {});
  EXPECT_EQ(QueryStreamImpl(device_index, stream_id),
            QueryStreamResult::kWaitingForCompletion);

  // Only actually completing all work on the stream makes query return true.
  promise.Set(absl::OkStatus());
  EXPECT_EQ(QueryStreamImpl(device_index, stream_id),
            QueryStreamResult::kSuccess);
}

TEST_F(EventsQueueTest, NoOpEventsNotProcessed) {
  ClearAllStreams();
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();
  // We need to do a full sync here (not just ClearAllStreams) in case`
  // the materialization worker is doing work.
  TT_ASSERT_OK_AND_ASSIGN(auto sync_event,
                          EventSnapshot::Record(device_index, stream_id));
  ASSERT_TRUE(sync_event.Synchronize().ok());

  // Create a snapshot on a stream that is 100% empty.
  TT_ASSERT_OK_AND_ASSIGN(auto snapshot,
                          EventSnapshot::Record(device_index, stream_id));
  // It should immediately query as done.
  TT_ASSERT_OK_AND_ASSIGN(bool done, snapshot.Query());
  EXPECT_TRUE(done);

  // Later GetReadyWork does not return it as a request.
  auto ready_work = GetReadyWork(device_index, stream_id);
  EXPECT_TRUE(ready_work.ready_work_items.empty());
}

TEST_F(EventsQueueTest, StreamStateQueryWithPendingError) {
  ClearAllStreams();
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();

  // The stream is initially not active; query() returns true.
  EXPECT_EQ(QueryStreamImpl(device_index, stream_id),
            QueryStreamResult::kSuccess);

  auto [promise, future] = xla::MakePromise<void>();
  internal::MarkStreamActive(device_index, stream_id, std::move(future));

  // The stream is waiting on the injected future.
  EXPECT_EQ(QueryStreamImpl(device_index, stream_id),
            QueryStreamResult::kWaitingForCompletion);

  // The injected future fails.
  promise.Set(TT_ERROR(error::kAborted) << "test error");

  // Query returns true, as the stream will report an error on the next sync.
  EXPECT_EQ(QueryStreamImpl(device_index, stream_id),
            QueryStreamResult::kError);
}

TEST_F(EventsQueueTest, StreamStateQueryWithStreamDependency) {
  ClearAllStreams();
  ScopedPythonContextCapturer capturer(OpName::kEmpty);
  Shape shape(Dimensions{8}, mlir::ElementType::F32);
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();

  // The stream is initially not active; query() returns true.
  EXPECT_EQ(QueryStreamImpl(device_index, stream_id),
            QueryStreamResult::kSuccess);

  // Create some work on this stream.
  TT_ASSERT_OK_AND_ASSIGN(auto refs_a, DeviceBufferList::CreateDeferred(
                                           OpName::kAdd, DummyBuilder, {},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto ref_a = refs_a[0];
  RecordDeferredOpCreated(ref_a.device_buffer_list());

  // Querying the current stream shows that a materialization is needed to
  // resolve the deferred op.
  EXPECT_EQ(QueryStreamImpl(device_index, stream_id),
            QueryStreamResult::kNeedsMaterialize);

  // Record an event on the stream.
  TT_ASSERT_OK_AND_ASSIGN(auto snapshot,
                          EventSnapshot::Record(device_index, stream_id));
  // The event needs to be pulled and processed by the materialization worker.
  EXPECT_EQ(QueryStreamImpl(device_index, stream_id),
            QueryStreamResult::kNeedsMaterialize);

  // Create a new stream and switch to it.
  const auto other_stream_id = NextStreamId(device_index);
  ExchangeCurrentStreamId(device_index, other_stream_id);
  absl::Cleanup cleanup = [device_index, stream_id] {
    ExchangeCurrentStreamId(device_index, stream_id);
  };

  // Record that this new stream is blocked on the previous stream.
  InsertStreamWait(device_index, other_stream_id, snapshot);

  // Querying the new stream shows that it is blocked on the previous stream.
  EXPECT_EQ(QueryStreamImpl(device_index, other_stream_id),
            QueryStreamResult::kWaitingOnOtherStream);

  // Pull the work from the old stream, and mark the event as completed.
  auto ready_work = GetReadyWork(device_index, stream_id);
  ASSERT_EQ(ready_work.ready_work_items.size(), 2);
  ASSERT_TRUE(
      std::holds_alternative<SnapshotRequest>(ready_work.ready_work_items[1]));
  auto& snapshot_request =
      std::get<SnapshotRequest>(ready_work.ready_work_items[1]);
  snapshot_request.snapshot_to_start.Start(absl::OkStatus());
  WriteBackMaterializationFutures(device_index, stream_id, {});

  // Querying the new stream now shows that it is done (all blockers resolved
  // and no work added).
  EXPECT_EQ(QueryStreamImpl(device_index, other_stream_id),
            QueryStreamResult::kSuccess);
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

TEST(RepeatedOpsTest, DetectsRepeatedOps) {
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
  EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
      list_a, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));
  EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
      list_b, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));
  EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
      list_c, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));
  EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
      list_a, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));
  EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
      list_b, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));

  // When we push the second repetition, it is detected.
  EXPECT_TRUE(RecordDeferredOpAndDetectRepetition(
      list_c, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));

  // The third repetition is only detected when it ends.
  EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
      list_a, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));
  EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
      list_b, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));
  EXPECT_TRUE(RecordDeferredOpAndDetectRepetition(
      list_c, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));

  // Take the work off the stream, as the ops cannot be executed.
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();
  ASSERT_TRUE(InsertGraphBreak(device_index, stream_id, {},
                               MaterializationReason::kExplicitSync,
                               GraphSplitMode::kSplitGraph)
                  .ok());

  // Each (a, b, c) is a separate EagerExecution.
  const ReadyWork ready_work = GetReadyWork(device_index, stream_id);
  ASSERT_EQ(ready_work.ready_work_items.size(), 3);
  ASSERT_TRUE(
      std::holds_alternative<EagerExecution>(ready_work.ready_work_items[0]));
  EXPECT_TRUE(
      std::holds_alternative<EagerExecution>(ready_work.ready_work_items[1]));
  EXPECT_TRUE(
      std::holds_alternative<EagerExecution>(ready_work.ready_work_items[2]));

  WriteBackMaterializationFutures(device_index, stream_id, {});
  EXPECT_EQ(QueryStreamImpl(device_index, stream_id),
            QueryStreamResult::kSuccess);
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
  EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
      list_a, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));
  EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
      list_b, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));
  EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
      list_c, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));
  EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
      list_a, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));
  EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
      list_b, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));

  // Request an event snapshot.
  auto [device_index, stream_id] = GetCurrentDeviceStreamId();
  (void)EventSnapshot::Record(device_index, stream_id);

  // When we push the second repetition, it is not detected, as the state was
  // reset after the snapshot.
  EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
      list_c, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));

  // Pushing a third repetition also does not trigger detection yet.
  EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
      list_a, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));
  EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
      list_b, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));
  EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
      list_c, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));

  // But if the loop continues further, we do detect it starting from the
  // beginning of the loop, as (cab)x2.
  EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
      list_a, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));
  EXPECT_TRUE(RecordDeferredOpAndDetectRepetition(
      list_b, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));

  EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
      list_c, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));
  EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
      list_a, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));
  EXPECT_TRUE(RecordDeferredOpAndDetectRepetition(
      list_b, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));

  // Take the work off the stream, as the ops cannot be executed.
  // Work items should be:
  // {a, b, c, a, b}, snapshot, {c, a, b}, {c, a, b}, {c, a, b}
  ASSERT_TRUE(InsertGraphBreak(device_index, stream_id, {},
                               MaterializationReason::kExplicitSync,
                               GraphSplitMode::kSplitGraph)
                  .ok());
  ReadyWork ready_work = GetReadyWork(device_index, stream_id);
  ASSERT_EQ(ready_work.ready_work_items.size(), 5);
  EXPECT_TRUE(
      std::holds_alternative<EagerExecution>(ready_work.ready_work_items[0]));
  ASSERT_TRUE(
      std::holds_alternative<SnapshotRequest>(ready_work.ready_work_items[1]));
  auto& snapshot_request =
      std::get<SnapshotRequest>(ready_work.ready_work_items[1]);
  snapshot_request.snapshot_to_start.Start(absl::OkStatus());
  EXPECT_TRUE(
      std::holds_alternative<EagerExecution>(ready_work.ready_work_items[2]));
  EXPECT_TRUE(
      std::holds_alternative<EagerExecution>(ready_work.ready_work_items[3]));
  EXPECT_TRUE(
      std::holds_alternative<EagerExecution>(ready_work.ready_work_items[4]));

  WriteBackMaterializationFutures(device_index, stream_id, {});
  EXPECT_EQ(QueryStreamImpl(device_index, stream_id),
            QueryStreamResult::kSuccess);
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
  EXPECT_FALSE(ResumeRepeatedOpsGraphBreaks(device_index, stream_id,
                                            GraphSplitMode::kSplitGraph));

  // Push (abab), suspending graph breaks before the op that completes the
  // second repetition: the repetition is detected, but not reported.
  EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
      list_a, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));
  EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
      list_b, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));
  EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
      list_a, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));
  EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
      list_b, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kSuspend));

  // The requested graph break is reported once, on resume.
  EXPECT_TRUE(ResumeRepeatedOpsGraphBreaks(device_index, stream_id,
                                           GraphSplitMode::kSplitGraph));
  EXPECT_FALSE(ResumeRepeatedOpsGraphBreaks(device_index, stream_id,
                                            GraphSplitMode::kSplitGraph));

  // Once resumed, the next repetition is reported right away.
  EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
      list_a, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));
  EXPECT_TRUE(RecordDeferredOpAndDetectRepetition(
      list_b, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));

  // Take the graph break's work off the stream, as the ops cannot be executed.
  ASSERT_TRUE(InsertGraphBreak(device_index, stream_id, {},
                               MaterializationReason::kExplicitSync,
                               GraphSplitMode::kSplitGraph)
                  .ok());

  // Work items should be:
  // {a, b}, {a, b}, {a, b}
  const ReadyWork ready_work = GetReadyWork(device_index, stream_id);
  ASSERT_EQ(ready_work.ready_work_items.size(), 3);
  EXPECT_TRUE(
      std::holds_alternative<EagerExecution>(ready_work.ready_work_items[0]));
  EXPECT_TRUE(
      std::holds_alternative<EagerExecution>(ready_work.ready_work_items[1]));
  EXPECT_TRUE(
      std::holds_alternative<EagerExecution>(ready_work.ready_work_items[2]));

  WriteBackMaterializationFutures(device_index, stream_id, {});
  EXPECT_EQ(QueryStreamImpl(device_index, stream_id),
            QueryStreamResult::kSuccess);
}

TEST(RepeatedOpsTest, GraphBreakResetsRepeatedOpsState) {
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
  EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
      list_a, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kSuspend));
  EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
      list_b, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));
  EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
      list_a, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));
  // Even though (abab) would normally be a detected repetition, it is ignored
  // as we're still suspended.
  EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
      list_b, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));

  // Inserting a graph break before calling Resume means the repetition is
  // not detected.
  ASSERT_TRUE(InsertGraphBreak(device_index, stream_id, {},
                               MaterializationReason::kUnknown,
                               GraphSplitMode::kSplitGraph)
                  .ok());
  // Even if the pattern continues, it is not detected until another 2 full
  // repetitions are added.
  EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
      list_a, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));
  EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
      list_b, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));
  EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
      list_a, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));
  EXPECT_TRUE(RecordDeferredOpAndDetectRepetition(
      list_b, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));

  // Take the graph break's work off the stream, as the ops cannot be executed.
  ASSERT_TRUE(InsertGraphBreak(device_index, stream_id, {},
                               MaterializationReason::kExplicitSync,
                               GraphSplitMode::kSplitGraph)
                  .ok());
  // Work items should be:
  // {a, b, a, b}, {a, b}, {a, b}
  const ReadyWork ready_work = GetReadyWork(device_index, stream_id);
  ASSERT_EQ(ready_work.ready_work_items.size(), 3);
  EXPECT_TRUE(
      std::holds_alternative<EagerExecution>(ready_work.ready_work_items[0]));
  EXPECT_TRUE(
      std::holds_alternative<EagerExecution>(ready_work.ready_work_items[1]));
  EXPECT_TRUE(
      std::holds_alternative<EagerExecution>(ready_work.ready_work_items[2]));

  WriteBackMaterializationFutures(device_index, stream_id, {});
  EXPECT_EQ(QueryStreamImpl(device_index, stream_id),
            QueryStreamResult::kSuccess);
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
    EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
        list, GraphSplitMode::kSplitGraph,
        SuspendRepeatedOpGraphBreaks::kSuspend));
  }
  EXPECT_TRUE(ResumeRepeatedOpsGraphBreaks(device_index, stream_id,
                                           GraphSplitMode::kSplitGraph));

  // Push (aa) while graph breaks are suspended, completing another repetition.
  // Resetting the heuristic drops the requested graph break.
  for (int i = 0; i < 2; ++i) {
    EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
        list, GraphSplitMode::kSplitGraph,
        SuspendRepeatedOpGraphBreaks::kSuspend));
  }
  ResetRepeatedOpsHeuristicState();
  EXPECT_FALSE(ResumeRepeatedOpsGraphBreaks(device_index, stream_id,
                                            GraphSplitMode::kSplitGraph));

  // So does clearing the streams.
  for (int i = 0; i < 4; ++i) {
    EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
        list, GraphSplitMode::kSplitGraph,
        SuspendRepeatedOpGraphBreaks::kSuspend));
  }
  refs.clear();
  list.reset();
  ClearAllStreams();
  EXPECT_FALSE(ResumeRepeatedOpsGraphBreaks(device_index, stream_id,
                                            GraphSplitMode::kSplitGraph));

  EXPECT_EQ(QueryStreamImpl(device_index, stream_id),
            QueryStreamResult::kSuccess);
}

TEST(RepeatedOpsTest, PrefixAndRepeatedSequencesSeparated) {
  ClearAllStreams();
  ScopedPythonContextCapturer capturer(OpName::kEmpty);
  Shape shape(Dimensions{8}, mlir::ElementType::F32);
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();

  // Create five ops: a, b, c, d, e.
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
  TT_ASSERT_OK_AND_ASSIGN(auto refs_d, DeviceBufferList::CreateDeferred(
                                           OpName::kDiv, DummyBuilder, {},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto list_d = refs_d[0].device_buffer_list();
  TT_ASSERT_OK_AND_ASSIGN(auto refs_e, DeviceBufferList::CreateDeferred(
                                           OpName::kEmbedding, DummyBuilder, {},
                                           OpParamCacheKeys::Empty(), {shape}));
  auto list_e = refs_e[0].device_buffer_list();

  // Push (abcdecd). This has no repeated sequences yet.
  EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
      list_a, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));
  EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
      list_b, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));
  EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
      list_c, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));
  EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
      list_d, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));
  EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
      list_e, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));
  EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
      list_c, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));
  EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
      list_d, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));

  // Push (e), so the deferred op queue is now (abcdecde).
  // This should detect a prefix of (ab) and a repetition of (cde)x2.
  EXPECT_TRUE(RecordDeferredOpAndDetectRepetition(
      list_e, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));

  // Pulling the ready work should give us two work items, one for (ab) and one
  // for the first (cde). The second (cde) is left in the deferred ops queue.
  auto ready_work = GetReadyWork(device_index, stream_id);
  ASSERT_EQ(ready_work.ready_work_items.size(), 2);

  ASSERT_TRUE(
      std::holds_alternative<EagerExecution>(ready_work.ready_work_items[0]));
  std::vector<SharedDeviceBufferList> must_execute = std::move(
      std::get<EagerExecution>(ready_work.ready_work_items[0]).must_execute);
  ASSERT_EQ(must_execute.size(), 2);
  EXPECT_EQ(must_execute[0], list_a);
  EXPECT_EQ(must_execute[1], list_b);

  ASSERT_TRUE(
      std::holds_alternative<EagerExecution>(ready_work.ready_work_items[1]));
  must_execute = std::move(
      std::get<EagerExecution>(ready_work.ready_work_items[1]).must_execute);
  ASSERT_EQ(must_execute.size(), 3);
  EXPECT_EQ(must_execute[0], list_c);
  EXPECT_EQ(must_execute[1], list_d);
  EXPECT_EQ(must_execute[2], list_e);

  // Push another (cde). On the next e, the previous (cde) is pushed to the
  // work queue.
  EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
      list_c, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));
  EXPECT_FALSE(RecordDeferredOpAndDetectRepetition(
      list_d, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));
  EXPECT_TRUE(RecordDeferredOpAndDetectRepetition(
      list_e, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));
  ready_work = GetReadyWork(device_index, stream_id);
  ASSERT_EQ(ready_work.ready_work_items.size(), 1);
  ASSERT_TRUE(
      std::holds_alternative<EagerExecution>(ready_work.ready_work_items[0]));
  must_execute = std::move(
      std::get<EagerExecution>(ready_work.ready_work_items[0]).must_execute);
  ASSERT_EQ(must_execute.size(), 3);
  EXPECT_EQ(must_execute[0], list_c);
  EXPECT_EQ(must_execute[1], list_d);
  EXPECT_EQ(must_execute[2], list_e);

  // Break the pattern by pushing (a), which does not match (cde).
  // This causes the last (cde) to be pushed to the work queue.
  EXPECT_TRUE(RecordDeferredOpAndDetectRepetition(
      list_a, GraphSplitMode::kSplitGraph,
      SuspendRepeatedOpGraphBreaks::kUnchanged));
  ready_work = GetReadyWork(device_index, stream_id);
  ASSERT_EQ(ready_work.ready_work_items.size(), 1);
  ASSERT_TRUE(
      std::holds_alternative<EagerExecution>(ready_work.ready_work_items[0]));
  must_execute = std::move(
      std::get<EagerExecution>(ready_work.ready_work_items[0]).must_execute);
  ASSERT_EQ(must_execute.size(), 3);
  EXPECT_EQ(must_execute[0], list_c);
  EXPECT_EQ(must_execute[1], list_d);
  EXPECT_EQ(must_execute[2], list_e);

  // (a) is left in the deferred ops queue and is picked up by the next
  // graph break.
  ASSERT_TRUE(InsertGraphBreak(device_index, stream_id, {},
                               MaterializationReason::kUnknown,
                               GraphSplitMode::kSplitGraph)
                  .ok());
  ready_work = GetReadyWork(device_index, stream_id);
  ASSERT_EQ(ready_work.ready_work_items.size(), 1);
  ASSERT_TRUE(
      std::holds_alternative<EagerExecution>(ready_work.ready_work_items[0]));
  must_execute = std::move(
      std::get<EagerExecution>(ready_work.ready_work_items[0]).must_execute);
  ASSERT_EQ(must_execute.size(), 1);
  EXPECT_EQ(must_execute[0], list_a);

  WriteBackMaterializationFutures(device_index, stream_id, {});
  EXPECT_EQ(QueryStreamImpl(device_index, stream_id),
            QueryStreamResult::kSuccess);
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

#if TT_TORCH_VERSION_GE(2, 12)  // PyTorch 2.12 added Stream::is_capturing().
TEST(StreamGraphCaptureTest, StreamsReportCapture) {
  // Links the TPU device guard, which c10::Stream::is_capturing() calls.
  ASSERT_EQ(AddTpuHooks(), absl::OkStatus());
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

}  // namespace

}  // namespace torch_tpu
