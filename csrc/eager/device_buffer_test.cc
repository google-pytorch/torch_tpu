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

#include "csrc/eager/device_buffer.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/log/absl_check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/notification.h"
#include "absl/types/span.h"
#include "c10/core/Stream.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/shape.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/common/thread_pool.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/python_context.h"
#include "csrc/pjrt/pjrt_state.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "xla/future.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace torch_tpu {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::HasSubstr;

absl::StatusOr<std::unique_ptr<xla::PjRtBuffer>> CreateScalarPjRtBuffer(
    xla::PjRtClient* const client, const float value) {
  TT_ASSIGN_OR_RETURN(xla::PjRtDevice* const device,
                      PjrtBackend::GetInstance().GetDevice());
  TT_ASSIGN_OR_RETURN(xla::PjRtMemorySpace* const memory_space,
                      device->default_memory_space());
  return client->BufferFromHostBuffer(
      &value, xla::PrimitiveType::F32, /*dims=*/{1},
      /*byte_strides=*/std::nullopt,
      xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
      memory_space, /*device_layout=*/nullptr);
}

absl::StatusOr<DeviceBufferRef> CreateScalarMaterializedRef() {
  TT_ASSIGN_OR_RETURN(xla::PjRtClient* const client,
                      PjrtBackend::GetInstance().GetClient());
  TT_ASSIGN_OR_RETURN(std::unique_ptr<xla::PjRtBuffer> buffer,
                      CreateScalarPjRtBuffer(client, /*value=*/1.0f));
  return DeviceBufferList::CreateMaterialized(std::move(buffer));
}

TEST(DeviceBufferRefTest, WeakTest) {
  // Creates a DeviceBufferRef.
  std::optional<DeviceBufferRef> keepalive;
  TT_ASSERT_OK_AND_ASSIGN(
      keepalive, DeviceBufferList::CreatePlaceholder(Dimensions({2, 3}),
                                                     mlir::ElementType::F32));
  ASSERT_TRUE(keepalive.has_value());

  const DeviceBufferList* const list_addr =
      keepalive->device_buffer_list().get();
  const int64_t index = keepalive->index();

  // Make a weak reference to it.
  const DeviceBufferRef::Weak weak = keepalive->weak();

  {
    // Check that we can recover the original DeviceBufferRef while it exists.
    EXPECT_FALSE(weak.expired());
    const std::optional<DeviceBufferRef> recovered = weak.lock();
    ASSERT_TRUE(recovered.has_value());
    EXPECT_EQ(recovered->device_buffer_list().get(), list_addr);
    EXPECT_EQ(recovered->index(), index);
  }

  // The original DeviceBufferRef is dropped.
  keepalive.reset();

  // Check that the weak reference is now empty.
  EXPECT_TRUE(weak.expired());
  const std::optional<DeviceBufferRef> recovered = weak.lock();
  EXPECT_FALSE(recovered.has_value());
}

TEST(DeviceBufferRefTest, CreatePendingExecutionBoundedDynamicProducer) {
  const Shape shape(Dimensions{4}, mlir::ElementType::F32);
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef static_pending,
      DeviceBufferList::CreatePendingExecution(shape, 0, 0));
  EXPECT_EQ(static_pending.known_device_shape(), nullptr);
  EXPECT_FALSE(
      static_pending.device_buffer_list()->has_bounded_dynamic_producer());
  EXPECT_FALSE(static_pending.may_have_dynamic_on_device_shape());
  EXPECT_FALSE(static_pending.on_device_shape_is_dynamic());
  EXPECT_FALSE(MayHaveDynamicShapeInDeferredGraph(static_pending));

  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef dynamic_pending,
      DeviceBufferList::CreatePendingExecution(
          shape, 0, 0, PendingExecutionShapeKind::kBoundedDynamic));
  EXPECT_EQ(dynamic_pending.known_device_shape(), nullptr);
  EXPECT_TRUE(
      dynamic_pending.device_buffer_list()->has_bounded_dynamic_producer());
  EXPECT_TRUE(dynamic_pending.may_have_dynamic_on_device_shape());
  EXPECT_FALSE(dynamic_pending.on_device_shape_is_dynamic());
  EXPECT_TRUE(MayHaveDynamicShapeInDeferredGraph(dynamic_pending));
}

absl::StatusOr<DynamicMlirOpResults> DummyMlirBuilder(
    mlir::MlirBuilder& /*builder*/, absl::Span<mlir::MlirOp> /*inputs*/) {
  return DynamicMlirOpResults{};
}

TEST(DeviceBufferRefTest,
     MayHaveDynamicShapeInDeferredGraphTraversesDeferredInputs) {
  ScopedPythonContextCapturer capturer(OpName::kEmpty);
  const Shape shape(Dimensions{4}, mlir::ElementType::F32);
  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<DeviceBufferRef> leaf_a_refs,
      DeviceBufferList::CreateDeferred(OpName::kAdd, DummyMlirBuilder, {},
                                       OpParamCacheKeys::Empty(), {shape}));
  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<DeviceBufferRef> leaf_b_refs,
      DeviceBufferList::CreateDeferred(OpName::kAdd, DummyMlirBuilder, {},
                                       OpParamCacheKeys::Empty(), {shape}));
  DeviceBufferRef leaf_a = leaf_a_refs[0];
  DeviceBufferRef leaf_b = leaf_b_refs[0];

  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<DeviceBufferRef> mid_left_refs,
      DeviceBufferList::CreateDeferred(OpName::kAdd, DummyMlirBuilder, {leaf_a},
                                       OpParamCacheKeys::Empty(), {shape}));
  TT_ASSERT_OK_AND_ASSIGN(std::vector<DeviceBufferRef> mid_right_refs,
                          DeviceBufferList::CreateDeferred(
                              OpName::kAdd, DummyMlirBuilder, {leaf_a, leaf_b},
                              OpParamCacheKeys::Empty(), {shape}));
  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<DeviceBufferRef> root_refs,
      DeviceBufferList::CreateDeferred(OpName::kAdd, DummyMlirBuilder,
                                       {mid_left_refs[0], mid_right_refs[0]},
                                       OpParamCacheKeys::Empty(), {shape}));

  EXPECT_FALSE(MayHaveDynamicShapeInDeferredGraph(root_refs[0]));

  // Mark an ancestor dynamic after CreateDeferred so downstream buffers keep
  // has_bounded_dynamic_producer() == false and require DFS input traversal.
  ASSERT_TRUE(leaf_b
                  .MarkDynamic(/*dimension=*/0, /*lower_bound=*/2,
                               /*upper_bound=*/4)
                  .ok());
  EXPECT_FALSE(
      mid_right_refs[0].device_buffer_list()->has_bounded_dynamic_producer());
  EXPECT_FALSE(
      root_refs[0].device_buffer_list()->has_bounded_dynamic_producer());
  EXPECT_FALSE(MayHaveDynamicShapeInDeferredGraph(mid_left_refs[0]));
  EXPECT_TRUE(MayHaveDynamicShapeInDeferredGraph(mid_right_refs[0]));
  EXPECT_TRUE(MayHaveDynamicShapeInDeferredGraph(root_refs[0]));
}

TEST(DeviceBufferRefTest,
     WrapXlaErrorFutureRetainsKeepaliveUntilErrorResolves) {
  std::optional<DeviceBufferRef> ref;
  TT_ASSERT_OK_AND_ASSIGN(ref,
                          DeviceBufferList::CreatePendingExecution(
                              Shape(Dimensions({4}), mlir::ElementType::F32),
                              /*device_index=*/0, /*stream_id=*/0));
  const DeviceBufferRef::Weak weak = ref->weak();

  auto [promise, future] = xla::MakePromise<void>();
  const xla::Future<void> wrapped = WrapXlaErrorFuture(
      future, "while wrapping error", ref->device_buffer_list());
  EXPECT_FALSE(wrapped.IsKnownReady());

  // Complete the pending materialization promise before dropping `ref` so
  // `WrapXlaErrorFuture`'s keepalive is what keeps the `DeviceBufferList` alive
  // until `future` settles.
  ref->device_buffer_list()->SetAsError(
      absl::Status(absl::StatusCode::kCancelled,  // STATUS_CODE_OK
                   "test cleanup"));
  ref.reset();
  EXPECT_FALSE(weak.expired());

  bool expired_before_completion_callback = false;
  wrapped.OnReady(
      [&expired_before_completion_callback, &weak](const absl::Status&) {
        expired_before_completion_callback = weak.expired();
      });
  promise.Set(absl::Status(absl::StatusCode::kInternal,  // STATUS_CODE_OK
                           "async in-place failure"));
  EXPECT_TRUE(expired_before_completion_callback);
  EXPECT_THAT(wrapped.Await(),
              StatusIs(absl::StatusCode::kInternal,  // STATUS_CODE_OK
                       AllOf(HasSubstr("while wrapping error"),
                             HasSubstr("async in-place failure"))));
  EXPECT_TRUE(weak.expired());

  // Default null keepalive also wraps without requiring a keepalive object.
  auto [null_promise, null_future] = xla::MakePromise<void>();
  null_promise.Set(absl::Status(absl::StatusCode::kInternal,  // STATUS_CODE_OK
                                "null keepalive failure"));
  EXPECT_THAT(WrapXlaErrorFuture(null_future, "without keepalive").Await(),
              StatusIs(absl::StatusCode::kInternal,  // STATUS_CODE_OK
                       AllOf(HasSubstr("without keepalive"),
                             HasSubstr("null keepalive failure"))));
}

TEST(DeviceBufferRefTest, GetReadyFutureReturnsMaterializationError) {
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef ref,
                          DeviceBufferList::CreatePendingExecution(
                              Shape(Dimensions({4}), mlir::ElementType::F32),
                              /*device_index=*/0, /*stream_id=*/0));
  const xla::Future<void> async_ready = ref.GetReadyFuture();
  EXPECT_FALSE(async_ready.IsKnownReady());

  ref.device_buffer_list()->SetAsError(TT_ERROR(error::kInternal)
                                       << "materialization boom");
  EXPECT_THAT(async_ready.Await(),
              StatusIs(error::kInternal, HasSubstr("materialization boom")));

  // Calling `GetReadyFuture()` after materialization has already failed hits
  // the synchronous error fast path without re-wrapping.
  const xla::Future<void> sync_ready = ref.GetReadyFuture();
  EXPECT_TRUE(sync_ready.IsKnownReady());
  EXPECT_THAT(sync_ready.Await(),
              StatusIs(error::kInternal, HasSubstr("materialization boom")));
}

TEST(DeviceBufferRefDeathTest, RecordInPlaceWriteRejectsUnmaterializedList) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef ref,
      DeviceBufferList::CreatePendingExecution(
          Shape(Dimensions({4}), mlir::ElementType::F32), /*device_index=*/0,
          /*stream_id=*/0));
  EXPECT_DEATH(ref.RecordInPlaceWrite(xla::Future<void>(absl::OkStatus()),
                                      /*stream_id=*/0),
               "requires a materialized DeviceBufferList");
}

TEST(DeviceBufferRefDeathTest, RecordInPlaceWriteRejectsMaterializationError) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef ref,
      DeviceBufferList::CreatePendingExecution(
          Shape(Dimensions({4}), mlir::ElementType::F32), /*device_index=*/0,
          /*stream_id=*/0));
  ref.device_buffer_list()->SetAsError(TT_ERROR(error::kInternal)
                                       << "materialization error");
  EXPECT_DEATH(ref.RecordInPlaceWrite(xla::Future<void>(absl::OkStatus()),
                                      /*stream_id=*/0),
               "requires a successfully materialized DeviceBufferList");
}

TEST(DeviceBufferRefDeathTest, RecordInPlaceWriteRejectsInvalidFuture) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_DEATH(
      {
        PjrtBackend::GetInstance().SetPjRtInitializationOptions(
            {.device_type = "tpu"});
        ABSL_CHECK_OK(PjrtBackend::GetInstance().EnsureInitialized());
        TT_ASSIGN_OR_CRASH(const DeviceBufferRef ref,
                           CreateScalarMaterializedRef());
        ref.RecordInPlaceWrite(xla::Future<void>(), /*stream_id=*/0);
      },
      "requires a valid ready future");
}

TEST(DeviceBufferRefDeathTest, RecordInPlaceWriteRejectsMultiOutputList) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_DEATH(
      {
        PjrtBackend::GetInstance().SetPjRtInitializationOptions(
            {.device_type = "tpu"});
        ABSL_CHECK_OK(PjrtBackend::GetInstance().EnsureInitialized());
        TT_ASSIGN_OR_CRASH(xla::PjRtClient* const client,
                           PjrtBackend::GetInstance().GetClient());
        const ScopedPythonContextCapturer capturer(OpName::kEmpty);
        const Shape shape(Dimensions({1}), mlir::ElementType::F32);
        auto builder = [](mlir::MlirBuilder&, absl::Span<mlir::MlirOp>)
            -> absl::StatusOr<DynamicMlirOpResults> {
          return DynamicMlirOpResults{};
        };
        TT_ASSIGN_OR_CRASH(
            const std::vector<DeviceBufferRef> refs,
            DeviceBufferList::CreateDeferred(
                OpName::kEmpty, builder,
                /*inputs=*/{}, OpParamCacheKeys::Empty(), {shape, shape}));
        std::vector<absl_nonnull std::unique_ptr<xla::PjRtBuffer>> buffers;
        for (const float value : {1.0f, 2.0f}) {
          TT_ASSIGN_OR_CRASH(std::unique_ptr<xla::PjRtBuffer> buf,
                             CreateScalarPjRtBuffer(client, value));
          buffers.push_back(std::move(buf));
        }
        ABSL_CHECK_OK(refs[0].device_buffer_list()->SetAsMaterialized(
            std::move(buffers)));
        refs[0].RecordInPlaceWrite(xla::Future<void>(absl::OkStatus()),
                                   /*stream_id=*/0);
      },
      "requires a single-output DeviceBufferList");
}

TEST(DeviceBufferRefDeathTest, RecordInPlaceWriteRejectsDeletedBuffer) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_DEATH(
      {
        PjrtBackend::GetInstance().SetPjRtInitializationOptions(
            {.device_type = "tpu"});
        ABSL_CHECK_OK(PjrtBackend::GetInstance().EnsureInitialized());
        TT_ASSIGN_OR_CRASH(const DeviceBufferRef ref,
                           CreateScalarMaterializedRef());
        TT_ASSIGN_OR_CRASH(xla::PjRtBuffer* const pjrt_buf, ref.AwaitBuffer());
        pjrt_buf->Delete();
        ref.RecordInPlaceWrite(xla::Future<void>(absl::OkStatus()),
                               /*stream_id=*/0);
      },
      "cannot record onto a deleted buffer");
}

class DeviceBufferPjrtTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    PjrtBackend::GetInstance().SetPjRtInitializationOptions(
        {.device_type = "tpu"});
    ABSL_CHECK_OK(PjrtBackend::GetInstance().EnsureInitialized());
  }

  static void TearDownTestSuite() { PjrtBackend::GetInstance().Shutdown(); }
};

TEST_F(DeviceBufferPjrtTest,
       GetReadyFutureRetainsKeepaliveUntilAsyncInPlaceErrorCompletes) {
  std::optional<DeviceBufferRef> ref;
  TT_ASSERT_OK_AND_ASSIGN(ref, CreateScalarMaterializedRef());
  const DeviceBufferRef::Weak weak = ref->weak();

  auto [promise, future] = xla::MakePromise<void>();
  ref->RecordInPlaceWrite(std::move(future), ref->stream_id());
  const xla::Future<void> ready = ref->GetReadyFuture();
  ref.reset();
  EXPECT_FALSE(weak.expired());

  bool expired_before_completion_callback = false;
  ready.OnReady(
      [&expired_before_completion_callback, &weak](const absl::Status&) {
        expired_before_completion_callback = weak.expired();
      });
  promise.Set(TT_ERROR(error::kInternal) << "async execution error");
  EXPECT_TRUE(expired_before_completion_callback);
  EXPECT_THAT(
      ready.Await(),
      StatusIs(error::kInternal, AllOf(HasSubstr("buffer failed to execute"),
                                       HasSubstr("async execution error"))));
  EXPECT_TRUE(weak.expired());
}

TEST_F(DeviceBufferPjrtTest,
       RecordInPlaceWriteInvalidatesSynchronizeEpochAndStream) {
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef buf,
                          CreateScalarMaterializedRef());
  ASSERT_THAT(buf.Synchronize(), IsOk());
  EXPECT_TRUE(buf.device_buffer_list()->is_synchronized());

  auto [promise, future] = xla::MakePromise<void>();
  const c10::StreamId other_stream = 42;
  buf.RecordInPlaceWrite(std::move(future), other_stream);
  EXPECT_EQ(buf.stream_id(), other_stream);
  EXPECT_FALSE(buf.device_buffer_list()->is_synchronized());

  const xla::Future<void> ready = buf.GetReadyFuture();
  EXPECT_FALSE(ready.IsKnownReady());
  promise.Set();
  EXPECT_THAT(ready.Await(), IsOk());
  ASSERT_THAT(buf.Synchronize(), IsOk());
  EXPECT_TRUE(buf.device_buffer_list()->is_synchronized());

  const c10::StreamId third_stream = 43;
  auto [err_promise, err_future] = xla::MakePromise<void>();
  buf.RecordInPlaceWrite(std::move(err_future), third_stream);
  EXPECT_EQ(buf.stream_id(), third_stream);
  EXPECT_FALSE(buf.device_buffer_list()->is_synchronized());

  const xla::Future<void> err_ready = buf.GetReadyFuture();
  EXPECT_FALSE(err_ready.IsKnownReady());
  err_promise.Set(TT_ERROR(error::kInternal) << "in-place sync failure");
  EXPECT_THAT(
      err_ready.Await(),
      StatusIs(error::kInternal, AllOf(HasSubstr("buffer failed to execute"),
                                       HasSubstr("in-place sync failure"))));
  EXPECT_THAT(buf.Synchronize(),
              StatusIs(error::kInternal,
                       AllOf(HasSubstr("failed to synchronize device buffer"),
                             HasSubstr("in-place sync failure"))));
  EXPECT_FALSE(buf.device_buffer_list()->is_synchronized());
}

TEST_F(DeviceBufferPjrtTest, RecordInPlaceWriteSupersedesStalePjRtReadyError) {
  TT_ASSERT_OK_AND_ASSIGN(const std::shared_ptr<xla::PjRtClient> client,
                          PjrtBackend::GetInstance().GetSharedClient());
  TT_ASSERT_OK_AND_ASSIGN(xla::PjRtDevice* const device,
                          PjrtBackend::GetInstance().GetDevice());
  TT_ASSERT_OK_AND_ASSIGN(xla::PjRtMemorySpace* const memory_space,
                          device->default_memory_space());
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> err_pjrt_buf,
      client->CreateErrorBuffer(
          TT_ERROR(error::kInternal) << "stale replay 1 error",
          xla::ShapeUtil::MakeShape(xla::F32, {4}), memory_space));
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef buf,
      DeviceBufferList::CreateMaterialized(std::move(err_pjrt_buf)));

  // Populate the memoized error on `PjRtCApiBuffer::GetReadyFuture()`.
  EXPECT_THAT(buf.Synchronize(),
              StatusIs(error::kInternal, HasSubstr("stale replay 1 error")));
  EXPECT_THAT(
      buf.GetReadyFuture().Await(),
      StatusIs(error::kInternal, AllOf(HasSubstr("buffer failed to execute"),
                                       HasSubstr("stale replay 1 error"))));

  // A newer in-place write supersedes the stale memoized error.
  buf.RecordInPlaceWrite(xla::Future<void>(absl::OkStatus()), buf.stream_id());
  EXPECT_THAT(buf.Synchronize(), IsOk());
  EXPECT_THAT(buf.GetReadyFuture().Await(), IsOk());
}

TEST_F(DeviceBufferPjrtTest, SynchronizeDeletedBufferRespectsInPlaceWrite) {
  TT_ASSERT_OK_AND_ASSIGN(const std::shared_ptr<xla::PjRtClient> client,
                          PjrtBackend::GetInstance().GetSharedClient());
  TT_ASSERT_OK_AND_ASSIGN(xla::PjRtDevice* const device,
                          PjrtBackend::GetInstance().GetDevice());
  TT_ASSERT_OK_AND_ASSIGN(xla::PjRtMemorySpace* const memory_space,
                          device->default_memory_space());
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> err_pjrt_buf,
      client->CreateErrorBuffer(
          TT_ERROR(error::kInternal) << "donated error should be skipped",
          xla::ShapeUtil::MakeShape(xla::F32, {4}), memory_space));
  err_pjrt_buf->Delete();
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef deleted_without_in_place,
      DeviceBufferList::CreateMaterialized(std::move(err_pjrt_buf)));
  EXPECT_THAT(deleted_without_in_place.Synchronize(), IsOk());

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef deleted_with_in_place,
                          CreateScalarMaterializedRef());
  auto [err_promise, err_future] = xla::MakePromise<void>();
  err_promise.Set(TT_ERROR(error::kInternal)
                  << "in-place error on deleted buffer");
  deleted_with_in_place.RecordInPlaceWrite(std::move(err_future),
                                           deleted_with_in_place.stream_id());
  TT_ASSERT_OK_AND_ASSIGN(xla::PjRtBuffer* const pjrt_buf,
                          deleted_with_in_place.AwaitBuffer());
  pjrt_buf->Delete();
  ASSERT_TRUE(pjrt_buf->IsDeleted());
  EXPECT_THAT(deleted_with_in_place.Synchronize(),
              StatusIs(error::kInternal,
                       HasSubstr("in-place error on deleted buffer")));
}

TEST_F(DeviceBufferPjrtTest,
       ConcurrentRecordInPlaceWriteAndSynchronizeEpochProtocol) {
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef buf,
                          CreateScalarMaterializedRef());
  ASSERT_THAT(buf.Synchronize(), IsOk());

  constexpr int kIterations = 250;
  torch_tpu::ThreadPool pool("seqlock", /*num_threads=*/1);
  absl::Notification start_latch;
  absl::Notification writer_done;
  pool.Schedule([buf, &start_latch, &writer_done]() {
    start_latch.WaitForNotification();
    for (int i = 0; i < kIterations; ++i) {
      auto [promise, future] = xla::MakePromise<void>();
      buf.RecordInPlaceWrite(std::move(future), static_cast<c10::StreamId>(i));
      if (i % 5 == 0) {
        promise.Set(TT_ERROR(error::kInternal) << "transient replay error");
      } else {
        promise.Set(absl::OkStatus());
      }
    }
    writer_done.Notify();
  });

  start_latch.Notify();
  for (int i = 0; i < kIterations; ++i) {
    const absl::Status status = buf.Synchronize();
    EXPECT_TRUE(status.ok() || status.code() == error::kInternal) << status;
  }
  writer_done.WaitForNotification();

  // A final failing write must never leave `is_synchronized()` true, and a
  // final succeeding write advances cleanly to synchronized.
  buf.RecordInPlaceWrite(
      xla::Future<void>(TT_ERROR(error::kInternal) << "final write failure"),
      /*stream_id=*/kIterations);
  EXPECT_FALSE(buf.device_buffer_list()->is_synchronized());
  EXPECT_THAT(buf.Synchronize(),
              StatusIs(error::kInternal, HasSubstr("final write failure")));

  buf.RecordInPlaceWrite(xla::Future<void>(absl::OkStatus()),
                         /*stream_id=*/kIterations + 1);
  EXPECT_THAT(buf.Synchronize(), IsOk());
  EXPECT_TRUE(buf.device_buffer_list()->is_synchronized());
}

TEST_F(DeviceBufferPjrtTest,
       OverlappingRecordInPlaceWriteInvalidatesSynchronizedState) {
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef buf,
                          CreateScalarMaterializedRef());
  ASSERT_THAT(buf.Synchronize(), IsOk());
  EXPECT_TRUE(buf.device_buffer_list()->is_synchronized());

  absl::Notification awaiting_future1;
  auto [promise1, future1] = xla::MakePromise<void>([&awaiting_future1]() {
    awaiting_future1.Notify();
    return xla::FutureHelpers::ProfilingKeys{};
  });
  buf.RecordInPlaceWrite(std::move(future1), /*stream_id=*/1);
  EXPECT_FALSE(buf.device_buffer_list()->is_synchronized());

  absl::Notification sync_done;
  absl::Status sync_status;
  torch_tpu::ThreadPool pool("seq_overlap", /*num_threads=*/1);
  pool.Schedule([buf, &sync_done, &sync_status]() {
    sync_status = buf.Synchronize();
    sync_done.Notify();
  });
  awaiting_future1.WaitForNotification();

  // Record a second failing write while `Synchronize()` is blocked on
  // `future1`.
  auto [promise2, future2] = xla::MakePromise<void>();
  buf.RecordInPlaceWrite(std::move(future2), /*stream_id=*/2);
  promise1.Set(absl::OkStatus());
  sync_done.WaitForNotification();
  EXPECT_THAT(sync_status, IsOk());
  EXPECT_FALSE(buf.device_buffer_list()->is_synchronized());
  EXPECT_EQ(buf.stream_id(), 2);

  // Even when `promise2` fails later, the next `Synchronize()` must still await
  // and propagate `future2` instead of hitting a stale synchronized fast path.
  promise2.Set(TT_ERROR(error::kInternal)
               << "overlapping in-place write failed");
  EXPECT_THAT(buf.Synchronize(),
              StatusIs(error::kInternal,
                       AllOf(HasSubstr("failed to synchronize device buffer"),
                             HasSubstr("overlapping in-place write failed"))));
  EXPECT_FALSE(buf.device_buffer_list()->is_synchronized());

  buf.RecordInPlaceWrite(xla::Future<void>(absl::OkStatus()), /*stream_id=*/3);
  EXPECT_THAT(buf.Synchronize(), IsOk());
  EXPECT_TRUE(buf.device_buffer_list()->is_synchronized());
}

}  // namespace
}  // namespace torch_tpu
