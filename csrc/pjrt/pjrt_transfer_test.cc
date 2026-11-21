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

#include "csrc/pjrt/pjrt_transfer.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/cleanup/cleanup.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/notification.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "c10/core/Device.h"
#include "c10/core/Stream.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/common/thread_pool.h"
#include "csrc/eager/current_stream.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/events_queue.h"
#include "csrc/eager/materialize.h"
#include "csrc/eager/split_traversal.h"
#include "csrc/eager/structured_log_buffer.h"
#include "csrc/pjrt/pjrt_state.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "xla/future.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace torch_tpu {
namespace {

using absl_testing::IsOk;
using absl_testing::StatusIs;
using testing::AllOf;
using testing::ElementsAre;
using testing::HasSubstr;

class PjrtTransferTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    PjrtBackend::GetInstance().SetPjRtInitializationOptions(
        {.device_type = "tpu"});
    ASSERT_THAT(PjrtBackend::GetInstance().EnsureInitialized(), IsOk());
  }

  static void TearDownTestSuite() {
    ShutDownMaterializationState();
    ClearAllStreams();
    PjrtBackend::GetInstance().Shutdown();
  }

  void SetUp() override { ClearAllStreams(); }
  void TearDown() override { ClearAllStreams(); }
};

absl::StatusOr<DeviceBufferRef> CreateFloatBuffer(
    absl::Span<const float> values) {
  std::vector<uint8_t> bytes;
  bytes.reserve(values.size() * sizeof(float));
  for (const float value : values) {
    std::array<uint8_t, sizeof(float)> raw;
    std::memcpy(raw.data(), &value, sizeof(float));
    bytes.insert(bytes.end(), raw.begin(), raw.end());
  }
  return HostToDeviceTransfer::FromBytesVector(
             std::move(bytes), mlir::ElementType::F32,
             {static_cast<int64_t>(values.size())})
      .Run();
}

TEST_F(PjrtTransferTest,
       RecordInPlaceWriteInvalidatesSynchronizeEpochAndStream) {
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef buf,
                          CreateFloatBuffer({1.0f, 2.0f}));
  ASSERT_THAT(buf.Synchronize(), IsOk());
  EXPECT_TRUE(buf.device_buffer_list()->is_synchronized());

  auto [promise, future] = xla::MakePromise<void>();
  const c10::StreamId other_stream = 42;
  buf.RecordInPlaceWrite(std::move(future), other_stream);
  EXPECT_EQ(buf.stream_id(), other_stream);
  EXPECT_FALSE(buf.device_buffer_list()->is_synchronized());

  xla::Future<void> ready = buf.GetReadyFuture();
  EXPECT_FALSE(ready.IsKnownReady());
  promise.Set();
  EXPECT_THAT(ready.Await(), IsOk());
  ASSERT_THAT(buf.Synchronize(), IsOk());
  EXPECT_TRUE(buf.device_buffer_list()->is_synchronized());

  // Omitting `stream_id` preserves the buffer's existing stream assignment.
  buf.RecordInPlaceWrite(xla::Future<void>(absl::OkStatus()), std::nullopt);
  EXPECT_EQ(buf.stream_id(), other_stream);
  ASSERT_THAT(buf.Synchronize(), IsOk());
  EXPECT_TRUE(buf.device_buffer_list()->is_synchronized());

  auto [err_promise, err_future] = xla::MakePromise<void>();
  err_promise.Set(absl::Status(absl::StatusCode::kInternal,  // STATUS_CODE_OK
                               "in-place sync failure"));
  buf.RecordInPlaceWrite(std::move(err_future), other_stream);
  EXPECT_THAT(buf.Synchronize(),
              StatusIs(absl::StatusCode::kInternal,  // STATUS_CODE_OK
                       HasSubstr("in-place sync failure")));
  EXPECT_FALSE(buf.device_buffer_list()->is_synchronized());
}

TEST_F(PjrtTransferTest,
       PendingInPlaceReadyFutureRetainsKeepaliveUntilErrorResolves) {
  std::optional<DeviceBufferRef> buf;
  TT_ASSERT_OK_AND_ASSIGN(buf, CreateFloatBuffer({1.0f, 2.0f}));
  ASSERT_THAT(buf->Synchronize(), IsOk());
  const DeviceBufferRef::Weak weak = buf->weak();

  auto [promise, future] = xla::MakePromise<void>();
  buf->RecordInPlaceWrite(std::move(future));
  xla::Future<void> ready = buf->GetReadyFuture();
  EXPECT_FALSE(ready.IsKnownReady());

  bool expired_in_callback = false;
  ready.OnReady([&expired_in_callback, &weak](const absl::Status&) {
    expired_in_callback = weak.expired();
  });

  buf.reset();
  EXPECT_FALSE(weak.expired());

  promise.Set(absl::Status(absl::StatusCode::kInternal,  // STATUS_CODE_OK
                           "async in-place failure"));
  EXPECT_TRUE(expired_in_callback);
  EXPECT_THAT(ready.Await(),
              StatusIs(absl::StatusCode::kInternal,  // STATUS_CODE_OK
                       HasSubstr("async in-place failure")));
  EXPECT_TRUE(weak.expired());
}

TEST_F(PjrtTransferTest, RecordInPlaceWriteSupersedesStalePjRtReadyError) {
  TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::PjRtClient> client,
                          PjrtBackend::GetInstance().GetSharedClient());
  TT_ASSERT_OK_AND_ASSIGN(xla::PjRtDevice* const device,
                          PjrtBackend::GetInstance().GetDevice());
  TT_ASSERT_OK_AND_ASSIGN(xla::PjRtMemorySpace* const memory_space,
                          device->default_memory_space());
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> err_pjrt_buf,
      client->CreateErrorBuffer(
          absl::Status(absl::StatusCode::kInternal,  // STATUS_CODE_OK
                       "stale replay 1 error"),
          xla::ShapeUtil::MakeShape(xla::F32, {4}), memory_space));
  TT_ASSERT_OK_AND_ASSIGN(
      DeviceBufferRef buf,
      DeviceBufferList::CreateMaterialized(std::move(err_pjrt_buf)));

  // Populate the memoized error on `PjRtCApiBuffer::GetReadyFuture()`.
  EXPECT_THAT(buf.Synchronize(),
              StatusIs(absl::StatusCode::kInternal,  // STATUS_CODE_OK
                       HasSubstr("stale replay 1 error")));
  EXPECT_THAT(buf.GetReadyFuture().Await(),
              StatusIs(absl::StatusCode::kInternal,  // STATUS_CODE_OK
                       HasSubstr("stale replay 1 error")));

  // A newer in-place write supersedes the stale memoized error.
  buf.RecordInPlaceWrite(xla::Future<void>(absl::OkStatus()));
  EXPECT_THAT(buf.Synchronize(), IsOk());
  EXPECT_THAT(buf.GetReadyFuture().Await(), IsOk());
}

TEST_F(PjrtTransferTest,
       PreparedRawDmaBufferWaitsOnAndPropagatesInPlaceWriteFuture) {
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef buf,
                          CreateFloatBuffer({1.0f, 2.0f, 3.0f, 4.0f}));

  // Pending in-place write future must block `PreparedRawDmaBuffer::Prepare`
  // until resolved.
  auto [promise, future] = xla::MakePromise<void>();
  buf.RecordInPlaceWrite(std::move(future));
  absl::Notification prepare_done;
  absl::Status prepare_status;
  torch_tpu::ThreadPool pool("transfer", /*num_threads=*/1);
  pool.Schedule([buf, &prepare_done,
                 &prepare_status]() {  // REF_CAPTURE_OK=pool destroyed below
    prepare_status = PreparedRawDmaBuffer::Prepare(buf).status();
    prepare_done.Notify();
  });
  EXPECT_FALSE(
      prepare_done.WaitForNotificationWithTimeout(absl::Milliseconds(50)));
  promise.Set();
  prepare_done.WaitForNotification();
  EXPECT_THAT(prepare_status, IsOk());

  // Failed in-place write future must propagate through `WrapXlaError`.
  auto [err_promise, err_future] = xla::MakePromise<void>();
  err_promise.Set(absl::Status(absl::StatusCode::kInternal,  // STATUS_CODE_OK
                               "in-place dma write failed"));
  buf.RecordInPlaceWrite(std::move(err_future));
  EXPECT_THAT(
      PreparedRawDmaBuffer::Prepare(buf).status(),
      StatusIs(absl::StatusCode::kInternal,  // STATUS_CODE_OK
               AllOf(HasSubstr("device buffer computation failed or not ready"),
                     HasSubstr("in-place dma write failed"))));

  // Recording a subsequent successful in-place write clears the failure.
  buf.RecordInPlaceWrite(xla::Future<void>(absl::OkStatus()));
  EXPECT_THAT(PreparedRawDmaBuffer::Prepare(buf).status(), IsOk());
}

TEST_F(PjrtTransferTest,
       DeviceToHostTransferWaitsOnAndPropagatesInPlaceWriteFuture) {
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef buf,
                          CreateFloatBuffer({1.5f, 2.5f, -3.5f, 4.5f}));
  ASSERT_THAT(buf.Synchronize(), IsOk());

  // Pending in-place write future blocks `DeviceToHostTransfer` until set.
  auto [promise, future] = xla::MakePromise<void>();
  buf.RecordInPlaceWrite(std::move(future));
  std::vector<float> dst(4, 0.0f);
  xla::Future<> d2h = DeviceToHostTransfer::IntoBytes(buf, dst.data()).Run();
  EXPECT_FALSE(d2h.IsKnownReady());
  promise.Set();
  ASSERT_THAT(d2h.Await(), IsOk());
  EXPECT_THAT(dst, ElementsAre(1.5f, 2.5f, -3.5f, 4.5f));

  // Async failed in-place write propagates through `WrapXlaErrorFuture`.
  auto [async_err_promise, async_err_future] = xla::MakePromise<void>();
  buf.RecordInPlaceWrite(std::move(async_err_future));
  std::vector<float> async_err_dst(4, 0.0f);
  xla::Future<> async_err_d2h =
      DeviceToHostTransfer::IntoBytes(buf, async_err_dst.data()).Run();
  EXPECT_FALSE(async_err_d2h.IsKnownReady());
  async_err_promise.Set(
      absl::Status(absl::StatusCode::kInternal,  // STATUS_CODE_OK
                   "async d2h in-place failure"));
  EXPECT_THAT(
      async_err_d2h.Await(),
      StatusIs(
          absl::StatusCode::kInternal,  // STATUS_CODE_OK
          AllOf(
              HasSubstr("failed to synchronize in-place write before transfer"),
              HasSubstr("async d2h in-place failure"))));

  // Already-ready failed in-place write short-circuits immediately even when
  // an external `wait_for` future is still pending.
  auto [ready_err_promise, ready_err_future] = xla::MakePromise<void>();
  ready_err_promise.Set(
      absl::Status(absl::StatusCode::kInternal,  // STATUS_CODE_OK
                   "ready d2h in-place failure"));
  buf.RecordInPlaceWrite(std::move(ready_err_future));
  auto [wait_promise, wait_future] = xla::MakePromise<void>();
  bool wait_resolved = false;
  const absl::Cleanup resolve_wait = [&]() {
    if (!wait_resolved) {
      wait_resolved = true;
      wait_promise.Set();
    }
  };
  std::vector<float> ready_err_dst(4, 0.0f);
  xla::Future<> ready_err_d2h =
      DeviceToHostTransfer::IntoBytes(buf, ready_err_dst.data())
          .RunAfter({wait_future});
  EXPECT_THAT(
      ready_err_d2h.Await(),
      StatusIs(
          absl::StatusCode::kInternal,  // STATUS_CODE_OK
          AllOf(
              HasSubstr("failed to synchronize in-place write before transfer"),
              HasSubstr("ready d2h in-place failure"))));

  // Subsequent ready OK in-place write completes immediately.
  wait_resolved = true;
  wait_promise.Set();
  buf.RecordInPlaceWrite(xla::Future<void>(absl::OkStatus()));
  std::vector<float> recovery_dst(4, 0.0f);
  ASSERT_THAT(
      DeviceToHostTransfer::IntoBytes(buf, recovery_dst.data()).Run().Await(),
      IsOk());
  EXPECT_THAT(recovery_dst, ElementsAre(1.5f, 2.5f, -3.5f, 4.5f));
}

TEST_F(PjrtTransferTest, ConcurrentRecordInPlaceWriteAndSynchronizeSeqlock) {
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef buf,
                          CreateFloatBuffer({1.0f, 2.0f}));
  ASSERT_THAT(buf.Synchronize(), IsOk());

  constexpr int kIterations = 250;
  torch_tpu::ThreadPool pool("seqlock_test", /*num_threads=*/2);
  absl::Notification writer_done;
  pool.Schedule([buf, &writer_done]() {
    for (int i = 0; i < kIterations; ++i) {
      auto [promise, future] = xla::MakePromise<void>();
      buf.RecordInPlaceWrite(std::move(future), static_cast<c10::StreamId>(i));
      promise.Set(absl::OkStatus());
    }
    writer_done.Notify();
  });

  while (!writer_done.HasBeenNotified()) {
    EXPECT_THAT(buf.Synchronize(), IsOk());
  }
  EXPECT_THAT(buf.Synchronize(), IsOk());
  EXPECT_TRUE(buf.device_buffer_list()->is_synchronized());
}

TEST_F(PjrtTransferTest, QueryStreamImplChecksInPlaceReadyFuture) {
  constexpr c10::DeviceIndex kDeviceIndex = 0;
  const c10::StreamId stream_id = NextStreamId(kDeviceIndex);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef buf,
                          CreateFloatBuffer({1.0f, 2.0f}));
  ASSERT_THAT(buf.Synchronize(), IsOk());

  auto [promise, future] = xla::MakePromise<void>();
  buf.RecordInPlaceWrite(std::move(future), stream_id);
  ASSERT_THAT(
      InsertGraphBreak(kDeviceIndex, stream_id, {buf.device_buffer_list()},
                       MaterializationReason::kExplicitSync,
                       GraphSplitMode::kFullGraph),
      IsOk());
  ASSERT_EQ(GetReadyWork(kDeviceIndex, stream_id).ready_work_items.size(), 1);
  WriteBackMaterializationFutures(kDeviceIndex, stream_id, {}, buf);
  EXPECT_EQ(QueryStreamImpl(kDeviceIndex, stream_id),
            QueryStreamResult::kWaitingForCompletion);

  promise.Set(absl::OkStatus());
  EXPECT_EQ(QueryStreamImpl(kDeviceIndex, stream_id),
            QueryStreamResult::kSuccess);

  auto [err_promise, err_future] = xla::MakePromise<void>();
  err_promise.Set(TT_ERROR(error::kInternal) << "in-place query failure");
  buf.RecordInPlaceWrite(std::move(err_future), stream_id);
  ASSERT_THAT(
      InsertGraphBreak(kDeviceIndex, stream_id, {buf.device_buffer_list()},
                       MaterializationReason::kExplicitSync,
                       GraphSplitMode::kFullGraph),
      IsOk());
  ASSERT_EQ(GetReadyWork(kDeviceIndex, stream_id).ready_work_items.size(), 1);
  WriteBackMaterializationFutures(kDeviceIndex, stream_id, {}, buf);
  EXPECT_EQ(QueryStreamImpl(kDeviceIndex, stream_id),
            QueryStreamResult::kError);
}

TEST_F(PjrtTransferTest,
       DeviceToHostTransferInPlacePendingBlocksFlushStreamForGraphReplay) {
  constexpr c10::DeviceIndex kDeviceIndex = 0;
  const c10::StreamId stream_id = NextStreamId(kDeviceIndex);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef buf,
                          CreateFloatBuffer({1.5f, 2.5f, -3.5f, 4.5f}));
  ASSERT_THAT(buf.Synchronize(), IsOk());

  auto [promise, future] = xla::MakePromise<void>();
  buf.RecordInPlaceWrite(std::move(future), stream_id);

  std::vector<float> dst(4, 0.0f);
  {
    const auto [prev_device, prev_stream] = GetCurrentDeviceStreamId();
    ExchangeCurrentStreamId(kDeviceIndex, stream_id);
    const absl::Cleanup restore_stream = [prev_device, prev_stream] {
      ExchangeCurrentStreamId(prev_device, prev_stream);
    };
    ScheduleDeviceToHostTransfer(
        DeviceToHostTransfer::IntoBytes(buf, dst.data()));
  }

  absl::Notification flush_done;
  absl::Status flush_status;
  torch_tpu::ThreadPool pool("d2h_flush", /*num_threads=*/1);
  pool.Schedule([stream_id, &flush_done, &flush_status]() {
    flush_status = FlushStreamForGraphReplay(kDeviceIndex, stream_id);
    flush_done.Notify();
  });

  EXPECT_FALSE(
      flush_done.WaitForNotificationWithTimeout(absl::Milliseconds(50)));

  promise.Set(absl::OkStatus());
  flush_done.WaitForNotification();
  EXPECT_THAT(flush_status, IsOk());

  TT_ASSERT_OK_AND_ASSIGN(
      EventSnapshot snapshot,
      MaterializeStream(kDeviceIndex, stream_id,
                        MaterializationReason::kExplicitSync));
  ASSERT_THAT(snapshot.Synchronize(), IsOk());
  EXPECT_THAT(dst, ElementsAre(1.5f, 2.5f, -3.5f, 4.5f));
}

}  // namespace
}  // namespace torch_tpu
