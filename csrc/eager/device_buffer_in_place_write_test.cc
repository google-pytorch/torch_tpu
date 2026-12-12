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

#include <atomic>
#include <memory>
#include <optional>
#include <utility>

#include "absl/cleanup/cleanup.h"
#include "absl/log/absl_check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/notification.h"
#include "absl/time/time.h"
#include "csrc/common/compilation_cache.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/common/thread_pool.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/events_queue.h"
#include "csrc/eager/materialize.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/eager/tpu_hooks.h"
#include "csrc/pjrt/pjrt_state.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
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

class DeviceBufferInPlaceWriteTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    PjrtBackend::GetInstance().SetPjRtInitializationOptions(
        {.device_type = "tpu"});
    ABSL_CHECK_OK(AddTpuHooks());
    RegisterTpuAllocator();
    CompilationCache::GetInstance().SetOptions({});
  }

  static void TearDownTestSuite() {
    ShutDownMaterializationState();
    CompilationCache::ShutDown();
    PjrtBackend::GetInstance().Shutdown();
  }

  void SetUp() override { ClearAllStreams(); }
  void TearDown() override { ClearAllStreams(); }
};

TEST_F(DeviceBufferInPlaceWriteTest,
       RecordInPlaceWriteInvalidatesSynchronizeEpoch) {
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef buf,
                          CreateScalarMaterializedRef());
  ASSERT_THAT(buf.Synchronize(), IsOk());
  EXPECT_TRUE(buf.device_buffer_list()->is_synchronized());

  auto [promise, future] = xla::MakePromise<void>();
  buf.RecordInPlaceWrite(std::move(future));
  EXPECT_FALSE(buf.device_buffer_list()->is_synchronized());

  const xla::Future<void> ready = buf.GetReadyFuture();
  EXPECT_FALSE(ready.IsKnownReady());
  promise.Set();
  EXPECT_THAT(ready.Await(), IsOk());
  ASSERT_THAT(buf.Synchronize(), IsOk());
  EXPECT_TRUE(buf.device_buffer_list()->is_synchronized());

  auto [err_promise, err_future] = xla::MakePromise<void>();
  buf.RecordInPlaceWrite(std::move(err_future));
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

TEST_F(DeviceBufferInPlaceWriteTest,
       RecordInPlaceWriteSupersedesStalePjRtReadyError) {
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
  buf.RecordInPlaceWrite(xla::Future<void>(absl::OkStatus()));
  EXPECT_THAT(buf.Synchronize(), IsOk());
  EXPECT_THAT(buf.GetReadyFuture().Await(), IsOk());
}

TEST_F(DeviceBufferInPlaceWriteTest,
       SynchronizeDeletedBufferRespectsInPlaceWrite) {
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
  deleted_with_in_place.RecordInPlaceWrite(std::move(err_future));
  TT_ASSERT_OK_AND_ASSIGN(xla::PjRtBuffer* const pjrt_buf,
                          deleted_with_in_place.AwaitBuffer());
  pjrt_buf->Delete();
  ASSERT_TRUE(pjrt_buf->IsDeleted());
  EXPECT_THAT(deleted_with_in_place.Synchronize(),
              StatusIs(error::kInternal,
                       HasSubstr("in-place error on deleted buffer")));
}

TEST_F(DeviceBufferInPlaceWriteTest,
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
  std::atomic<bool> p1_set{false};
  absl::Notification sync_done;
  absl::Status sync_status;
  torch_tpu::ThreadPool pool("seq_overlap", /*num_threads=*/1);
  const absl::Cleanup release_p1 = [&promise1, &p1_set] {
    if (!p1_set.exchange(true, std::memory_order_acq_rel)) {
      promise1.Set(absl::OkStatus());
    }
  };
  buf.RecordInPlaceWrite(std::move(future1));
  EXPECT_FALSE(buf.device_buffer_list()->is_synchronized());

  pool.Schedule([buf, &sync_done, &sync_status]() {
    sync_status = buf.Synchronize();
    sync_done.Notify();
  });
  ASSERT_TRUE(
      awaiting_future1.WaitForNotificationWithTimeout(absl::Seconds(10)));

  // Record a second failing write while `Synchronize()` is blocked on
  // `future1`.
  auto [promise2, future2] = xla::MakePromise<void>();
  buf.RecordInPlaceWrite(std::move(future2));
  p1_set.store(true, std::memory_order_release);
  promise1.Set(absl::OkStatus());
  ASSERT_TRUE(sync_done.WaitForNotificationWithTimeout(absl::Seconds(10)));
  EXPECT_THAT(sync_status, IsOk());
  EXPECT_FALSE(buf.device_buffer_list()->is_synchronized());

  // Even when `promise2` fails later, the next `Synchronize()` must still await
  // and propagate `future2` instead of hitting a stale synchronized fast path.
  promise2.Set(TT_ERROR(error::kInternal)
               << "overlapping in-place write failed");
  EXPECT_THAT(buf.Synchronize(),
              StatusIs(error::kInternal,
                       AllOf(HasSubstr("failed to synchronize device buffer"),
                             HasSubstr("overlapping in-place write failed"))));
  EXPECT_FALSE(buf.device_buffer_list()->is_synchronized());

  buf.RecordInPlaceWrite(xla::Future<void>(absl::OkStatus()));
  EXPECT_THAT(buf.Synchronize(), IsOk());
  EXPECT_TRUE(buf.device_buffer_list()->is_synchronized());
}

TEST_F(DeviceBufferInPlaceWriteTest,
       OverlappingSynchronizeEpochDoesNotRegressOnLateWaiter) {
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef buf,
                          CreateScalarMaterializedRef());
  ASSERT_THAT(buf.Synchronize(), IsOk());

  absl::Notification awaiting_future1;
  auto [promise1, future1] = xla::MakePromise<void>([&awaiting_future1]() {
    awaiting_future1.Notify();
    return xla::FutureHelpers::ProfilingKeys{};
  });
  std::atomic<bool> p1_set{false};
  absl::Notification waiter1_done;
  absl::Status waiter1_status;
  torch_tpu::ThreadPool pool("cas_noreg", /*num_threads=*/1);
  const absl::Cleanup release_p1 = [&promise1, &p1_set] {
    if (!p1_set.exchange(true, std::memory_order_acq_rel)) {
      promise1.Set(absl::OkStatus());
    }
  };
  buf.RecordInPlaceWrite(std::move(future1));

  pool.Schedule([buf, &waiter1_done, &waiter1_status]() {
    waiter1_status = buf.Synchronize();
    waiter1_done.Notify();
  });
  ASSERT_TRUE(
      awaiting_future1.WaitForNotificationWithTimeout(absl::Seconds(10)));

  // Advance to epoch 2 and complete Synchronize() for epoch 2 BEFORE waiter 1
  // finishes epoch 1.
  buf.RecordInPlaceWrite(xla::Future<void>(absl::OkStatus()));
  ASSERT_THAT(buf.Synchronize(), IsOk());
  EXPECT_TRUE(buf.device_buffer_list()->is_synchronized());

  p1_set.store(true, std::memory_order_release);
  promise1.Set(absl::OkStatus());
  ASSERT_TRUE(waiter1_done.WaitForNotificationWithTimeout(absl::Seconds(10)));
  EXPECT_THAT(waiter1_status, IsOk());
  EXPECT_TRUE(buf.device_buffer_list()->is_synchronized());
}

}  // namespace
}  // namespace torch_tpu
