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

#include <atomic>
#include <utility>

#include "absl/log/absl_check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/synchronization/notification.h"
#include "absl/time/time.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/common/thread_pool.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/pjrt/pjrt_state.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "xla/future.h"

namespace torch_tpu {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::HasSubstr;

class PjrtTransferTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    PjrtBackend::GetInstance().SetPjRtInitializationOptions(
        {.device_type = "tpu"});
    ABSL_CHECK_OK(PjrtBackend::GetInstance().EnsureInitialized());
  }

  static void TearDownTestSuite() { PjrtBackend::GetInstance().Shutdown(); }
};

TEST_F(PjrtTransferTest,
       PreparedRawDmaBufferWaitsOnAndPropagatesInPlaceWriteFuture) {
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef buf,
      HostToDeviceTransfer::FromZeroes(mlir::ElementType::F32, {4}).Run());

  // Pending in-place write future must block `PreparedRawDmaBuffer::Prepare`
  // until resolved.
  auto [promise, future] = xla::MakePromise<void>();
  buf.RecordInPlaceWrite(std::move(future), buf.stream_id());
  absl::Notification prepare_started;
  absl::Notification prepare_done;
  absl::Status prepare_status;
  std::atomic<bool> promise_set{false};
  bool saw_promise_set = false;
  torch_tpu::ThreadPool pool("transfer", /*num_threads=*/1);
  pool.Schedule([buf, &prepare_started, &prepare_done, &prepare_status,
                 &promise_set, &saw_promise_set]() {
    prepare_started.Notify();
    prepare_status = PreparedRawDmaBuffer::Prepare(buf).status();
    saw_promise_set = promise_set.load(std::memory_order_acquire);
    prepare_done.Notify();
  });
  prepare_started.WaitForNotification();
  EXPECT_FALSE(
      prepare_done.WaitForNotificationWithTimeout(absl::Milliseconds(50)));
  promise_set.store(true, std::memory_order_release);
  promise.Set();
  prepare_done.WaitForNotification();
  EXPECT_TRUE(saw_promise_set);
  EXPECT_THAT(prepare_status, IsOk());

  // Failed in-place write future must propagate through `WrapXlaError`.
  auto [err_promise, err_future] = xla::MakePromise<void>();
  err_promise.Set(TT_ERROR(error::kInternal) << "in-place dma write failed");
  buf.RecordInPlaceWrite(std::move(err_future), buf.stream_id());
  EXPECT_THAT(
      PreparedRawDmaBuffer::Prepare(buf).status(),
      StatusIs(error::kInternal,
               AllOf(HasSubstr("TPU buffer computation failed or not ready"),
                     HasSubstr("in-place dma write failed"))));

  // Recording a subsequent successful in-place write clears the failure.
  buf.RecordInPlaceWrite(xla::Future<void>(absl::OkStatus()), buf.stream_id());
  EXPECT_THAT(PreparedRawDmaBuffer::Prepare(buf).status(), IsOk());
}

}  // namespace
}  // namespace torch_tpu
