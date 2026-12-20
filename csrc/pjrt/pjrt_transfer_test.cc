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
#include <atomic>
#include <utility>

#include "absl/cleanup/cleanup.h"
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
using ::testing::ElementsAre;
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
  absl::Notification awaiting_prepare;
  auto [promise, future] = xla::MakePromise<void>([&awaiting_prepare]() {
    awaiting_prepare.Notify();
    return xla::FutureHelpers::ProfilingKeys{};
  });
  std::atomic<bool> promise_set{false};
  absl::Notification prepare_done;
  absl::Status prepare_status;
  bool saw_promise_set = false;
  torch_tpu::ThreadPool pool("transfer", /*num_threads=*/1);
  const absl::Cleanup release_promise = [&promise, &promise_set] {
    if (!promise_set.exchange(true, std::memory_order_acq_rel)) {
      promise.Set();
    }
  };
  buf.RecordInPlaceWrite(std::move(future));
  pool.Schedule(
      [buf, &prepare_done, &prepare_status, &promise_set, &saw_promise_set]() {
        prepare_status = PreparedRawDmaBuffer::Prepare(buf).status();
        saw_promise_set = promise_set.load(std::memory_order_acquire);
        prepare_done.Notify();
      });
  ASSERT_TRUE(
      awaiting_prepare.WaitForNotificationWithTimeout(absl::Seconds(10)));
  EXPECT_FALSE(prepare_done.HasBeenNotified());
  promise_set.store(true, std::memory_order_release);
  promise.Set();
  ASSERT_TRUE(prepare_done.WaitForNotificationWithTimeout(absl::Seconds(10)));
  EXPECT_TRUE(saw_promise_set);
  EXPECT_THAT(prepare_status, IsOk());

  // Failed in-place write future must propagate through `WrapXlaError`.
  auto [err_promise, err_future] = xla::MakePromise<void>();
  err_promise.Set(TT_ERROR(error::kInternal) << "in-place dma write failed");
  buf.RecordInPlaceWrite(std::move(err_future));
  EXPECT_THAT(
      PreparedRawDmaBuffer::Prepare(buf).status(),
      StatusIs(error::kInternal,
               AllOf(HasSubstr("TPU buffer computation failed or not ready"),
                     HasSubstr("in-place dma write failed"))));

  // Recording a subsequent successful in-place write clears the failure.
  buf.RecordInPlaceWrite(xla::Future<void>(absl::OkStatus()));
  EXPECT_THAT(PreparedRawDmaBuffer::Prepare(buf).status(), IsOk());
}

TEST_F(PjrtTransferTest,
       ReusedPreparedRawDmaBufferRechecksEpochAfterRecordInPlaceWrite) {
  const std::array<float, 4> initial_values = {1.0f, 2.0f, 3.0f, 4.0f};
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef buf,
                          HostToDeviceTransfer::FromTensor(
                              initial_values.data(), initial_values.data(),
                              mlir::ElementType::F32, {4})
                              .Run());
  TT_ASSERT_OK_AND_ASSIGN(const PreparedRawDmaBuffer prepared,
                          PreparedRawDmaBuffer::Prepare(buf));

  std::array<float, 4> dst = {0.0f, 0.0f, 0.0f, 0.0f};
  TT_ASSERT_OK_AND_ASSIGN(
      xla::Future<> initial_copy,
      prepared.CopyDtoH(dst.data(), /*offset=*/0, sizeof(dst)));
  EXPECT_THAT(initial_copy.Await(), IsOk());
  EXPECT_THAT(dst, ElementsAre(1.0f, 2.0f, 3.0f, 4.0f));

  // A subsequent failed in-place write must fail reuse on the same handle
  // before launching DMA.
  auto [err_promise, err_future] = xla::MakePromise<void>();
  err_promise.Set(TT_ERROR(error::kInternal) << "reused dma write failed");
  buf.RecordInPlaceWrite(std::move(err_future));
  EXPECT_THAT(
      prepared.CopyDtoH(dst.data(), /*offset=*/0, sizeof(dst)).status(),
      StatusIs(error::kInternal,
               AllOf(HasSubstr("TPU buffer computation failed or not ready"),
                     HasSubstr("reused dma write failed"))));
  const std::array<float, 4> new_host = {5.0f, 6.0f, 7.0f, 8.0f};
  EXPECT_THAT(
      prepared.CopyHtoD(new_host.data(), /*offset=*/0, sizeof(new_host))
          .status(),
      StatusIs(error::kInternal,
               AllOf(HasSubstr("TPU buffer computation failed or not ready"),
                     HasSubstr("reused dma write failed"))));

  // A pending in-place write blocks reused CopyDtoH until fulfilled, then
  // completes the D2H transfer cleanly.
  absl::Notification awaiting_pending;
  auto [pending_promise, pending_future] =
      xla::MakePromise<void>([&awaiting_pending]() {
        awaiting_pending.Notify();
        return xla::FutureHelpers::ProfilingKeys{};
      });
  std::atomic<bool> pending_set{false};
  absl::Notification copy_done;
  absl::Status copy_status;
  bool saw_pending_set = false;
  torch_tpu::ThreadPool pool("dma_reuse", /*num_threads=*/1);
  const absl::Cleanup release_pending = [&pending_promise, &pending_set] {
    if (!pending_set.exchange(true, std::memory_order_acq_rel)) {
      pending_promise.Set();
    }
  };
  buf.RecordInPlaceWrite(std::move(pending_future));

  pool.Schedule([&prepared, &dst, &copy_done, &copy_status, &pending_set,
                 &saw_pending_set]() {
    absl::StatusOr<xla::Future<>> future =
        prepared.CopyDtoH(dst.data(), /*offset=*/0, sizeof(dst));
    copy_status = future.ok() ? future->Await() : future.status();
    saw_pending_set = pending_set.load(std::memory_order_acquire);
    copy_done.Notify();
  });
  ASSERT_TRUE(
      awaiting_pending.WaitForNotificationWithTimeout(absl::Seconds(10)));
  EXPECT_FALSE(copy_done.HasBeenNotified());

  dst.fill(0.0f);
  pending_set.store(true, std::memory_order_release);
  pending_promise.Set();
  ASSERT_TRUE(copy_done.WaitForNotificationWithTimeout(absl::Seconds(10)));
  EXPECT_TRUE(saw_pending_set);
  EXPECT_THAT(copy_status, IsOk());
  EXPECT_THAT(dst, ElementsAre(1.0f, 2.0f, 3.0f, 4.0f));
}

}  // namespace
}  // namespace torch_tpu
