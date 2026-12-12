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

#include "csrc/eager/materialization_waker.h"

#include <atomic>
#include <cstdint>
#include <optional>
#include <utility>
#include <variant>

#include "absl/cleanup/cleanup.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/synchronization/notification.h"
#include "absl/time/time.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/thread_pool.h"
#include "csrc/eager/current_stream.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "xla/future.h"

namespace torch_tpu {
namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

TEST(MaterializationWakerTest,
     PullPrioritizesDrainedFlushOverReadyWorkAndWaitsForBlockedStream) {
  std::atomic<int64_t> pending_tasks{0};
  MaterializationWaker waker(&pending_tasks);
  constexpr DeviceIndex kDeviceIndex = 0;
  constexpr StreamId kReadyStream = 1;
  constexpr StreamId kBlockedStream = 2;
  constexpr StreamId kFlushedStream = 3;

  auto [blocked_promise, blocked_future] = xla::MakePromise<void>();
  bool blocked_fulfilled = false;
  const absl::Cleanup fulfill_blocked = [&blocked_promise, &blocked_fulfilled] {
    if (!blocked_fulfilled) {
      blocked_fulfilled = true;
      blocked_promise.Set(absl::OkStatus());
    }
  };

  waker.Push(kDeviceIndex, kReadyStream);
  waker.PushBlocked(kDeviceIndex, kBlockedStream, std::move(blocked_future));

  auto [blocked_flush_promise, blocked_flush_future] = xla::MakePromise<void>();
  EXPECT_EQ(waker.PushFlush(kDeviceIndex, kBlockedStream,
                            std::move(blocked_flush_promise)),
            MaterializationWaker::PushFlushResult::kEnqueued);

  auto [drained_flush_promise, drained_flush_future] = xla::MakePromise<void>();
  EXPECT_EQ(waker.PushFlush(kDeviceIndex, kFlushedStream,
                            std::move(drained_flush_promise)),
            MaterializationWaker::PushFlushResult::kEnqueued);
  EXPECT_EQ(pending_tasks.load(std::memory_order_acquire), 4);

  // Drained flush barriers are pulled ahead of ready materialization work on
  // other streams, while flush barriers for streams with remaining tasks wait.
  MaterializationOrShutdown first = waker.Pull();
  ASSERT_TRUE(std::holds_alternative<FlushWorkerTask>(first));
  EXPECT_EQ(std::get<FlushWorkerTask>(first).stream_id, kFlushedStream);
  std::get<FlushWorkerTask>(first).promise.Set(absl::OkStatus());
  pending_tasks.fetch_sub(1, std::memory_order_acq_rel);
  EXPECT_TRUE(drained_flush_future.IsKnownReady());

  MaterializationOrShutdown second = waker.Pull();
  ASSERT_TRUE(std::holds_alternative<MaterializationTask>(second));
  EXPECT_EQ(std::get<MaterializationTask>(second).stream_id, kReadyStream);
  pending_tasks.fetch_sub(1, std::memory_order_acq_rel);

  // Once the blocked stream's blocking future becomes ready, its
  // materialization task is pulled before its queued flush barrier.
  blocked_fulfilled = true;
  blocked_promise.Set(absl::OkStatus());

  MaterializationOrShutdown third = waker.Pull();
  ASSERT_TRUE(std::holds_alternative<MaterializationTask>(third));
  EXPECT_EQ(std::get<MaterializationTask>(third).stream_id, kBlockedStream);
  pending_tasks.fetch_sub(1, std::memory_order_acq_rel);

  MaterializationOrShutdown fourth = waker.Pull();
  ASSERT_TRUE(std::holds_alternative<FlushWorkerTask>(fourth));
  EXPECT_EQ(std::get<FlushWorkerTask>(fourth).stream_id, kBlockedStream);
  std::get<FlushWorkerTask>(fourth).promise.Set(absl::OkStatus());
  pending_tasks.fetch_sub(1, std::memory_order_acq_rel);
  EXPECT_TRUE(blocked_flush_future.IsKnownReady());

  auto [idle_flush_promise, idle_flush_future] = xla::MakePromise<void>();
  EXPECT_EQ(waker.PushFlush(kDeviceIndex, kReadyStream,
                            std::move(idle_flush_promise)),
            MaterializationWaker::PushFlushResult::kIdle);
}

TEST(MaterializationWakerTest,
     PushDeduplicatesExistingTaskAndShutdownFailsQueuedFlushes) {
  std::atomic<int64_t> pending_tasks{0};
  MaterializationWaker waker(&pending_tasks);
  constexpr DeviceIndex kDeviceIndex = 0;
  constexpr StreamId kStreamId = 1;

  auto [first_promise, first_future] = xla::MakePromise<void>();
  auto [second_promise, second_future] = xla::MakePromise<void>();
  bool fulfilled = false;
  const absl::Cleanup fulfill_promises = [&first_promise, &second_promise,
                                          &fulfilled] {
    if (!fulfilled) {
      fulfilled = true;
      first_promise.Set(absl::OkStatus());
      second_promise.Set(absl::OkStatus());
    }
  };

  waker.PushBlocked(kDeviceIndex, kStreamId, std::move(first_future));
  // Updating or pushing the same stream must not double-count `pending_tasks`.
  waker.Push(kDeviceIndex, kStreamId);
  waker.PushBlocked(kDeviceIndex, kStreamId, std::move(second_future));
  EXPECT_EQ(pending_tasks.load(std::memory_order_acquire), 1);

  auto [flush_promise, flush_future] = xla::MakePromise<void>();
  EXPECT_EQ(waker.PushFlush(kDeviceIndex, kStreamId, std::move(flush_promise)),
            MaterializationWaker::PushFlushResult::kEnqueued);
  EXPECT_EQ(pending_tasks.load(std::memory_order_acquire), 2);

  waker.Shutdown();
  auto [post_shutdown_promise, post_shutdown_future] = xla::MakePromise<void>();
  EXPECT_EQ(waker.PushFlush(kDeviceIndex, kStreamId,
                            std::move(post_shutdown_promise)),
            MaterializationWaker::PushFlushResult::kShuttingDown);

  MaterializationOrShutdown pulled = waker.Pull();
  EXPECT_TRUE(std::holds_alternative<ShutdownSentinel>(pulled));
  EXPECT_EQ(pending_tasks.load(std::memory_order_acquire), 1);

  waker.FailRemainingFlushTasks(TT_ERROR(error::kCancelled) << "shutting down");
  EXPECT_EQ(pending_tasks.load(std::memory_order_acquire), 0);
  EXPECT_THAT(flush_future.Await(),
              StatusIs(error::kCancelled, HasSubstr("shutting down")));
}

TEST(MaterializationWakerTest, PushBlockedUpdateWakesPullingThread) {
  std::atomic<int64_t> pending_tasks{0};
  MaterializationWaker waker(&pending_tasks);
  constexpr DeviceIndex kDeviceIndex = 0;
  constexpr StreamId kStreamId = 1;

  auto [pending_promise, pending_future] = xla::MakePromise<void>();
  bool pending_fulfilled = false;
  const absl::Cleanup cleanup_pending = [&pending_promise, &pending_fulfilled] {
    if (!pending_fulfilled) {
      pending_fulfilled = true;
      pending_promise.Set(absl::OkStatus());
    }
  };
  waker.PushBlocked(kDeviceIndex, kStreamId, std::move(pending_future));

  absl::Notification pull_started;
  absl::Notification pull_done;
  std::optional<MaterializationOrShutdown> pulled;
  {
    torch_tpu::ThreadPool pool("waker_test", /*num_threads=*/1);
    pool.Schedule([&waker, &pull_started, &pull_done, &pulled]() {
      pull_started.Notify();
      pulled = waker.Pull();
      pull_done.Notify();
    });
    pull_started.WaitForNotification();
    EXPECT_FALSE(
        pull_done.WaitForNotificationWithTimeout(absl::Milliseconds(20)));
    // Updating the existing blocked task with an already-ready future must
    // wake `Pull()` even when it is already asleep on the unready task.
    waker.PushBlocked(kDeviceIndex, kStreamId,
                      xla::Future<void>(absl::OkStatus()));
    EXPECT_TRUE(pull_done.WaitForNotificationWithTimeout(absl::Seconds(10)));
    if (!pull_done.HasBeenNotified()) {
      waker.Shutdown();
    }
  }
  ASSERT_TRUE(pulled.has_value());
  ASSERT_TRUE(std::holds_alternative<MaterializationTask>(*pulled));
  EXPECT_EQ(std::get<MaterializationTask>(*pulled).stream_id, kStreamId);
  pending_tasks.fetch_sub(1, std::memory_order_acq_rel);
  EXPECT_EQ(pending_tasks.load(std::memory_order_acquire), 0);
}

}  // namespace
}  // namespace torch_tpu
