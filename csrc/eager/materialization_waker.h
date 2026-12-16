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

#ifndef TORCH_TPU_CSRC_EAGER_MATERIALIZATION_WAKER_H_
#define TORCH_TPU_CSRC_EAGER_MATERIALIZATION_WAKER_H_

#include <atomic>
#include <cstdint>
#include <deque>
#include <optional>
#include <variant>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/base/thread_annotations.h"
#include "absl/status/status.h"
#include "absl/synchronization/mutex.h"
#include "csrc/eager/current_stream.h"
#include "xla/future.h"

namespace torch_tpu {

// A task to materialize a stream.
// This checks the stream state and enqueues all necessary executions to
// catch the stream up to the most recent snapshot (created by
// EventSnapshot::Record or RecordDeviceSnapshots).
struct MaterializationTask {
  DeviceIndex device_index;
  StreamId stream_id;
};

// Signals that a shutdown has been initiated.
enum class ShutdownSentinel {};

// Barrier task forwarded through `materialize_thread_` -> `execute_thread_` so
// callers can wait until all prior background materialization and PJRT enqueue
// tasks have been submitted to PJRT.
struct FlushWorkerTask {
  DeviceIndex device_index = 0;
  StreamId stream_id = 0;
  xla::Promise<void> promise;
};

using MaterializationOrShutdown =
    std::variant<ShutdownSentinel, MaterializationTask, FlushWorkerTask>;

// A waker for materialization tasks.
// Streams can become blocked while waiting for executions on other streams.
// If some streams are blocked while others are unblocked, this class executes
// the unblocked streams, prioritizing them in order of original insertion.
// If all streams are blocked (or there are no streams at all) then it puts
// the thread to sleep until either a new stream is added, or a future signals
// that a previously blocked stream has been unblocked.
class MaterializationWaker {
 public:
  enum class PushFlushResult {
    kEnqueued,
    kIdle,
    kShuttingDown,
  };

  // `*pending_tasks` must outlive this `MaterializationWaker`.
  explicit MaterializationWaker(
      std::atomic<int64_t>* absl_nonnull pending_tasks)
      : pending_tasks_(pending_tasks) {}

  MaterializationWaker(const MaterializationWaker&) = delete;
  MaterializationWaker& operator=(const MaterializationWaker&) = delete;

  // Initiates a shutdown. After this is called, no new tasks will be accepted;
  // existing tasks will be executed if they are unblocked, but as soon as they
  // are all blocked we will stop executing immediately.
  void Shutdown();

  // Pushes a new, unblocked materialization task to the waker.
  // If a task for the same stream already exists, this is a no-op.
  void Push(DeviceIndex device_index, StreamId stream_id);

  // Enqueues a flush barrier for `(device_index, stream_id)` to be forwarded
  // once materialization tasks on that stream have drained. Returns
  // `kShuttingDown` if shutdown has begun or `kIdle` if no tasks remain in
  // flight.
  [[nodiscard]] PushFlushResult PushFlush(DeviceIndex device_index,
                                          StreamId stream_id,
                                          xla::Promise<void> promise);

  // Pushes a new, blocked materialization task to the waker.
  // If this device and stream already exists, then the blocking future is
  // updated to the new one.
  void PushBlocked(DeviceIndex device_index, StreamId stream_id,
                   xla::Future<void> blocked_until);

  // Blocks the calling thread until there is unblocked work to be processed.
  MaterializationOrShutdown Pull();

  // Fails any flush barriers that remained queued after `Shutdown()` joined the
  // worker threads.
  void FailRemainingFlushTasks(const absl::Status& shutdown_status);

 private:
  struct BlockedMaterializationTask {
    DeviceIndex device_index;
    StreamId stream_id;
    xla::Future<void> blocked_until = absl::OkStatus();
  };

  // Removes and returns the first queued flush barrier whose stream has no
  // materialization task left in `tasks_`, or `std::nullopt` when shutting down
  // or when none is ready.
  std::optional<FlushWorkerTask> TakeDrainedFlushLocked()
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  // Convenience function, common between Push, PushBlocked, and
  // TakeDrainedFlushLocked.
  BlockedMaterializationTask* absl_nullable FindBlockedMaterializationTask(
      DeviceIndex device_index, StreamId stream_id)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  std::atomic<int64_t>* absl_nonnull pending_tasks_;
  absl::Mutex mu_;
  std::vector<BlockedMaterializationTask> tasks_ ABSL_GUARDED_BY(mu_);
  std::deque<FlushWorkerTask> flush_tasks_ ABSL_GUARDED_BY(mu_);
  bool shutdown_ ABSL_GUARDED_BY(mu_) = false;
  bool sleeping_ ABSL_GUARDED_BY(mu_) = false;
};

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_EAGER_MATERIALIZATION_WAKER_H_
