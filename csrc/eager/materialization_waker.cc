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
#include <deque>
#include <optional>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/base/thread_annotations.h"
#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "absl/synchronization/mutex.h"
#include "csrc/eager/current_stream.h"
#include "xla/future.h"

namespace torch_tpu {

void MaterializationWaker::Shutdown() {
  absl::MutexLock lock(mu_);
  shutdown_ = true;
  sleeping_ = false;
}

void MaterializationWaker::Push(const DeviceIndex device_index,
                                const StreamId stream_id) {
  absl::MutexLock lock(mu_);
  if (shutdown_) {
    return;
  }
  if (FindBlockedMaterializationTask(device_index, stream_id) != nullptr) {
    return;
  }
  pending_tasks_->fetch_add(1, std::memory_order_acq_rel);
  tasks_.emplace_back(device_index, stream_id);
  sleeping_ = false;
}

MaterializationWaker::PushFlushResult MaterializationWaker::PushFlush(
    const DeviceIndex device_index, const StreamId stream_id,
    xla::Promise<void> promise) {
  absl::MutexLock lock(mu_);
  if (shutdown_) {
    return PushFlushResult::kShuttingDown;
  }
  if (pending_tasks_->load(std::memory_order_acquire) == 0) {
    return PushFlushResult::kIdle;
  }
  pending_tasks_->fetch_add(1, std::memory_order_acq_rel);
  flush_tasks_.push_back(FlushWorkerTask{
      .device_index = device_index,
      .stream_id = stream_id,
      .promise = std::move(promise),
  });
  sleeping_ = false;
  return PushFlushResult::kEnqueued;
}

void MaterializationWaker::PushBlocked(const DeviceIndex device_index,
                                       const StreamId stream_id,
                                       xla::Future<void> blocked_until) {
  // Register the callback without holding the mutex.
  // If `blocked_until` is already ready, this will be called immediately by
  // the registering thread, which acquires the mutex; `absl::MutexLock` is not
  // re-entry safe, so the callback must be fully registered before we acquire
  // the mutex below to prevent recursive deadlock.
  blocked_until.OnReady([this](const absl::Status& status) {
    if (!status.ok()) {
      // Satisfy the `status.IgnoreError()` linter.
      ABSL_VLOG(1)
          << "stream-blocking future failed, waking up materialization "
             "thread anyway. Error: "
          << status;
    }
    absl::MutexLock lock(mu_);
    if (shutdown_) {
      return;
    }
    sleeping_ = false;
  });

  absl::MutexLock lock(mu_);
  if (shutdown_) {
    return;
  }
  if (auto* existing_task =
          FindBlockedMaterializationTask(device_index, stream_id);
      existing_task != nullptr) {
    existing_task->blocked_until = std::move(blocked_until);
    sleeping_ = false;
    return;
  }
  pending_tasks_->fetch_add(1, std::memory_order_acq_rel);
  tasks_.emplace_back(device_index, stream_id, std::move(blocked_until));
  sleeping_ = false;
}

MaterializationOrShutdown MaterializationWaker::Pull() {
  absl::MutexLock lock(mu_);

  while (true) {
    // Forward any stream flush barrier whose stream has no task remaining in
    // `tasks_` before scanning ready tasks for other streams, so continuous
    // work on unrelated streams cannot starve a replay flush. Because
    // `Pull()` runs between steps on the single materialization thread, any
    // prior `MaterializationTask` for that stream has already pushed its
    // `ExecutionTask`s into FIFO `execute_tasks_`.
    if (std::optional<FlushWorkerTask> flush_task = TakeDrainedFlushLocked();
        flush_task.has_value()) {
      return std::move(*flush_task);
    }

    // Check if we have an unblocked task; if so, return it.
    if (auto it = absl::c_find_if(tasks_,
                                  [](const BlockedMaterializationTask& task) {
                                    return task.blocked_until.IsReady();
                                  });
        it != tasks_.end()) {
      MaterializationTask task = {
          .device_index = it->device_index,
          .stream_id = it->stream_id,
      };
      tasks_.erase(it);
      return task;
    }

    // No unblocked task. If we're shutting down, do not wait for any to
    // become unblocked, just exit now.
    if (shutdown_) {
      if (!tasks_.empty()) {
        pending_tasks_->fetch_sub(static_cast<int64_t>(tasks_.size()),
                                  std::memory_order_acq_rel);
        tasks_.clear();
      }
      return ShutdownSentinel{};
    }

    // Wait until any blocked task is ready, or we get a new one, or we are
    // shutting down.
    sleeping_ = true;
    mu_.Await(absl::Condition(
        +[](bool* sleeping) { return !(*sleeping); }, &sleeping_));
  }
}

void MaterializationWaker::FailRemainingFlushTasks(
    const absl::Status& shutdown_status) {
  std::deque<FlushWorkerTask> remaining_flushes;
  {
    absl::MutexLock lock(mu_);
    if (flush_tasks_.empty()) {
      return;
    }
    ABSL_LOG(WARNING) << "[MaterializationWorker::Shutdown] "
                      << "flush_tasks_ is not empty after shutdown sentinel. "
                         "Discarding "
                      << flush_tasks_.size() << " tasks";
    remaining_flushes.swap(flush_tasks_);
  }
  while (!remaining_flushes.empty()) {
    remaining_flushes.front().promise.Set(shutdown_status);
    pending_tasks_->fetch_sub(1, std::memory_order_acq_rel);
    remaining_flushes.pop_front();
  }
}

std::optional<FlushWorkerTask> MaterializationWaker::TakeDrainedFlushLocked()
    ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
  if (shutdown_) {
    return std::nullopt;
  }
  for (auto it = flush_tasks_.begin(); it != flush_tasks_.end(); ++it) {
    if (FindBlockedMaterializationTask(it->device_index, it->stream_id) ==
        nullptr) {
      FlushWorkerTask flush_task = std::move(*it);
      flush_tasks_.erase(it);
      return flush_task;
    }
  }
  return std::nullopt;
}

MaterializationWaker::BlockedMaterializationTask* absl_nullable
MaterializationWaker::FindBlockedMaterializationTask(
    const DeviceIndex device_index, const StreamId stream_id)
    ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
  for (auto& task : tasks_) {
    if (task.device_index == device_index && task.stream_id == stream_id) {
      return &task;
    }
  }
  return nullptr;
}

}  // namespace torch_tpu
