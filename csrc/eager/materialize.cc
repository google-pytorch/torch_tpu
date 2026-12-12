/*
 * Copyright 2025 Google LLC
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

#include "csrc/eager/materialize.h"

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <optional>
#include <queue>
#include <string_view>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/no_destructor.h"
#include "absl/base/nullability.h"
#include "absl/base/optimization.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/absl_check.h"
#include "absl/log/absl_log.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "c10/core/Device.h"
#include "c10/core/Stream.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/compilation.h"
#include "csrc/common/context_manager.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/reroute_warnings.h"
#include "csrc/common/shape.h"
#include "csrc/common/status_builder.h"
#include "csrc/eager/current_stream.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/eager_mode.h"
#include "csrc/eager/events_queue.h"
#include "csrc/eager/execution_task.h"
#include "csrc/eager/graph_capture_state.h"
#include "csrc/eager/split_traversal.h"
#include "csrc/eager/structured_log_buffer.h"
#include "csrc/eager/traversal_utils.h"
#include "csrc/pjrt/pjrt_execute.h"
#include "mlir/IR/MLIRContext.h"
#include "tsl/profiler/lib/connected_traceme.h"
#include "tsl/profiler/lib/context_types.h"
#include "tsl/profiler/lib/traceme.h"
#include "xla/future.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/shape.h"

namespace torch_tpu {
namespace {

// A task to materialize a stream.
// This will check the stream state and enqueue all necessary executions to
// catch the stream up to the most recent snapshot (created by
// EventSnapshot::Record or RecordDeviceSnapshots)
struct MaterializationTask {
  c10::DeviceIndex device_index;
  c10::StreamId stream_id;
};

// Signals that a shutdown has been initiated.
enum class ShutdownSentinel {};

struct StreamExecutionTask {
  c10::DeviceIndex device_index = 0;
  c10::StreamId stream_id = 0;
  ExecutionTask task;
};

using MaterializationOrShutdown =
    std::variant<ShutdownSentinel, MaterializationTask>;
using ExecutionOrShutdown = std::variant<ShutdownSentinel, StreamExecutionTask>;

absl::Status MaterializationWorkerShutdownError() {
  return TT_ERROR(error::kCancelled)  // ERROR_COV_INFEASIBLE=unreachable
                                      // from Python
         << "materialization worker is shutting down";
}

// Tracks in-flight MaterializationTask and ExecutionTask counts per
// `(device_index, stream_id)` so a replay flush on an idle stream returns
// immediately without waiting behind unrelated active or blocked streams.
class StreamInflightTracker {
 public:
  void Add(const c10::DeviceIndex device_index, const c10::StreamId stream_id,
           const int64_t delta) ABSL_LOCKS_EXCLUDED(mu_) {
    ABSL_DCHECK_GT(delta, 0);
    absl::MutexLock lock(mu_);
    counts_[DeviceStreamId{device_index, stream_id}] += delta;
  }

  void Done(const c10::DeviceIndex device_index, const c10::StreamId stream_id,
            const int64_t delta = 1) ABSL_LOCKS_EXCLUDED(mu_) {
    ABSL_DCHECK_GT(delta, 0);
    absl::MutexLock lock(mu_);
    const auto it = counts_.find(DeviceStreamId{device_index, stream_id});
    ABSL_DCHECK(it != counts_.end() && it->second >= delta);
    if (it != counts_.end()) {
      it->second -= delta;
      if (it->second <= 0) {
        counts_.erase(it);
      }
    }
  }

  void Shutdown() ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    shutdown_ = true;
  }

  absl::Status WaitUntilIdle(const c10::DeviceIndex device_index,
                             const c10::StreamId stream_id)
      ABSL_LOCKS_EXCLUDED(mu_) {
    const DeviceStreamId key{device_index, stream_id};
    absl::MutexLock lock(mu_);
    auto is_idle_or_shutdown = [this, key]()
                                   ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
                                     return shutdown_ || !counts_.contains(key);
                                   };
    mu_.Await(absl::Condition(&is_idle_or_shutdown));
    if (shutdown_) {
      return MaterializationWorkerShutdownError();
    }
    return absl::OkStatus();
  }

 private:
  absl::Mutex mu_;
  absl::flat_hash_map<DeviceStreamId, int64_t> counts_ ABSL_GUARDED_BY(mu_);
  bool shutdown_ ABSL_GUARDED_BY(mu_) = false;
};

// A waker for materialization tasks.
// Streams can become blocked while waiting for executions on other streams.
// If some streams are blocked while others are unblocked, this class will
// executed the unblocked streams, prioritizing them in order of original
// insertion.
// If all streams are blocked (or there are no streams at all) then it will put
// the thread to sleep until either a new stream is added, or a future signals
// that a previously blocked stream has been unblocked.
class MaterializationWaker {
 public:
  explicit MaterializationWaker(StreamInflightTracker& inflight)
      : inflight_(inflight) {}

  // Initiates a shutdown. After this is called, no new tasks will be accepted;
  // existing tasks will be executed if they are unblocked, but as soon as they
  // are all blocked we will stop executing immediately.
  void Shutdown() {
    absl::MutexLock lock(mu_);
    shutdown_ = true;
    sleeping_ = false;
  }

  // Pushes a new, unblocked materialization task to the waker.
  // If a task for the same stream already exists, this is a no-op.
  void Push(c10::DeviceIndex device_index, c10::StreamId stream_id) {
    absl::MutexLock lock(mu_);
    if (shutdown_) {
      return;
    }
    if (FindBlockedMaterializationTask(device_index, stream_id) != nullptr) {
      return;
    }
    inflight_.Add(device_index, stream_id, 1);
    tasks_.emplace_back(device_index, stream_id);
    sleeping_ = false;
  }

  // Pushes a new, blocked materialization task to the waker.
  // If this device and stream already exists, then the blocking future is
  // updated to the new one.
  void PushBlocked(c10::DeviceIndex device_index, c10::StreamId stream_id,
                   xla::Future<void> blocked_until) {
    // Register the callback without holding the mutex.
    // If blocked_until is already ready, this will be called immediately by
    // the registering thread, which acquires the mutex; absl::MutexLock is not
    // re-entry safe, so the callback must be fully registered before we acquire
    // the mutex below to prevent recursive deadlock.
    blocked_until.OnReady([this](absl::Status status) mutable {
      if (!status.ok()) {
        // Satisfy the status.IgnoreError() linter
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
      return;
    }
    inflight_.Add(device_index, stream_id, 1);
    tasks_.emplace_back(device_index, stream_id, std::move(blocked_until));
  }

  // Blocks the calling thread until there is unblocked work to be processed.
  MaterializationOrShutdown Pull() {
    absl::MutexLock lock(mu_);

    while (true) {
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
        for (const BlockedMaterializationTask& task : tasks_) {
          inflight_.Done(task.device_index, task.stream_id);
        }
        tasks_.clear();
        return ShutdownSentinel{};
      }

      // Wait until any blocked task is ready, or we get a new one, or we are
      // shutting down.
      sleeping_ = true;
      mu_.Await(absl::Condition(
          +[](bool* sleeping) { return !(*sleeping); }, &sleeping_));
    }
  }

 private:
  struct BlockedMaterializationTask {
    c10::DeviceIndex device_index;
    c10::StreamId stream_id;
    xla::Future<void> blocked_until = absl::OkStatus();
  };

  // Convenience function, common between Push and PushBlocked.
  BlockedMaterializationTask* absl_nullable FindBlockedMaterializationTask(
      c10::DeviceIndex device_index, c10::StreamId stream_id)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    for (auto& task : tasks_) {
      if (task.device_index == device_index && task.stream_id == stream_id) {
        return &task;
      }
    }
    return nullptr;
  }

  StreamInflightTracker& inflight_;
  absl::Mutex mu_;
  std::vector<BlockedMaterializationTask> tasks_ ABSL_GUARDED_BY(mu_);
  bool shutdown_ ABSL_GUARDED_BY(mu_) = false;
  bool sleeping_ ABSL_GUARDED_BY(mu_) = false;
};

// Checks that all must_materialize nodes in the task have started
// materializing. If any are not materializing, then those nodes are marked
// as an error and the first error is returned to signal an overall task
// failure.
absl::Status VerifyMustMaterialize(
    absl::Span<const SharedDeviceBufferList> must_materialize) {
  absl::Status first_missing_node_error = absl::OkStatus();
  for (const auto& node : must_materialize) {
    if (!node->is_materializing()) {
      auto error = TT_ERROR(error::kInternal)
                   << "materialization failed for node " << node;
      node->SetAsError(error);
      if (first_missing_node_error.ok()) {
        first_missing_node_error = error;
      }
    }
  }
  return first_missing_node_error;
}

enum class DeviceOutputTracking {
  kDeferToSnapshot,
  kRecordReadyFuture,
};

// Returns a ready future for `ref`, treating a buffer already deleted or
// donated to a subsequent execution as complete on device.
xla::Future<void> GetSnapshotDeviceReadyFuture(const DeviceBufferRef& ref) {
  xla::Future<void> ready = ref.GetReadyFuture();
  if (ready.IsKnownReady() && !ready.Await().ok() &&
      ref.GetMaterializationFuture().IsKnownReady()) {
    if (const auto buf = ref.AwaitBuffer(); buf.ok() && (*buf)->IsDeleted()) {
      return xla::Future<void>(absl::OkStatus());
    }
  }
  return ready;
}

// Appends futures for an ExecutionTask's outputs to `futures` and updates
// `last_device_output` when `output_tracking == kDeferToSnapshot`.
//
// All device-resident outputs of a single PjRtLoadedExecutable::Execute call
// share the same underlying TPU completion event, while pinned-host outputs
// additionally wait on their individual D2H transfer events. Because TensorCore
// executions on `execute_thread_` are enqueued onto a single in-order PJRT
// device queue, awaiting the latest TensorCore output at EventSnapshot time is
// sufficient for device completion, while `GetMaterializationFuture()` still
// surfaces compilation and synchronous enqueue errors without registering a
// `PJRT_Event_OnReady` callback on every op. Standalone SparseCore programs
// (`CorePinningMode::kSparseCore`, which run on a separate hardware queue when
// `!TcControl()`) and `CompiledExecution` tasks record `GetReadyFuture()`
// directly without overwriting `last_device_output`.
void AppendExecutionTaskReadyFutures(
    const ExecutionTask& execution_task, DeviceOutputTracking output_tracking,
    std::vector<xla::Future<void>>& futures,
    std::optional<DeviceBufferRef>& last_device_output) {
  const DeviceBufferRef* representative_device_output = nullptr;
  for (const DeviceBufferRef& output : execution_task.outputs()) {
    if (output.is_pinned_host()) {
      futures.push_back(output.GetReadyFuture());
    } else {
      representative_device_output = &output;
    }
  }
  if (representative_device_output != nullptr) {
    if (output_tracking == DeviceOutputTracking::kDeferToSnapshot) {
      futures.push_back(
          representative_device_output->GetMaterializationFuture());
      last_device_output = *representative_device_output;
    } else {
      futures.push_back(representative_device_output->GetReadyFuture());
    }
  }
}

// Attempts to compile one or more eager execution tasks using the given
// MLIR context.
// All successfully compiled ExecutionTasks are added to
// `flattened_execution_tasks` and futures for their execution are added to
// `materialization_futures`.
// If any error occurs, the error is stored in `materialization_error` if it is
// currently not set (OkStatus()).
void ProcessEagerExecution(
    EagerExecution eager_execution, mlir::MLIRContext& mlir_context,
    std::vector<ExecutionTask>& flattened_execution_tasks,
    std::vector<xla::Future<void>>& materialization_futures,
    std::optional<DeviceBufferRef>& last_device_output,
    absl::Status& materialization_error) {
  std::optional<tsl::profiler::TraceMeConsumer> trace_consumer;
  if (eager_execution.trace_context_id.has_value()) {
    trace_consumer.emplace("ProcessEagerExecution",
                           tsl::profiler::ContextType::kGeneric,
                           *eager_execution.trace_context_id);
  }
  PrepareTraversalsOptions options{
      .graph_split_mode = eager_execution.settings.graph_split_mode,
      .core_pinning_mode = eager_execution.core_pinning_mode,
      .skinny_sparse_core_offload_mode = GetSkinnySparseCoreOffloadMode(),
  };
  auto traversals =
      PrepareTraversals(std::move(eager_execution.must_execute),
                        eager_execution.must_materialize, options);

  auto tasks_result =
      MakeExecutionTasks(std::move(traversals), mlir_context,
                         *eager_execution.settings.compilation_context,
                         eager_execution.settings.compilation_mode,
                         eager_execution.settings.reason);

  if (tasks_result.first_error.ok()) {
    tasks_result.first_error =
        VerifyMustMaterialize(eager_execution.must_materialize);
  }
  if (!tasks_result.first_error.ok() && materialization_error.ok()) {
    materialization_error = tasks_result.first_error;
  }
  for (auto& execution_task : tasks_result.execution_tasks) {
    std::optional<tsl::profiler::TraceMeProducer> trace_producer;
    if (ABSL_PREDICT_FALSE(tsl::profiler::TraceMe::Active())) {
      trace_producer.emplace("EnqueueExecutionTask",
                             tsl::profiler::ContextType::kGeneric);
      execution_task.set_trace_context_id(trace_producer->GetContextId());
    }
    const DeviceOutputTracking output_tracking =
        execution_task.core_pinning_mode() == CorePinningMode::kSparseCore
            ? DeviceOutputTracking::kRecordReadyFuture
            : DeviceOutputTracking::kDeferToSnapshot;
    AppendExecutionTaskReadyFutures(execution_task, output_tracking,
                                    materialization_futures,
                                    last_device_output);
    flattened_execution_tasks.push_back(std::move(execution_task));
  }
}

void ProcessCompiledExecution(
    CompiledExecution compiled_execution,
    std::vector<ExecutionTask>& flattened_execution_tasks,
    std::vector<xla::Future<void>>& materialization_futures,
    std::optional<DeviceBufferRef>& last_device_output) {
  AppendExecutionTaskReadyFutures(compiled_execution,
                                  DeviceOutputTracking::kRecordReadyFuture,
                                  materialization_futures, last_device_output);
  flattened_execution_tasks.push_back(std::move(compiled_execution));
}

void ProcessSnapshotRequest(
    SnapshotRequest snapshot_request,
    std::vector<xla::Future<void>>& materialization_futures,
    std::optional<DeviceBufferRef>& last_device_output,
    absl::Status& materialization_error) {
  const std::optional<DeviceBufferRef>& latest_output =
      last_device_output.has_value() ? last_device_output
                                     : snapshot_request.last_device_output;
  if (materialization_error.ok()) {
    if (latest_output.has_value()) {
      snapshot_request.futures.push_back(
          GetSnapshotDeviceReadyFuture(*latest_output));
    }
    snapshot_request.futures.insert(
        snapshot_request.futures.end(),
        std::make_move_iterator(materialization_futures.begin()),
        std::make_move_iterator(materialization_futures.end()));
    snapshot_request.snapshot_to_start.Start(
        xla::JoinFutures(snapshot_request.futures));
  } else {
    snapshot_request.snapshot_to_start.Start(materialization_error);
    materialization_error = absl::OkStatus();
  }
  last_device_output.reset();
  snapshot_request.futures.clear();
  materialization_futures.clear();
}

void ProcessReadyWorkItem(
    ReadyWorkItem ready_work_item, mlir::MLIRContext& mlir_context,
    std::vector<ExecutionTask>& flattened_execution_tasks,
    std::vector<xla::Future<void>>& materialization_futures,
    std::optional<DeviceBufferRef>& last_device_output,
    absl::Status& materialization_error) {
  if (auto* eager_execution = std::get_if<EagerExecution>(&ready_work_item)) {
    ProcessEagerExecution(std::move(*eager_execution), mlir_context,
                          flattened_execution_tasks, materialization_futures,
                          last_device_output, materialization_error);
  } else if (auto* compiled_execution =
                 std::get_if<CompiledExecution>(&ready_work_item)) {
    ProcessCompiledExecution(std::move(*compiled_execution),
                             flattened_execution_tasks, materialization_futures,
                             last_device_output);
  } else {
    auto& snapshot_request = std::get<SnapshotRequest>(ready_work_item);
    ProcessSnapshotRequest(std::move(snapshot_request), materialization_futures,
                           last_device_output, materialization_error);
  }
}

// Processes a MaterializationTask, converting it into a sequence of
// ExecutionTasks.
std::vector<ExecutionTask> ProcessMaterializationTask(
    MaterializationTask& task, mlir::MLIRContext& mlir_context,
    MaterializationWaker& materialization_waker) {
  ABSL_VLOG(1) << "[MaterializationWorker] Processing MaterializationTask with "
               << "stream " << task.stream_id << " on device "
               << task.device_index;
  std::vector<ExecutionTask> flattened_execution_tasks;
  std::vector<xla::Future<void>> materialization_futures;
  std::optional<DeviceBufferRef> last_device_output;
  absl::Status materialization_error = absl::OkStatus();
  auto [ready_work, maybe_blocked_after] =
      GetReadyWork(task.device_index, task.stream_id);
  for (auto& ready_work_item : ready_work) {
    ProcessReadyWorkItem(std::move(ready_work_item), mlir_context,
                         flattened_execution_tasks, materialization_futures,
                         last_device_output, materialization_error);
  }

  ABSL_VLOG(2) << "[MaterializationWorker] Created "
               << flattened_execution_tasks.size()
               << " ExecutionTasks for stream " << task.stream_id
               << " on device " << task.device_index << " to satisfy "
               << ready_work.size() << " ready work blocks";

  if (!materialization_error.ok()) {
    materialization_futures.push_back(xla::Future<void>(materialization_error));
  }
  if (!ready_work.empty()) {
    // Even in the (unlikely) case that ready_work is entirely no-ops, we still
    // need to write back a list of 0 futures and nullopt last_device_output
    // to signal that we have finished processing the work.
    WriteBackMaterializationFutures(task.device_index, task.stream_id,
                                    std::move(materialization_futures),
                                    std::move(last_device_output));
  }

  if (maybe_blocked_after.has_value()) {
    // If the ready work on a stream does not fully catch the stream up,
    // re-enqueue it with a future to signal when it should be rechecked.
    materialization_waker.PushBlocked(task.device_index, task.stream_id,
                                      std::move(*maybe_blocked_after));
  }
  return flattened_execution_tasks;
}

absl::Status MarkPinnedHostOutputs(
    absl::Span<const DeviceBufferRef> outputs,
    const SharedLoadedExecutableWithMetadata& executable) {
  TT_ASSIGN_OR_RETURN(
      const auto output_memory_kinds,
      executable->GetLoadedExecutable()->GetOutputMemoryKinds());

  if (output_memory_kinds.empty()) {
    return absl::OkStatus();
  }

  const auto& kinds = output_memory_kinds.front();
  ABSL_DCHECK_EQ(outputs.size(), kinds.size());
  for (size_t i = 0; i < outputs.size(); ++i) {
    if (kinds[i] == "pinned_host") {
      outputs[i].set_is_pinned_host();
    }
  }

  return absl::OkStatus();
}

class MaterializationWorker {
 public:
  MaterializationWorker(const MaterializationWorker&) = delete;
  MaterializationWorker& operator=(const MaterializationWorker&) = delete;
  MaterializationWorker(MaterializationWorker&&) = delete;
  MaterializationWorker& operator=(MaterializationWorker&&) = delete;

  MaterializationWorker() { StartThreads(); }

  ~MaterializationWorker() { Shutdown(); }

  // Shuts down the worker threads. Reordering the shutdown sequence ensures
  // that materialize_thread_ finishes enqueuing tasks before execute_thread_
  // shuts down.
  void Shutdown() {
    bool expected_shutdown = false;
    // The shutdown_ flag prevents duplicate shutdown runs.
    if (shutdown_.compare_exchange_strong(expected_shutdown, true)) {
      inflight_.Shutdown();
      materialization_waker_.Shutdown();
      // Release the lock so that the thread can dequeue until the sentinel.
      if (materialize_thread_.joinable()) {
        materialize_thread_.join();
      }
      {
        absl::MutexLock lock(execute_mu_);
        execute_tasks_.push(ShutdownSentinel{});
      }
      if (execute_thread_.joinable()) {
        execute_thread_.join();
      }
      FailRemainingExecutionTasks();
    }
  }

  void EnqueueStream(const c10::DeviceIndex device_index,
                     const c10::StreamId stream_id) {
    ABSL_VLOG(1) << "[MaterializationWorker] Enqueuing stream " << stream_id
                 << " on device " << device_index << " for materialization";
    materialization_waker_.Push(device_index, stream_id);
  }

  absl::Status FlushEnqueuedTasks(const c10::DeviceIndex device_index,
                                  const c10::StreamId stream_id) {
    return inflight_.WaitUntilIdle(device_index, stream_id);
  }

  // Dequeues an execution task or a shutdown signal.
  ExecutionOrShutdown DequeueExecutionTask() {
    absl::MutexLock lock(execute_mu_);
    execute_mu_.Await(absl::Condition(
        +[](std::queue<ExecutionOrShutdown>* tasks) { return !tasks->empty(); },
        &execute_tasks_));
    auto popped_task = std::move(execute_tasks_.front());
    execute_tasks_.pop();
    return popped_task;
  }

  void StartThreads() {
    materialize_thread_ = std::thread([this]() { MaterializeLoop(); });
    execute_thread_ = std::thread([this]() { ExecuteLoop(); });
  }

 private:
  // Processes a single materialization task.
  // Returns true if the loop should continue, or false if the worker should
  // shutdown.
  bool MaterializeLoopStep(mlir::MLIRContext& mlir_context) {
    MaterializationOrShutdown task_or_shutdown = materialization_waker_.Pull();
    if (std::holds_alternative<ShutdownSentinel>(task_or_shutdown)) {
      return false;
    }
    auto& task = std::get<MaterializationTask>(task_or_shutdown);
    ABSL_VLOG(1) << "[MaterializationWorker] Processing MaterializationTask";
    auto execution_tasks =
        ProcessMaterializationTask(task, mlir_context, materialization_waker_);

    // Enqueue as many execution tasks as were successfully created,
    // incrementing the stream's in-flight count before retiring the
    // MaterializationTask so a flush waiter never sees 0 between stages.
    ABSL_VLOG(1) << "[MaterializationWorker] Enqueuing "
                 << execution_tasks.size() << " ExecutionTasks";
    {
      absl::MutexLock lock(execute_mu_);
      if (!execution_tasks.empty()) {
        inflight_.Add(task.device_index, task.stream_id,
                      static_cast<int64_t>(execution_tasks.size()));
      }
      for (auto& execution_task : execution_tasks) {
        execute_tasks_.push(StreamExecutionTask{
            .device_index = task.device_index,
            .stream_id = task.stream_id,
            .task = std::move(execution_task),
        });
      }
    }
    inflight_.Done(task.device_index, task.stream_id);
    return true;
  }

  void MaterializeLoop() {
    // Prevent materialization worker threads from accessing
    // thread-local context states to enforce they always rely on
    // resolved configurations passed down from the dispatch thread.
    DisallowThisThreadToAccessContextState();
    // Let dispatch threads surface this thread's warnings to Python.
    RouteWarningsOnThisThreadToDispatchThread();

    // Create the MLIR context outside the loop once and reuse for
    // materialization tasks.
    absl_nonnull std::unique_ptr<mlir::MLIRContext> mlir_context =
        MakeMlirContext();
    while (MaterializeLoopStep(*mlir_context)) {
      // MaterializeLoopStep will return false when it dequeues a
      // ShutdownSentinel.
    }
  }

  void ExecuteLoop() {
    // Prevent execution worker threads from accessing thread-local context
    // states to enforce they always rely on resolved configurations passed
    // down from the dispatch thread.
    DisallowThisThreadToAccessContextState();
    // Let dispatch threads surface this thread's warnings to Python.
    RouteWarningsOnThisThreadToDispatchThread();

    while (true) {
      auto task_or_shutdown = DequeueExecutionTask();
      if (std::holds_alternative<ShutdownSentinel>(task_or_shutdown)) {
        break;
      }
      c10::DeviceIndex device_index = 0;
      c10::StreamId stream_id = 0;
      {
        StreamExecutionTask stream_task =
            std::move(std::get<StreamExecutionTask>(task_or_shutdown));
        task_or_shutdown.emplace<ShutdownSentinel>();
        device_index = stream_task.device_index;
        stream_id = stream_task.stream_id;
        ABSL_VLOG(1) << "[MaterializationWorker] Processing ExecutionTask";
        auto status = stream_task.task.Run();
        if (!status.ok()) {
          ABSL_LOG(ERROR) << "[MaterializationWorker] ExecutionTask failed: "
                          << status;
        }
      }
      // Mark done only after `stream_task` (including its buffer refs and
      // closures) has been destroyed so a flush waiter cannot proceed while
      // references are still held.
      inflight_.Done(device_index, stream_id);
    }
  }

  void FailRemainingExecutionTasks() {
    absl::MutexLock lock(execute_mu_);
    if (execute_tasks_.empty()) return;

    // execute_tasks_ should be empty, but we clear it to be safe.
    ABSL_LOG(WARNING) << "[MaterializationWorker::Shutdown] "
                      << "execute_tasks_ is not empty after shutdown "
                         "sentinel. Discarding "
                      << execute_tasks_.size() << " tasks";
    const absl::Status shutdown_status = MaterializationWorkerShutdownError();
    while (!execute_tasks_.empty()) {
      auto& task_or_shutdown = execute_tasks_.front();
      if (auto* stream_task =
              std::get_if<StreamExecutionTask>(&task_or_shutdown)) {
        stream_task->task.SetOutputNodesAsError(shutdown_status);
        inflight_.Done(stream_task->device_index, stream_task->stream_id);
      }
      execute_tasks_.pop();
    }
  }
  std::thread materialize_thread_;
  std::thread execute_thread_;

  // Set to true when the MaterializationWorker is undergoing shutdown,
  // preventing concurrent or duplicate shutdown sequences from executing.
  std::atomic<bool> shutdown_{false};
  StreamInflightTracker inflight_;

  MaterializationWaker materialization_waker_{inflight_};

  absl::Mutex execute_mu_;
  // Queue of execution tasks. Storing std::variant allows enqueuing
  // ShutdownSentinel as a shutdown sentinel / poison pill.
  std::queue<ExecutionOrShutdown> execute_tasks_ ABSL_GUARDED_BY(execute_mu_);
};

MaterializationWorker& GetMaterializationWorker() {
  static absl::NoDestructor<MaterializationWorker> worker;
  return *worker;
}

inline const SharedDeviceBufferList& GetDeviceBufferList(
    const SharedDeviceBufferList& node) {
  return node;
}

inline const SharedDeviceBufferList& GetDeviceBufferList(
    const DeviceBufferRef& buffer_ref) {
  return buffer_ref.device_buffer_list();
}

// Makes a copy of all SharedDeviceBufferLists in `items` that are deferred and
// unique and on the specified stream.
// Returns an error if any item is a placeholder.
template <typename T>
absl::StatusOr<std::vector<SharedDeviceBufferList>> GetUniqueDeferredNodes(
    absl::Span<const T> items, c10::DeviceIndex device_index,
    std::optional<c10::StreamId> stream_id) {
  std::vector<SharedDeviceBufferList> nodes_to_materialize;  // return value

  // Depending on the number of items to scan, we either use an inlined vector
  // or a hash set to deduplicate nodes.
  if (items.size() <= 16) {
    absl::InlinedVector<const DeviceBufferList*, 16> seen;
    for (const T& item : items) {
      const SharedDeviceBufferList& node = GetDeviceBufferList(item);
      if (node->device_index() != device_index) {
        continue;
      }
      if (stream_id.has_value() && node->stream_id() != *stream_id) {
        continue;
      }
      if (ABSL_PREDICT_FALSE(node->is_placeholder())) {
        return TT_ERROR(  // ERROR_COV_INFEASIBLE=unreachable; MaterializeSpan
                          // checks placeholders first
                   error::kInternal)
               << "cannot Materialize() a placeholder tensor or a tensor that "
                  "depends on a placeholder. \nPlaceholder tensors should only "
                  "appear in compiled mode, which should never try to "
                  "materialize tensors";
      }
      if (node->is_deferred()) {
        const DeviceBufferList* ptr = node.get();
        bool duplicate = false;
        for (const DeviceBufferList* s : seen) {
          if (s == ptr) {
            duplicate = true;
            break;
          }
        }
        if (!duplicate) {
          seen.push_back(ptr);
          if (nodes_to_materialize.empty()) {
            nodes_to_materialize.reserve(items.size());
          }
          nodes_to_materialize.push_back(node);
        }
      }
    }
  } else {
    absl::flat_hash_set<const DeviceBufferList*> seen;
    for (const T& item : items) {
      const SharedDeviceBufferList& node = GetDeviceBufferList(item);
      if (node->device_index() != device_index) {
        continue;
      }
      if (stream_id.has_value() && node->stream_id() != *stream_id) {
        continue;
      }
      if (ABSL_PREDICT_FALSE(node->is_placeholder())) {
        return TT_ERROR(  // ERROR_COV_INFEASIBLE=unreachable; MaterializeSpan
                          // checks placeholders first
                   error::kInternal)
               << "cannot Materialize() a placeholder tensor or a tensor that "
                  "depends on a placeholder. \nPlaceholder tensors should only "
                  "appear in compiled mode, which should never try to "
                  "materialize tensors";
      }
      if (node->is_deferred()) {
        if (seen.empty()) {
          seen.reserve(items.size());
          nodes_to_materialize.reserve(items.size());
        }
        if (seen.insert(node.get()).second) {
          nodes_to_materialize.push_back(node);
        }
      }
    }
  }
  return nodes_to_materialize;
}

// Dispatches only as many stream materialization tasks as necessary to ensure
// all deferred nodes in `items` are enqueued for materialization.
// Note: unlike MaterializeStream (which always enqueues a stream sync, even if
// all must_materialize are already materialized), this function does not
// enqueue any stream syncs if all items are already materialized.
// Returns an error if any item is a placeholder.
template <typename T>
absl::Status MaterializeSpan(absl::Span<const T> items,
                             MaterializationReason reason,
                             GraphSplitMode graph_split_mode) {
  if (items.empty()) {
    return absl::OkStatus();
  }
  if (ABSL_PREDICT_FALSE(IsGraphCaptureActive())) {
    return InvalidateGraphCaptureOnMaterialize();
  }

  // In the majority of cases, we expect that there will very few distinct
  // streams, so we use a vector instead of a map.
  struct DeviceStreamId {
    c10::DeviceIndex device_index;
    c10::StreamId stream_id;
  };
  absl::InlinedVector<DeviceStreamId, 2> device_stream_ids;
  for (const T& item : items) {
    const SharedDeviceBufferList& node = GetDeviceBufferList(item);
    // Check if this node needs to be materialized.
    if (ABSL_PREDICT_FALSE(node->is_placeholder())) {
      return TT_ERROR(error::kInternal)
             << "cannot Materialize() a placeholder tensor or a tensor that "
                "depends on a placeholder. \nPlaceholder tensors should only "
                "appear in compiled mode, which should never try to "
                "materialize tensors";
    }
    if (!node->is_deferred()) {
      continue;
    }

    // This node needs to be materialized. Check if we already enqueued its
    // stream for materialization.
    if (auto it =
            std::find_if(device_stream_ids.begin(), device_stream_ids.end(),
                         [&node](const DeviceStreamId& id) {
                           return id.device_index == node->device_index() &&
                                  id.stream_id == node->stream_id();
                         });
        it != device_stream_ids.end()) {
      continue;
    }

    // Found a new stream to enqueue.
    // Copy out only its unique, deferred nodes to a vector
    // and push the vector to the worker as a stream materialization task.
    TT_ASSIGN_OR_RETURN(
        std::vector<SharedDeviceBufferList> nodes_on_stream,
        GetUniqueDeferredNodes(items, node->device_index(), node->stream_id()));
    TT_RETURN_IF_ERROR(InsertGraphBreak(node->device_index(), node->stream_id(),
                                        std::move(nodes_on_stream), reason,
                                        graph_split_mode));
    GetMaterializationWorker().EnqueueStream(node->device_index(),
                                             node->stream_id());
    // Record that we enqueued this stream.
    device_stream_ids.push_back(DeviceStreamId{
        .device_index = node->device_index(), .stream_id = node->stream_id()});
  }
  return absl::OkStatus();
}

}  // namespace

void ShutDownMaterializationState() { GetMaterializationWorker().Shutdown(); }

absl::Status Materialize(absl::Span<const SharedDeviceBufferList> nodes,
                         MaterializationReason reason,
                         GraphSplitMode graph_split_mode) {
  return MaterializeSpan(nodes, reason, graph_split_mode);
}

absl::Status Materialize(absl::Span<const DeviceBufferRef> buffer_refs,
                         MaterializationReason reason,
                         GraphSplitMode graph_split_mode) {
  return MaterializeSpan(buffer_refs, reason, graph_split_mode);
}

namespace {

PendingExecutionShapeKind GetPendingExecutionShapeKind(
    const xla::Shape& xla_shape) {
  return xla_shape.is_dynamic() ? PendingExecutionShapeKind::kBoundedDynamic
                                : PendingExecutionShapeKind::kStatic;
}

absl::StatusOr<std::vector<DeviceBufferRef>> EnqueueExecutableWithOutputs(
    SharedLoadedExecutableWithMetadata executable,
    std::vector<DeviceBufferRef> arguments,
    std::vector<DeviceBufferRef> outputs, const c10::DeviceIndex device_index,
    const c10::StreamId stream_id, const EagerMode eager_mode,
    const std::string_view task_name,
    const BufferDonationPolicy donation_policy,
    absl::flat_hash_set<int> non_donatable_parameters) {
  TT_RETURN_IF_ERROR(MarkPinnedHostOutputs(outputs, executable));

  const std::optional<DeviceStreamId> capture_stream =
      GetActiveGraphCaptureStream();
  if (ABSL_PREDICT_FALSE(capture_stream.has_value())) {
    TT_RETURN_IF_ERROR(ValidateGraphCaptureStream(
        *capture_stream,
        DeviceStreamId{.device_index = device_index, .stream_id = stream_id}));
    for (const DeviceBufferRef& output : outputs) {
      output.device_buffer_list()->SetAsError(
          TensorAccessedByGraphCaptureError());
    }
  }

  // Outside graph capture, arguments are already materializing; during
  // capture, deferred arguments remain unmaterialized for `TpuGraphImpl` stage
  // resolution.
  // Intentional copy on outputs; we need to both include them in the task
  // and return them to the caller.
  TT_ASSIGN_OR_RETURN(
      ExecutionTask task,
      ExecutionTask::FromExecutable(std::move(executable), std::move(arguments),
                                    outputs, task_name, donation_policy,
                                    std::move(non_donatable_parameters)));

  // Insert the task into the stream's event queue with a snapshot. This ensures
  // that anything which refers to the output of this task will be enqueued
  // after it.
  RecordCompiledExecutionTask(std::move(task), device_index, stream_id,
                              eager_mode);

  // While capturing a graph, `events_queue` retains the work for
  // `DrainCapturedDeviceWork()` instead of waking the materialization worker.
  if (ABSL_PREDICT_TRUE(!capture_stream.has_value())) {
    // Notify the materialization worker that there is work to do on this
    // stream.
    GetMaterializationWorker().EnqueueStream(device_index, stream_id);
  }

  return outputs;
}

}  // namespace

absl::Status FlushStreamForGraphReplay(const c10::DeviceIndex device_index,
                                       const c10::StreamId stream_id) {
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=C++ internal helper not directly
                 // reachable from Python during FX trace or active graph
                 // capture.
      GetEagerMode() != EagerMode::kInternalCompileFxGraph,
      error::kFailedPrecondition)
      << "cannot flush stream for graph replay during an FX trace";
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=C++ internal helper not directly
                 // reachable from Python during FX trace or active graph
                 // capture.
      !IsGraphCaptureActive(), error::kFailedPrecondition)
      << "cannot flush stream for graph replay while capturing a graph";
  if (PrepareStreamForDirectExecution(device_index, stream_id)) {
    GetMaterializationWorker().EnqueueStream(device_index, stream_id);
  }
  return GetMaterializationWorker().FlushEnqueuedTasks(device_index, stream_id);
}

absl::StatusOr<std::vector<DeviceBufferRef>> EnqueueExecutable(
    SharedLoadedExecutableWithMetadata executable,
    std::vector<DeviceBufferRef> arguments, const std::string_view task_name,
    const BufferDonationPolicy donation_policy,
    absl::flat_hash_set<int> non_donatable_parameters) {
  // Get the stream from the calling thread, not from the execution worker
  // thread.
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();
  const auto eager_mode = GetEagerMode();
  const absl::Span<const xla::Shape> output_shapes =
      executable->output_shapes();
  std::vector<DeviceBufferRef> outputs;
  outputs.reserve(output_shapes.size());
  for (const xla::Shape& xla_shape : output_shapes) {
    TT_ASSIGN_OR_RETURN(const Shape shape, MakeShape(xla_shape));
    TT_ASSIGN_OR_RETURN(DeviceBufferRef output_ref,
                        DeviceBufferList::CreatePendingExecution(
                            shape, device_index, stream_id,
                            GetPendingExecutionShapeKind(xla_shape)));
    outputs.push_back(std::move(output_ref));
  }
  return EnqueueExecutableWithOutputs(
      std::move(executable), std::move(arguments), std::move(outputs),
      device_index, stream_id, eager_mode, task_name, donation_policy,
      std::move(non_donatable_parameters));
}

absl::StatusOr<std::vector<DeviceBufferRef>> EnqueueExecutable(
    SharedLoadedExecutableWithMetadata executable,
    std::vector<DeviceBufferRef> arguments,
    absl::Span<const Shape> output_shapes, std::string_view task_name,
    const BufferDonationPolicy donation_policy,
    absl::flat_hash_set<int> non_donatable_parameters) {
  // Get the stream from the calling thread, not from the execution worker
  // thread.
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();
  const auto eager_mode = GetEagerMode();
  const absl::Span<const xla::Shape> executable_output_shapes =
      executable->output_shapes();
  ABSL_CHECK_EQ(  // CRASH_OK=Callers match executable output count.
      output_shapes.size(), executable_output_shapes.size())
      << "Expected output_shapes size to match executable output count. This "
         "is a TorchTPU bug.";
  // Create a set of output DeviceBufferRefs to hold the materialized results.
  std::vector<DeviceBufferRef> outputs;
  outputs.reserve(output_shapes.size());
  for (size_t i = 0; i < output_shapes.size(); ++i) {
    // Create pending buffer lists to hold the results.
    TT_ASSIGN_OR_RETURN(
        DeviceBufferRef output_ref,
        DeviceBufferList::CreatePendingExecution(
            output_shapes[i], device_index, stream_id,
            GetPendingExecutionShapeKind(executable_output_shapes[i])));
    outputs.push_back(std::move(output_ref));
  }
  return EnqueueExecutableWithOutputs(
      std::move(executable), std::move(arguments), std::move(outputs),
      device_index, stream_id, eager_mode, task_name, donation_policy,
      std::move(non_donatable_parameters));
}

absl::StatusOr<EventSnapshot> MaterializeStream(
    c10::DeviceIndex device_index, c10::StreamId stream_id,
    MaterializationReason reason, GraphSplitMode mode,
    absl::Span<const SharedDeviceBufferList> must_materialize) {
  if (ABSL_PREDICT_FALSE(IsGraphCaptureActive())) {
    return InvalidateGraphCaptureOnMaterialize();
  }
#ifndef NDEBUG
  for (const auto& node : must_materialize) {
    ABSL_CHECK_EQ(node->device_index(),  // CRASH_OK=not visible to Python
                  device_index);
    ABSL_CHECK_EQ(node->stream_id(),  // CRASH_OK=not visible to Python
                  stream_id);
  }
#endif
  TT_ASSIGN_OR_RETURN(
      std::vector<SharedDeviceBufferList> must_materialize_vec,
      GetUniqueDeferredNodes(must_materialize, device_index, stream_id));
  TT_ASSIGN_OR_RETURN(
      EventSnapshot snapshot,
      EventSnapshot::Record(device_index, stream_id,
                            std::move(must_materialize_vec), reason, mode));
  if (absl::StatusOr<bool> done = snapshot.Query(); done.ok() && *done) {
    // Don't need to wake up the materialization thread for no-op events.
    return snapshot;
  }
  GetMaterializationWorker().EnqueueStream(device_index, stream_id);
  return snapshot;
}

absl::StatusOr<std::vector<EventSnapshot>> MaterializeDevice(
    c10::DeviceIndex device_index, MaterializationReason reason,
    GraphSplitMode mode,
    absl::Span<const SharedDeviceBufferList> must_materialize) {
  if (ABSL_PREDICT_FALSE(IsGraphCaptureActive())) {
    return InvalidateGraphCaptureOnMaterialize();
  }
#ifndef NDEBUG
  for (const auto& node : must_materialize) {
    ABSL_CHECK_EQ(node->device_index(),  // CRASH_OK=not visible to Python
                  device_index);
  }
#endif
  auto must_materialize_vec_or = GetUniqueDeferredNodes(
      must_materialize, device_index, /*stream_id=*/std::nullopt);
  if (!must_materialize_vec_or.ok()) {
    // Convert from a single error to a single-element vector of a ready, error
    // future.
    return {must_materialize_vec_or.status()};
  }

  auto device_snapshots = RecordDeviceSnapshots(
      device_index, std::move(*must_materialize_vec_or), reason, mode);

  auto& materialization_worker = GetMaterializationWorker();
  for (auto& pending_stream : device_snapshots) {
    if (absl::StatusOr<bool> done = pending_stream.Query();
        done.ok() && *done) {
      // Don't need to wake up the materialization thread for no-op events.
      continue;
    }
    materialization_worker.EnqueueStream(pending_stream.device_index(),
                                         pending_stream.stream_id());
  }

  return device_snapshots;
}

absl::StatusOr<EventSnapshot> MaterializeCurrentStream(
    MaterializationReason reason, GraphSplitMode mode,
    absl::Span<const SharedDeviceBufferList> must_materialize) {
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();
  return MaterializeStream(device_index, stream_id, reason, mode,
                           must_materialize);
}

absl::Status EagerlyExecuteStream(
    c10::DeviceIndex device_index, c10::StreamId stream_id,
    MaterializationReason reason, GraphSplitMode mode,
    absl::Span<const SharedDeviceBufferList> must_materialize) {
  if (ABSL_PREDICT_FALSE(IsGraphCaptureActive())) {
    return InvalidateGraphCaptureOnMaterialize();
  }
  TT_RETURN_IF_ERROR(
      InsertGraphBreak(device_index, stream_id,
                       std::vector<SharedDeviceBufferList>(
                           must_materialize.begin(), must_materialize.end()),
                       reason, mode));
  GetMaterializationWorker().EnqueueStream(device_index, stream_id);
  return absl::OkStatus();
}

absl::Status EagerlyExecuteCurrentStream(
    MaterializationReason reason, GraphSplitMode mode,
    absl::Span<const SharedDeviceBufferList> must_materialize) {
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();
  return EagerlyExecuteStream(device_index, stream_id, reason, mode,
                              must_materialize);
}

absl::Status InvalidateGraphCaptureOnMaterialize() {
  return InvalidateActiveGraphCapture(
      TT_ERROR(error::kFailedPrecondition)
      << "cannot materialize tensors or synchronize streams while capturing a "
         "graph");
}

}  // namespace torch_tpu
