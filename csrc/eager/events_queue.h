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

#ifndef TORCH_TPU_CSRC_EAGER_EVENTS_QUEUE_H_
#define TORCH_TPU_CSRC_EAGER_EVENTS_QUEUE_H_

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "c10/core/Device.h"
#include "c10/core/Stream.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/compilation.h"
#include "csrc/common/compilation_spec.h"
#include "csrc/eager/current_stream.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/eager_mode.h"
#include "csrc/eager/execution_task.h"
#include "csrc/eager/split_traversal.h"
#include "csrc/eager/structured_log_buffer.h"
#include "csrc/pjrt/pjrt_transfer.h"
#include "xla/future.h"

namespace torch_tpu {

// Records on the events queue that a new deferred op has been created.
void RecordDeferredOpCreated(const SharedDeviceBufferList& device_buffer_list);

// Records on the events queue that a new deferred op has been created, and
// applies the repeated ops heuristic.
// Returns true if the stream should be materialized. While the heuristic's
// graph breaks are suspended on the stream (see SuspendRepeatedOpsGraphBreaks),
// returns false instead, and the stream remembers that a graph break was
// requested.
bool RecordDeferredOpAndDetectRepetition(
    const SharedDeviceBufferList& device_buffer_list);

// Suspends the graph breaks requested by the repeated ops heuristic on the
// stream of `device_buffer_list`, until ResumeRepeatedOpsGraphBreaks() is
// called for that stream or a graph break is inserted on it for any reason.
//
// This keeps the heuristic from splitting a sequence of deferred ops that must
// be compiled into the same graph, such as the ops of an in-place update that
// donates the destination tensor's buffer before the tensor's c10::DataPtr is
// updated to the result.
void SuspendRepeatedOpsGraphBreaks(
    const SharedDeviceBufferList& device_buffer_list);

// Resumes the graph breaks requested by the repeated ops heuristic on the given
// stream. Returns true if the heuristic requested a graph break while they were
// suspended, in which case the caller should insert one.
[[nodiscard]] bool ResumeRepeatedOpsGraphBreaks(c10::DeviceIndex device_index,
                                                c10::StreamId stream_id);

// Resets the state of the repeated ops heuristic for all streams, including
// any graph break it requested while suspended, but leaves all events in the
// queue.
void ResetRepeatedOpsHeuristicState();

// Clears all references to DeviceBufferLists from the events queue, forgets all
// prior stream futures, clears any active graph capture state, and resets to
// only a single default stream per device.
void ClearAllStreams();

// Tracks that a compiled mode execution task has been created.
void RecordCompiledExecutionTask(ExecutionTask&& execution_task,
                                 c10::DeviceIndex device_index,
                                 c10::StreamId stream_id, EagerMode eager_mode);

// Schedules a host-to-device transfer to be executed on the current stream as
// soon as it is valid to do so. This will wait for any prior blocking waits
// (from torch.Event.wait or torch.Stream.wait_event) and then start.
// If there are no prior blocking waits, this will start immediately.
// Returns the DeviceBufferRef that will hold the transferred data. The future
// for the transfer is recorded on the stream; the next-created Event on the
// current stream will wait for the transfer to complete and report any error.
absl::StatusOr<DeviceBufferRef> ScheduleHostToDeviceTransfer(
    HostToDeviceTransfer host_to_device_transfer);

// Schedules a device-to-host transfer to be executed on the current stream as
// soon as it is valid to do so. This will begin as soon as the device buffer
// has a ready PjRtBuffer and there are no prior blocking waits on the stream.
// If already materialized and there are no prior blocking waits, this will
// start immediately.
// The future for the transfer is recorded on the stream; the next-created Event
// on the current stream will wait for the transfer to complete and report any
// error.
void ScheduleDeviceToHostTransfer(DeviceToHostTransfer device_to_host_transfer);

// An EventSnapshot is a joined XLA future that represents the state of
// a stream at a particular point in time.
class EventSnapshot {
 public:
  // EventSnapshots must be constructed with a device and stream index.
  EventSnapshot() = delete;

  // Constructs an EventSnapshot for the given device and stream.
  // The snapshot is not yet started. If `graph_capture_id` is set, this
  // snapshot represents a symbolic event recorded during that graph capture.
  explicit EventSnapshot(
      c10::DeviceIndex device_index, c10::StreamId stream_id,
      std::optional<uint64_t> graph_capture_id = std::nullopt)
      : device_index_(device_index),
        stream_id_(stream_id),
        graph_capture_id_(graph_capture_id),
        state_(std::make_shared<State>()) {}

  // EventSnapshots are cheaply copyable and movable.
  EventSnapshot(const EventSnapshot& other) = default;
  EventSnapshot& operator=(const EventSnapshot& other) = default;
  EventSnapshot(EventSnapshot&& other) = default;
  EventSnapshot& operator=(EventSnapshot&& other) = default;

  // Records an EventSnapshot for the given device and stream.
  // The snapshot is not yet started.
  static absl::StatusOr<EventSnapshot> Record(
      c10::DeviceIndex device_index, c10::StreamId stream_id,
      std::vector<SharedDeviceBufferList> must_materialize = {},
      MaterializationReason reason = MaterializationReason::kUnknown,
      GraphSplitMode mode = GraphSplitMode::kSplitGraph);

  // Records a symbolic EventSnapshot on a stream that is actively capturing a
  // graph (`graph_capture_id`), flushing preceding deferred ops into
  // `work_queue_` and enqueueing a `SnapshotRequest` without triggering
  // materialization or taking the immediately-ready shortcut.
  static absl::StatusOr<EventSnapshot> RecordForGraphCapture(
      c10::DeviceIndex device_index, c10::StreamId stream_id,
      uint64_t graph_capture_id);

  // Starts the event snapshot, providing the future that will be used to
  // signal completion. This must only be called once; usually by the
  // materialization worker thread (unless the stream is cleared).
  void Start(xla::Future<void> future) { state_->Start(std::move(future)); }

  // Blocks the calling thread until the event snapshot has been started by
  // the materialization worker thread.
  absl::Status BlockUntilStarted() const {
    return state_->started_future().Await();
  }

  // Blocks the calling thread until the event snapshot is complete, then
  // surfaces the warnings rerouted from background threads. Must be called on a
  // dispatch thread.
  absl::Status Synchronize() const;

  // Query whether the event snapshot has completed.
  absl::StatusOr<bool> Query() const;

  // Returns the time at which this event snapshot completed, or the error if
  // it failed.
  absl::StatusOr<std::chrono::steady_clock::time_point> CompletionTime() const;

  // A future that is set to OkStatus when the event snapshot completes or
  // fails.
  xla::Future<void> OkCallback() const { return state_->ok_callback_future(); }

  // Directly returns the wrapped future.
  xla::Future<void> completion_future() const {
    return state_->completion_future();
  }

  c10::DeviceIndex device_index() const { return device_index_; }
  c10::StreamId stream_id() const { return stream_id_; }
  [[nodiscard]] std::optional<uint64_t> graph_capture_id() const {
    return graph_capture_id_;
  }
  [[nodiscard]] bool is_graph_captured() const {
    return graph_capture_id_.has_value();
  }

  bool operator==(const EventSnapshot& other) const;

  template <typename H>
  friend H AbslHashValue(H h, const EventSnapshot& snapshot) {
    return H::combine(std::move(h), snapshot.device_index_, snapshot.stream_id_,
                      snapshot.state_.get());
  }

 private:
  // EventSnapshot::State is a lock-free state management class that tracks the
  // state of an EventSnapshot.
  class State {
   public:
    // Default constructor; initializes as not-yet-started.
    State();

    // Starts the event snapshot, providing the future that will be used to
    // signal completion. This must only be called once; usually by the
    // materialization worker thread (unless the stream is cleared first).
    void Start(xla::Future<void> future);

    // A future that will be completed when the event snapshot has started.
    // This is valid to access before Start() is called.
    xla::Future<void> started_future() const { return started_future_; }

    // A future that will be completed with the time at which the event
    // snapshot completed. This is valid to access before Start() is called;
    // it will always be completed with either the completion time or an error.
    xla::Future<std::chrono::steady_clock::time_point> completion_time_future()
        const {
      return completion_time_future_;
    }

    // A future that will be completed with OkStatus when the event snapshot
    // completes or fails. This is used to chain event snapshots to ensure later
    // snapshots do not finish before earlier ones.
    // This is valid to access before Start() is called.
    xla::Future<void> ok_callback_future() const { return ok_callback_future_; }

    // A future that will be completed when the event snapshot has completed.
    // This is **NOT VALID** to access before Start() is called; synchronization
    // and querying should first check started_future() before accessing this.
    xla::Future<void> completion_future() const { return completion_future_; }

   private:
    // Promises that must be set during the lifecycle of the event snapshot.
    struct Promises {
      // The promise backing started_future.
      xla::Promise<void> start;
      // The promise to supply a completion time through.
      xla::Promise<std::chrono::steady_clock::time_point> completion_time;
      // The promise backing OkCallback().
      xla::Promise<void> ok_callback;
    };

    // Before Start() is called, has_promises_ is true; the first caller to
    // Start() sets it to false and extract the promises. Second or later
    // callers to Start() will see false and crash.
    std::atomic_bool has_promises_ = false;
    std::optional<Promises> promises_;

    // Always-valid futures that are initialized in the constructor.
    xla::Future<void> started_future_;
    xla::Future<std::chrono::steady_clock::time_point> completion_time_future_;
    xla::Future<void> ok_callback_future_;

    // This is initialized with only an error message; it will be set to an
    // actual future by Start().
    xla::Future<void> completion_future_;
  };

  // The device and stream that this event snapshot is associated with.
  c10::DeviceIndex device_index_;
  c10::StreamId stream_id_;
  // Non-nullopt when this event snapshot was recorded during graph capture.
  std::optional<uint64_t> graph_capture_id_;

  // An EventSnapshot is cheaply-copyable; all copies share the same underlying
  // state.
  absl_nonnull std::shared_ptr<State> state_;
};

// Instructs the stream specified by device_index and stream_id to wait for the
// given EventSnapshot to complete before starting any subsequent work.
// Mismatched waits (waiting on a graph-captured EventSnapshot from a
// non-capturing stream, or waiting on a non-captured EventSnapshot from a
// capturing stream) are no-ops.
void InsertStreamWait(c10::DeviceIndex device_index, c10::StreamId stream_id,
                      EventSnapshot snapshot);

// Records one EventSnapshot for each stream on the given device.
std::vector<EventSnapshot> RecordDeviceSnapshots(
    c10::DeviceIndex device_index,
    std::vector<SharedDeviceBufferList> must_materialize = {},
    MaterializationReason reason = MaterializationReason::kUnknown,
    GraphSplitMode mode = GraphSplitMode::kSplitGraph);

// Returns the CompilationMode for the given EagerMode.
CompilationMode GetCompilationMode(EagerMode eager_mode);

// Settings for how to compile a set of traversals to reach a snapshot.
// These are frozen at the time of the snapshot request, and used to dictate
// later behavior.
struct MaterializationSettings {
  MaterializationSettings(MaterializationReason reason,
                          GraphSplitMode graph_split_mode, EagerMode eager_mode)
      : graph_split_mode(graph_split_mode),
        reason(reason),
        compilation_mode(GetCompilationMode(eager_mode)),
        compilation_context(GetCompilationContext()) {}
  GraphSplitMode graph_split_mode;
  MaterializationReason reason;
  CompilationMode compilation_mode;
  // Immutable, shared set of pre-resolved CompilationSpecs for every
  // CompilationMode. Held by shared_ptr so that freezing the settings does not
  // deep-copy xla::CompileOptions, and so that callers can borrow a spec by
  // reference for as long as these settings are alive.
  absl_nonnull std::shared_ptr<const CompilationContext> compilation_context;
};

// A block of DeferredOp nodes that should be compiled and executed together.
struct EagerExecution {
  // The nodes that must be executed by the block.
  std::vector<SharedDeviceBufferList> must_execute;
  // The nodes that must be materialized by the block.
  std::vector<SharedDeviceBufferList> must_materialize;
  // The core that the must_execute nodes should be executed on.
  CorePinningMode core_pinning_mode = CorePinningMode::kUnpinned;
  // Settings for the materialization.
  MaterializationSettings settings;
};

using CompiledExecution = ExecutionTask;

// A request for an EventSnapshot. This should capture the futures for all
// prior operations on the stream.
struct SnapshotRequest {
  // Futures that must be completed before the snapshot is reached.
  std::vector<xla::Future<void>> futures;
  // The latest device-resident TensorCore eager output buffer on the stream
  // prior to this snapshot request, if any.
  std::optional<DeviceBufferRef> last_device_output;
  // When the execution for the traversals has started, the materialization
  // worker should call Start() on this snapshot.
  EventSnapshot snapshot_to_start;
};

// Explicit user-inserted cross-stream wait (`Stream.wait_event` or
// `Event.wait(stream)`).
using CrossStreamWait = EventSnapshot;

// A pinned CPU host-to-device copy recorded on a stream during graph capture.
struct CapturedHostCopy {
  DeviceBufferRef placeholder;
};

// Marks an in-place non-empty storage overwrite on a stream during graph
// capture so copy-only forked streams participate in fork-join causal ordering
// and cross-stream storage read-after-write and buffer-visibility validation
// without splitting surrounding deferred ops.
struct StorageWriteMarker {
  uint64_t write_id = 0;
  DeviceBufferRef written_buffer;
  std::optional<DeviceBufferRef> overwritten_buffer = std::nullopt;
};

// Marks a cross-stream read of a storage slot previously overwritten on another
// stream during graph capture, validated against `StorageWriteMarker` clocks.
struct StorageReadMarker {
  uint64_t write_id = 0;
};

using ReadyWorkItem =
    std::variant<EagerExecution, CompiledExecution, SnapshotRequest>;

using CapturedWorkItem =
    std::variant<EagerExecution, CompiledExecution, SnapshotRequest,
                 CrossStreamWait, CapturedHostCopy, StorageWriteMarker,
                 StorageReadMarker>;

struct ReadyWork {
  std::vector<ReadyWorkItem> ready_work_items;
  std::optional<xla::Future<void>> blocked_after = std::nullopt;
};

// All work items drained from a single captured stream.
struct StreamWork {
  c10::StreamId stream_id = 0;
  CorePinningMode core_pinning_mode = CorePinningMode::kUnpinned;
  std::vector<CapturedWorkItem> work_items;
};

// Returns a list of work items that are ready to be processed for the given
// device and stream, and a future indicating when more work will be ready.
// Returns empty without advancing stream state while graph capture is active on
// the stream.
ReadyWork GetReadyWork(c10::DeviceIndex device_index, c10::StreamId stream_id);

// Flushes deferred ops, drains all queued work items, and ends graph capture on
// every capturing stream of `device_index`, returning their `StreamWork` in
// stream-ID order while preserving any pre-capture in-flight device completion
// tracking on those streams. Returns empty for an invalid device index.
std::vector<StreamWork> DrainCapturedDeviceWork(c10::DeviceIndex device_index);

// Records a pinned host-to-device copy placeholder onto the capturing stream's
// work queue without flushing deferred ops (preserving single-stream XLA
// fusion across host copies).
void RecordCapturedHostCopy(c10::DeviceIndex device_index,
                            c10::StreamId stream_id,
                            DeviceBufferRef placeholder);

// Records an in-place storage write marker (`write_id`, `written_buffer`) onto
// the capturing stream's work queue without flushing deferred ops. When a
// prior captured-storage buffer (`overwritten_buffer`) is overwritten before
// downstream read validation, replay retains and validates its visibility too.
void RecordCapturedStorageWrite(
    c10::DeviceIndex device_index, c10::StreamId stream_id, uint64_t write_id,
    DeviceBufferRef written_buffer,
    std::optional<DeviceBufferRef> overwritten_buffer = std::nullopt);

// Records a cross-stream storage read marker referencing `write_id` onto the
// capturing stream's work queue without flushing deferred ops.
void RecordCapturedStorageRead(c10::DeviceIndex device_index,
                               c10::StreamId stream_id, uint64_t write_id);

// Sets the core pinning mode for the given stream.
void SetCorePinningMode(c10::DeviceIndex device_index, c10::StreamId stream_id,
                        CorePinningMode pinned);

// Returns the core pinning mode configured on the given stream, or
// `CorePinningMode::kUnpinned` if the stream has no state.
[[nodiscard]] CorePinningMode GetCorePinningMode(c10::DeviceIndex device_index,
                                                 c10::StreamId stream_id);

// Pending stream state captured before direct PJRT execution graph enqueueing.
struct StreamDirectExecutionBarrier {
  // True when deferred ops were flushed into `StreamState::work_queue_` or
  // `StreamState::work_queue_` is non-empty on the stream.
  bool needs_worker_flush = false;
  // Unresolved futures indicating deferred H2D/D2H transfers that have not yet
  // been submitted to PJRT.
  std::vector<xla::Future<void>> wait_futures;
};

// Flushes any unqueued deferred ops on `(device_index, stream_id)` into
// `StreamState::work_queue_` and returns whether `MaterializationWorker` must
// be flushed and any pending deferred transfer-submission futures to await
// before directly enqueueing work onto PJRT.
[[nodiscard]] StreamDirectExecutionBarrier PrepareStreamForDirectExecution(
    c10::DeviceIndex device_index, c10::StreamId stream_id);

// Indicates that the current stream of unexecuted DeferredOps should be split
// here and queued for async eager background materialization.
// Returns an error if the current execution mode is kInternalCompileFxGraph.
absl::Status InsertGraphBreak(
    c10::DeviceIndex device_index, c10::StreamId stream_id,
    std::vector<SharedDeviceBufferList> must_materialize,
    MaterializationReason reason, GraphSplitMode mode);

// Begins a process-wide graph capture rooted at `stream` and marks `stream` as
// capturing. Returns the capture's monotonic ID, or nullopt if a capture is
// already active or `stream` cannot be captured (e.g. default stream, invalid
// device index, or stream with pending unmaterialized work).
[[nodiscard]] std::optional<uint64_t> TryBeginActiveGraphCapture(
    DeviceStreamId stream);

// Records that a graph capture begins on the given stream, which then reports
// that it is capturing (see IsStreamCapturing()) until EndStreamGraphCapture()
// or DrainCapturedDeviceWork(). Returns false, and records nothing, if a graph
// capture is already in progress on the stream, if the stream has pending
// unmaterialized deferred ops or queued work items, if the device index is
// invalid, or if `stream_id` is not the ID of a non-default stream: like on
// CUDA, the default stream cannot be captured.
[[nodiscard]] bool TryBeginStreamGraphCapture(c10::DeviceIndex device_index,
                                              c10::StreamId stream_id);

// Records that the graph capture in progress on the given stream, if any, has
// ended.
void EndStreamGraphCapture(c10::DeviceIndex device_index,
                           c10::StreamId stream_id);

// Returns whether a graph capture is in progress on the given stream, as
// `c10::Stream::is_capturing()` reports. Returns false for an invalid device
// index or stream ID. Unlike the functions that record work on a stream, this
// never creates the state of the stream.
[[nodiscard]] bool IsStreamCapturing(c10::DeviceIndex device_index,
                                     c10::StreamId stream_id);

// Returns an error, which does not invalidate the capture, if `stream` is
// neither `capture_stream` nor a secondary stream forked into the active graph
// capture via `Stream.wait_event()` / `Stream.wait_stream()`.
absl::Status ValidateGraphCaptureStream(DeviceStreamId capture_stream,
                                        DeviceStreamId stream);
void WriteBackMaterializationFutures(
    c10::DeviceIndex device_index, c10::StreamId stream_id,
    std::vector<xla::Future<void>>&& futures,
    std::optional<DeviceBufferRef> last_device_output = std::nullopt);

namespace internal {

// Injects a future representing some conceptual "work" onto the stream.
// This is only used for testing and debugging purposes; actual work should be
// recorded using ScheduleHostToDeviceTransfer, RecordDeferredOpCreated, or
// ScheduleDeviceToHostTransfer as appropriate.
void MarkStreamActive(c10::DeviceIndex device_index, c10::StreamId stream_id,
                      xla::Future<void> future);

}  // namespace internal

// The result of querying a stream, indicating the current progress of the work
// on the stream.
enum class QueryStreamResult {
  // The stream is blocked waiting on an event from another stream; it can't be
  // started yet.
  kWaitingOnOtherStream,
  // The stream has execution work that needs to be processed by the
  // materialization worker to start its execution.
  kNeedsMaterialize,
  // The stream has started all of its execution work and h2d/d2h transfers, and
  // is now waiting for completion.
  kWaitingForCompletion,
  // The stream has successfully completed all of its execution work and h2d/d2h
  // transfers.
  kSuccess,
  // The stream has completed as much work as possible, but some of the work
  // failed.
  kError,
};

// Returns the state of the given stream.
// Name has to be "...Impl" because of a name collision in tpu_hooks.cc
// where TpuDeviceGuardImpl::QueryStream calls this function.
[[nodiscard]] QueryStreamResult QueryStreamImpl(c10::DeviceIndex device_index,
                                                c10::StreamId stream_id);

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_EAGER_EVENTS_QUEUE_H_
