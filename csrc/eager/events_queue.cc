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

#include "csrc/eager/events_queue.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <iterator>
#include <memory>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

#include "absl/base/attributes.h"
#include "absl/base/no_destructor.h"
#include "absl/base/nullability.h"
#include "absl/base/optimization.h"
#include "absl/base/thread_annotations.h"
#include "absl/log/absl_check.h"
#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "c10/core/Device.h"
#include "c10/core/Stream.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/compilation_spec.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/reroute_warnings.h"
#include "csrc/common/shape.h"
#include "csrc/eager/current_stream.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/eager_mode.h"
#include "csrc/eager/execution_task.h"
#include "csrc/eager/graph_capture_state.h"
#include "csrc/eager/split_traversal.h"
#include "csrc/eager/structured_log_buffer.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/python_context.h"
#include "csrc/pjrt/pjrt_transfer.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "xla/future.h"
#include "xla/pjrt/pjrt_client.h"

namespace torch_tpu {

namespace {

constexpr int kMinRepeatedSubsequenceLength = 2;
constexpr int kMaxRepeatedSubsequenceLength = 128;
constexpr int kMinRepetitionCount = 2;
constexpr int kMaxTorchDevices = 8;

// The number of streams that a graph capture is in progress on, so that graph
// capture queries return quickly while there is none, which is the common case.
ABSL_CONST_INIT std::atomic<int> g_active_graph_captures{0};

void CollectDeferredOpCrossStreamDeps(
    const DeferredOp& deferred_op, const DeviceBufferList& node,
    std::vector<xla::Future<void>>& cross_stream_data_dependencies) {
  for (const auto& input : deferred_op.inputs()) {
    if (input.is_executing()) continue;
    if (input.is_constant()) {
      // Constants are not typically materialized, so we don't wait for them to
      // be materialized.
      continue;
    }
    if (input.device_index() == node.device_index() &&
        input.stream_id() == node.stream_id()) {
      continue;
    }
    cross_stream_data_dependencies.push_back(input.GetMaterializationFuture());
  }
}

void CollectCompiledExecutionCrossStreamDeps(
    const ExecutionTask& execution_task, const c10::DeviceIndex device_index,
    const c10::StreamId stream_id,
    std::vector<xla::Future<void>>& cross_stream_data_dependencies) {
  for (const auto& argument : execution_task.arguments()) {
    if (argument.is_executing()) continue;
    if (argument.device_index() == device_index &&
        argument.stream_id() == stream_id) {
      continue;
    }
    cross_stream_data_dependencies.push_back(
        argument.GetMaterializationFuture());
  }
}

// Creates a new deferred DeviceBufferList which represents a data dependency
// but no actual computation.
//
// This is used to enforce device-side execution timing across event snapshots.
//
// The created op can take any number of inputs (which may be zero), ensuring
// that any executable containing them will not begin executing until the prior
// execution has completed. The returned value will be zero-sized; awaiting its
// materialization will enforce timing without actual execution or memory use.
//
// Note however that any input will still be kept alive by this op, which may
// delay memory freeing if the awaited input could otherwise have been freed.
// NOLINTNEXTLINE:add usage in future CL
SharedDeviceBufferList CreateNoOpDependency(
    absl::Span<const DeviceBufferRef> wait_for = {}) {
  std::vector<Shape> output_shapes = {Shape({0}, mlir::ElementType::UI8)};

  auto op_name = OpName::kTorchTpuInternalDataDependency;
  ScopedPythonContextCapturer capturer(op_name);
  auto op_builder = [](mlir::MlirBuilder& builder,
                       absl::Span<mlir::MlirOp> inputs)
      -> absl::StatusOr<DynamicMlirOpResults> {
    // Intentionally do not check the number of inputs and discard them.
    auto ranked_tensor_type =
        mlir::makeTensorType(builder.getContext(), {0}, mlir::ElementType::UI8);
    auto dense_elements_attr =
        mlir::DenseElementsAttr::getFromRawBuffer(ranked_tensor_type, {});
    return DynamicMlirOpResults{
        mlir::stablehlo::Constant(builder, dense_elements_attr)};
  };
  auto refs_or = DeviceBufferList::CreateDeferred(
      op_name, std::move(op_builder), /*inputs=*/{}, OpParamCacheKeys::Empty(),
      std::move(output_shapes));
  ABSL_CHECK_OK(refs_or);  // CRASH_OK
  return refs_or->at(0).device_buffer_list();
}

enum class PruneReadyMode {
  kRetainErrors,
  kAllReady,
};

void PruneCompletedFutures(
    std::vector<xla::Future<void>>& futures,
    const PruneReadyMode mode = PruneReadyMode::kRetainErrors) {
  futures.erase(std::remove_if(futures.begin(), futures.end(),
                               [mode](const xla::Future<void>& future) {
                                 return !future.IsValid() ||
                                        (future.IsReady() &&
                                         (mode == PruneReadyMode::kAllReady ||
                                          future.Await().ok()));
                               }),
                futures.end());
}

// Sets the promises that release the next event snapshot of a stream. Setting
// one completes the next snapshot, whose callback releases the snapshot after
// it, so setting each promise directly nests one call per snapshot, and a long
// chain overflows the stack of the thread that completed the first snapshot.
// Instead, a promise released while a thread is already setting promises is
// queued, and that thread sets it after the current one returns, so a chain of
// any length completes in a loop.
class SnapshotChainReleaser {
 public:
  void Release(xla::Promise<void> promise) {
    {
      absl::MutexLock lock(mu_);
      if (releasing_) {
        pending_.push_back(std::move(promise));
        return;
      }
      releasing_ = true;
    }
    promise.Set(absl::OkStatus());
    std::vector<xla::Promise<void>> promises;
    while (true) {
      {
        absl::MutexLock lock(mu_);
        if (pending_.empty()) {
          releasing_ = false;
          return;
        }
        promises.swap(pending_);
      }
      for (xla::Promise<void>& next : promises) {
        next.Set(absl::OkStatus());
      }
      promises.clear();
    }
  }

 private:
  absl::Mutex mu_;
  // Promises released while a thread was setting promises.
  std::vector<xla::Promise<void>> pending_ ABSL_GUARDED_BY(mu_);
  // Whether a thread is setting promises.
  bool releasing_ ABSL_GUARDED_BY(mu_) = false;
};

// Releases the next event snapshot of a stream.
void ReleaseNextSnapshot(xla::Promise<void> promise) {
  static absl::NoDestructor<SnapshotChainReleaser> releaser;
  releaser->Release(std::move(promise));
}

// The collective does not need to be delayed by any cross-stream data
// dependencies.
struct NoDataDependency {};

// The collective must be delayed by the given data dependency, but earlier ops
// on the same stream do not need to be. Here, we insert a graph break, then
// the data dependency, then the collective.
// This is used when the collective is SplitBefore or SplitBoth.
struct GraphBreakThenDataDependency {
  xla::Future<void> future;
};

// The collective must be delayed by the given data dependency, and may be
// fused with earlier ops; do not insert a graph break, and instead prepend the
// data dependency before the current deferred ops.
// This is used when the collective is neither SplitBefore nor SplitBoth.
struct PrependDataDependency {
  xla::Future<void> future;
};

using CollectiveDataDependency =
    std::variant<NoDataDependency, GraphBreakThenDataDependency,
                 PrependDataDependency>;

// Distributed collectives on TPU must be executed in a consistent order
// across all process ranks, otherwise a deadlock will occur.
// If collectives are issued on the same device and stream, they will be
// already be well-ordered, so no additional timing dependency is needed.
// However if multiple streams are used, then each time we change which stream
// is being used for collectives, we must insert a data dependency to ensure
// a unique, consistent order.
//
// TODO(b/588534313): this does not consider collectives inside compiled mode
// executables;  executing collectives both eagerly and in compiled executables
// on different streams without Event.waits to order them could cause deadlocks.
// Fixing this would require including a "has_collective" indicator on
// LoadedExecutableWithMetadata, populating it during compiled mode, and
// forwarding it through RecordCompiledExecutionTask.
class GlobalCollectivesOrder {
 public:
  static GlobalCollectivesOrder& Get() {
    static absl::NoDestructor<GlobalCollectivesOrder> collectives_order;
    return *collectives_order;
  }

  // Records the given collective as the most recent, and if necessary,
  // returns a future that must be awaited before the argument is executed,
  // along with where the data dependency should be inserted (before or after
  // the unpackaged deferred ops).
  CollectiveDataDependency GetImpliedDataDependency(
      const SharedDeviceBufferList& next_collective,
      const bool is_split_before) {
    absl::MutexLock lock(mu_);

    // Check the state before updating it.
    const bool is_same_stream =
        next_collective->device_index() == prev_collective_device_index_ &&
        next_collective->stream_id() == prev_collective_stream_id_;

    // Pull the prior future, and update the state.
    xla::Future<void> prev_future = std::move(prev_collective_materialized_);
    prev_collective_materialized_ = next_collective->GetMaterializationFuture();
    prev_collective_device_index_ = next_collective->device_index();
    prev_collective_stream_id_ = next_collective->stream_id();

    if (is_same_stream || prev_future.IsKnownReady()) {
      // If the previous collective is on the same stream as the next one, then
      // there is no dependency needed; collectives on the same stream are
      // already well-ordered.
      // If there is no previous collective, then there is no dependency
      // needed.
      // If the previous collective has already started execution, then the
      // correct order is already guaranteed and we don't need an explicit wait.
      return NoDataDependency{};
    }
    if (is_split_before) {
      // If there was already going to be a graph break before this op, then
      // we can safely insert a graph break before it. This avoids delaying
      // earlier non-collective ops unnecessarily.
      return GraphBreakThenDataDependency{std::move(prev_future)};
    } else {
      // If the collective should be fused with earlier ops, then these earlier
      // ops must also be delayed by the data dependency.
      return PrependDataDependency{std::move(prev_future)};
    }
  }

  // Resets the tracked collectives order to the default state.
  void Reset() {
    absl::MutexLock lock(mu_);
    prev_collective_materialized_ = absl::OkStatus();
    prev_collective_device_index_ = -1;
    prev_collective_stream_id_ = -1;
  }

 private:
  absl::Mutex mu_;
  xla::Future<void> prev_collective_materialized_ ABSL_GUARDED_BY(mu_) =
      absl::OkStatus();
  c10::DeviceIndex prev_collective_device_index_ ABSL_GUARDED_BY(mu_) = -1;
  c10::StreamId prev_collective_stream_id_ ABSL_GUARDED_BY(mu_) = -1;
};

// Device-side execution may be blocked by either:
//   - Explicit user-inserted waits (Stream.wait_event or Event.wait(stream))
//   - Implied data dependencies on ops on other streams, including
//     distributed collectives.
using CrossStreamDataDependency = xla::Future<void>;
using WorkQueueItem =
    std::variant<EagerExecution, CompiledExecution, SnapshotRequest,
                 CrossStreamWait, CrossStreamDataDependency, CapturedHostCopy,
                 StorageWriteMarker, StorageReadMarker>;

class StreamState {
 public:
  // Clears all tracked DeviceBufferLists from the events queue, and resets the
  // repeated ops heuristic state.
  void Clear() {
    std::optional<DeviceBufferRef> dropped_last_device_output;
    {
      absl::MutexLock lock(mu_);
      repetition_hashes_.clear();
      repetition_i_ = 0;
      repeated_ops_graph_breaks_suspended_ = false;
      repeated_ops_graph_break_requested_ = false;
      if (!work_queue_.empty()) {
        // Drop all unresolved SnapshotEvents and fail their promises.
        // This error is only visible via a race condition where an Event is
        // recorded by not yet processed by the MaterializationWorker when
        // Clear() is called. Not tested as it would be inherently flaky.
        absl::Status cancel_status =
            TT_ERROR(  // ERROR_COV_INFEASIBLE=see above
                error::kCancelled)
            << "stream state was cleared";
        for (auto& work_item : work_queue_) {
          if (auto* snapshot_request =
                  std::get_if<SnapshotRequest>(&work_item)) {
            snapshot_request->snapshot_to_start.Start(cancel_status);
          }
        }
        work_queue_.clear();
      }
      materializing_ = false;

      // At this point, there are no "live nodes" holding onto deferred ops, so
      // all ops that have no side effects (directly or indirectly) should be
      // expired.
      std::erase_if(deferred_ops_,
                    [](const DeferredOpEvent& deferred_op_event) {
                      return deferred_op_event.side_effects == nullptr &&
                             deferred_op_event.no_side_effects.expired();
                    });

      // Reset the deferred op hash for all remaining deferred ops.
      for (auto& deferred_op_event : deferred_ops_) {
        deferred_op_event.deferred_op_hash = 0;
      }
      futures_.clear();
      dropped_last_device_output =
          std::exchange(last_device_output_, std::nullopt);
      transfer_blocks_.clear();
      pending_transfer_submissions_.clear();
      if (is_capturing_graph_) {
        ABSL_LOG(WARNING)
            << "clearing the state of a stream that a graph capture "
               "is in progress on, which ends the capture";
        SetCapturingGraphLocked(false);
      }
    }
    dropped_last_device_output.reset();
  }

  // If a deferred op has no side effects, then as soon as all of its DataPtrs
  // go out of scope, it is dead code and can be removed. But if it does have
  // side effects, it must be kept alive until it is executed, even if it is
  // dead code.
  //
  // Distributed collectives may have an implied data dependency that must be
  // recorded to ensure a consistent global execution order.
  //
  // When using the repeated ops heuristic, we also need to hash the deferred op
  // to efficiently detect repetitions.
  struct DeferredOpEvent {
    static std::optional<DeferredOpEvent> FromDeferredOp(
        const SharedDeviceBufferList& device_buffer_list,
        bool compute_hash = false) {
      if (device_buffer_list->is_constant()) {
        // Compiled mode constants and empty tensors are handled specially;
        // normally, memoizing a computation by materializing it is used to
        // prevent later re-execution.
        // However, materializing a constant prevents later constant folding;
        // re-execution preserves their constantness in later compilations.
        return std::nullopt;
      }

      const auto deferred_op = device_buffer_list->deferred_op();
      if (!deferred_op) {
        return std::nullopt;
      }
      DeferredOpEvent event;
      if (IsSideEffectingOp(deferred_op->op_name())) {
        ABSL_VLOG(3) << "[DeferredOpEvent] Created side-effecting event for "
                     << device_buffer_list.get() << "("
                     << ToString(deferred_op->op_name()) << ")";
        event.side_effects = device_buffer_list;
        event.is_split_before = IsSplitBefore(deferred_op->split_mode());
      } else {
        ABSL_VLOG(3)
            << "[DeferredOpEvent] Created non-side-effecting event for "
            << device_buffer_list.get() << "("
            << ToString(deferred_op->op_name()) << ")";
        event.no_side_effects = device_buffer_list;
      }
      if (compute_hash) {
        event.deferred_op_hash = deferred_op->Hash();
      }
      return event;
    }

    absl_nullable std::shared_ptr<DeviceBufferList> lock() const {
      return side_effects ? side_effects : no_side_effects.lock();
    }

    // At most one of these will be a valid shared pointer.
    // If neither is valid, that indicates the DeviceBufferList has been freed.
    std::weak_ptr<DeviceBufferList> no_side_effects;
    absl_nullable std::shared_ptr<DeviceBufferList> side_effects;
    bool is_split_before = false;

    // If compute_hash is true, this will contain a minimal hash of the
    // deferred op. This is used for heuristically detecting repeated ops, and
    // is not sufficient to serve as a cache key.
    size_t deferred_op_hash = 0;
  };

  void RecordDeferredOpCreated(const SharedDeviceBufferList& device_buffer_list,
                               const EagerMode eager_mode) {
    if (auto event = DeferredOpEvent::FromDeferredOp(device_buffer_list,
                                                     /*compute_hash=*/false);
        event.has_value()) {
      absl::MutexLock lock(mu_);
      RecordCollectiveDataDependencyLocked(*event, eager_mode);
      deferred_ops_.push_back(std::move(*event));
    }
  }

  bool RecordDeferredOpAndDetectRepetition(
      const SharedDeviceBufferList& device_buffer_list,
      const EagerMode eager_mode) {
    auto maybe_event = DeferredOpEvent::FromDeferredOp(device_buffer_list,
                                                       /*compute_hash=*/true);
    if (!maybe_event.has_value()) {
      return false;
    }
    auto& event = *maybe_event;
    const size_t new_hash = event.deferred_op_hash;

    absl::MutexLock lock(mu_);
    RecordCollectiveDataDependencyLocked(event, eager_mode);
    deferred_ops_.push_back(std::move(event));
    if (is_capturing_graph_) {
      return false;
    }

    // Fast path: assume that the last sequence is still repeating.
    // For example, if the last six ops were [A, B, C, A, B, C], check if we're
    // part of another [A, B, C] loop.
    switch (CheckLastRepeatedSequence(new_hash)) {
      case StreamState::CheckLastRepeatedSequenceResult::kContinueWaiting:
        // We've seen [A, B] and are expecting [A, B, C]; don't materialize yet.
        return false;
      case StreamState::CheckLastRepeatedSequenceResult::kRepetitionComplete:
        // We expected to see [A, B, C] and just completed [A, B, C];
        // materialize C to take advantage of the already compiled loop region.
        return RequestRepeatedOpsGraphBreakLocked();
      case StreamState::CheckLastRepeatedSequenceResult::kPatternBreak:
        // We expected to see [A, B, C] but just saw op D.
        // Reset and scan for a new repeated pattern.
        break;
    }

    // Scan for a new repeated sequence.
    const int64_t repetition_length = FindRepeatedSequence(new_hash);
    if (repetition_length == 0) {
      // The deferred op queue does not end with a repeated sequence within
      // the min/max sequence length range. No early materializations here.
      return {};
    }

    // The last `repetition_length` ops have been repeated at least twice.
    // Record this to avoid repeated scans.
    RecordRepeatedHashPattern(repetition_length);

    // Get the last node of each loop of the repeated sequence, and the last
    // node in the non-looping prefix (if any).
    return RequestRepeatedOpsGraphBreakLocked();
  }

  void SuspendRepeatedOpsGraphBreaks() {
    absl::MutexLock lock(mu_);
    repeated_ops_graph_breaks_suspended_ = true;
  }

  bool ResumeRepeatedOpsGraphBreaks() {
    absl::MutexLock lock(mu_);
    repeated_ops_graph_breaks_suspended_ = false;
    const bool break_requested =
        std::exchange(repeated_ops_graph_break_requested_, false);
    return break_requested && !is_capturing_graph_;
  }

  void InsertGraphBreak(std::vector<SharedDeviceBufferList> must_materialize,
                        MaterializationReason reason, GraphSplitMode mode,
                        EagerMode eager_mode) {
    absl::MutexLock lock(mu_);
    InsertGraphBreakLocked(std::move(must_materialize), reason, mode,
                           eager_mode,
                           /*execution_task=*/std::nullopt);
  }

  EventSnapshot RequestEventSnapshot(
      c10::DeviceIndex device_index, c10::StreamId stream_id,
      std::vector<SharedDeviceBufferList> must_materialize,
      MaterializationReason reason, GraphSplitMode mode, EagerMode eager_mode) {
    EventSnapshot snapshot(device_index, stream_id);
    bool immediately_ready = false;
    std::optional<DeviceBufferRef> dropped_last_device_output = std::nullopt;
    {
      absl::MutexLock lock(mu_);
      RequestEventSnapshotLocked(std::move(must_materialize), reason, mode,
                                 eager_mode, snapshot, immediately_ready,
                                 dropped_last_device_output);
    }
    dropped_last_device_output.reset();
    if (immediately_ready) {
      snapshot.Start(absl::OkStatus());
    }
    return snapshot;
  }

  std::optional<EventSnapshot> RequestGraphCaptureEventSnapshot(
      const c10::DeviceIndex device_index, const c10::StreamId stream_id,
      const uint64_t graph_capture_id, const EagerMode eager_mode) {
    EventSnapshot snapshot(device_index, stream_id, graph_capture_id);
    absl::MutexLock lock(mu_);
    if (!is_capturing_graph_) {
      return std::nullopt;
    }
    InsertGraphBreakLocked(/*must_materialize=*/{},
                           MaterializationReason::kExplicitSync,
                           GraphSplitMode::kFullGraph, eager_mode,
                           /*execution_task=*/std::nullopt);
    work_queue_.push_back(SnapshotRequest{
        .futures = {},
        .last_device_output = std::nullopt,
        .snapshot_to_start = snapshot,  // intentional copy
    });
    return snapshot;
  }

  ReadyWork GetReadyWork() {
    absl::MutexLock lock(mu_);
    if (is_capturing_graph_) {
      return {};
    }
    std::vector<ReadyWorkItem> ready_work_items;
    std::optional<xla::Future<void>> blocked_after = std::nullopt;

    // Pull from the front of the work queue until we find a blocking wait or
    // the queue is empty.
    while (!work_queue_.empty()) {
      // TODO(b/588541705): this is more defensive than necessary.
      // If both this stream and the waited-on stream are on the TensorCore, and
      // the waited-on stream has no pending d2h/h2d transfers, then it's safe
      // to ignore it as any EagerExecution or CompiledExecution will not start
      // until the event is reached. This requires recording stream pinning and
      // differentiating future types on an EventSnapshot so we can identify
      // this case.
      if (auto* wait = std::get_if<CrossStreamWait>(&work_queue_.front())) {
        // Found a wait event; do we need to block on it?
        xla::Future<void> wait_ok_callback = wait->OkCallback();
        if (wait_ok_callback.IsReady()) {
          // The cross-stream wait is ready; discard it and continue.
          work_queue_.pop_front();
          continue;
        }
        // Found a blocking wait; record it and stop.
        blocked_after = std::move(wait_ok_callback);
        break;
      }
      if (auto* data_dependency =
              std::get_if<CrossStreamDataDependency>(&work_queue_.front())) {
        // Found a data dependency; do we need to block on it?
        if (data_dependency->IsReady()) {
          // The data dependency is resolved; discard it and continue.
          work_queue_.pop_front();
          continue;
        }
        // Found a blocking data dependency; record it and stop.
        blocked_after = *data_dependency;
        break;
      }
      if (std::holds_alternative<CapturedHostCopy>(work_queue_.front()) ||
          std::holds_alternative<StorageWriteMarker>(work_queue_.front()) ||
          std::holds_alternative<StorageReadMarker>(work_queue_.front())) {
        // Capture-only items should be drained by `DrainCapturedWork`; discard
        // defensively if capture ended without draining.
        work_queue_.pop_front();
        continue;
      }
      ready_work_items.push_back(
          ExtractReadyWorkItem(std::move(work_queue_.front())));
      work_queue_.pop_front();
    }
    materializing_ = !ready_work_items.empty();
    return {std::move(ready_work_items), std::move(blocked_after)};
  }

  // If graph capture is active on this stream, flushes deferred ops, drains all
  // queued work items, clears captured work/heuristic state (preserving
  // pre-capture in-flight materialization and device completion tracking), and
  // ends capture on this stream. Otherwise returns nullopt.
  std::optional<std::vector<CapturedWorkItem>> DrainCapturedWork(
      const EagerMode eager_mode) ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    if (!is_capturing_graph_) {
      return std::nullopt;
    }
    InsertGraphBreakLocked(/*must_materialize=*/{},
                           MaterializationReason::kExplicitSync,
                           GraphSplitMode::kFullGraph, eager_mode,
                           /*execution_task=*/std::nullopt);
    std::vector<CapturedWorkItem> work_items;
    work_items.reserve(work_queue_.size());
    for (WorkQueueItem& item : work_queue_) {
      work_items.push_back(ExtractCapturedWorkItem(std::move(item)));
    }
    work_queue_.clear();
    repetition_hashes_.clear();
    SetCapturingGraphLocked(false);
    return work_items;
  }

  // Records that a graph capture begins on this stream. Returns false, and
  // records nothing, if a graph capture is already in progress on this stream
  // or if unmaterialized pre-capture work is still queued on this stream.
  [[nodiscard]] bool TryBeginGraphCapture() ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    if (is_capturing_graph_ || HasPendingUnmaterializedWorkLocked()) {
      return false;
    }
    SetCapturingGraphLocked(true);
    return true;
  }

  // Records that the graph capture in progress on this stream, if any, has
  // ended.
  void EndGraphCapture() ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    SetCapturingGraphLocked(false);
  }

  // Returns whether a graph capture is in progress on this stream.
  [[nodiscard]] bool IsCapturingGraph() ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    return is_capturing_graph_;
  }

  // Returns the core pinning mode of this events queue.
  CorePinningMode core_pinning_mode() const {
    return core_pinning_mode_.load(std::memory_order_acquire);
  }
  // Sets the device pinning mode of this events queue.
  void SetCorePinningMode(CorePinningMode core_pinning_mode) {
    core_pinning_mode_.store(core_pinning_mode, std::memory_order_release);
  }

  StreamDirectExecutionBarrier PrepareForDirectExecution(
      const EagerMode eager_mode) ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    if (!deferred_ops_.empty()) {
      InsertGraphBreakLocked(
          /*must_materialize=*/{}, MaterializationReason::kCompileModeExecution,
          GraphSplitMode::kSplitGraph, eager_mode,
          /*execution_task=*/std::nullopt);
    }
    PruneCompletedFutures(pending_transfer_submissions_,
                          PruneReadyMode::kAllReady);
    return StreamDirectExecutionBarrier{
        .needs_worker_flush = !work_queue_.empty(),
        .wait_futures = pending_transfer_submissions_,
    };
  }

  void ResetRepeatedOpsHeuristicState() {
    absl::MutexLock lock(mu_);
    repetition_hashes_.clear();
    repetition_i_ = 0;
    repeated_ops_graph_break_requested_ = false;
    for (auto& deferred_op_event : deferred_ops_) {
      deferred_op_event.deferred_op_hash = 0;
    }
  }

  absl::StatusOr<DeviceBufferRef> ScheduleHostToDeviceTransfer(
      HostToDeviceTransfer transfer) {
    // Copy the transfer-blocking futures so that the transfer start can start
    // without holding the mutex.
    auto [error_map_promise, error_map_future] = xla::MakePromise<void>();
    std::vector<xla::Future<void>> transfer_blocks;
    {
      absl::MutexLock lock(mu_);
      PruneCompletedFutures(transfer_blocks_);
      transfer_blocks = transfer_blocks_;
      futures_.push_back(std::move(error_map_future));
    }

    absl::StatusOr<DeviceBufferRef> device_buffer_ref =
        transfer.RunAfter(transfer_blocks);
    if (!device_buffer_ref.ok()) {
      error_map_promise.Set(
          WrapXlaError(device_buffer_ref.status(),
                       /*context=*/"failed to copy buffer from host to "
                                   "device"));
    } else {
      // Satisfy TorchTPU error formatting requirements.
      device_buffer_ref->GetReadyFuture().OnReady(
          [error_map_promise = std::move(error_map_promise)](
              const absl::Status& status) mutable {
            error_map_promise.Set(
                WrapXlaError(status,
                             /*context=*/"failed to copy buffer from host to "
                                         "device"));
          });
      xla::Future<void> materialization_future =
          device_buffer_ref->GetMaterializationFuture();
      if (!materialization_future.IsKnownReady()) {
        absl::MutexLock lock(mu_);
        if (pending_transfer_submissions_.size() + 1 >
            pending_transfer_submissions_.capacity()) {
          PruneCompletedFutures(pending_transfer_submissions_,
                                PruneReadyMode::kAllReady);
        }
        pending_transfer_submissions_.push_back(
            std::move(materialization_future));
      }
    }
    return device_buffer_ref;
  }

  void ScheduleDeviceToHostTransfer(DeviceToHostTransfer transfer) {
    // Copy the transfer-blocking futures so that the transfer start can start
    // without holding the mutex.
    std::vector<xla::Future<void>> transfer_blocks;
    {
      absl::MutexLock lock(mu_);
      PruneCompletedFutures(transfer_blocks_);
      transfer_blocks = transfer_blocks_;
    }
    xla::Future<void> submission_future = transfer.submission_future();
    xla::Future<void> transfer_future = transfer.RunAfter(transfer_blocks);
    {
      absl::MutexLock lock(mu_);
      futures_.push_back(std::move(transfer_future));
      if (!submission_future.IsKnownReady()) {
        if (pending_transfer_submissions_.size() + 1 >
            pending_transfer_submissions_.capacity()) {
          PruneCompletedFutures(pending_transfer_submissions_,
                                PruneReadyMode::kAllReady);
        }
        pending_transfer_submissions_.push_back(std::move(submission_future));
      }
    }
  }

  void InsertStreamWait(EventSnapshot snapshot, EagerMode eager_mode) {
    absl::MutexLock lock(mu_);
    if (snapshot.is_graph_captured() != is_capturing_graph_) {
      // Captured snapshots are drained symbolically and never started by
      // MaterializationWorker, and capturing streams only record symbolic
      // graph-captured waits; ignore mismatched waits rather than pushing a
      // never-completing callback into `futures_` or queueing a non-captured
      // snapshot on a capturing stream without recording its wait.
      return;
    }
    if (!is_capturing_graph_) {
      xla::Future<void> snapshot_ok_callback = snapshot.OkCallback();
      // The next event will not be ready until the awaited snapshot is ready.
      futures_.push_back(snapshot_ok_callback);  // intentional copy

      // Any transfers on this stream must delay until the awaited snapshot is
      // ready.
      if (transfer_blocks_.size() + 1 > transfer_blocks_.capacity()) {
        PruneCompletedFutures(transfer_blocks_);
      }
      transfer_blocks_.push_back(std::move(snapshot_ok_callback));
    }

    // Any executions (eager or compiled) on this stream must delay until the
    // awaited snapshot is ready.
    const GraphSplitMode graph_split_mode =
        (is_capturing_graph_ || eager_mode != EagerMode::kDeferAndFuse)
            ? GraphSplitMode::kFullGraph
            : GraphSplitMode::kSplitGraph;
    InsertGraphBreakLocked(/*must_materialize=*/{},
                           MaterializationReason::kExplicitSync,
                           graph_split_mode, eager_mode,
                           /*execution_task=*/std::nullopt);
    work_queue_.push_back(std::move(snapshot));
  }

  void MarkActive(std::vector<xla::Future<void>>&& new_futures) {
    if (new_futures.empty()) {
      return;
    }
    absl::MutexLock lock(mu_);
    if (futures_.size() + new_futures.size() > futures_.capacity()) {
      PruneCompletedFutures(futures_);
    }
    futures_.insert(futures_.end(),
                    std::make_move_iterator(new_futures.begin()),
                    std::make_move_iterator(new_futures.end()));
  }

  void RecordCompiledExecutionTask(ExecutionTask&& execution_task,
                                   const c10::DeviceIndex device_index,
                                   const c10::StreamId stream_id,
                                   EagerMode eager_mode) {
    absl::MutexLock lock(mu_);
    (void)InsertGraphBreakLocked(
        /*must_materialize=*/{}, MaterializationReason::kCompileModeExecution,
        GraphSplitMode::kSplitGraph, eager_mode,
        PendingCompiledExecution{
            .task = std::move(execution_task),
            .stream = {.device_index = device_index, .stream_id = stream_id},
        });
  }

  void RecordCapturedHostCopy(DeviceBufferRef placeholder)
      ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    if (!is_capturing_graph_) {
      return;
    }
    work_queue_.push_back(
        CapturedHostCopy{.placeholder = std::move(placeholder)});
  }

  void RecordCapturedStorageWrite(
      const uint64_t write_id, DeviceBufferRef written_buffer,
      std::optional<DeviceBufferRef> overwritten_buffer = std::nullopt)
      ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    if (!is_capturing_graph_) {
      return;
    }
    work_queue_.push_back(StorageWriteMarker{
        .write_id = write_id,
        .written_buffer = std::move(written_buffer),
        .overwritten_buffer = std::move(overwritten_buffer),
    });
  }

  void RecordCapturedStorageRead(const uint64_t write_id)
      ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    if (!is_capturing_graph_) {
      return;
    }
    work_queue_.push_back(StorageReadMarker{.write_id = write_id});
  }

  void WriteBackMaterializationFutures(
      std::vector<xla::Future<void>>&& futures,
      std::optional<DeviceBufferRef> last_device_output) {
    // Destroy any replaced DeviceBufferRef outside `mu_` to avoid running
    // `~PjRtCApiBuffer()` while holding `StreamState::mu_` on the hot path.
    std::optional<DeviceBufferRef> old_device_output;
    absl::MutexLock lock(mu_);
    if (!materializing_) {
      // This only happens if Clear() was called while this stream was
      // materializing. If this happens, we drop the futures to respect the
      // stream-clearing request.
      return;
    }
    materializing_ = false;
    for (auto& work_item : work_queue_) {
      if (auto* snapshot_request = std::get_if<SnapshotRequest>(&work_item)) {
        if (snapshot_request->snapshot_to_start.is_graph_captured()) {
          continue;
        }
        auto& existing_futures = snapshot_request->futures;
        existing_futures.insert(existing_futures.end(),
                                std::make_move_iterator(futures.begin()),
                                std::make_move_iterator(futures.end()));
        if (last_device_output.has_value()) {
          old_device_output =
              std::exchange(snapshot_request->last_device_output,
                            std::move(last_device_output));
        }
        return;
      }
    }
    futures_.insert(futures_.end(), std::make_move_iterator(futures.begin()),
                    std::make_move_iterator(futures.end()));
    if (last_device_output.has_value()) {
      old_device_output =
          std::exchange(last_device_output_, std::move(last_device_output));
    }
  }

  QueryStreamResult Query() {
    QueryStreamResult query_result = QueryStreamResult::kError;
    std::optional<DeviceBufferRef> dropped_last_device_output = std::nullopt;
    {
      absl::MutexLock lock(mu_);
      query_result = QueryLocked(dropped_last_device_output);
    }
    dropped_last_device_output.reset();
    return query_result;
  }

 private:
  // Sets whether a graph capture is in progress on this stream, and keeps the
  // number of streams that a graph capture is in progress on up to date.
  void SetCapturingGraphLocked(const bool is_capturing)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    if (is_capturing != is_capturing_graph_) {
      is_capturing_graph_ = is_capturing;
      g_active_graph_captures.fetch_add(is_capturing ? 1 : -1,
                                        std::memory_order_acq_rel);
    }
  }

  bool HasPendingUnmaterializedWorkLocked() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    if (QueryWorkQueue() != QueryStreamResult::kSuccess) {
      return true;
    }
    std::erase_if(deferred_ops_, [](const DeferredOpEvent& event) {
      return event.side_effects == nullptr && event.no_side_effects.expired();
    });
    return !deferred_ops_.empty();
  }

  // Result of CheckLastRepeatedSequence, representing the relationship of the
  // newest op to the prior loop sequence.
  enum class CheckLastRepeatedSequenceResult {
    // We've seen a partial prefix of the last repeated sequence, but not the
    // full sequence. Collect more ops to see if the sequence completes.
    kContinueWaiting,
    // We've seen another full loop of the last repeated sequence. Materialize
    // the single loop we just completed and reset to check the next repetition.
    kRepetitionComplete,
    // We definitely are not following the last repeated sequence. Reset and
    // scan for a new pattern.
    kPatternBreak,
  };

  // Helper function for RecordDeferredOpAndDetectRepetition.
  // Checks if the new hash is consistent with the last repeated sequence.
  [[nodiscard]] CheckLastRepeatedSequenceResult CheckLastRepeatedSequence(
      size_t new_hash) ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  // Helper function for RecordDeferredOpAndDetectRepetition.
  // Performs a full scan to try to find a repeated sequence.
  // Returns the length of the sequence if found, or 0 if no sequence is found
  // within the min/max sequence length range.
  [[nodiscard]] int64_t FindRepeatedSequence(size_t new_hash)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  // Returns whether `repetition_length` ops repeat `kMinRepetitionCount` times
  // at the end of `deferred_ops_`.
  [[nodiscard]] bool MatchesRepeatedSuffixLocked(
      std::deque<DeferredOpEvent>::const_reverse_iterator curr_it,
      std::deque<DeferredOpEvent>::const_reverse_iterator prev_it,
      int64_t repetition_length) const ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  // Helper function for RecordDeferredOpAndDetectRepetition.
  // Records the repeated hash pattern to repetition_hashes_.
  void RecordRepeatedHashPattern(int64_t repetition_length)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  // Helper function for RecordDeferredOpAndDetectRepetition, called when the
  // newest op completes a repeated sequence.
  // Returns true if the caller should insert a graph break now. If graph breaks
  // are suspended, returns false and records the request for
  // ResumeRepeatedOpsGraphBreaks() instead.
  [[nodiscard]] bool RequestRepeatedOpsGraphBreakLocked()
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    if (!repeated_ops_graph_breaks_suspended_) {
      return true;
    }
    repeated_ops_graph_break_requested_ = true;
    return false;
  }

  void CollectDeferredOpsForGraphBreakLocked(
      std::vector<SharedDeviceBufferList>& must_execute,
      std::vector<SharedDeviceBufferList>& must_materialize,
      std::vector<xla::Future<void>>& cross_stream_data_dependencies)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    for (const auto& deferred_op_event : deferred_ops_) {
      // Check for dead code elimination; if a node is dropped without being
      // read, it doesn't need to be executed.
      auto maybe_node = deferred_op_event.lock();
      if (!maybe_node) continue;

      // Check for cross-stream data dependencies; if we find any, insert them
      // into the work queue as blockers for this eager execution block. Skip
      // while capturing a graph: captured ops do not execute, so their
      // materialization futures never complete, and cross-stream ordering is
      // validated explicitly via `EventSnapshot` waits instead.
      auto deferred_op = maybe_node->deferred_op();
      if (!deferred_op) continue;
      if (!is_capturing_graph_) {
        CollectDeferredOpCrossStreamDeps(*deferred_op, *maybe_node,
                                         cross_stream_data_dependencies);
      }

      // Populate must_execute and must_materialize (if needed) for this node.
      if (maybe_node->live_data_ptrs() > 0) {
        must_materialize.push_back(maybe_node);
      }
      must_execute.push_back(std::move(maybe_node));
    }
  }

  void EnqueueCrossStreamDependenciesLocked(
      std::vector<xla::Future<void>>& cross_stream_data_dependencies)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    if (!cross_stream_data_dependencies.empty()) {
      work_queue_.push_back(xla::JoinFutures(cross_stream_data_dependencies));
      cross_stream_data_dependencies.clear();
    }
  }

  struct PendingCompiledExecution {
    ExecutionTask task;
    DeviceStreamId stream;
  };

  void InsertGraphBreakLocked(
      std::vector<SharedDeviceBufferList> must_materialize,
      MaterializationReason reason, GraphSplitMode mode, EagerMode eager_mode,
      std::optional<PendingCompiledExecution> execution_task)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    // Freeze the graph state at the time of the snapshot request.
    // All (non-constant) deferred ops created since the last snapshot must be
    // executed; any which have a current live Tensor reference must be
    // materialized.
    std::vector<SharedDeviceBufferList> must_execute;
    std::vector<xla::Future<void>> cross_stream_data_dependencies;
    CollectDeferredOpsForGraphBreakLocked(must_execute, must_materialize,
                                          cross_stream_data_dependencies);
    deferred_ops_.clear();
    // The queue is now empty; reset the repetition index to start scanning for
    // an existing or new pattern.
    repetition_i_ = 0;
    // This graph break satisfies any graph break that the repeated ops
    // heuristic requested while suspended, and ends the suspension, so that a
    // suspension that is never resumed (e.g. because the dispatch that started
    // it failed) cannot outlive the next graph break.
    repeated_ops_graph_breaks_suspended_ = false;
    repeated_ops_graph_break_requested_ = false;
    const GraphSplitMode effective_mode =
        is_capturing_graph_ ? GraphSplitMode::kFullGraph : mode;
    if (!must_execute.empty() || !must_materialize.empty()) {
      EnqueueCrossStreamDependenciesLocked(cross_stream_data_dependencies);
      work_queue_.push_back(EagerExecution{
          std::move(must_execute), std::move(must_materialize),
          core_pinning_mode_.load(std::memory_order_acquire),
          MaterializationSettings(reason, effective_mode, eager_mode)});
    }
    if (execution_task.has_value()) {
      if (!is_capturing_graph_) {
        CollectCompiledExecutionCrossStreamDeps(
            execution_task->task, execution_task->stream.device_index,
            execution_task->stream.stream_id, cross_stream_data_dependencies);
      }
      EnqueueCrossStreamDependenciesLocked(cross_stream_data_dependencies);
      work_queue_.push_back(std::move(execution_task->task));
    }
  }

  void RequestEventSnapshotLocked(
      std::vector<SharedDeviceBufferList> must_materialize,
      MaterializationReason reason, GraphSplitMode mode, EagerMode eager_mode,
      EventSnapshot& new_snapshot, bool& immediately_ready,
      std::optional<DeviceBufferRef>& dropped_last_device_output)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    if (must_materialize.empty()) {
      if (QueryLocked(dropped_last_device_output) ==
          QueryStreamResult::kSuccess) {
        // This stream has no errors and nothing to wait for, so the event is
        // already complete.
        immediately_ready = true;
        return;
      }
      // If there is work to do, or errors to capture and report, we must
      // actually insert a real SnapshotRequest into the work queue.
      // Fall through to the code below.
    }

    InsertGraphBreakLocked(std::move(must_materialize), reason, mode,
                           eager_mode, std::nullopt);
    PruneCompletedFutures(futures_);

    // Explanation: synchronizing the last EventSnapshot should also await all
    // prior EventSnapshots. We achieve this by chaining a promise/future;
    // each event snapshot will have a future that will be set by the prior
    // event snapshot.
    work_queue_.push_back(SnapshotRequest{
        .futures = std::move(futures_),
        .last_device_output = std::exchange(last_device_output_, std::nullopt),
        .snapshot_to_start = new_snapshot,  // intentional copy
    });
    futures_.push_back(new_snapshot.OkCallback());
  }

  // Helper function for QueryLocked.
  // Returns kNeedsMaterialize, kWaitingOnOtherStream, or kSuccess depending on
  // the state of the work queue.
  QueryStreamResult QueryWorkQueue() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    while (!work_queue_.empty()) {
      // If the stream has any blocking cross-stream waits or data
      // dependencies, it is not done.
      if (auto* cross_stream_wait =
              std::get_if<CrossStreamWait>(&work_queue_.front())) {
        xla::Future<void> wait_ok_callback = cross_stream_wait->OkCallback();
        if (!wait_ok_callback.IsReady()) {
          return QueryStreamResult::kWaitingOnOtherStream;
        }
        work_queue_.pop_front();
        continue;
      }
      if (auto* data_dependency =
              std::get_if<CrossStreamDataDependency>(&work_queue_.front())) {
        if (!data_dependency->IsReady()) {
          return QueryStreamResult::kWaitingOnOtherStream;
        }
        work_queue_.pop_front();
        continue;
      }
      // Found a work item that is not a cross-stream wait or data dependency.
      // If the work queue is not empty, then we need to ensure it gets
      // processed by the materialization worker.
      return QueryStreamResult::kNeedsMaterialize;
    }
    return QueryStreamResult::kSuccess;
  }

  // Helper function for QueryLocked.
  // Sets result to kNeedsMaterialize if there are any deferred ops with
  // side effects or with live references.
  void QueryDeferredOps(QueryStreamResult& result)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    for (const DeferredOpEvent& deferred_op_event : deferred_ops_) {
      if (deferred_op_event.side_effects ||
          !deferred_op_event.no_side_effects.expired()) {
        result = QueryStreamResult::kNeedsMaterialize;
        return;
      }
    }
  }

  // Helper function for QueryLocked.
  // Sets result to kWaitingForCompletion if any future is not ready.
  // Sets result to kError if any future has failed.
  void QueryFutures(QueryStreamResult& result)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    PruneCompletedFutures(futures_);
    for (const xla::Future<void>& future : futures_) {
      if (!future.IsKnownReady()) {
        result = QueryStreamResult::kWaitingForCompletion;
        return;
      }
      if (!future.Await().ok()) {
        result = QueryStreamResult::kError;
      }
    }
  }

  // Helper function for QueryLocked.
  // Checks the status of the last device output and updates the result
  // accordingly. If the last device output is materialized and ready, it is
  // swapped with the dropped_last_device_output.
  void QueryLastDeviceOutput(
      QueryStreamResult& result,
      std::optional<DeviceBufferRef>& dropped_last_device_output)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    if (!last_device_output_.has_value()) {
      // No last device output to check, result is unchanged.
      return;
    }

    if (!last_device_output_->is_materialized()) {
      // Last device output is not yet materialized, waiting for completion.
      result = QueryStreamResult::kWaitingForCompletion;
      return;
    }

    absl::StatusOr<xla::PjRtBuffer*> buffer_or =
        last_device_output_->AwaitBuffer();
    if (!buffer_or.ok()) {
      // The last device output had an error.
      result = QueryStreamResult::kError;
      return;
    }

    xla::PjRtBuffer* buffer = buffer_or.value();
    // Get the future before checking IsDeleted().
    // If the buffer is deleted before GetReadyFuture() is called, then the
    // ready future will contain an error, which we can ignore (donated outputs
    // are considered to be ready).
    // If the buffer is deleted after GetReadyFuture and before we check
    // IsDeleted(), then IsDeleted() will correctly reflect the donation.
    // If the buffer is deleted after both GetReadyFuture() and
    // IsDeleted() are called, the deletion will not update the ready future;
    // it will reflect the pre-deletion state. This is appropriate for a
    // point-in-time query.
    const std::optional<xla::Future<void>> in_place_ready =
        last_device_output_->device_buffer_list()->GetInPlaceReadyFuture();
    xla::Future<void> ready_future = in_place_ready.has_value()
                                         ? *in_place_ready
                                         : buffer_or.value()->GetReadyFuture();

    if (!in_place_ready.has_value() && buffer->IsDeleted()) {
      // Buffers are only donated or deleted after materialization is complete.
      // This is not an error.
      last_device_output_.swap(dropped_last_device_output);
      return;
    }

    if (!ready_future.IsKnownReady()) {
      // The buffer inside the last device output is not yet ready.
      result = QueryStreamResult::kWaitingForCompletion;
      return;
    }

    if (!ready_future.Await().ok()) {
      // Execution started (we have a PjRtBuffer) but failed to complete
      // (it has a failed internal future).
      result = QueryStreamResult::kError;
      return;
    }
    // Once the last device output is materialized and ready, we don't
    // need it any longer.
    last_device_output_.swap(dropped_last_device_output);
  }

  QueryStreamResult QueryLocked(
      std::optional<DeviceBufferRef>& drop_last_device_output)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    auto result = QueryWorkQueue();
    // If the work queue is blocked on a cross-stream wait or data dependency,
    // or if there are any blocks of actual work to do, then the stream is
    // not done.
    if (result != QueryStreamResult::kSuccess) {
      return result;
    }

    // If there are any deferred ops to execute, the stream is not done, and
    // we need a Materialize() call to kick off execution.
    QueryDeferredOps(result);
    if (result != QueryStreamResult::kSuccess) {
      return result;
    }

    // The stream is actively being worked on by the materialization worker;
    // it is not done.
    if (materializing_) {
      return QueryStreamResult::kWaitingForCompletion;
    }

    // If any future is not ready, the stream is not done.
    // PruneCompletedFutures retains failed futures, so we still have to check
    // all futures for done-ness.
    QueryFutures(result);
    if (result != QueryStreamResult::kSuccess &&
        result != QueryStreamResult::kError) {
      return result;
    }

    QueryLastDeviceOutput(result, drop_last_device_output);
    return result;
  }

  absl::Mutex mu_;
  std::vector<xla::Future<void>> futures_ ABSL_GUARDED_BY(mu_);
  std::optional<DeviceBufferRef> last_device_output_ ABSL_GUARDED_BY(mu_);
  std::vector<xla::Future<void>> transfer_blocks_ ABSL_GUARDED_BY(mu_);
  std::vector<xla::Future<void>> pending_transfer_submissions_
      ABSL_GUARDED_BY(mu_);

  std::deque<DeferredOpEvent> deferred_ops_ ABSL_GUARDED_BY(mu_);

  std::deque<WorkQueueItem> work_queue_ ABSL_GUARDED_BY(mu_);

  // Set to true when GetReadyWork is called, so that concurrent QueryStream()
  // knows that the stream is not done yet. Set to false when
  // WriteBackMaterializationFutures is called (even if nothing is actually
  // written) to indicate the materialization worker is no longer processing
  // and QueryStream() may return true.
  bool materializing_ ABSL_GUARDED_BY(mu_) = false;

  // Asserts that work_item is not a CrossStreamWait or
  // CrossStreamDataDependency, and returns the underlying item.
  static ReadyWorkItem ExtractReadyWorkItem(WorkQueueItem&& work_item) {
    if (auto* snapshot_request = std::get_if<SnapshotRequest>(&work_item)) {
      return std::move(*snapshot_request);
    } else if (auto* eager_execution =
                   std::get_if<EagerExecution>(&work_item)) {
      return std::move(*eager_execution);
    } else {
      auto& compiled_execution = std::get<CompiledExecution>(work_item);
      return std::move(compiled_execution);
    }
  }

  // Asserts that work_item is not a CrossStreamDataDependency and converts it
  // to a CapturedWorkItem.
  static CapturedWorkItem ExtractCapturedWorkItem(WorkQueueItem&& work_item) {
    if (auto* eager_execution = std::get_if<EagerExecution>(&work_item)) {
      return std::move(*eager_execution);
    }
    if (auto* compiled_execution = std::get_if<CompiledExecution>(&work_item)) {
      return std::move(*compiled_execution);
    }
    if (auto* snapshot_request = std::get_if<SnapshotRequest>(&work_item)) {
      return std::move(*snapshot_request);
    }
    if (auto* captured_host_copy = std::get_if<CapturedHostCopy>(&work_item)) {
      return std::move(*captured_host_copy);
    }
    if (auto* storage_write_marker =
            std::get_if<StorageWriteMarker>(&work_item)) {
      return std::move(*storage_write_marker);
    }
    if (auto* storage_read_marker =
            std::get_if<StorageReadMarker>(&work_item)) {
      return std::move(*storage_read_marker);
    }
    auto* cross_stream_wait = std::get_if<CrossStreamWait>(&work_item);
    ABSL_CHECK(cross_stream_wait != nullptr)  // CRASH_OK=graph capture never
                                              // enqueues
                                              // CrossStreamDataDependency
        << "Unexpected CrossStreamDataDependency in captured work queue. "
           "This is a TorchTPU bug.";
    return std::move(*cross_stream_wait);
  }

  void RecordCollectiveDataDependencyLocked(const DeferredOpEvent& event,
                                            const EagerMode eager_mode)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    // Captured ops do not materialize or execute during capture, so registering
    // them in GlobalCollectivesOrder would leave an unresolved dependency
    // future and could trigger InsertGraphBreakLocked on captured ops.
    if (event.side_effects == nullptr || is_capturing_graph_) {
      return;
    }
    CollectiveDataDependency dependency =
        GlobalCollectivesOrder::Get().GetImpliedDataDependency(
            event.side_effects, event.is_split_before);
    if (auto* graph_break =
            std::get_if<GraphBreakThenDataDependency>(&dependency)) {
      GraphSplitMode graph_split_mode =
          (eager_mode == EagerMode::kDeferAndFuse ? GraphSplitMode::kSplitGraph
                                                  : GraphSplitMode::kFullGraph);
      InsertGraphBreakLocked(
          /*must_materialize=*/{}, MaterializationReason::kDistributedOp,
          graph_split_mode, eager_mode, /*execution_task=*/std::nullopt);
      work_queue_.push_back(std::move(graph_break->future));
    } else if (auto* prepend =
                   std::get_if<PrependDataDependency>(&dependency)) {
      work_queue_.push_back(std::move(prepend->future));
    }
    // Do nothing for NoDataDependency{}.
  }

  // If a sequence repeats twice, we anticipate that it may repeat three or
  // more times.
  // We store the hashes of the repeated segment to efficiently identify these
  // 3rd and future repetitions without repeatedly rescanning.
  std::vector<size_t> repetition_hashes_ ABSL_GUARDED_BY(mu_);
  // The index of the next hash in repetition_hashes_ to check.
  int64_t repetition_i_ = 0;

  // Whether graph breaks requested by the repeated ops heuristic are suspended
  // (see SuspendRepeatedOpsGraphBreaks).
  bool repeated_ops_graph_breaks_suspended_ ABSL_GUARDED_BY(mu_) = false;
  // Whether the repeated ops heuristic requested a graph break while graph
  // breaks were suspended.
  bool repeated_ops_graph_break_requested_ ABSL_GUARDED_BY(mu_) = false;

  std::atomic<CorePinningMode> core_pinning_mode_ = CorePinningMode::kUnpinned;

  bool is_capturing_graph_ ABSL_GUARDED_BY(mu_) = false;
};
StreamState::CheckLastRepeatedSequenceResult
StreamState::CheckLastRepeatedSequence(size_t new_hash)
    ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
  if (repetition_i_ >= repetition_hashes_.size()) {
    // This should only happen when repetition_hashes_ is empty and
    // repetition_i_ is 0, meaning that there is no known repeated sequence to
    // check.
    return StreamState::CheckLastRepeatedSequenceResult::kPatternBreak;
  }

  // There was a previously-identified repetition, check if we're consistent
  // with another loop of the same sequence.
  const auto expected_hash = repetition_hashes_[repetition_i_];
  if (new_hash != expected_hash) {
    // Pattern break; we were looking for a sequence like [A, B, C] but just
    // saw a pattern like [A, D], meaning that we need to recheck for a new
    // repeated pattern.
    repetition_i_ = 0;
    repetition_hashes_.clear();
    return StreamState::CheckLastRepeatedSequenceResult::kPatternBreak;
  }

  // Consistent with the repetition so far, see if we've completed it.
  repetition_i_++;
  if (repetition_i_ == repetition_hashes_.size()) {
    // We've just fully completed another repetition. For example we just
    // pushed hash [C] when the last seen repetition was [A, B, C].
    // Reset the loop counter, we only need to materialize the list
    // we just pushed.
    repetition_i_ = 0;
    return StreamState::CheckLastRepeatedSequenceResult::kRepetitionComplete;
  }
  // Keep waiting for more ops to see if we're still repeating the last-seen
  // loop.
  return StreamState::CheckLastRepeatedSequenceResult::kContinueWaiting;
}

bool StreamState::MatchesRepeatedSuffixLocked(
    std::deque<DeferredOpEvent>::const_reverse_iterator curr_it,
    std::deque<DeferredOpEvent>::const_reverse_iterator prev_it,
    const int64_t repetition_length) const ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
  const int64_t required_matches =
      (kMinRepetitionCount - 1) * repetition_length;
  for (int64_t matches = 0; matches < required_matches;
       ++matches, ++prev_it, ++curr_it) {
    if (prev_it == deferred_ops_.rend() ||
        prev_it->deferred_op_hash != curr_it->deferred_op_hash) {
      return false;
    }
  }
  return true;
}

int64_t StreamState::FindRepeatedSequence(size_t new_hash)
    ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
  const auto last_deferred_op_it = deferred_ops_.rbegin();
  if (last_deferred_op_it == deferred_ops_.rend()) {
    // The queue is empty, nothing to detect.
    return 0;
  }
  // Initialize our iterator to be kMinRepeatedSubsequenceLength ops from the
  // end of the queue.
  auto prior_repetition_end_it = deferred_ops_.rbegin();
  int64_t repetition_length = 0;
  while (prior_repetition_end_it != deferred_ops_.rend() &&
         repetition_length < kMinRepeatedSubsequenceLength) {
    ++repetition_length;
    ++prior_repetition_end_it;
  }

  // Incrementally increase the sequence length until we find 2 loops at the
  // end of the deferred ops queue, or we exceed the maximum sequence length.
  while (prior_repetition_end_it != deferred_ops_.rend() &&
         repetition_length <= kMaxRepeatedSubsequenceLength) {
    // Look for points where we pushed the same hash value as new_hash.
    if (prior_repetition_end_it->deferred_op_hash != new_hash) {
      ++repetition_length;
      ++prior_repetition_end_it;
      continue;
    }
    if (MatchesRepeatedSuffixLocked(
            last_deferred_op_it, prior_repetition_end_it, repetition_length)) {
      return repetition_length;
    }
    ++repetition_length;
    ++prior_repetition_end_it;
  }
  return 0;
}

void StreamState::RecordRepeatedHashPattern(int64_t repetition_length)
    ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
  repetition_hashes_.resize(repetition_length);
  auto reverse_it = deferred_ops_.rbegin();
  for (int i = repetition_length - 1; i >= 0; --i) {
    repetition_hashes_[i] = reverse_it->deferred_op_hash;
    ++reverse_it;
  }
}

struct DeviceState {
  StreamState* absl_nonnull GetOrCreateStreamState(int64_t stream_id);

  // Returns the state of the given stream, or nullptr if it has none yet.
  // `stream_id` must not be negative.
  StreamState* absl_nullable FindStreamState(int64_t stream_id) {
    if (stream_id == 0) {
      return &default_stream_state;
    }
    const size_t stream_index = stream_id - 1;
    absl::MutexLock lock(mutex);
    return stream_index < stream_states.size()
               ? stream_states[stream_index].get()
               : nullptr;
  }

  std::vector<StreamState* absl_nonnull> GetAllStreamStates() {
    absl::MutexLock lock(mutex);
    std::vector<StreamState* absl_nonnull> including_default;
    including_default.reserve(stream_states.size() + 1);
    including_default.push_back(&default_stream_state);
    for (const auto& stream_state : stream_states) {
      including_default.push_back(stream_state.get());
    }
    return including_default;
  }

  void Clear() {
    // Keep the default stream but clear it so it is empty.
    default_stream_state.Clear();

    // Drop all other stream states.
    absl::MutexLock lock(mutex);
    for (auto& stream_state : stream_states) {
      stream_state->Clear();
    }
    stream_states.clear();
  }

  void ResetRepeatedOpsHeuristicState() {
    default_stream_state.ResetRepeatedOpsHeuristicState();
    absl::MutexLock lock(mutex);
    for (auto& stream_state : stream_states) {
      stream_state->ResetRepeatedOpsHeuristicState();
    }
  }

  StreamState default_stream_state;
  absl::Mutex mutex;
  // TODO: currently this vector only grows and never deallocates a StreamState
  // once created. This could cause host-side OOMs if the user creates new
  // streams in a loop.
  // Possible alternatives:
  //   - Allocate a fixed number of stream states and reuse them; this is the
  //     approach used by XPU. This may have unexpected behavior for users with
  //     many streams, as multiple Python streams will actually be the same C++
  //     stream.
  //   - Use a destructor on the TorchTPU specific torch.tpu.Stream object with
  //     a free-list to reuse streams. This will *not* work for the generic
  //     c10::Stream object as this has no destructor we can hook into, so
  //     torch.Stream(device="tpu") objects cannot be reused.
  std::vector<std::unique_ptr<StreamState>> stream_states
      ABSL_GUARDED_BY(mutex);
};

StreamState* absl_nonnull DeviceState::GetOrCreateStreamState(
    int64_t stream_id) {
  ABSL_CHECK(stream_id >= 0);  // CRASH_OK
  if (stream_id == 0) {
    return &default_stream_state;
  }
  auto stream_index = stream_id - 1;
  absl::MutexLock lock(mutex);
  while (stream_states.size() <= stream_index) {
    stream_states.push_back(std::make_unique<StreamState>());
  }
  return stream_states[stream_index].get();
}

struct StreamStates {
  DeviceState& GetDeviceState(c10::DeviceIndex device_index) {
    ABSL_CHECK(device_index >= 0 &&  // CRASH_OK
               device_index < kMaxTorchDevices);
    return device_states[device_index];
  }

  void Clear() {
    for (auto& device_state : device_states) {
      device_state.Clear();
    }
  }

  std::array<DeviceState, kMaxTorchDevices> device_states;
};

StreamStates& GetStreamStates() {
  static absl::NoDestructor<StreamStates> states;
  return *states;
}

StreamState* absl_nonnull GetOrCreateStreamState(c10::DeviceIndex device_index,
                                                 int64_t stream_id) {
  return GetStreamStates()
      .GetDeviceState(device_index)
      .GetOrCreateStreamState(stream_id);
}

// Returns the state of the given stream, or nullptr if the device index or
// stream ID is invalid, or if the stream has no state yet. Unlike
// GetOrCreateStreamState(), never creates the state of a stream, so that
// queries about arbitrary streams cannot allocate memory or crash.
StreamState* absl_nullable FindStreamState(c10::DeviceIndex device_index,
                                           c10::StreamId stream_id) {
  if (device_index < 0 || device_index >= kMaxTorchDevices || stream_id < 0) {
    return nullptr;
  }
  return GetStreamStates().device_states[device_index].FindStreamState(
      stream_id);
}

std::vector<StreamState* absl_nonnull> GetDeviceStreamStates(
    c10::DeviceIndex device_index) {
  return GetStreamStates().GetDeviceState(device_index).GetAllStreamStates();
}

StreamState* absl_nonnull GetStreamFor(
    const SharedDeviceBufferList& device_buffer_list) {
  return GetOrCreateStreamState(device_buffer_list->device_index(),
                                device_buffer_list->stream_id());
}
}  // namespace

namespace internal {
namespace {
void MarkStreamActive(c10::DeviceIndex device_index, int64_t stream_id,
                      std::vector<xla::Future<void>>&& new_futures) {
  GetOrCreateStreamState(device_index, stream_id)
      ->MarkActive(std::move(new_futures));
}
}  // namespace

void MarkStreamActive(c10::DeviceIndex device_index, int64_t stream_id,
                      xla::Future<void> future) {
  std::vector<xla::Future<void>> futures;
  futures.reserve(1);
  futures.push_back(std::move(future));
  MarkStreamActive(device_index, stream_id, std::move(futures));
}

}  // namespace internal

void RecordDeferredOpCreated(const SharedDeviceBufferList& device_buffer_list) {
  const EagerMode eager_mode = GetEagerMode();
  if (eager_mode == EagerMode::kInternalCompileFxGraph) {
    // In FX trace mode, nothing happens on device, so we don't add anything to
    // any stream.
    return;
  }
  GetStreamFor(device_buffer_list)
      ->RecordDeferredOpCreated(device_buffer_list, eager_mode);
}

void RecordCompiledExecutionTask(ExecutionTask&& execution_task,
                                 c10::DeviceIndex device_index,
                                 c10::StreamId stream_id,
                                 EagerMode eager_mode) {
  ABSL_CHECK_NE(  // CRASH_OK=Must exit trace before executing
      eager_mode, EagerMode::kInternalCompileFxGraph);
  GetOrCreateStreamState(device_index, stream_id)
      ->RecordCompiledExecutionTask(std::move(execution_task), device_index,
                                    stream_id, eager_mode);
}

ReadyWork GetReadyWork(c10::DeviceIndex device_index, c10::StreamId stream_id) {
  StreamState* stream_state = GetOrCreateStreamState(device_index, stream_id);
  // Take all the deferred ops and live nodes from the stream state.
  // This is the only part than needs to hold the lock.
  ReadyWork ready_work = stream_state->GetReadyWork();
  for (auto& ready_work_item : ready_work.ready_work_items) {
    if (auto* snapshot_request =
            std::get_if<SnapshotRequest>(&ready_work_item)) {
      PruneCompletedFutures(snapshot_request->futures);
    }
  }
  return ready_work;
}

std::vector<StreamWork> DrainCapturedDeviceWork(
    const c10::DeviceIndex device_index) {
  if (device_index < 0 || device_index >= kMaxTorchDevices) {
    return {};
  }
  const EagerMode eager_mode = GetEagerMode();
  std::vector<StreamState* absl_nonnull> device_streams =
      GetDeviceStreamStates(device_index);
  std::vector<StreamWork> captured_streams;
  for (c10::StreamId stream_id = 0;
       stream_id < static_cast<c10::StreamId>(device_streams.size());
       ++stream_id) {
    StreamState* const stream_state = device_streams[stream_id];
    std::optional<std::vector<CapturedWorkItem>> work_items =
        stream_state->DrainCapturedWork(eager_mode);
    if (!work_items.has_value()) {
      continue;
    }
    captured_streams.push_back(StreamWork{
        .stream_id = stream_id,
        .core_pinning_mode = stream_state->core_pinning_mode(),
        .work_items = std::move(*work_items),
    });
  }
  return captured_streams;
}

absl::StatusOr<DeviceBufferRef> ScheduleHostToDeviceTransfer(
    HostToDeviceTransfer host_to_device_transfer) {
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();
  return GetOrCreateStreamState(device_index, stream_id)
      ->ScheduleHostToDeviceTransfer(std::move(host_to_device_transfer));
}

void ScheduleDeviceToHostTransfer(
    DeviceToHostTransfer device_to_host_transfer) {
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();
  GetOrCreateStreamState(device_index, stream_id)
      ->ScheduleDeviceToHostTransfer(std::move(device_to_host_transfer));
}

void InsertStreamWait(c10::DeviceIndex device_index, c10::StreamId stream_id,
                      EventSnapshot snapshot) {
  const auto eager_mode = GetEagerMode();
  if (eager_mode == EagerMode::kInternalCompileFxGraph) {
    return;
  }
  GetOrCreateStreamState(device_index, stream_id)
      ->InsertStreamWait(std::move(snapshot), eager_mode);
}

std::vector<EventSnapshot> RecordDeviceSnapshots(
    c10::DeviceIndex device_index,
    std::vector<SharedDeviceBufferList> must_materialize,
    MaterializationReason reason, GraphSplitMode mode) {
  ABSL_VLOG(1) << "RecordDeviceSnapshots: device="
               << static_cast<int>(device_index);
  auto eager_mode = GetEagerMode();
  if (eager_mode == EagerMode::kInternalCompileFxGraph) {
    return {};
  }
  auto device_streams = GetDeviceStreamStates(device_index);
  std::vector<EventSnapshot> snapshots;
  snapshots.reserve(device_streams.size());
  for (c10::StreamId stream_id = 0; stream_id < device_streams.size();
       ++stream_id) {
    auto* stream_state = device_streams[stream_id];
    std::vector<SharedDeviceBufferList> stream_must_materialize;
    for (auto& node : must_materialize) {
      if (node != nullptr && node->device_index() == device_index &&
          node->stream_id() == stream_id) {
        stream_must_materialize.push_back(std::move(node));
      }
    }
    snapshots.push_back(stream_state->RequestEventSnapshot(
        device_index, stream_id, std::move(stream_must_materialize), reason,
        mode, eager_mode));
  }
  return snapshots;
}

absl::StatusOr<EventSnapshot> EventSnapshot::Record(
    c10::DeviceIndex device_index, c10::StreamId stream_id,
    std::vector<SharedDeviceBufferList> must_materialize,
    MaterializationReason reason, GraphSplitMode mode) {
  auto eager_mode = GetEagerMode();
  TT_RET_CHECK(eager_mode != EagerMode::kInternalCompileFxGraph,
               error::kInvalidArgument)
      << "cannot record event during an FX trace";
  return GetOrCreateStreamState(device_index, stream_id)
      ->RequestEventSnapshot(device_index, stream_id,
                             std::move(must_materialize), reason, mode,
                             eager_mode);
}

absl::StatusOr<EventSnapshot> EventSnapshot::RecordForGraphCapture(
    const c10::DeviceIndex device_index, const c10::StreamId stream_id,
    const uint64_t graph_capture_id) {
  const EagerMode eager_mode = GetEagerMode();
  TT_RET_CHECK(eager_mode != EagerMode::kInternalCompileFxGraph,
               error::kInvalidArgument)
      << "cannot record event during an FX trace";
  StreamState* const stream_state = FindStreamState(device_index, stream_id);
  std::optional<EventSnapshot> snapshot =
      stream_state != nullptr
          ? stream_state->RequestGraphCaptureEventSnapshot(
                device_index, stream_id, graph_capture_id, eager_mode)
          : std::nullopt;
  TT_RET_CHECK(snapshot.has_value(), error::kFailedPrecondition)
      << "cannot record an event on an uncaptured stream while capturing a "
         "graph";
  return *std::move(snapshot);
}

EventSnapshot::State::State() {
  auto [start_promise, started_future] = xla::MakePromise<void>();
  auto [completion_time_promise, completion_time_future] =
      xla::MakePromise<std::chrono::steady_clock::time_point>();
  auto [ok_callback_promise, ok_callback_future] = xla::MakePromise<void>();

  promises_ = Promises{.start = std::move(start_promise),
                       .completion_time = std::move(completion_time_promise),
                       .ok_callback = std::move(ok_callback_promise)};
  has_promises_.store(true, std::memory_order_release);

  started_future_ = std::move(started_future);
  completion_time_future_ = std::move(completion_time_future);
  ok_callback_future_ = std::move(ok_callback_future);

  completion_future_ = TT_ERROR(  // ERROR_COV_INFEASIBLE=prevents invalid
                                  // initialization, unreachable from Python
                           error::kFailedPrecondition)
                       << "cannot await an event that is not started";
}

void EventSnapshot::State::Start(xla::Future<void> future) {
  bool can_start = has_promises_.exchange(false, std::memory_order_seq_cst);
  ABSL_CHECK(can_start)  // CRASH_OK=called only once by MaterializationWorker
      << "cannot signal an event has started more than once";
  Promises promises = std::move(promises_.value());
  completion_future_ = std::move(future);
  if (completion_future_.IsReady()) {
    absl::Status status = completion_future_.Await();
    promises.start.Set(status);
    if (status.ok()) {
      promises.completion_time.Set(std::chrono::steady_clock::now());
    } else {
      promises.completion_time.Set(status);
    }
    ReleaseNextSnapshot(std::move(promises.ok_callback));
    return;
  }

  completion_future_.OnReady(
      [completion_time_promise = std::move(promises.completion_time),
       ok_callback_promise =
           std::move(promises.ok_callback)](absl::Status status) mutable {
        if (status.ok()) {
          completion_time_promise.Set(std::chrono::steady_clock::now());
        } else {
          completion_time_promise.Set(status);
        }
        ReleaseNextSnapshot(std::move(ok_callback_promise));
      });
  promises.start.Set(absl::OkStatus());
}

absl::Status EventSnapshot::Synchronize() const {
  if (is_graph_captured()) {
    return TT_ERROR(error::kFailedPrecondition)
           << "cannot synchronize an event recorded during graph capture";
  }
  TT_RETURN_IF_ERROR(state_->ok_callback_future().Await());
  absl::Status completion_status = state_->completion_future().Await();
  SurfaceReroutedWarnings();
  return completion_status;
}

absl::StatusOr<bool> EventSnapshot::Query() const {
  if (is_graph_captured()) {
    return TT_ERROR(error::kFailedPrecondition)
           << "cannot query an event recorded during graph capture";
  }
  if (!state_->ok_callback_future().IsReady()) {
    return false;
  }
  TT_RETURN_IF_ERROR(state_->completion_future().Await());
  return true;
}

absl::StatusOr<std::chrono::steady_clock::time_point>
EventSnapshot::CompletionTime() const {
  if (is_graph_captured()) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=ElapsedTime checks
                      // is_graph_captured() and Query() first
               error::kFailedPrecondition)
           << "cannot query completion time of an event recorded during graph "
              "capture";
  }
  return state_->completion_time_future().Await();
}

bool EventSnapshot::operator==(const EventSnapshot& other) const {
  return device_index_ == other.device_index_ &&
         stream_id_ == other.stream_id_ && state_.get() == other.state_.get();
}

void ClearAllStreams() {
  internal::ClearActiveGraphCaptureWithLock([] {
    GetStreamStates().Clear();
    ResetStreamIdCounters();
    GlobalCollectivesOrder::Get().Reset();
  });
}

void RecordCapturedHostCopy(const c10::DeviceIndex device_index,
                            const c10::StreamId stream_id,
                            DeviceBufferRef placeholder) {
  if (GetEagerMode() == EagerMode::kInternalCompileFxGraph) {
    return;
  }
  if (StreamState* const stream_state =
          FindStreamState(device_index, stream_id);
      stream_state != nullptr) {
    stream_state->RecordCapturedHostCopy(std::move(placeholder));
  }
}

void RecordCapturedStorageWrite(
    const c10::DeviceIndex device_index, const c10::StreamId stream_id,
    const uint64_t write_id, DeviceBufferRef written_buffer,
    std::optional<DeviceBufferRef> overwritten_buffer) {
  if (GetEagerMode() == EagerMode::kInternalCompileFxGraph) {
    return;
  }
  if (StreamState* const stream_state =
          FindStreamState(device_index, stream_id);
      stream_state != nullptr) {
    stream_state->RecordCapturedStorageWrite(
        write_id, std::move(written_buffer), std::move(overwritten_buffer));
  }
}

void RecordCapturedStorageRead(const c10::DeviceIndex device_index,
                               const c10::StreamId stream_id,
                               const uint64_t write_id) {
  if (GetEagerMode() == EagerMode::kInternalCompileFxGraph) {
    return;
  }
  if (StreamState* const stream_state =
          FindStreamState(device_index, stream_id);
      stream_state != nullptr) {
    stream_state->RecordCapturedStorageRead(write_id);
  }
}

void SetCorePinningMode(c10::DeviceIndex device_index, c10::StreamId stream_id,
                        CorePinningMode pinned) {
  GetOrCreateStreamState(device_index, stream_id)->SetCorePinningMode(pinned);
}

CorePinningMode GetCorePinningMode(const c10::DeviceIndex device_index,
                                   const c10::StreamId stream_id) {
  StreamState* const stream_state = FindStreamState(device_index, stream_id);
  return stream_state != nullptr ? stream_state->core_pinning_mode()
                                 : CorePinningMode::kUnpinned;
}

StreamDirectExecutionBarrier PrepareStreamForDirectExecution(
    const c10::DeviceIndex device_index, const c10::StreamId stream_id) {
  StreamState* const stream_state = FindStreamState(device_index, stream_id);
  if (stream_state == nullptr) {
    return {};
  }
  return stream_state->PrepareForDirectExecution(GetEagerMode());
}

bool RecordDeferredOpAndDetectRepetition(
    const SharedDeviceBufferList& device_buffer_list) {
  const EagerMode eager_mode = GetEagerMode();
  if (eager_mode == EagerMode::kInternalCompileFxGraph) {
    // In FX trace mode, nothing happens on device, so we don't add anything to
    // any stream and never materialize.
    return false;
  }
  return GetStreamFor(device_buffer_list)
      ->RecordDeferredOpAndDetectRepetition(device_buffer_list, eager_mode);
}

void SuspendRepeatedOpsGraphBreaks(
    const SharedDeviceBufferList& device_buffer_list) {
  GetStreamFor(device_buffer_list)->SuspendRepeatedOpsGraphBreaks();
}

bool ResumeRepeatedOpsGraphBreaks(c10::DeviceIndex device_index,
                                  c10::StreamId stream_id) {
  return GetOrCreateStreamState(device_index, stream_id)
      ->ResumeRepeatedOpsGraphBreaks();
}

void ResetRepeatedOpsHeuristicState() {
  for (auto& device_state : GetStreamStates().device_states) {
    device_state.ResetRepeatedOpsHeuristicState();
  }
}

CompilationMode GetCompilationMode(EagerMode eager_mode) {
  switch (eager_mode) {
    case EagerMode::kInternalDeferAll:
    case EagerMode::kDeferAndFuse:
    case EagerMode::kInternalCompileFxGraph:
      return CompilationMode::kFastRuntime;
    case EagerMode::kDeferNever:
    case EagerMode::kDeferNeverAndLaunchBlocking:
      return CompilationMode::kFastCompile;
  };
}

absl::Status InsertGraphBreak(
    c10::DeviceIndex device_index, c10::StreamId stream_id,
    std::vector<SharedDeviceBufferList> must_materialize,
    MaterializationReason reason, GraphSplitMode mode) {
  const EagerMode eager_mode = GetEagerMode();
  if (eager_mode == EagerMode::kInternalCompileFxGraph) {
    return TT_ERROR(error::kFailedPrecondition)
           << "cannot materialize tensors during an FX trace.\nData-dependent "
              "ops must have graph breaks inserted in the FX graph before "
              "tracing";
  }
  GetOrCreateStreamState(device_index, stream_id)
      ->InsertGraphBreak(std::move(must_materialize), reason, mode, eager_mode);
  return absl::OkStatus();
}

std::optional<uint64_t> TryBeginActiveGraphCapture(
    const DeviceStreamId stream) {
  return internal::TryBeginActiveGraphCaptureWithLock(stream, [stream] {
    return TryBeginStreamGraphCapture(stream.device_index, stream.stream_id);
  });
}

bool TryBeginStreamGraphCapture(const c10::DeviceIndex device_index,
                                const c10::StreamId stream_id) {
  // Like on CUDA, the default stream (stream 0) cannot be captured.
  if (device_index < 0 || device_index >= kMaxTorchDevices || stream_id <= 0) {
    return false;
  }
  return GetOrCreateStreamState(device_index, stream_id)
      ->TryBeginGraphCapture();
}

void EndStreamGraphCapture(const c10::DeviceIndex device_index,
                           const c10::StreamId stream_id) {
  if (StreamState* const stream_state =
          FindStreamState(device_index, stream_id);
      stream_state != nullptr) {
    stream_state->EndGraphCapture();
  }
}

bool IsStreamCapturing(const c10::DeviceIndex device_index,
                       const c10::StreamId stream_id) {
  if (ABSL_PREDICT_TRUE(
          g_active_graph_captures.load(std::memory_order_acquire) == 0)) {
    return false;
  }
  StreamState* const stream_state = FindStreamState(device_index, stream_id);
  return stream_state != nullptr && stream_state->IsCapturingGraph();
}

absl::Status ValidateGraphCaptureStream(const DeviceStreamId capture_stream,
                                        const DeviceStreamId stream) {
  if (stream.device_index == capture_stream.device_index &&
      (stream.stream_id == capture_stream.stream_id ||
       IsStreamCapturing(stream.device_index, stream.stream_id))) {
    return absl::OkStatus();
  }
  // DeviceIndex is a char type, so it is cast to int to print as a number.
  return TT_ERROR(error::kFailedPrecondition)
         << "operations captured into a graph must run on the stream the "
            "capture began on (device "
         << static_cast<int>(capture_stream.device_index) << ", stream "
         << capture_stream.stream_id
         << ") or a stream forked from it, but an operation ran on device "
         << static_cast<int>(stream.device_index) << ", stream "
         << stream.stream_id;
}
void WriteBackMaterializationFutures(
    c10::DeviceIndex device_index, c10::StreamId stream_id,
    std::vector<xla::Future<void>>&& futures,
    std::optional<DeviceBufferRef> last_device_output) {
  GetOrCreateStreamState(device_index, stream_id)
      ->WriteBackMaterializationFutures(std::move(futures),
                                        std::move(last_device_output));
}

QueryStreamResult QueryStreamImpl(c10::DeviceIndex device_index,
                                  c10::StreamId stream_id) {
  return GetOrCreateStreamState(device_index, stream_id)->Query();
}

}  // namespace torch_tpu
