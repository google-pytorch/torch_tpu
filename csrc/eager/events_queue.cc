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
#include <thread>  // NOLINT(build/c++11)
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
#include "csrc/eager/split_traversal.h"
#include "csrc/eager/structured_log_buffer.h"
#include "csrc/eager/traversal.h"
#include "csrc/eager/traversal_utils.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/python_context.h"
#include "csrc/pjrt/pjrt_transfer.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "xla/future.h"

namespace torch_tpu {

namespace {

constexpr int kMinRepeatedSubsequenceLength = 2;
constexpr int kMaxRepeatedSubsequenceLength = 128;
constexpr int kMinRepetitionCount = 2;
constexpr int kMaxTorchDevices = 8;

// The number of streams that a graph capture is in progress on, so that graph
// capture queries return quickly while there is none, which is the common case.
ABSL_CONST_INIT std::atomic<int> g_active_graph_captures{0};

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

void PruneCompletedFutures(std::vector<xla::Future<void>>& futures) {
  futures.erase(
      std::remove_if(futures.begin(), futures.end(),
                     [](const xla::Future<void>& future) {
                       return !future.IsValid() ||
                              (future.IsReady() && future.Await().ok());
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

class StreamState {
 public:
  // Clears all tracked DeviceBufferLists from the events queue, and resets the
  // repeated ops heuristic state.
  void Clear() {
    absl::MutexLock lock(mu_);
    repetition_hashes_.clear();
    repetition_i_ = 0;
    repeated_ops_graph_breaks_suspended_ = false;
    repeated_ops_graph_break_requested_ = false;
    // Drop all unresolved SnapshotEvents and fail their promises.
    // This error is only visible via a race condition where an Event is
    // recorded by not yet processed by the MaterializationWorker when
    // Clear() is called. Not tested as it would be inherently flaky.
    absl::Status cancel_status = TT_ERROR(  // ERROR_COV_INFEASIBLE=see above
                                     error::kCancelled)
                                 << "stream state was cleared";
    for (auto& work_item : work_queue_) {
      if (auto* snapshot_request = std::get_if<SnapshotRequest>(&work_item)) {
        snapshot_request->snapshot_to_start.Start(cancel_status);
      }
    }
    work_queue_.clear();

    // At this point, there are no "live nodes" holding onto deferred ops, so
    // all ops that have no side effects (directly or indirectly) should be
    // expired.
    std::erase_if(deferred_ops_, [](const DeferredOpEvent& deferred_op_event) {
      return deferred_op_event.side_effects == nullptr &&
             deferred_op_event.no_side_effects.expired();
    });

    // Reset the deferred op hash for all remaining deferred ops.
    for (auto& deferred_op_event : deferred_ops_) {
      deferred_op_event.deferred_op_hash = 0;
    }
    futures_.clear();
    last_device_output_.reset();
    transfer_blocks_.clear();
    if (graph_capture_state_ != GraphCaptureState::kNone) {
      ABSL_LOG(WARNING)
          << "clearing the state of a stream that a graph capture "
             "is in progress on, which ends the capture";
      EndGraphCaptureLocked();
    }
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

  absl::Status RecordDeferredOpCreated(
      const SharedDeviceBufferList& device_buffer_list,
      const EagerMode eager_mode) {
    auto event = DeferredOpEvent::FromDeferredOp(device_buffer_list,
                                                 /*compute_hash=*/false);
    if (!event.has_value() &&
        ABSL_PREDICT_TRUE(
            g_active_graph_captures.load(std::memory_order_acquire) == 0)) {
      return absl::OkStatus();
    }
    absl::MutexLock lock(mu_);
    if (IsGraphCapturedByAnotherThreadLocked()) {
      return StreamCapturedByAnotherThreadError();
    }
    if (event.has_value()) {
      RecordCollectiveDataDependencyLocked(*event, eager_mode);
      deferred_ops_.push_back(std::move(*event));
    }
    return absl::OkStatus();
  }

  absl::Status RecordDeferredOpAndInsertGraphBreak(
      const SharedDeviceBufferList& device_buffer_list,
      const MaterializationReason reason, const GraphSplitMode mode,
      const EagerMode eager_mode) {
    auto event = DeferredOpEvent::FromDeferredOp(device_buffer_list,
                                                 /*compute_hash=*/false);
    absl::MutexLock lock(mu_);
    if (IsGraphCapturedByAnotherThreadLocked()) {
      return StreamCapturedByAnotherThreadError();
    }
    if (graph_capture_state_ == GraphCaptureState::kActive) {
      return ActiveGraphCaptureErrorLocked();
    }
    std::vector<SharedDeviceBufferList> must_materialize;
    if (device_buffer_list->is_deferred() &&
        (!event.has_value() || device_buffer_list->live_data_ptrs() == 0)) {
      must_materialize.push_back(device_buffer_list);
    }
    if (event.has_value()) {
      RecordCollectiveDataDependencyLocked(*event, eager_mode);
      deferred_ops_.push_back(std::move(*event));
    }
    InsertGraphBreakLocked(std::move(must_materialize), reason, mode,
                           eager_mode,
                           /*execution_task=*/std::nullopt);
    return absl::OkStatus();
  }

  absl::StatusOr<EventSnapshot> RecordDeferredOpAndRequestSnapshot(
      const SharedDeviceBufferList& device_buffer_list,
      const MaterializationReason reason, const GraphSplitMode mode,
      const EagerMode eager_mode) {
    auto event = DeferredOpEvent::FromDeferredOp(device_buffer_list,
                                                 /*compute_hash=*/false);
    absl::MutexLock lock(mu_);
    if (IsGraphCapturedByAnotherThreadLocked()) {
      return StreamCapturedByAnotherThreadError();
    }
    if (graph_capture_state_ == GraphCaptureState::kActive) {
      return ActiveGraphCaptureErrorLocked();
    }
    std::vector<SharedDeviceBufferList> must_materialize;
    if (device_buffer_list->is_deferred() &&
        (!event.has_value() || device_buffer_list->live_data_ptrs() == 0)) {
      must_materialize.push_back(device_buffer_list);
    }
    if (event.has_value()) {
      RecordCollectiveDataDependencyLocked(*event, eager_mode);
      deferred_ops_.push_back(std::move(*event));
    }
    return RequestEventSnapshotLocked(
        device_buffer_list->device_index(), device_buffer_list->stream_id(),
        std::move(must_materialize), reason, mode, eager_mode);
  }

  absl::StatusOr<bool> RecordDeferredOpAndDetectRepetition(
      const SharedDeviceBufferList& device_buffer_list,
      const RepeatedOpsBreakPolicy break_policy,
      const std::optional<GraphSplitMode> insert_break_mode,
      const EagerMode eager_mode) {
    auto maybe_event = DeferredOpEvent::FromDeferredOp(device_buffer_list,
                                                       /*compute_hash=*/true);
    if (!maybe_event.has_value() &&
        break_policy == RepeatedOpsBreakPolicy::kPreserve &&
        ABSL_PREDICT_TRUE(
            g_active_graph_captures.load(std::memory_order_acquire) == 0)) {
      return false;
    }

    absl::MutexLock lock(mu_);
    if (IsGraphCapturedByAnotherThreadLocked()) {
      return StreamCapturedByAnotherThreadError();
    }
    if (break_policy == RepeatedOpsBreakPolicy::kSuspend) {
      repeated_ops_graph_breaks_suspended_ = true;
    }
    if (!maybe_event.has_value()) {
      return false;
    }
    auto& event = *maybe_event;
    RecordCollectiveDataDependencyLocked(event, eager_mode);
    const size_t new_hash = event.deferred_op_hash;
    deferred_ops_.push_back(std::move(event));

    auto maybe_insert_repeated_ops_break =
        [this, insert_break_mode, eager_mode]()
            ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
              if (graph_capture_state_ == GraphCaptureState::kActive ||
                  !RequestRepeatedOpsGraphBreakLocked()) {
                return false;
              }
              if (insert_break_mode.has_value()) {
                InsertGraphBreakLocked(
                    /*must_materialize=*/{},
                    MaterializationReason::kRepeatedOpDetection,
                    *insert_break_mode, eager_mode,
                    /*execution_task=*/std::nullopt);
              }
              return true;
            };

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
        return maybe_insert_repeated_ops_break();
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
      return false;
    }

    // The last `repetition_length` ops have been repeated at least twice.
    // Record this to avoid repeated scans.
    RecordRepeatedHashPattern(repetition_length);

    // Get the last node of each loop of the repeated sequence, and the last
    // node in the non-looping prefix (if any).
    return maybe_insert_repeated_ops_break();
  }

  bool ResumeRepeatedOpsGraphBreaks(
      const std::optional<GraphSplitMode> insert_break_mode,
      const EagerMode eager_mode) {
    absl::MutexLock lock(mu_);
    if (IsGraphCapturedByAnotherThreadLocked()) {
      return false;
    }
    repeated_ops_graph_breaks_suspended_ = false;
    const bool break_requested =
        std::exchange(repeated_ops_graph_break_requested_, false);
    if (!break_requested ||
        graph_capture_state_ == GraphCaptureState::kActive) {
      return false;
    }
    if (insert_break_mode.has_value()) {
      InsertGraphBreakLocked(/*must_materialize=*/{},
                             MaterializationReason::kRepeatedOpDetection,
                             *insert_break_mode, eager_mode,
                             /*execution_task=*/std::nullopt);
    }
    return true;
  }

  absl::Status InsertGraphBreak(
      std::vector<SharedDeviceBufferList> must_materialize,
      MaterializationReason reason, GraphSplitMode mode, EagerMode eager_mode) {
    absl::MutexLock lock(mu_);
    if (IsGraphCapturedByAnotherThreadLocked()) {
      return StreamCapturedByAnotherThreadError();
    }
    if (graph_capture_state_ == GraphCaptureState::kActive) {
      return ActiveGraphCaptureErrorLocked();
    }
    InsertGraphBreakLocked(std::move(must_materialize), reason, mode,
                           eager_mode,
                           /*execution_task=*/std::nullopt);
    return absl::OkStatus();
  }

  absl::StatusOr<bool> InsertGraphBreakIfNotCapturedByAnotherThread(
      std::vector<SharedDeviceBufferList> must_materialize,
      MaterializationReason reason, GraphSplitMode mode, EagerMode eager_mode) {
    absl::MutexLock lock(mu_);
    if (IsGraphCapturedByAnotherThreadLocked()) {
      return false;
    }
    if (graph_capture_state_ == GraphCaptureState::kActive) {
      return ActiveGraphCaptureErrorLocked();
    }
    InsertGraphBreakLocked(std::move(must_materialize), reason, mode,
                           eager_mode,
                           /*execution_task=*/std::nullopt);
    return true;
  }

  // Queues `must_materialize` on this stream if no capture is active, or
  // returns `must_materialize` unqueued when another thread owns a capture on
  // this stream and every node is a pre-capture constant op so the caller can
  // queue them on the default stream instead.
  absl::StatusOr<std::optional<std::vector<SharedDeviceBufferList>>>
  TryInsertMaterializeGraphBreak(
      std::vector<SharedDeviceBufferList> must_materialize,
      MaterializationReason reason, GraphSplitMode mode, EagerMode eager_mode)
      ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    if (IsGraphCapturedByAnotherThreadLocked()) {
      for (const SharedDeviceBufferList& node : must_materialize) {
        if (node != nullptr &&
            IsDeferredNodeOfAnotherThreadGraphCaptureLocked(*node)) {
          return TensorAccessedByGraphCaptureError();
        }
      }
      return std::move(must_materialize);
    }
    ABSL_CHECK(  // CRASH_OK=MaterializeSpan rejects current-thread capture
        graph_capture_state_ == GraphCaptureState::kNone)
        << "MaterializeSpan reached a stream owned by current-thread capture."
           " This is a TorchTPU bug.";
    InsertGraphBreakLocked(std::move(must_materialize), reason, mode,
                           eager_mode, /*execution_task=*/std::nullopt);
    return std::optional<std::vector<SharedDeviceBufferList>>();
  }
  absl::StatusOr<EventSnapshot> RequestEventSnapshot(
      c10::DeviceIndex device_index, c10::StreamId stream_id,
      std::vector<SharedDeviceBufferList> must_materialize,
      MaterializationReason reason, GraphSplitMode mode, EagerMode eager_mode) {
    absl::MutexLock lock(mu_);
    if (IsGraphCapturedByAnotherThreadLocked()) {
      return TT_ERROR(error::kFailedPrecondition)
             << "cannot synchronize a stream that another thread is capturing "
                "a graph on";
    }
    return RequestEventSnapshotLocked(device_index, stream_id,
                                      std::move(must_materialize), reason, mode,
                                      eager_mode);
  }

  std::optional<EventSnapshot> RequestEventSnapshotIfNotCapturedByAnotherThread(
      c10::DeviceIndex device_index, c10::StreamId stream_id,
      std::vector<SharedDeviceBufferList> must_materialize,
      MaterializationReason reason, GraphSplitMode mode, EagerMode eager_mode)
      ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    if (IsGraphCapturedByAnotherThreadLocked()) {
      return std::nullopt;
    }
    return RequestEventSnapshotLocked(device_index, stream_id,
                                      std::move(must_materialize), reason, mode,
                                      eager_mode);
  }

  std::variant<EventSnapshot, std::vector<SharedDeviceBufferList>>
  RequestEventSnapshotIfNotActivelyCapturedByAnotherThread(
      c10::DeviceIndex device_index, c10::StreamId stream_id,
      std::vector<SharedDeviceBufferList> must_materialize,
      MaterializationReason reason, GraphSplitMode mode, EagerMode eager_mode)
      ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    // Skip streams where another thread is actively recording graph ops;
    // streams in `kReserved` are still flushing pre-capture eager work and
    // must be synchronized by device-wide syncs.
    if (graph_capture_state_ == GraphCaptureState::kActive &&
        graph_capture_owner_ != std::this_thread::get_id()) {
      return std::move(must_materialize);
    }
    return RequestEventSnapshotLocked(device_index, stream_id,
                                      std::move(must_materialize), reason, mode,
                                      eager_mode);
  }

  ReadyWork GetReadyWork() {
    absl::MutexLock lock(mu_);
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
      ready_work_items.push_back(
          ExtractReadyWorkItem(std::move(work_queue_.front())));
      work_queue_.pop_front();
    }
    return {std::move(ready_work_items), std::move(blocked_after)};
  }

  // Records that the current thread reserves this stream to capture a graph on
  // it, and owns the capture. Returns false, and records nothing, if a graph
  // capture is already in progress on this stream.
  [[nodiscard]] bool TryReserveGraphCapture() ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    if (graph_capture_state_ != GraphCaptureState::kNone) {
      return false;
    }
    graph_capture_owner_ = std::this_thread::get_id();
    SetGraphCaptureStateLocked(GraphCaptureState::kReserved);
    return true;
  }

  // Records that the graph capture that the current thread reserved this stream
  // for begins, and returns the unique ID of the capture session.
  uint64_t ActivateGraphCapture() ABSL_LOCKS_EXCLUDED(mu_) {
    static ABSL_CONST_INIT std::atomic<uint64_t> next_capture_id{1};
    absl::MutexLock lock(mu_);
    ABSL_CHECK(  // CRASH_OK=only TpuGraphImpl activates the captures it
                 // reserved
        graph_capture_state_ == GraphCaptureState::kReserved &&
        graph_capture_owner_ == std::this_thread::get_id())
        << "Cannot activate graph capture on an unreserved or unowned stream. "
           "This is a TorchTPU bug.";
    graph_capture_start_creation_index_ = DeviceBufferList::NextCreationIndex();
    graph_capture_id_ = next_capture_id.fetch_add(1, std::memory_order_relaxed);
    SetGraphCaptureStateLocked(GraphCaptureState::kActive);
    return graph_capture_id_;
  }

  // Records that the graph capture in progress on this stream, if any, has
  // ended.
  void EndGraphCapture() ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    EndGraphCaptureLocked();
  }

  // Drops captured deferred ops and ends the graph capture if `capture_id`
  // is still the capture in progress on this stream. Returns true if it
  // matched and ended.
  bool AbortGraphCaptureIfId(const uint64_t capture_id)
      ABSL_LOCKS_EXCLUDED(mu_) {
    std::vector<SharedDeviceBufferList> dropped_ops;
    {
      absl::MutexLock lock(mu_);
      if (graph_capture_state_ == GraphCaptureState::kNone ||
          graph_capture_id_ != capture_id) {
        return false;
      }
      dropped_ops = ExtractDeferredOpsLocked();
      EndGraphCaptureLocked();
    }
    return true;
  }

  // Returns whether a graph capture is in progress on this stream, including a
  // capture that an error invalidated.
  [[nodiscard]] bool IsCapturingGraph() ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    return graph_capture_state_ == GraphCaptureState::kActive;
  }

  // Returns whether the current thread owns the graph capture in progress on
  // this stream.
  [[nodiscard]] bool IsGraphCapturedByCurrentThread() ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    return graph_capture_state_ == GraphCaptureState::kActive &&
           graph_capture_owner_ == std::this_thread::get_id();
  }

  // Returns whether a thread other than the current one reserved this stream
  // for a graph capture, or is capturing a graph on it.
  [[nodiscard]] bool IsGraphCapturedByAnotherThread() ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    return IsGraphCapturedByAnotherThreadLocked();
  }

  // Returns whether `node` (on this stream) belongs to a graph capture owned by
  // a thread other than the current one.
  [[nodiscard]] bool IsDeferredNodeOfAnotherThreadGraphCapture(
      const DeviceBufferList& node) ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    return IsDeferredNodeOfAnotherThreadGraphCaptureLocked(node);
  }

  // Records that the thread that owns the graph capture in progress on this
  // stream exits, if it is the current thread. Then no thread owns the capture.
  void MarkGraphCaptureOwnerExited() ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    if (graph_capture_state_ != GraphCaptureState::kNone &&
        graph_capture_owner_ == std::this_thread::get_id()) {
      graph_capture_owner_exited_ = true;
      // A thread created later can get the id of the exited thread.
      graph_capture_owner_ = std::thread::id();
    }
  }

  // Returns whether the thread that owns the graph capture in progress on this
  // stream exited.
  [[nodiscard]] bool HasGraphCaptureOwnerExited() ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    return graph_capture_state_ != GraphCaptureState::kNone &&
           graph_capture_owner_exited_;
  }
  // Records `error` as the reason why the graph capture in progress on this
  // stream failed, unless an earlier error did. Does nothing if no graph
  // capture is in progress on this stream.
  void InvalidateGraphCapture(absl::Status error) ABSL_LOCKS_EXCLUDED(mu_) {
    ABSL_DCHECK(!error.ok());
    absl::MutexLock lock(mu_);
    if (graph_capture_state_ == GraphCaptureState::kActive &&
        graph_capture_error_.ok()) {
      graph_capture_error_ = std::move(error);
    }
  }

  // Like InvalidateGraphCapture(), except it invalidates only if `capture_id`
  // matches the capture in progress on this stream.
  void InvalidateGraphCaptureIfId(const uint64_t capture_id, absl::Status error)
      ABSL_LOCKS_EXCLUDED(mu_) {
    ABSL_DCHECK(!error.ok());
    absl::MutexLock lock(mu_);
    if (graph_capture_state_ == GraphCaptureState::kActive &&
        graph_capture_id_ == capture_id && graph_capture_error_.ok()) {
      graph_capture_error_ = std::move(error);
    }
  }

  // Returns the error that invalidated the graph capture in progress on this
  // stream, or OK.
  absl::Status GraphCaptureError() ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    return graph_capture_error_;
  }

  // Removes the deferred ops recorded on this stream, and returns those that
  // are still alive in recording order.
  std::vector<SharedDeviceBufferList> ExtractDeferredOps()
      ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    return ExtractDeferredOpsLocked();
  }

  // Returns the core pinning mode of this events queue.
  CorePinningMode core_pinning_mode() const { return core_pinning_mode_; }
  // Sets the device pinning mode of this events queue.
  void SetCorePinningMode(CorePinningMode core_pinning_mode) {
    core_pinning_mode_ = core_pinning_mode;
  }

  StreamDirectExecutionBarrier PrepareForDirectExecution(EagerMode eager_mode)
      ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    if (!deferred_ops_.empty()) {
      InsertGraphBreakLocked(
          /*must_materialize=*/{}, MaterializationReason::kCompileModeExecution,
          GraphSplitMode::kSplitGraph, eager_mode,
          /*execution_task=*/std::nullopt);
    }
    PruneCompletedFutures(transfer_blocks_);
    return StreamDirectExecutionBarrier{
        .needs_worker_flush = !work_queue_.empty(),
        .wait_futures = transfer_blocks_,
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
      if (IsGraphCapturedByAnotherThreadLocked()) {
        return StreamCapturedByAnotherThreadError();
      }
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
    }
    return device_buffer_ref;
  }

  absl::Status ScheduleDeviceToHostTransfer(DeviceToHostTransfer transfer) {
    TT_RETURN_IF_ERROR(
        ScheduleDeviceToHostTransferImpl(std::move(transfer), std::nullopt)
            .status());
    return absl::OkStatus();
  }

  absl::StatusOr<DeviceToHostTransferSnapshot>
  ScheduleDeviceToHostTransferAndRecordSnapshot(
      const c10::DeviceIndex device_index, const c10::StreamId stream_id,
      DeviceToHostTransfer transfer,
      std::vector<SharedDeviceBufferList> must_materialize,
      const MaterializationReason reason, const GraphSplitMode mode,
      const EagerMode eager_mode) {
    TT_ASSIGN_OR_RETURN(
        std::optional<DeviceToHostTransferSnapshot> result,
        ScheduleDeviceToHostTransferImpl(
            std::move(transfer),
            D2HSnapshotRequest{.device_index = device_index,
                               .stream_id = stream_id,
                               .must_materialize = std::move(must_materialize),
                               .reason = reason,
                               .mode = mode,
                               .eager_mode = eager_mode}));
    return std::move(*result);
  }

  absl::Status InsertStreamWait(EventSnapshot snapshot,
                                const EagerMode eager_mode) {
    absl::MutexLock lock(mu_);
    if (IsGraphCapturedByAnotherThreadLocked()) {
      return TT_ERROR(error::kFailedPrecondition)
             << "cannot make a stream wait on an event while another thread is "
                "capturing a graph on the stream";
    }
    if (graph_capture_state_ == GraphCaptureState::kActive) {
      return ActiveGraphCaptureErrorLocked();
    }
    xla::Future<void> snapshot_ok_callback = snapshot.OkCallback();
    // The next event will not be ready until the awaited snapshot is ready.
    futures_.push_back(snapshot_ok_callback);  // intentional copy

    // Any transfers on this stream must delay until the awaited snapshot is
    // ready.
    if (transfer_blocks_.size() + 1 > transfer_blocks_.capacity()) {
      PruneCompletedFutures(transfer_blocks_);
    }
    transfer_blocks_.push_back(std::move(snapshot_ok_callback));

    // Any executions (eager or compiled) on this stream must delay until the
    // awaited snapshot is ready.
    GraphSplitMode graph_split_mode =
        (eager_mode == EagerMode::kDeferAndFuse ? GraphSplitMode::kSplitGraph
                                                : GraphSplitMode::kFullGraph);
    InsertGraphBreakLocked(/*must_materialize=*/{},
                           MaterializationReason::kExplicitSync,
                           graph_split_mode, eager_mode,
                           /*execution_task=*/std::nullopt);
    work_queue_.push_back(std::move(snapshot));
    return absl::OkStatus();
  }

  [[nodiscard]] absl::Status MarkActive(xla::Future<void> future) {
    absl::MutexLock lock(mu_);
    if (IsGraphCapturedByAnotherThreadLocked()) {
      return StreamCapturedByAnotherThreadError();
    }
    AppendActiveFutureLocked(std::move(future));
    return absl::OkStatus();
  }

  void ReattachCompletionFuture(xla::Future<void> future) {
    absl::MutexLock lock(mu_);
    AppendActiveFutureLocked(std::move(future));
  }

  absl::Status RecordCompiledExecutionTask(ExecutionTask&& execution_task,
                                           EagerMode eager_mode) {
    absl::MutexLock lock(mu_);
    if (IsGraphCapturedByAnotherThreadLocked()) {
      return StreamCapturedByAnotherThreadError();
    }
    InsertGraphBreakLocked(
        /*must_materialize=*/{}, MaterializationReason::kCompileModeExecution,
        GraphSplitMode::kSplitGraph, eager_mode, std::move(execution_task));
    return absl::OkStatus();
  }

  void WriteBackMaterializationFutures(
      std::vector<xla::Future<void>>&& futures,
      std::optional<DeviceBufferRef> last_device_output) {
    // Destroy any replaced DeviceBufferRef outside `mu_` to avoid running
    // `~PjRtCApiBuffer()` while holding `StreamState::mu_` on the hot path.
    std::optional<DeviceBufferRef> old_device_output;
    absl::MutexLock lock(mu_);
    for (auto& work_item : work_queue_) {
      if (auto* snapshot_request = std::get_if<SnapshotRequest>(&work_item)) {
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

 private:
  // The state of graph capture on a stream.
  enum class GraphCaptureState {
    // No graph capture is reserved or in progress on the stream.
    kNone,
    // A thread reserved the stream to capture a graph on it, and flushes the
    // work recorded on the stream before the capture begins.
    kReserved,
    // A graph capture is in progress on the stream, including a capture that an
    // error invalidated (see `graph_capture_error_`).
    kActive,
  };

  // Sets the state of graph capture on this stream, and keeps the number of
  // streams reserved for or capturing a graph up to date.
  void SetGraphCaptureStateLocked(const GraphCaptureState state)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    const bool was_in_progress =
        graph_capture_state_ != GraphCaptureState::kNone;
    const bool in_progress = state != GraphCaptureState::kNone;
    graph_capture_state_ = state;
    if (in_progress != was_in_progress) {
      g_active_graph_captures.fetch_add(in_progress ? 1 : -1,
                                        std::memory_order_acq_rel);
    }
  }

  // Ends the graph capture in progress on this stream, if any.
  void EndGraphCaptureLocked() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    SetGraphCaptureStateLocked(GraphCaptureState::kNone);
    graph_capture_owner_ = std::thread::id();
    graph_capture_owner_exited_ = false;
    graph_capture_error_ = absl::OkStatus();
    graph_capture_start_creation_index_ = 0;
    graph_capture_id_ = 0;
  }

  std::vector<SharedDeviceBufferList> ExtractDeferredOpsLocked()
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    std::vector<SharedDeviceBufferList> deferred_ops;
    deferred_ops.reserve(deferred_ops_.size());
    for (const DeferredOpEvent& deferred_op_event : deferred_ops_) {
      absl_nullable std::shared_ptr<DeviceBufferList> deferred_op =
          deferred_op_event.lock();
      if (deferred_op != nullptr) {
        deferred_ops.push_back(std::move(deferred_op));
      }
    }
    deferred_ops_.clear();
    repetition_i_ = 0;
    repeated_ops_graph_breaks_suspended_ = false;
    repeated_ops_graph_break_requested_ = false;
    return deferred_ops;
  }

  [[nodiscard]] bool IsGraphCapturedByAnotherThreadLocked() const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    return graph_capture_state_ != GraphCaptureState::kNone &&
           graph_capture_owner_ != std::this_thread::get_id();
  }

  [[nodiscard]] bool IsDeferredNodeOfAnotherThreadGraphCaptureLocked(
      const DeviceBufferList& node) const ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    if (!IsGraphCapturedByAnotherThreadLocked()) {
      return false;
    }
    // Constant ops (e.g. `torch.empty`) are omitted from `deferred_ops_`, so
    // pre-capture constant buffers remain deferred after `capture_begin()`
    // flushes the stream. Only constant buffers created after capture became
    // active belong to the capture.
    if (node.is_constant()) {
      return graph_capture_state_ == GraphCaptureState::kActive &&
             node.creation_index() >= graph_capture_start_creation_index_;
    }
    return true;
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

  void InsertGraphBreakLocked(
      std::vector<SharedDeviceBufferList> must_materialize,
      MaterializationReason reason, GraphSplitMode mode, EagerMode eager_mode,
      std::optional<ExecutionTask> execution_task)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    // Freeze the graph state at the time of the snapshot request.
    // All (non-constant) deferred ops created since the last snapshot must be
    // executed; any which have a current live Tensor reference must be
    // materialized.
    std::vector<SharedDeviceBufferList> must_execute;
    std::vector<xla::Future<void>> cross_stream_data_dependencies;
    for (const auto& deferred_op_event : deferred_ops_) {
      // Check for dead code elimination; if a node is dropped without being
      // read, it doesn't need to be executed.
      auto maybe_node = deferred_op_event.lock();
      if (!maybe_node) continue;

      // Check for cross-stream data dependencies; if we find any, insert them
      // into the work queue as blockers for this eager execution block.
      auto deferred_op = maybe_node->deferred_op();
      if (!deferred_op) continue;
      for (const auto& input : deferred_op->inputs()) {
        if (input.is_executing()) continue;
        if (input.is_constant()) {
          // Constants are not typically materialized, so we don't wait for them
          // to be materialized.
          continue;
        }
        if (input.device_index() == maybe_node->device_index() &&
            input.stream_id() == maybe_node->stream_id()) {
          continue;
        }
        cross_stream_data_dependencies.push_back(
            input.GetMaterializationFuture());
      }

      // Populate must_execute and must_materialize (if needed) for this node.
      if (maybe_node->live_data_ptrs() > 0) {
        must_materialize.push_back(maybe_node);
      }
      must_execute.push_back(std::move(maybe_node));
    }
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
    if (!must_execute.empty() || !must_materialize.empty()) {
      if (!cross_stream_data_dependencies.empty()) {
        work_queue_.push_back(xla::JoinFutures(cross_stream_data_dependencies));
        cross_stream_data_dependencies.clear();
      }
      work_queue_.push_back(
          EagerExecution{std::move(must_execute), std::move(must_materialize),
                         core_pinning_mode_,
                         MaterializationSettings(reason, mode, eager_mode)});
    }
    if (execution_task.has_value()) {
      // Check for cross-stream data dependencies for compiled executions.
      const c10::DeviceIndex device_index =
          execution_task->outputs().front().device_index();
      const c10::StreamId stream_id =
          execution_task->outputs().front().stream_id();
      for (const auto& argument : execution_task->arguments()) {
        if (argument.is_executing()) continue;
        if (argument.device_index() == device_index &&
            argument.stream_id() == stream_id) {
          continue;
        }
        cross_stream_data_dependencies.push_back(
            argument.GetMaterializationFuture());
      }

      if (!cross_stream_data_dependencies.empty()) {
        work_queue_.push_back(xla::JoinFutures(cross_stream_data_dependencies));
        cross_stream_data_dependencies.clear();
      }
      work_queue_.push_back(std::move(execution_task.value()));
    }
  }

  EventSnapshot RequestEventSnapshotLocked(
      c10::DeviceIndex device_index, c10::StreamId stream_id,
      std::vector<SharedDeviceBufferList> must_materialize,
      MaterializationReason reason, GraphSplitMode mode, EagerMode eager_mode)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    InsertGraphBreakLocked(std::move(must_materialize), reason, mode,
                           eager_mode, std::nullopt);
    PruneCompletedFutures(futures_);

    // Explanation: synchronizing the last EventSnapshot should also await all
    // prior EventSnapshots. We achieve this by chaining a promise/future;
    // each event snapshot will have a future that will be set by the prior
    // event snapshot.
    EventSnapshot new_snapshot(device_index, stream_id);
    work_queue_.push_back(SnapshotRequest{
        .futures = std::move(futures_),
        .last_device_output = std::exchange(last_device_output_, std::nullopt),
        .snapshot_to_start = new_snapshot,  // intentional copy
    });
    futures_.push_back(new_snapshot.OkCallback());
    return new_snapshot;
  }

  struct D2HSnapshotRequest {
    c10::DeviceIndex device_index;
    c10::StreamId stream_id;
    std::vector<SharedDeviceBufferList> must_materialize;
    MaterializationReason reason;
    GraphSplitMode mode;
    EagerMode eager_mode;
  };

  absl::Status ActiveGraphCaptureErrorLocked()
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    // The deferred ops recorded on a stream that a graph capture is in
    // progress on belong to the captured graph, so they must not run.
    absl::Status error = TT_ERROR(  // ERROR_COV_INFEASIBLE=callers raise first
                             error::kFailedPrecondition)
                         << "cannot run the operations of a stream while "
                            "capturing a graph on it";
    if (graph_capture_owner_ == std::this_thread::get_id() &&
        graph_capture_error_.ok()) {
      graph_capture_error_ = error;
    }
    return error;
  }

  void AppendActiveFutureLocked(xla::Future<void> future)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    if (futures_.size() == futures_.capacity()) {
      PruneCompletedFutures(futures_);
    }
    futures_.push_back(std::move(future));
  }

  absl::StatusOr<std::optional<DeviceToHostTransferSnapshot>>
  ScheduleDeviceToHostTransferImpl(
      DeviceToHostTransfer transfer,
      std::optional<D2HSnapshotRequest> snapshot_request) {
    // Reserve the completion future on the stream before starting `transfer` so
    // a concurrent stream sync or graph capture awaits `dest_ptr` writes
    // without holding `mu_` across `RunAfter`.
    auto [transfer_done_promise, transfer_done_future] =
        xla::MakePromise<void>();
    std::optional<xla::Future<void>> caller_transfer_future;
    if (snapshot_request.has_value()) {
      caller_transfer_future = transfer_done_future;
    }
    std::vector<xla::Future<void>> transfer_blocks;
    std::optional<EventSnapshot> snapshot;
    {
      absl::MutexLock lock(mu_);
      if (IsGraphCapturedByAnotherThreadLocked()) {
        return StreamCapturedByAnotherThreadError();
      }
      PruneCompletedFutures(transfer_blocks_);
      transfer_blocks = transfer_blocks_;
      futures_.push_back(std::move(transfer_done_future));
      if (snapshot_request.has_value()) {
        snapshot.emplace(RequestEventSnapshotLocked(
            snapshot_request->device_index, snapshot_request->stream_id,
            std::move(snapshot_request->must_materialize),
            snapshot_request->reason, snapshot_request->mode,
            snapshot_request->eager_mode));
      }
    }
    xla::Future<void> transfer_future = transfer.RunAfter(transfer_blocks);
    transfer_future.OnReady(
        [transfer_done_promise =
             std::move(transfer_done_promise)](absl::Status status) mutable {
          transfer_done_promise.Set(std::move(status));
        });
    if (!snapshot.has_value()) {
      return std::nullopt;
    }
    return DeviceToHostTransferSnapshot{
        .snapshot = std::move(*snapshot),
        .transfer_future = std::move(*caller_transfer_future),
    };
  }

  absl::Mutex mu_;
  std::vector<xla::Future<void>> futures_ ABSL_GUARDED_BY(mu_);
  std::optional<DeviceBufferRef> last_device_output_ ABSL_GUARDED_BY(mu_);
  std::vector<xla::Future<void>> transfer_blocks_ ABSL_GUARDED_BY(mu_);

  std::deque<DeferredOpEvent> deferred_ops_ ABSL_GUARDED_BY(mu_);

  // Device-side execution may be blocked by either:
  //   - Explicit user-inserted waits (Stream.wait_event or Event.wait(stream))
  //   - Implied data dependencies on ops on other streams, including
  //     distributed collectives.
  using CrossStreamWait = EventSnapshot;
  using CrossStreamDataDependency = xla::Future<void>;
  using WorkQueueItem =
      std::variant<EagerExecution, CompiledExecution, SnapshotRequest,
                   CrossStreamWait, CrossStreamDataDependency>;
  std::deque<WorkQueueItem> work_queue_ ABSL_GUARDED_BY(mu_);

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

  void RecordCollectiveDataDependencyLocked(const DeferredOpEvent& event,
                                            const EagerMode eager_mode)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    // Captured ops do not materialize or execute during capture, so registering
    // them in GlobalCollectivesOrder would leave an unresolved dependency
    // future and could trigger InsertGraphBreakLocked on captured ops.
    if (event.side_effects == nullptr ||
        graph_capture_state_ == GraphCaptureState::kActive) {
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
  // (see RepeatedOpsBreakPolicy::kSuspend).
  bool repeated_ops_graph_breaks_suspended_ ABSL_GUARDED_BY(mu_) = false;
  // Whether the repeated ops heuristic requested a graph break while graph
  // breaks were suspended.
  bool repeated_ops_graph_break_requested_ ABSL_GUARDED_BY(mu_) = false;

  std::atomic<CorePinningMode> core_pinning_mode_ = CorePinningMode::kUnpinned;

  GraphCaptureState graph_capture_state_ ABSL_GUARDED_BY(mu_) =
      GraphCaptureState::kNone;
  // The OS/C++ thread that owns the graph capture in progress on this stream.
  // Keyed by `std::thread::id` rather than a Python-thread context
  // (`c10::ThreadLocalDebugInfo` or `PyThreadState`) so that C++ worker-pool
  // threads do not inherit single-threaded capture ownership, GIL-free C++
  // callers work, and C++ `thread_local` destructors can still match the owner
  // after `PyThreadState` teardown; backward passes still run on this thread
  // because capture disables autograd multithreading.
  std::thread::id graph_capture_owner_ ABSL_GUARDED_BY(mu_);
  // Whether the thread that owns the graph capture in progress on this stream
  // exited.
  bool graph_capture_owner_exited_ ABSL_GUARDED_BY(mu_) = false;
  // The error that invalidated the graph capture in progress on this stream.
  absl::Status graph_capture_error_ ABSL_GUARDED_BY(mu_);
  // The global DeviceBufferList creation index when the active graph capture
  // began on this stream.
  uint64_t graph_capture_start_creation_index_ ABSL_GUARDED_BY(mu_) = 0;
  // Unique ID identifying the active capture session on this stream.
  uint64_t graph_capture_id_ ABSL_GUARDED_BY(mu_) = 0;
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

int64_t StreamState::FindRepeatedSequence(size_t new_hash)
    ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
  auto last_deferred_op_it = deferred_ops_.rbegin();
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
    // Initialize curr_it at the end of the queue, and prev_it
    // `repetition_length` from the end.
    auto prev_it = prior_repetition_end_it;  // intentional copy
    auto curr_it = last_deferred_op_it;      // intentional copy

    const int64_t required_matches =
        (kMinRepetitionCount - 1) * repetition_length;
    int64_t matches = 0;
    while (matches < required_matches && prev_it != deferred_ops_.rend()) {
      if (prev_it->deferred_op_hash != curr_it->deferred_op_hash) {
        // Sequence mismatch, the current `repetition_length` is not valid.
        break;
      }
      if (++matches == required_matches) {
        // Repetition found, stop looking.
        break;
      }
      ++prev_it;
      ++curr_it;
    }
    if (matches == required_matches) {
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

absl::Status MarkStreamActive(c10::DeviceIndex device_index,
                              c10::StreamId stream_id,
                              xla::Future<void> future) {
  return GetOrCreateStreamState(device_index, stream_id)
      ->MarkActive(std::move(future));
}

void ReattachStreamCompletionFuture(c10::DeviceIndex device_index,
                                    c10::StreamId stream_id,
                                    xla::Future<void> future) {
  GetOrCreateStreamState(device_index, stream_id)
      ->ReattachCompletionFuture(std::move(future));
}

}  // namespace internal

absl::Status RecordDeferredOpCreated(
    const SharedDeviceBufferList& device_buffer_list) {
  const EagerMode eager_mode = GetEagerMode();
  if (eager_mode == EagerMode::kInternalCompileFxGraph) {
    // In FX trace mode, nothing happens on device, so we don't add anything to
    // any stream.
    return absl::OkStatus();
  }
  return GetStreamFor(device_buffer_list)
      ->RecordDeferredOpCreated(device_buffer_list, eager_mode);
}

absl::Status RecordCompiledExecutionTask(ExecutionTask&& execution_task,
                                         c10::DeviceIndex device_index,
                                         c10::StreamId stream_id,
                                         EagerMode eager_mode) {
  ABSL_CHECK_NE(  // CRASH_OK=Must exit trace before executing
      eager_mode, EagerMode::kInternalCompileFxGraph);
  return GetOrCreateStreamState(device_index, stream_id)
      ->RecordCompiledExecutionTask(std::move(execution_task), eager_mode);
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

absl::StatusOr<DeviceBufferRef> ScheduleHostToDeviceTransfer(
    HostToDeviceTransfer host_to_device_transfer) {
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();
  return GetOrCreateStreamState(device_index, stream_id)
      ->ScheduleHostToDeviceTransfer(std::move(host_to_device_transfer));
}

absl::Status ScheduleDeviceToHostTransfer(
    DeviceToHostTransfer device_to_host_transfer) {
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();
  return GetOrCreateStreamState(device_index, stream_id)
      ->ScheduleDeviceToHostTransfer(std::move(device_to_host_transfer));
}

absl::StatusOr<DeviceToHostTransferSnapshot>
ScheduleDeviceToHostTransferAndRecordSnapshot(
    DeviceToHostTransfer device_to_host_transfer,
    std::vector<SharedDeviceBufferList> must_materialize,
    const MaterializationReason reason, const GraphSplitMode mode) {
  const EagerMode eager_mode = GetEagerMode();
  ABSL_CHECK_NE(  // CRASH_OK=Must exit FX trace before D2H transfer
      eager_mode, EagerMode::kInternalCompileFxGraph)
      << "Must exit FX trace before scheduling D2H transfer. This is a "
         "TorchTPU bug.";
  const auto [device_index, stream_id] = GetCurrentDeviceStreamId();
  return GetOrCreateStreamState(device_index, stream_id)
      ->ScheduleDeviceToHostTransferAndRecordSnapshot(
          device_index, stream_id, std::move(device_to_host_transfer),
          std::move(must_materialize), reason, mode, eager_mode);
}

absl::Status InsertStreamWait(c10::DeviceIndex device_index,
                              c10::StreamId stream_id, EventSnapshot snapshot) {
  const auto eager_mode = GetEagerMode();
  if (eager_mode == EagerMode::kInternalCompileFxGraph) {
    return absl::OkStatus();
  }
  return GetOrCreateStreamState(device_index, stream_id)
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
  snapshots.reserve(device_streams.size() + 1);
  std::vector<SharedDeviceBufferList> rerouted_constants;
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
    // The deferred ops on a stream that another thread captures a graph on
    // belong to the graph, so they must not run; pre-capture constant ops have
    // no stream dependencies and reroute to the default stream instead.
    std::variant<EventSnapshot, std::vector<SharedDeviceBufferList>> result =
        stream_state->RequestEventSnapshotIfNotActivelyCapturedByAnotherThread(
            device_index, stream_id, std::move(stream_must_materialize), reason,
            mode, eager_mode);
    if (auto* snapshot = std::get_if<EventSnapshot>(&result)) {
      snapshots.push_back(std::move(*snapshot));
    } else {
      for (SharedDeviceBufferList& node :
           std::get<std::vector<SharedDeviceBufferList>>(result)) {
        if (node != nullptr && node->is_constant()) {
          rerouted_constants.push_back(std::move(node));
        }
      }
    }
  }
  if (!rerouted_constants.empty()) {
    absl::StatusOr<EventSnapshot> default_snapshot =
        GetOrCreateStreamState(device_index, /*stream_id=*/0)
            ->RequestEventSnapshot(device_index, /*stream_id=*/0,
                                   std::move(rerouted_constants), reason, mode,
                                   eager_mode);
    ABSL_CHECK_OK(default_snapshot);  // CRASH_OK=stream 0 cannot be captured
    snapshots.push_back(*std::move(default_snapshot));
  }
  return snapshots;
}

namespace {

absl::StatusOr<EagerMode> GetEagerModeForEventSnapshot() {
  const EagerMode eager_mode = GetEagerMode();
  TT_RET_CHECK(eager_mode != EagerMode::kInternalCompileFxGraph,
               error::kInvalidArgument)
      << "cannot record EventSnapshot during an FX trace";
  return eager_mode;
}

}  // namespace

absl::StatusOr<EventSnapshot> EventSnapshot::Record(
    c10::DeviceIndex device_index, c10::StreamId stream_id,
    std::vector<SharedDeviceBufferList> must_materialize,
    MaterializationReason reason, GraphSplitMode mode) {
  TT_ASSIGN_OR_RETURN(const EagerMode eager_mode,
                      GetEagerModeForEventSnapshot());
  return GetOrCreateStreamState(device_index, stream_id)
      ->RequestEventSnapshot(device_index, stream_id,
                             std::move(must_materialize), reason, mode,
                             eager_mode);
}

absl::StatusOr<std::optional<EventSnapshot>>
EventSnapshot::RecordIfNotCapturedByAnotherThread(
    c10::DeviceIndex device_index, c10::StreamId stream_id,
    std::vector<SharedDeviceBufferList> must_materialize,
    MaterializationReason reason, GraphSplitMode mode) {
  TT_ASSIGN_OR_RETURN(const EagerMode eager_mode,
                      GetEagerModeForEventSnapshot());
  return GetOrCreateStreamState(device_index, stream_id)
      ->RequestEventSnapshotIfNotCapturedByAnotherThread(
          device_index, stream_id, std::move(must_materialize), reason, mode,
          eager_mode);
}

EventSnapshot::State::State() {
  auto [start_promise, started_future] = xla::MakePromise<void>();
  auto [completion_time_promise, completion_time_future] =
      xla::MakePromise<std::chrono::steady_clock::time_point>();
  auto [ok_callback_promise, ok_callback_future] = xla::MakePromise<void>();

  promises_ = Promises{.start = std::move(start_promise),
                       .completion_time = std::move(completion_time_promise),
                       .ok_callback = std::move(ok_callback_promise)};
  has_promises_ = true;

  started_future_ = std::move(started_future);
  completion_time_future_ = std::move(completion_time_future);
  ok_callback_future_ = std::move(ok_callback_future);

  completion_future_ = TT_ERROR(  // ERROR_COV_INFEASIBLE=prevents invalid
                                  // initialization, unreachable from Python
                           error::kFailedPrecondition)
                       << "cannot await an event that is not started";
}

void EventSnapshot::State::Start(xla::Future<void> future) {
  bool can_start = has_promises_.exchange(false);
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
  TT_RETURN_IF_ERROR(state_->ok_callback_future().Await());
  absl::Status completion_status = state_->completion_future().Await();
  SurfaceReroutedWarnings();
  return completion_status;
}

absl::StatusOr<bool> EventSnapshot::Query() const {
  if (!state_->ok_callback_future().IsReady()) {
    return false;
  }
  TT_RETURN_IF_ERROR(state_->completion_future().Await());
  return true;
}

bool EventSnapshot::operator==(const EventSnapshot& other) const {
  return device_index_ == other.device_index_ &&
         stream_id_ == other.stream_id_ && state_.get() == other.state_.get();
}

void ClearAllStreams() {
  GetStreamStates().Clear();
  ResetStreamIdCounters();
  GlobalCollectivesOrder::Get().Reset();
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

absl::StatusOr<bool> RecordDeferredOpAndDetectRepetition(
    const SharedDeviceBufferList& device_buffer_list,
    const RepeatedOpsBreakPolicy break_policy,
    const std::optional<GraphSplitMode> insert_break_mode) {
  const EagerMode eager_mode = GetEagerMode();
  if (eager_mode == EagerMode::kInternalCompileFxGraph) {
    // In FX trace mode, nothing happens on device, so we don't add anything to
    // any stream and never materialize.
    return false;
  }
  return GetStreamFor(device_buffer_list)
      ->RecordDeferredOpAndDetectRepetition(device_buffer_list, break_policy,
                                            insert_break_mode, eager_mode);
}

absl::Status RecordDeferredOpAndInsertGraphBreak(
    const SharedDeviceBufferList& device_buffer_list,
    const MaterializationReason reason, const GraphSplitMode mode) {
  const EagerMode eager_mode = GetEagerMode();
  ABSL_CHECK_NE(  // CRASH_OK=Must exit FX trace before inserting graph break
      eager_mode, EagerMode::kInternalCompileFxGraph)
      << "Must exit FX trace before inserting graph break. This is a "
         "TorchTPU bug.";
  return GetStreamFor(device_buffer_list)
      ->RecordDeferredOpAndInsertGraphBreak(device_buffer_list, reason, mode,
                                            eager_mode);
}

absl::StatusOr<EventSnapshot> RecordDeferredOpAndRequestSnapshot(
    const SharedDeviceBufferList& device_buffer_list,
    const MaterializationReason reason, const GraphSplitMode mode) {
  const EagerMode eager_mode = GetEagerMode();
  ABSL_CHECK_NE(  // CRASH_OK=Must exit FX trace before requesting snapshot
      eager_mode, EagerMode::kInternalCompileFxGraph)
      << "Must exit FX trace before requesting snapshot. This is a "
         "TorchTPU bug.";
  return GetStreamFor(device_buffer_list)
      ->RecordDeferredOpAndRequestSnapshot(device_buffer_list, reason, mode,
                                           eager_mode);
}

bool ResumeRepeatedOpsGraphBreaks(
    c10::DeviceIndex device_index, c10::StreamId stream_id,
    const std::optional<GraphSplitMode> insert_break_mode) {
  const EagerMode eager_mode = GetEagerMode();
  if (eager_mode == EagerMode::kInternalCompileFxGraph) {
    return false;
  }
  return GetOrCreateStreamState(device_index, stream_id)
      ->ResumeRepeatedOpsGraphBreaks(insert_break_mode, eager_mode);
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

namespace {

absl::StatusOr<EagerMode> GetEagerModeForGraphBreak() {
  const EagerMode eager_mode = GetEagerMode();
  if (eager_mode == EagerMode::kInternalCompileFxGraph) {
    return TT_ERROR(error::kFailedPrecondition)
           << "cannot materialize tensors during an FX trace.\nData-dependent "
              "ops must have graph breaks inserted in the FX graph before "
              "tracing";
  }
  return eager_mode;
}

}  // namespace

absl::Status InsertGraphBreak(
    c10::DeviceIndex device_index, c10::StreamId stream_id,
    std::vector<SharedDeviceBufferList> must_materialize,
    MaterializationReason reason, GraphSplitMode mode) {
  TT_ASSIGN_OR_RETURN(const EagerMode eager_mode, GetEagerModeForGraphBreak());
  return GetOrCreateStreamState(device_index, stream_id)
      ->InsertGraphBreak(std::move(must_materialize), reason, mode, eager_mode);
}

absl::StatusOr<bool> InsertGraphBreakIfNotCapturedByAnotherThread(
    c10::DeviceIndex device_index, c10::StreamId stream_id,
    std::vector<SharedDeviceBufferList> must_materialize,
    MaterializationReason reason, GraphSplitMode mode) {
  TT_ASSIGN_OR_RETURN(const EagerMode eager_mode, GetEagerModeForGraphBreak());
  return GetOrCreateStreamState(device_index, stream_id)
      ->InsertGraphBreakIfNotCapturedByAnotherThread(
          std::move(must_materialize), reason, mode, eager_mode);
}

absl::StatusOr<c10::StreamId> InsertMaterializeGraphBreak(
    c10::DeviceIndex device_index, c10::StreamId stream_id,
    std::vector<SharedDeviceBufferList> must_materialize,
    MaterializationReason reason, GraphSplitMode mode) {
  const EagerMode eager_mode = GetEagerMode();
  if (eager_mode == EagerMode::kInternalCompileFxGraph) {
    TT_RETURN_IF_ERROR(InsertGraphBreak(
        device_index, stream_id, std::move(must_materialize), reason, mode));
    return stream_id;
  }
  TT_ASSIGN_OR_RETURN(
      std::optional<std::vector<SharedDeviceBufferList>> rerouted,
      GetOrCreateStreamState(device_index, stream_id)
          ->TryInsertMaterializeGraphBreak(std::move(must_materialize), reason,
                                           mode, eager_mode));
  if (rerouted.has_value()) {
    TT_RETURN_IF_ERROR(
        GetOrCreateStreamState(device_index, /*stream_id=*/0)
            ->InsertGraphBreak(std::move(*rerouted), reason, mode, eager_mode));
    return c10::StreamId{0};
  }
  return stream_id;
}
bool TryReserveStreamGraphCapture(const c10::DeviceIndex device_index,
                                  const c10::StreamId stream_id) {
  // Like on CUDA, the default stream (stream 0) cannot be captured.
  if (device_index < 0 || device_index >= kMaxTorchDevices || stream_id <= 0) {
    return false;
  }
  return GetOrCreateStreamState(device_index, stream_id)
      ->TryReserveGraphCapture();
}

uint64_t ActivateStreamGraphCapture(const c10::DeviceIndex device_index,
                                    const c10::StreamId stream_id) {
  return GetOrCreateStreamState(device_index, stream_id)
      ->ActivateGraphCapture();
}

void EndStreamGraphCapture(const c10::DeviceIndex device_index,
                           const c10::StreamId stream_id) {
  if (StreamState* const stream_state =
          FindStreamState(device_index, stream_id);
      stream_state != nullptr) {
    stream_state->EndGraphCapture();
  }
}

bool AbortStreamGraphCaptureIfId(const c10::DeviceIndex device_index,
                                 const c10::StreamId stream_id,
                                 const uint64_t capture_id) {
  StreamState* const stream_state = FindStreamState(device_index, stream_id);
  return stream_state != nullptr &&
         stream_state->AbortGraphCaptureIfId(capture_id);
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

bool IsStreamCapturedByCurrentThread(const c10::DeviceIndex device_index,
                                     const c10::StreamId stream_id) {
  if (ABSL_PREDICT_TRUE(
          g_active_graph_captures.load(std::memory_order_acquire) == 0)) {
    return false;
  }
  StreamState* const stream_state = FindStreamState(device_index, stream_id);
  return stream_state != nullptr &&
         stream_state->IsGraphCapturedByCurrentThread();
}

bool IsStreamCapturedByAnotherThread(const c10::DeviceIndex device_index,
                                     const c10::StreamId stream_id) {
  // The default stream cannot be captured.
  if (ABSL_PREDICT_TRUE(
          g_active_graph_captures.load(std::memory_order_acquire) == 0 ||
          stream_id == 0)) {
    return false;
  }
  StreamState* const stream_state = FindStreamState(device_index, stream_id);
  return stream_state != nullptr &&
         stream_state->IsGraphCapturedByAnotherThread();
}

absl::Status StreamCapturedByAnotherThreadError() {
  return TT_ERROR(error::kFailedPrecondition)
         << "cannot run operations on a stream that another thread is "
            "capturing a graph on";
}

void MarkStreamGraphCaptureOwnerExited(const c10::DeviceIndex device_index,
                                       const c10::StreamId stream_id) {
  if (StreamState* const stream_state =
          FindStreamState(device_index, stream_id);
      stream_state != nullptr) {
    stream_state->MarkGraphCaptureOwnerExited();
  }
}

bool HasStreamGraphCaptureOwnerExited(const c10::DeviceIndex device_index,
                                      const c10::StreamId stream_id) {
  StreamState* const stream_state = FindStreamState(device_index, stream_id);
  return stream_state != nullptr && stream_state->HasGraphCaptureOwnerExited();
}

void InvalidateStreamGraphCapture(const c10::DeviceIndex device_index,
                                  const c10::StreamId stream_id,
                                  absl::Status error) {
  if (StreamState* const stream_state =
          FindStreamState(device_index, stream_id);
      stream_state != nullptr) {
    stream_state->InvalidateGraphCapture(std::move(error));
  }
}

void InvalidateStreamGraphCaptureIfId(const c10::DeviceIndex device_index,
                                      const c10::StreamId stream_id,
                                      const uint64_t capture_id,
                                      absl::Status error) {
  if (StreamState* const stream_state =
          FindStreamState(device_index, stream_id);
      stream_state != nullptr) {
    stream_state->InvalidateGraphCaptureIfId(capture_id, std::move(error));
  }
}

absl::Status GetStreamGraphCaptureError(const c10::DeviceIndex device_index,
                                        const c10::StreamId stream_id) {
  StreamState* const stream_state = FindStreamState(device_index, stream_id);
  return stream_state != nullptr ? stream_state->GraphCaptureError()
                                 : absl::OkStatus();
}

std::vector<SharedDeviceBufferList> ExtractCapturedDeferredOps(
    const c10::DeviceIndex device_index, const c10::StreamId stream_id) {
  return GetOrCreateStreamState(device_index, stream_id)->ExtractDeferredOps();
}

std::vector<absl_nonnull std::unique_ptr<Traversal>> ExtractCapturedTraversals(
    const c10::DeviceIndex device_index, const c10::StreamId stream_id,
    absl::Span<const SharedDeviceBufferList> must_materialize) {
  StreamState* const stream_state =
      GetOrCreateStreamState(device_index, stream_id);
  std::vector<SharedDeviceBufferList> must_execute =
      stream_state->ExtractDeferredOps();
  if (must_execute.empty() && must_materialize.empty()) {
    return {};
  }
  return PrepareTraversals(
      std::move(must_execute), must_materialize,
      PrepareTraversalsOptions{
          .graph_split_mode = GraphSplitMode::kFullGraph,
          .core_pinning_mode = stream_state->core_pinning_mode(),
          .skinny_sparse_core_offload_mode = GetSkinnySparseCoreOffloadMode(),
      });
}

absl::Status TensorAccessedByGraphCaptureError() {
  return TT_ERROR(error::kFailedPrecondition)
         << "cannot use a tensor accessed by a graph capture in progress";
}

bool IsDeferredNodeOfAnotherThreadGraphCapture(const DeviceBufferList& node) {
  if (!node.is_deferred()) {
    return false;
  }
  const c10::StreamId stream_id = node.stream_id();
  if (ABSL_PREDICT_TRUE(
          g_active_graph_captures.load(std::memory_order_acquire) == 0 ||
          stream_id == 0)) {
    return false;
  }
  StreamState* const stream_state =
      FindStreamState(node.device_index(), stream_id);
  return stream_state != nullptr &&
         stream_state->IsDeferredNodeOfAnotherThreadGraphCapture(node);
}

void WriteBackMaterializationFutures(
    c10::DeviceIndex device_index, c10::StreamId stream_id,
    std::vector<xla::Future<void>>&& futures,
    std::optional<DeviceBufferRef> last_device_output) {
  GetOrCreateStreamState(device_index, stream_id)
      ->WriteBackMaterializationFutures(std::move(futures),
                                        std::move(last_device_output));
}

}  // namespace torch_tpu
