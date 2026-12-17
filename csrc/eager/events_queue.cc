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
#include "absl/container/flat_hash_set.h"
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
constexpr int kBufferedRepeatedSubsequences = 1;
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
      ABSL_VLOG(3) << "[DeferredOpEvent] Created non-side-effecting event for "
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

// A partitioned sequence of deferred ops, which can be converted to an
// EagerExecution.
struct DeferredOpPartition {
  // The nodes that must be executed, in order.
  std::vector<SharedDeviceBufferList> must_execute;
  // The nodes that must be the materialized outputs of the partition.
  std::vector<SharedDeviceBufferList> must_materialize;
  // Any cross-stream data dependencies that must be executed before the
  // partition.
  std::vector<xla::Future<void>> cross_stream_data_dependencies;
};

// Builds a single partition that executes all live nodes in the given sequence
// of deferred ops.
DeferredOpPartition BuildSinglePartition(
    std::deque<DeferredOpEvent>& deferred_ops,
    std::vector<SharedDeviceBufferList> must_materialize,
    const bool is_capturing_graph) {
  DeferredOpPartition partition;
  partition.must_materialize = std::move(must_materialize);
  while (!deferred_ops.empty()) {
    DeferredOpEvent deferred_op_event = std::move(deferred_ops.front());
    deferred_ops.pop_front();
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
    if (!is_capturing_graph) {
      CollectDeferredOpCrossStreamDeps(
          *deferred_op, *maybe_node, partition.cross_stream_data_dependencies);
    }

    // Populate must_execute and must_materialize (if needed) for this node.
    if (maybe_node->live_data_ptrs() > 0) {
      partition.must_materialize.push_back(maybe_node);
    }
    partition.must_execute.push_back(std::move(maybe_node));
  }
  return partition;
}

// Builds a set of nodes which are referenced by the suffix of a deque of
// deferred ops; these must be materialized so that the suffix can later be
// executed.
//
// This advances the iterator `it` by `num_suffix_ops` positions.
absl::flat_hash_set<const DeviceBufferList*> BuildSuffixMustMaterializeSet(
    std::deque<DeferredOpEvent>::reverse_iterator& it, int64_t num_suffix_ops) {
  absl::flat_hash_set<const DeviceBufferList*> must_materialize_set;
  for (int64_t i = 0; i < num_suffix_ops; ++i) {
    const DeferredOpEvent& event = *it;
    const auto device_buffer_list = event.lock();
    if (!device_buffer_list) {
      ++it;
      continue;
    }
    const auto deferred_op = device_buffer_list->deferred_op();
    if (!deferred_op) {
      ++it;
      continue;
    }
    for (const auto& input : deferred_op->inputs()) {
      if (input.is_constant() || !input.is_deferred()) {
        continue;
      }
      must_materialize_set.insert(input.device_buffer_list().get());
    }
    ++it;
  }
  return must_materialize_set;
}

// Helper struct for building partitions.
struct PartitionBuilder {
  // Creates a new PartitionBuilder.
  //
  // `suffix_must_materialize` is the set of nodes that must be materialized
  // in the partition, because they are referenced by ops in the suffix of the
  // deferred ops queue.
  // `is_capturing_graph` indicates whether the partition is being built while
  // capturing a graph.
  explicit PartitionBuilder(
      absl::flat_hash_set<const DeviceBufferList*> suffix_must_materialize,
      bool is_capturing_graph)
      : must_materialize_set(suffix_must_materialize),
        is_capturing_graph(is_capturing_graph) {}

  // Directs the builder to start building the given empty partition.
  void StartPartition(DeferredOpPartition& empty_partition) {
    partition = &empty_partition;
  }

  // Adds the given event to the current partition.
  // Precondition: StartPartition() has already been called.
  void AddEvent(const DeferredOpEvent& event);

  // Finalizes the current partition.
  // Precondition: StartPartition() has already been called.
  void FinishPartition();

  // The current partition being built.
  // Will be non-null after StartPartition() is called.
  DeferredOpPartition* absl_nullable partition = nullptr;
  // The set of nodes that are referenced by executed nodes in the current
  // partition, but defined in an earlier partition.
  absl::flat_hash_set<const DeviceBufferList*> earlier_partition_set;
  // Nodes that must be materialized because they are referenced by ops in a
  // later partition or in the suffix of the deferred ops queue.
  absl::flat_hash_set<const DeviceBufferList*> must_materialize_set;
  // Whether the partition is being built while capturing a graph.
  // This is used to skip cross-stream dependency collection, which is not
  // used by compiled graphs.
  bool is_capturing_graph = false;
};

void PartitionBuilder::AddEvent(const DeferredOpEvent& event) {
  const auto device_buffer_list = event.lock();
  if (!device_buffer_list) {
    return;
  }
  // We don't necessarily need to materialize nodes that are created and used
  // within the same partition; only those that cross partition boundaries.
  earlier_partition_set.erase(device_buffer_list.get());

  // Skip nodes that have no deferred op as they can't be executed.
  const auto deferred_op = device_buffer_list->deferred_op();
  if (!deferred_op) {
    must_materialize_set.erase(device_buffer_list.get());
    return;
  }

  // Add all live, deferred nodes to must_execute, and sometimes to
  // must_materialize.
  // NOTE: we build must_execute in **reverse order** to avoid iterating twice.
  // It will be reversed in FinishPartition().
  if (must_materialize_set.erase(device_buffer_list.get()) ||
      device_buffer_list->live_data_ptrs() > 0) {
    // All live nodes must be materialized. Nodes that are used across a
    // partition boundary must also be materialized, even if they are not live.
    partition->must_materialize.push_back(device_buffer_list);
  }
  partition->must_execute.push_back(device_buffer_list);

  if (!is_capturing_graph) {
    CollectDeferredOpCrossStreamDeps(*deferred_op, *device_buffer_list,
                                     partition->cross_stream_data_dependencies);
  }

  // If this op references a deferred, non-constant node in a previous
  // partition, then that node must be materialized when we see it.
  for (const auto& input : deferred_op->inputs()) {
    if (input.is_constant() || !input.is_deferred()) {
      continue;
    }
    earlier_partition_set.insert(input.device_buffer_list().get());
  }
}

void PartitionBuilder::FinishPartition() {
  // Because we build must_execute and must_materialize in reverse order, we
  // reverse them here to get the correct order.
  std::reverse(partition->must_execute.begin(), partition->must_execute.end());
  std::reverse(partition->must_materialize.begin(),
               partition->must_materialize.end());
  // Since we've finished the partition, all nodes in earlier_partition_set
  // must be materialized when we see them.
  for (const auto& input : earlier_partition_set) {
    must_materialize_set.insert(input);
  }
  earlier_partition_set.clear();
}

void BuildPartition(PartitionBuilder& builder, DeferredOpPartition& partition,
                    const int64_t partition_size,
                    std::deque<DeferredOpEvent>::reverse_iterator& it) {
  builder.StartPartition(partition);
  for (int64_t i = 0; i < partition_size; ++i) {
    const DeferredOpEvent& event = *it;
    builder.AddEvent(event);
    ++it;
  }
  builder.FinishPartition();
}

// Partitions the given deque of deferred ops based on the number of events per
// partition specified in `events_per_partition`.
//
// The total number of events in `events_per_partition` must be less than or
// equal to the size of `deferred_ops`. If it is less, then the remaining
// deferred ops are kept in the `deferred_ops` deque as a suffix.
std::vector<DeferredOpPartition> PartitionDeferredOps(
    std::deque<DeferredOpEvent>& deferred_ops,
    absl::Span<const int64_t> events_per_partition,
    const bool is_capturing_graph) {
  if (events_per_partition.empty()) {
    return {};
  }
  if (events_per_partition.size() == 1 &&
      events_per_partition[0] == deferred_ops.size()) {
    return {BuildSinglePartition(deferred_ops, /*must_materialize=*/{},
                                 is_capturing_graph)};
  }

  // We need to iterate in reverse order to identify cross-partition references.
  auto it = deferred_ops.rbegin();

  // Determine the length of the suffix, and ensure that all of its references
  // are included in the must_materialize set.
  int64_t total_events = 0;
  for (int64_t n : events_per_partition) {
    total_events += n;
  }
  absl::flat_hash_set<const DeviceBufferList*> must_materialize_set =
      BuildSuffixMustMaterializeSet(it, deferred_ops.size() - total_events);

  // Build each partition in reverse order.
  std::vector<DeferredOpPartition> partitions(events_per_partition.size());
  PartitionBuilder builder(std::move(must_materialize_set), is_capturing_graph);
  for (int64_t partition = events_per_partition.size() - 1; partition >= 0;
       --partition) {
    BuildPartition(builder, partitions[partition],
                   events_per_partition[partition], it);
  }
  ABSL_CHECK_EQ(it, deferred_ops.rend());  // CRASH_OK=invariant

  // Remove the partitioned events from the front of the deque.
  for (int64_t i = 0; i < total_events; ++i) {
    deferred_ops.pop_front();
  }
  return partitions;
}

// The result of checking whether one or more newly-added deferred ops
// continue a previously-detected repeated sequence.
enum class CheckLastRepeatedSequenceResult {
  // The new deferred ops continue the existing sequence; we don't need to
  // scan for a new sequence.
  kContinueWaiting,
  // The new deferred ops break the previously-identified sequence. We must
  // scan for a new sequence.
  kPatternBreak,
};

// The state of the repeated ops heuristic.
//
// If there is no currently-tracked repeated sequence, then this state is
// entirely zeroes with an empty repetition_hashes.
//
// If there is a currently-tracked repeated sequence, then we have:
//   - prefix_length: the number of deferred ops before the first repeatition
//     begins. This may be 0 if deferred_ops_ starts with the first repetition.
//   - repetition_hashes: the hashes of the ops in the repeated sequence.
//   - full_repetitions: the number of full repetitions of the sequence in
//     the deferred ops queue.
//   - suffix_length: the number of deferred ops after the last full
//     repetition.
struct RepeatedOpsState {
  // Restarts the repeated ops state, but does not clear the underlying
  // repetition_hashes.
  void Restart() {
    prefix_length = 0;
    suffix_length = 0;
    full_repetitions = 0;
  }

  // Resets the state to the default, forgetting any previously-tracked
  // sequence.
  void Clear() {
    Restart();
    repetition_hashes.clear();
  }

  // Returns the partition sizes that can now be executed, and updates the
  // internal state to reflect the number of full repetitions remaining.
  // Leaves at least `buffered_repetitions` full repetitions in the queue; if
  // this is `0` then all full repetitions are returned, along with any prefix
  // before the first repetition.
  Indices GetPartitionSizes(int64_t buffered_repetitions) {
    if (repetition_hashes.empty()) {
      return {};
    }
    Indices partition_sizes;

    // Include the prefix, if any.
    if (prefix_length > 0) {
      partition_sizes.push_back(prefix_length);
      prefix_length = 0;
    }

    // Include any repetitions in excess of the required buffered repetitions.
    if (full_repetitions > buffered_repetitions) {
      for (int64_t i = 0; i < full_repetitions - buffered_repetitions; ++i) {
        partition_sizes.push_back(repetition_hashes.size());
      }
      full_repetitions = buffered_repetitions;
    }
    return partition_sizes;
  }

  // Updates the state of prefix_length, full_repetitions, and suffix_length
  // based on the number of new deferred ops added to the queue.
  //
  // If the deferred ops continue the existing sequence, returns
  // kContinueWaiting, and the suffix_length represents the partial start of
  // repetition_hashes still being built.
  //
  // If the deferred ops break the existing sequence, returns kPatternBreak.
  CheckLastRepeatedSequenceResult CheckLastRepeatedSequence(
      const std::deque<DeferredOpEvent>& deferred_ops);

  // Scans the deferred ops queue for a trailing repeated sequence of at least
  // kMinRepetitionCount repetitions of at least kMinRepeatedSubsequenceLength
  // ops.
  //
  // Returns true if such a repeated sequence is found, false otherwise.
  bool Scan(const std::deque<DeferredOpEvent>& deferred_ops);

  // Helper for Scan().
  // Scans the deferred ops and looks for a trailing repeated sequence of
  // length `repetition_length` and at least kMinRepetitionCount repetitions.
  // prior_repetition_end_it must point to an op that is `repetition_length`
  // from the end of the deferred ops queue.
  bool ScanStep(const std::deque<DeferredOpEvent>& deferred_ops,
                const std::deque<DeferredOpEvent>::const_reverse_iterator&
                    prior_repetition_end_it,
                int64_t repetition_length);

  // The length of the non-repeated prefix of the deferred ops queue before
  // the first repetition begins. 0 if no repeated sequence is tracked.
  int64_t prefix_length = 0;
  // The hashes of the ops in the repeated sequence. Empty if no repeated
  // sequence is tracked.
  std::vector<size_t> repetition_hashes;
  // The number of full repetitions of the sequence in the deferred ops queue.
  // 0 if no repeated sequence is tracked.
  int64_t full_repetitions = 0;
  // The number of deferred ops after the last full repetition. 0 if no
  // repeated sequence is tracked.
  int64_t suffix_length = 0;
};

CheckLastRepeatedSequenceResult RepeatedOpsState::CheckLastRepeatedSequence(
    const std::deque<DeferredOpEvent>& deferred_ops) {
  if (repetition_hashes.empty()) {
    // Nothing to check. Force a re-scan.
    return CheckLastRepeatedSequenceResult::kPatternBreak;
  }
  const int64_t already_checked = prefix_length +
                                  full_repetitions * repetition_hashes.size() +
                                  suffix_length;
  ABSL_CHECK_LE(already_checked, deferred_ops.size());  // CRASH_OK=invariant
  const int64_t num_new_ops = deferred_ops.size() - already_checked;
  if (num_new_ops == 0) {
    return CheckLastRepeatedSequenceResult::kContinueWaiting;
  }
  // Move curr_it to the start of the unchecked tail of the queue.
  auto curr_it = deferred_ops.rbegin();
  for (int64_t i = 0; i < num_new_ops - 1; ++i) {
    ++curr_it;
  }
  ABSL_CHECK_LT(suffix_length, repetition_hashes.size());  // CRASH_OK=invariant
  for (int64_t i = 0; i < num_new_ops; ++i) {
    if (curr_it->deferred_op_hash != repetition_hashes[suffix_length]) {
      return CheckLastRepeatedSequenceResult::kPatternBreak;
    }
    if (++suffix_length == repetition_hashes.size()) {
      full_repetitions++;
      suffix_length = 0;
    }
    if (curr_it != deferred_ops.rbegin()) {
      --curr_it;
    }
  }
  return CheckLastRepeatedSequenceResult::kContinueWaiting;
}

bool RepeatedOpsState::ScanStep(
    const std::deque<DeferredOpEvent>& deferred_ops,
    const std::deque<DeferredOpEvent>::const_reverse_iterator&
        prior_repetition_end_it,
    const int64_t repetition_length) {
  auto curr_it = deferred_ops.rbegin();
  const size_t new_hash = curr_it->deferred_op_hash;

  // Filter to points where we pushed the same hash value as new_hash.
  if (prior_repetition_end_it->deferred_op_hash != new_hash) {
    return false;
  }
  // curr_it is at the end of the queue, and prev_it is `repetition_length`
  // from the end.
  auto prev_it = prior_repetition_end_it;  // intentional copy

  const int64_t required_matches =
      (kMinRepetitionCount - 1) * repetition_length;
  int64_t matches = 0;
  while (prev_it != deferred_ops.rend()) {
    if (prev_it->deferred_op_hash != curr_it->deferred_op_hash ||
        curr_it->deferred_op_hash == 0) {
      break;
    }
    ++matches;
    ++prev_it;
    ++curr_it;
  }
  if (matches < required_matches) {
    return false;
  }

  // Successfully found a repeated sequence of length `repetition_length` with
  // the minimum number of repetitions.
  // Update the state to reflect the number of full repetitions and the length
  // of the prefix and suffix.
  full_repetitions = (matches / repetition_length) + 1;
  prefix_length = deferred_ops.size() - repetition_length * full_repetitions;
  repetition_hashes.clear();
  repetition_hashes.resize(repetition_length);
  curr_it = deferred_ops.rbegin();
  for (int64_t i = repetition_length - 1; i >= 0; --i) {
    repetition_hashes[i] = curr_it->deferred_op_hash;
    ++curr_it;
  }
  suffix_length = 0;
  return true;
}

bool RepeatedOpsState::Scan(const std::deque<DeferredOpEvent>& deferred_ops) {
  auto last_deferred_op_it = deferred_ops.rbegin();
  if (last_deferred_op_it == deferred_ops.rend()) {
    // The queue is empty, nothing to detect.
    return false;
  }
  if (last_deferred_op_it->deferred_op_hash == 0) {
    // A hash of 0 indicates that repeated ops are not being detected.
    return false;
  }
  // Initialize our iterator to be kMinRepeatedSubsequenceLength ops from the
  // end of the queue.
  auto prior_repetition_end_it = deferred_ops.rbegin();
  int64_t repetition_length = 0;
  while (prior_repetition_end_it != deferred_ops.rend() &&
         repetition_length < kMinRepeatedSubsequenceLength) {
    ++repetition_length;
    ++prior_repetition_end_it;
  }

  // Incrementally increase the sequence length until we find 2 loops at the
  // end of the deferred ops queue, or we exceed the maximum sequence length.
  while (prior_repetition_end_it != deferred_ops.rend() &&
         repetition_length <= kMaxRepeatedSubsequenceLength) {
    if (ScanStep(deferred_ops, prior_repetition_end_it, repetition_length)) {
      // Found a repeated sequence of length `repetition_length`.
      return true;
    } else {
      // No repeated sequence of length `repetition_length` was found.
      // Increment the length and try again.
      ++repetition_length;
      ++prior_repetition_end_it;
    }
  }
  // No repeated sequence found.
  return false;
}

// Device-side execution may be blocked by either:
//   - Explicit user-inserted waits (Stream.wait_event or Event.wait(stream))
//   - Implied data dependencies on ops on other streams, including
//     distributed collectives.
using CrossStreamDataDependency = xla::Future<void>;
using WorkQueueItem =
    std::variant<EagerExecution, CompiledExecution, SnapshotRequest,
                 CrossStreamWait, CrossStreamDataDependency>;

class StreamState {
 public:
  // Clears all tracked DeviceBufferLists from the events queue, and resets the
  // repeated ops heuristic state.
  void Clear() {
    absl::MutexLock lock(mu_);
    repeated_ops_graph_breaks_suspended_ = false;
    repeated_ops_state_.Clear();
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
    materializing_ = false;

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
    if (is_capturing_graph_) {
      ABSL_LOG(WARNING)
          << "clearing the state of a stream that a graph capture "
             "is in progress on, which ends the capture";
      SetCapturingGraphLocked(false);
    }
  }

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

  // Pulls any deferred ops from the front of the deferred ops queue that are
  // part of a repeated sequence and pushes them to the work queue.
  //
  // Returns true if any new work was pushed to the work queue; false otherwise.
  bool PushDetectedRepeatedOpsLocked(const EagerMode eager_mode,
                                     const GraphSplitMode graph_split_mode)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    if (repeated_ops_graph_breaks_suspended_) {
      // Don't push new work if we're suspended.
      return false;
    }

    const CheckLastRepeatedSequenceResult check_result =
        repeated_ops_state_.CheckLastRepeatedSequence(deferred_ops_);
    bool pushed = false;

    if (check_result == CheckLastRepeatedSequenceResult::kContinueWaiting) {
      // If we're tracking a repeated sequence, then we leave 1 full repetition
      // in the deferred ops queue. This allows short-lived intermediate tensors
      // to be dropped; we are "buffering" one repetition.
      Indices split_indices =
          repeated_ops_state_.GetPartitionSizes(kBufferedRepeatedSubsequences);
      for (auto& partition : PartitionDeferredOps(deferred_ops_, split_indices,
                                                  is_capturing_graph_)) {
        pushed |= PushEagerExecutionLocked(
            partition, MaterializationReason::kRepeatedOpDetection,
            graph_split_mode, eager_mode);
      }
      return pushed;
    }

    // When the pattern of the last repetition breaks, we push all of the
    // detected repetitions.
    Indices split_indices = repeated_ops_state_.GetPartitionSizes(0);
    for (auto& partition : PartitionDeferredOps(deferred_ops_, split_indices,
                                                is_capturing_graph_)) {
      pushed |= PushEagerExecutionLocked(
          partition, MaterializationReason::kRepeatedOpDetection,
          graph_split_mode, eager_mode);
    }
    split_indices.clear();
    repeated_ops_state_.Clear();

    // Re-scan the suffix of the deferred ops queue to see if we have a new
    // repeated sequence.
    if (!repeated_ops_state_.Scan(deferred_ops_)) {
      return pushed;
    }

    // We have a new repeated sequence, retain the buffered repetition and
    // push the rest (along with any prefix).
    split_indices =
        repeated_ops_state_.GetPartitionSizes(kBufferedRepeatedSubsequences);
    for (auto& partition : PartitionDeferredOps(deferred_ops_, split_indices,
                                                is_capturing_graph_)) {
      pushed |= PushEagerExecutionLocked(
          partition, MaterializationReason::kRepeatedOpDetection,
          graph_split_mode, eager_mode);
    }
    return pushed;
  }

  bool RecordDeferredOpAndDetectRepetition(
      const SharedDeviceBufferList& device_buffer_list,
      const EagerMode eager_mode, const GraphSplitMode graph_split_mode,
      const SuspendRepeatedOpGraphBreaks suspend) {
    auto maybe_event = DeferredOpEvent::FromDeferredOp(device_buffer_list,
                                                       /*compute_hash=*/true);
    if (!maybe_event.has_value()) {
      return false;
    }
    auto& event = *maybe_event;

    absl::MutexLock lock(mu_);
    if (suspend == SuspendRepeatedOpGraphBreaks::kSuspend) {
      repeated_ops_graph_breaks_suspended_ = true;
    }

    RecordCollectiveDataDependencyLocked(event, eager_mode);
    deferred_ops_.push_back(std::move(event));
    if (is_capturing_graph_) {
      return false;
    }
    return PushDetectedRepeatedOpsLocked(eager_mode, graph_split_mode);
  }

  bool ResumeRepeatedOpsGraphBreaks(const EagerMode eager_mode,
                                    const GraphSplitMode graph_split_mode) {
    absl::MutexLock lock(mu_);
    repeated_ops_graph_breaks_suspended_ = false;
    return PushDetectedRepeatedOpsLocked(eager_mode, graph_split_mode);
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
    repeated_ops_state_.Clear();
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

  void ResetRepeatedOpsHeuristicState() {
    absl::MutexLock lock(mu_);
    repeated_ops_state_.Clear();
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
    xla::Future<void> transfer_future = transfer.RunAfter(transfer_blocks);
    {
      absl::MutexLock lock(mu_);
      futures_.push_back(std::move(transfer_future));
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
    // Don't clear any events from deferred_ops_; we need to maintain
    // consistency between the repeated ops state and the deferred ops queue.
    return std::any_of(deferred_ops_.begin(), deferred_ops_.end(),
                       [](const DeferredOpEvent& event) {
                         return event.side_effects ||
                                !event.no_side_effects.expired();
                       });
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

  // Pushes the given partitioned ops to the work queue if it has any work to
  // do. Returns true if the partitioned ops were pushed to the work queue,
  // false otherwise.
  bool PushEagerExecutionLocked(DeferredOpPartition& partitioned_ops,
                                MaterializationReason reason,
                                GraphSplitMode mode, EagerMode eager_mode)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    if (partitioned_ops.must_execute.empty() &&
        partitioned_ops.must_materialize.empty()) {
      return false;
    }

    const GraphSplitMode effective_mode =
        is_capturing_graph_ ? GraphSplitMode::kFullGraph : mode;
    EnqueueCrossStreamDependenciesLocked(
        partitioned_ops.cross_stream_data_dependencies);
    work_queue_.push_back(EagerExecution{
        std::move(partitioned_ops.must_execute),
        std::move(partitioned_ops.must_materialize),
        core_pinning_mode_.load(std::memory_order_acquire),
        MaterializationSettings(reason, effective_mode, eager_mode)});
    return true;
  }

  void InsertGraphBreakLocked(
      std::vector<SharedDeviceBufferList> must_materialize,
      MaterializationReason reason, GraphSplitMode mode, EagerMode eager_mode,
      std::optional<PendingCompiledExecution> execution_task)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    DeferredOpPartition full_partition = BuildSinglePartition(
        deferred_ops_, std::move(must_materialize), is_capturing_graph_);
    PushEagerExecutionLocked(full_partition, reason, mode, eager_mode);
    repeated_ops_graph_breaks_suspended_ = false;
    if (repeated_ops_state_.suffix_length > 0) {
      // Inserting a graph break in the middle of a repeated pattern forces a
      // pattern reset.
      repeated_ops_state_.Clear();
    }
    if (execution_task.has_value()) {
      std::vector<xla::Future<void>> cross_stream_data_dependencies;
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
    xla::Future<void> ready_future = buffer_or.value()->GetReadyFuture();

    if (buffer->IsDeleted()) {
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
    auto* cross_stream_wait = std::get_if<CrossStreamWait>(&work_item);
    ABSL_CHECK(cross_stream_wait != nullptr)  // CRASH_OK=graph capture never
                                              // enqueues
                                              // CrossStreamDataDependency
        << "unexpected CrossStreamDataDependency in captured work queue";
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

  RepeatedOpsState repeated_ops_state_ ABSL_GUARDED_BY(mu_);

  // Whether graph breaks requested by the repeated ops heuristic are suspended.
  bool repeated_ops_graph_breaks_suspended_ ABSL_GUARDED_BY(mu_) = false;

  std::atomic<CorePinningMode> core_pinning_mode_ = CorePinningMode::kUnpinned;

  bool is_capturing_graph_ ABSL_GUARDED_BY(mu_) = false;
};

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
      << "cannot record EventSnapshot during an FX trace";
  return GetOrCreateStreamState(device_index, stream_id)
      ->RequestEventSnapshot(device_index, stream_id,
                             std::move(must_materialize), reason, mode,
                             eager_mode);
}

absl::StatusOr<EventSnapshot> EventSnapshot::RecordForGraphCapture(
    const c10::DeviceIndex device_index, const c10::StreamId stream_id,
    const uint64_t graph_capture_id) {
  const EagerMode eager_mode = GetEagerMode();
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=RecordForGraphCapture is not yet wired
                 // to Python
      eager_mode != EagerMode::kInternalCompileFxGraph, error::kInvalidArgument)
      << "cannot record EventSnapshot during an FX trace";
  StreamState* const stream_state = FindStreamState(device_index, stream_id);
  std::optional<EventSnapshot> snapshot =
      stream_state != nullptr
          ? stream_state->RequestGraphCaptureEventSnapshot(
                device_index, stream_id, graph_capture_id, eager_mode)
          : std::nullopt;
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=RecordForGraphCapture is not yet wired
                 // to Python
      snapshot.has_value(), error::kFailedPrecondition)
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
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=RecordForGraphCapture is not yet
                      // wired to Python
               error::kFailedPrecondition)
           << "cannot synchronize an event recorded during graph capture";
  }
  TT_RETURN_IF_ERROR(state_->ok_callback_future().Await());
  absl::Status completion_status = state_->completion_future().Await();
  SurfaceReroutedWarnings();
  return completion_status;
}

absl::StatusOr<bool> EventSnapshot::Query() const {
  if (is_graph_captured()) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=RecordForGraphCapture is not yet
                      // wired to Python
               error::kFailedPrecondition)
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

bool RecordDeferredOpAndDetectRepetition(
    const SharedDeviceBufferList& device_buffer_list,
    GraphSplitMode graph_split_mode, SuspendRepeatedOpGraphBreaks suspend) {
  const EagerMode eager_mode = GetEagerMode();
  if (eager_mode == EagerMode::kInternalCompileFxGraph) {
    // In FX trace mode, nothing happens on device, so we don't add anything to
    // any stream and never materialize.
    return false;
  }
  return GetStreamFor(device_buffer_list)
      ->RecordDeferredOpAndDetectRepetition(device_buffer_list, eager_mode,
                                            graph_split_mode, suspend);
}

bool ResumeRepeatedOpsGraphBreaks(c10::DeviceIndex device_index,
                                  c10::StreamId stream_id,
                                  GraphSplitMode graph_split_mode) {
  const EagerMode eager_mode = GetEagerMode();
  return GetOrCreateStreamState(device_index, stream_id)
      ->ResumeRepeatedOpsGraphBreaks(eager_mode, graph_split_mode);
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
