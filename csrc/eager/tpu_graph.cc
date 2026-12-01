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

#include "csrc/eager/tpu_graph.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/attributes.h"
#include "absl/base/no_destructor.h"
#include "absl/base/nullability.h"
#include "absl/base/thread_annotations.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "c10/core/Stream.h"
#include "csrc/common/macro_utils.h"
#include "csrc/common/shape.h"
#include "mlir/IR/MLIRContext.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#if TT_TORCH_VERSION_GE(2, 12)
#include "ATen/core/GraphImplInterface.h"
#endif
#include "ATen/core/TensorBody.h"
#include "c10/core/Allocator.h"
#include "c10/core/AutogradState.h"
#include "c10/core/Device.h"
#include "c10/core/DeviceGuard.h"
#include "c10/core/Storage.h"
#include "c10/core/impl/COW.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/compilation.h"
#include "csrc/common/compilation_spec.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/layout_utils.h"
#include "csrc/common/utils.h"
#include "csrc/common/warnings.h"
#include "csrc/eager/current_stream.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/device_buffer_utils.h"
#include "csrc/eager/device_gen_impl.h"
#include "csrc/eager/eager_mode.h"
#include "csrc/eager/events_queue.h"
#include "csrc/eager/execution_task.h"
#include "csrc/eager/graph_capture_state.h"
#include "csrc/eager/host_allocator.h"
#include "csrc/eager/materialize.h"
#include "csrc/eager/split_traversal.h"
#include "csrc/eager/structured_log_buffer.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/eager/traversal.h"
#include "csrc/eager/traversal_utils.h"
#include "csrc/ops/stride/stride_helper.h"
#include "csrc/pjrt/pjrt_execute.h"
#include "csrc/pjrt/pjrt_execution_graph.h"
#include "csrc/pjrt/pjrt_transfer.h"
#include "torch/headeronly/core/DeviceType.h"
#include "xla/future.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/shape.h"
#include "xla/xla_data.pb.h"

namespace torch_tpu {

#if TT_TORCH_VERSION_GE(2, 12)  // See tpu_graph.h.

struct CapturedQueueState {
  c10::StreamId stream_id = 0;
  uint64_t stream_capture_id = 0;
  CorePinningMode core_pinning_mode = CorePinningMode::kUnpinned;
  uint64_t latest_step = 0;
  std::vector<uint64_t> clock;
};

struct CapturedSyncEventInfo {
  uint32_t recorded_queue_id = 0;
  std::vector<uint64_t> clock_snapshot;
};

struct PrecompiledCaptureSegment {
  SharedLoadedExecutableWithMetadata executable;
  std::vector<DeviceBufferRef> arguments;
  std::vector<DeviceBufferRef> outputs;
  std::string task_name;
  uint32_t queue_id = 0;
  uint64_t step = 0;
  std::vector<uint64_t> clock;
};

struct EagerCaptureSegment {
  std::vector<SharedDeviceBufferList> deferred_ops;
  uint32_t queue_id = 0;
  uint64_t step = 0;
  std::vector<uint64_t> clock;
};

struct HostCopyCaptureSegment {
  DeviceBufferRef placeholder;
  uint32_t queue_id = 0;
  uint64_t step = 0;
  std::vector<uint64_t> clock;
};

struct RecordEventCaptureSegment {
  uint32_t raw_event_id = 0;
  uint32_t queue_id = 0;
};

struct WaitEventCaptureSegment {
  uint32_t raw_event_id = 0;
  uint32_t queue_id = 0;
};

using CaptureSegment =
    std::variant<EagerCaptureSegment, PrecompiledCaptureSegment,
                 HostCopyCaptureSegment, RecordEventCaptureSegment,
                 WaitEventCaptureSegment>;

struct GraphCaptureSession {
  // The root stream on which `capture_begin()` started.
  DeviceStreamId stream;
  // Tracks the tensor storages that the capture reads and writes.
  absl_nonnull std::shared_ptr<GraphCaptureStorageState> storage;
  // Enrolled streams in queue order (`queues[0]` is `stream`).
  std::vector<CapturedQueueState> queues;
  absl::flat_hash_map<c10::StreamId, uint32_t> stream_to_queue;
  // Symbolic synchronization events recorded during capture.
  std::vector<CapturedSyncEventInfo> sync_events;
  // Topological sequence of segments recorded across all enrolled streams.
  std::vector<CaptureSegment> segments;
  // Whether autograd multithreading was enabled on the owner thread before
  // the capture disabled it.
  bool autograd_multithreading_was_enabled = true;
  // Whether the owner thread exited (or finished thread-local teardown) during
  // capture.
  std::atomic<bool> owner_exited{false};
  // Protected by OrphanedGraphCaptures::mu_.
  bool is_orphaned = false;
  bool counted_as_endable_orphan = false;
};

namespace {

void EnsureClockSize(std::vector<uint64_t>& clock, const size_t num_queues) {
  if (clock.size() < num_queues) {
    clock.resize(num_queues, 0);
  }
}

void FlushEnrolledQueueDeferredOps(GraphCaptureSession& session,
                                   const uint32_t queue_id) {
  std::vector<SharedDeviceBufferList> deferred_ops = ExtractCapturedDeferredOps(
      session.stream.device_index, session.queues[queue_id].stream_id);
  if (deferred_ops.empty()) {
    return;
  }
  CapturedQueueState& q = session.queues[queue_id];
  ++q.latest_step;
  EnsureClockSize(q.clock, session.queues.size());
  q.clock[queue_id] = q.latest_step;
  session.segments.push_back(EagerCaptureSegment{
      .deferred_ops = std::move(deferred_ops),
      .queue_id = queue_id,
      .step = q.latest_step,
      .clock = q.clock,
  });
}

// Holds the graph capture that the current thread owns, if any, which the graph
// that began the capture shares. Records that the owner thread exited if it
// exits during capture, so that any thread can then end the capture.
class CurrentThreadGraphCapture {
 public:
  CurrentThreadGraphCapture() = default;
  ~CurrentThreadGraphCapture();

  CurrentThreadGraphCapture(const CurrentThreadGraphCapture&) = delete;
  CurrentThreadGraphCapture& operator=(const CurrentThreadGraphCapture&) =
      delete;

  const std::shared_ptr<GraphCaptureSession>& session() const {
    return session_;
  }
  void set_session(std::shared_ptr<GraphCaptureSession> session) {
    session_ = std::move(session);
  }

 private:
  std::shared_ptr<GraphCaptureSession> session_;
};

// Unlike the destructors of static variables, the destructors of thread_local
// variables run when their thread exits (go/cpp-style#thread_local,
// b/172012313).
thread_local  // CPP_THREAD_LOCAL_OK=ownership stays on the capturing thread
    CurrentThreadGraphCapture
        current_thread_capture;  // NOLINT(google3-runtime-global-variables)

// Clears per-thread capture TLS on the owner thread of `session`.
void ClearCurrentThreadGraphCaptureState(const GraphCaptureSession& session) {
  if (current_thread_capture.session().get() == &session) {
    DiscardCurrentThreadGraphCaptureGenerators();
    ClearCurrentThreadGraphCaptureStream();
    c10::AutogradState::get_tls_state().set_multithreading_enabled(
        session.autograd_multithreading_was_enabled);
    current_thread_capture.set_session(nullptr);
  }
}

// Ends the graph capture of `session` on all its enrolled streams, and makes
// the current thread leave capture mode if it owns the capture. The tensor
// storage tracking of the capture must have ended.
void EndGraphCapture(const GraphCaptureSession& session) {
  for (const CapturedQueueState& q : session.queues) {
    EndStreamGraphCapture(session.stream.device_index, q.stream_id);
  }
  ClearCurrentThreadGraphCaptureState(session);
}

// Ends the graph capture of `session` without keeping the captured operations,
// and restores the tensor storages that existed before capture. Must run on the
// owner thread of the capture, or after the owner thread exited, so that no
// other thread uses the storages of the capture concurrently.
void AbortGraphCapture(std::shared_ptr<GraphCaptureSession> session) {
  const c10::DeviceGuard device_guard(
      c10::Device(c10::DeviceType::PrivateUse1, session->stream.device_index));
  const CapturedGraphStorages captured =
      EndGraphCaptureStorageTracking(*session->storage);
  session->segments.clear();
  // Poison created deferred storages directly under slot locks (without GIL or
  // deferred ops) while stream capture is still active, so a concurrent
  // capturing thread cannot observe an un-poisoned deferred buffer in the gap.
  // The callers either cannot raise or raise a more relevant error.
  ClearCapturedDeferredStorages(captured, StorageClearMode::kAborted)
      .IgnoreError();  // IGNORE_ERROR_OK=see above
  // Drop captured ops and end stream capture across enrolled streams only if
  // `session` still owns each stream's capture (ClearAllStreams() may have
  // reset it earlier).
  for (const CapturedQueueState& q : session->queues) {
    AbortStreamGraphCaptureIfId(session->stream.device_index, q.stream_id,
                                q.stream_capture_id);
  }
  ClearCurrentThreadGraphCaptureState(*session);
}

void EndOrphanedGraphCaptures();

// Per-thread reentrancy guard so calls triggered inside AbortGraphCapture()
// never re-enter EndEndable() or EndSessionIfOrphaned() and self-deadlock on
// `abort_mu_`.
ABSL_CONST_INIT thread_local  // CPP_THREAD_LOCAL_OK=per-thread reentrancy guard
    bool ending_orphans_on_current_thread = false;

// The graph captures whose graph was destroyed or reset during capture by a
// thread that could not end them.
class OrphanedGraphCaptures {
 public:
  // Adds `session` so an eligible thread can end it via EndEndable() or
  // EndSessionIfOrphaned(). Only sessions whose owner already exited make
  // HasOrphanedGraphCaptures() true.
  void Add(std::shared_ptr<GraphCaptureSession> session)
      ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    session->is_orphaned = true;
    if (session->owner_exited.load(std::memory_order_acquire)) {
      session->counted_as_endable_orphan = true;
      AddOrphanedGraphCapture(&EndOrphanedGraphCaptures);
    }
    sessions_.push_back(std::move(session));
  }

  // Records that `session`'s owner thread exited, advancing the endable-orphan
  // counter if `session` is already orphaned.
  void MarkOwnerExited(GraphCaptureSession& session) ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    session.owner_exited.store(true, std::memory_order_release);
    if (session.is_orphaned && !session.counted_as_endable_orphan) {
      session.counted_as_endable_orphan = true;
      AddOrphanedGraphCapture(&EndOrphanedGraphCaptures);
    }
  }

  // Ends all orphaned captures that the current thread can end, keeping their
  // orphaned count non-zero until AbortGraphCapture() completes and serializing
  // cleanup under `abort_mu_` so concurrent threads wait for storage
  // restoration before accessing the stream or storages.
  void EndEndable() ABSL_LOCKS_EXCLUDED(mu_, abort_mu_) {
    absl::MutexLock abort_lock(abort_mu_);
    while (true) {
      size_t endable_count = 0;
      std::vector<std::shared_ptr<GraphCaptureSession>> endable =
          TakeEndable(endable_count);
      if (endable.empty()) {
        return;
      }
      absl::Cleanup remove_counts = [endable_count] {
        for (size_t i = 0; i < endable_count; ++i) {
          RemoveOrphanedGraphCapture();
        }
      };
      for (std::shared_ptr<GraphCaptureSession>& session : endable) {
        AbortGraphCapture(std::move(session));
      }
    }
  }

  // Ends `session` if it was orphaned in `sessions_`, used when the live owner
  // thread starts a new capture while `HasOrphanedGraphCaptures()` may be
  // false.
  void EndSessionIfOrphaned(const std::shared_ptr<GraphCaptureSession>& session)
      ABSL_LOCKS_EXCLUDED(mu_, abort_mu_) {
    if (ending_orphans_on_current_thread) {
      return;
    }
    ending_orphans_on_current_thread = true;
    const absl::Cleanup done = [] { ending_orphans_on_current_thread = false; };
    absl::MutexLock abort_lock(abort_mu_);
    std::shared_ptr<GraphCaptureSession> taken;
    bool decrement_count = false;
    {
      absl::MutexLock lock(mu_);
      const auto it = std::find(sessions_.begin(), sessions_.end(), session);
      if (it == sessions_.end()) {
        return;
      }
      taken = std::move(*it);
      sessions_.erase(it);
      taken->is_orphaned = false;
      decrement_count = taken->counted_as_endable_orphan;
    }
    absl::Cleanup remove_count = [decrement_count] {
      if (decrement_count) {
        RemoveOrphanedGraphCapture();
      }
    };
    AbortGraphCapture(std::move(taken));
  }

 private:
  std::vector<std::shared_ptr<GraphCaptureSession>> TakeEndable(
      size_t& counted_endables) ABSL_LOCKS_EXCLUDED(mu_) {
    const bool current_thread_is_capturing = IsCurrentThreadCapturingGraph();
    std::vector<std::shared_ptr<GraphCaptureSession>> endable;
    absl::MutexLock lock(mu_);
    std::erase_if(sessions_,
                  [current_thread_is_capturing, &endable,
                   &counted_endables](std::shared_ptr<GraphCaptureSession>& s) {
                    if (current_thread_capture.session() == s ||
                        (!current_thread_is_capturing &&
                         s->owner_exited.load(std::memory_order_acquire))) {
                      s->is_orphaned = false;
                      if (s->counted_as_endable_orphan) {
                        ++counted_endables;
                      }
                      endable.push_back(std::move(s));
                      return true;
                    }
                    return false;
                  });
    return endable;
  }

  absl::Mutex abort_mu_ ABSL_ACQUIRED_BEFORE(mu_);
  absl::Mutex mu_;
  std::vector<std::shared_ptr<GraphCaptureSession>> sessions_
      ABSL_GUARDED_BY(mu_);
};

OrphanedGraphCaptures& GetOrphanedGraphCaptures() {
  static absl::NoDestructor<OrphanedGraphCaptures> captures;
  return *captures;
}

CurrentThreadGraphCapture::~CurrentThreadGraphCapture() {
  if (session_ != nullptr) {
    ClearCurrentThreadGraphCaptureStorage();
    ClearCurrentThreadGraphCaptureStream();
    for (const CapturedQueueState& q : session_->queues) {
      MarkStreamGraphCaptureOwnerExited(session_->stream.device_index,
                                        q.stream_id);
    }
    GetOrphanedGraphCaptures().MarkOwnerExited(*session_);
  }
}

// Ends the endable orphaned graph captures that the current thread can end.
void EndOrphanedGraphCaptures() {
  if (ABSL_PREDICT_TRUE(!HasOrphanedGraphCaptures()) ||
      ending_orphans_on_current_thread) {
    return;
  }
  ending_orphans_on_current_thread = true;
  const absl::Cleanup done = [] { ending_orphans_on_current_thread = false; };
  GetOrphanedGraphCaptures().EndEndable();
}

// Records a precompiled `torch.compile` executable invoked on the capturing
// thread into the active `GraphCaptureSession`, flushing any preceding eager
// deferred ops on its enrolled stream into an `EagerCaptureSegment`.
absl::Status CapturePrecompiledExecutableOnCurrentThread(
    SharedLoadedExecutableWithMetadata executable,
    std::vector<DeviceBufferRef> arguments,
    const absl::Span<const DeviceBufferRef> outputs,
    const c10::DeviceIndex device_index, const c10::StreamId stream_id,
    const std::string_view task_name) {
  const std::shared_ptr<GraphCaptureSession>& session =
      current_thread_capture.session();
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Checked by caller.
      session != nullptr, error::kInternal)
      << "no graph capture is in progress on this thread";
  TT_RETURN_IF_ERROR(ValidateGraphCaptureStream(
      session->stream,
      DeviceStreamId{.device_index = device_index, .stream_id = stream_id}));
  const auto queue_it = session->stream_to_queue.find(stream_id);
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=ValidateGraphCaptureStream checked.
      queue_it != session->stream_to_queue.end(), error::kInternal)
      << "enrolled capture stream is missing from stream_to_queue";
  const uint32_t queue_id = queue_it->second;
  for (const DeviceBufferRef& output : outputs) {
    output.device_buffer_list()->SetAsError(
        TensorAccessedByGraphCaptureError());
  }
  RegisterCapturedExecutableOutputs(*session->storage, outputs);
  FlushEnrolledQueueDeferredOps(*session, queue_id);
  CapturedQueueState& q = session->queues[queue_id];
  ++q.latest_step;
  EnsureClockSize(q.clock, session->queues.size());
  q.clock[queue_id] = q.latest_step;
  session->segments.push_back(PrecompiledCaptureSegment{
      .executable = std::move(executable),
      .arguments = std::move(arguments),
      .outputs = std::vector<DeviceBufferRef>(outputs.begin(), outputs.end()),
      .task_name = std::string(task_name),
      .queue_id = queue_id,
      .step = q.latest_step,
      .clock = q.clock,
  });
  return absl::OkStatus();
}

absl::Status CaptureHostInputOnCurrentThread(const DeviceBufferRef& placeholder,
                                             const DeviceStreamId stream) {
  const std::shared_ptr<GraphCaptureSession>& session =
      current_thread_capture.session();
  if (session == nullptr) {
    return absl::OkStatus();
  }
  const auto queue_it = session->stream_to_queue.find(stream.stream_id);
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=ValidateGraphCaptureStream checked.
      queue_it != session->stream_to_queue.end(), error::kInternal)
      << "enrolled capture stream is missing from stream_to_queue";
  const uint32_t queue_id = queue_it->second;
  FlushEnrolledQueueDeferredOps(*session, queue_id);
  CapturedQueueState& q = session->queues[queue_id];
  ++q.latest_step;
  EnsureClockSize(q.clock, session->queues.size());
  q.clock[queue_id] = q.latest_step;
  session->segments.push_back(HostCopyCaptureSegment{
      .placeholder = placeholder,
      .queue_id = queue_id,
      .step = q.latest_step,
      .clock = q.clock,
  });
  return absl::OkStatus();
}

void CaptureStorageWriteOnCurrentThread(const DeviceStreamId stream) {
  const std::shared_ptr<GraphCaptureSession>& session =
      current_thread_capture.session();
  if (session == nullptr) {
    return;
  }
  const auto queue_it = session->stream_to_queue.find(stream.stream_id);
  if (queue_it == session->stream_to_queue.end()) {
    return;
  }
  const uint32_t queue_id = queue_it->second;
  CapturedQueueState& q = session->queues[queue_id];
  ++q.latest_step;
  EnsureClockSize(q.clock, session->queues.size());
  q.clock[queue_id] = q.latest_step;
}

// Splits `segment` at hard `OpSplitMode` boundaries so each returned block has
// no internal split boundary under `GraphSplitMode::kFullGraph`, preserving
// `segment`'s queue and causal vector clock.
std::vector<EagerCaptureSegment> SplitEagerSegmentAtOpBoundaries(
    EagerCaptureSegment&& segment) {
  std::vector<EagerCaptureSegment> split_segments;
  std::vector<SharedDeviceBufferList> current;
  for (SharedDeviceBufferList& node : segment.deferred_ops) {
    const std::shared_ptr<DeferredOp> deferred_op = node->deferred_op();
    if (deferred_op == nullptr) {
      continue;
    }
    const OpSplitMode split_mode = deferred_op->split_mode();
    if (IsSplitBefore(split_mode) && !current.empty()) {
      split_segments.push_back(EagerCaptureSegment{
          .deferred_ops = std::move(current),
          .queue_id = segment.queue_id,
          .step = segment.step,
          .clock = segment.clock,
      });
      current.clear();
    }
    current.push_back(std::move(node));
    if (IsSplitAfter(split_mode)) {
      split_segments.push_back(EagerCaptureSegment{
          .deferred_ops = std::move(current),
          .queue_id = segment.queue_id,
          .step = segment.step,
          .clock = segment.clock,
      });
      current.clear();
    }
  }
  if (!current.empty()) {
    split_segments.push_back(EagerCaptureSegment{
        .deferred_ops = std::move(current),
        .queue_id = segment.queue_id,
        .step = segment.step,
        .clock = segment.clock,
    });
  }
  return split_segments;
}

// Returns the current buffer of `storage`, an input of the graph, interpreted
// with the shape and element type of `placeholder`, which stood for the
// contents of `storage` during capture.
absl::StatusOr<DeviceBufferRef> ReadStorageInput(
    const c10::Storage& storage, const DeviceBufferRef& placeholder) {
  TT_ASSIGN_OR_RETURN(DeviceBufferRef buffer, GetBaseBuffer(storage));
  const size_t buffer_bytes = PhysicalByteSize(buffer);
  const size_t placeholder_bytes = PhysicalByteSize(placeholder);
  TT_RET_CHECK(buffer_bytes == placeholder_bytes, error::kFailedPrecondition)
      << "cannot replay a graph because an input tensor storage was resized "
      << "from " << placeholder_bytes << " to " << buffer_bytes
      << " bytes after capture";
  if (buffer.dimensions() == placeholder.dimensions() &&
      buffer.element_type() == placeholder.element_type()) {
    return buffer;
  }
  // Writing through a view of a different shape or element type can replace
  // the base buffer of a storage with one of that shape or element type.
  const absl::Span<const int64_t> sizes = placeholder.dimensions();
  return CreateViewDeviceBufferRef(
      std::move(buffer),
      TpuLayout{.sizes = CopyIntVector(sizes),
                .strides = CalculateStridesContiguous(sizes),
                .storage_offset = 0,
                .element_type = placeholder.element_type()},
      /*view_is_conj=*/false, DonateBase::kDoNotDonate);
}

// Checks that `host` can still be copied cleanly into its captured host input.
absl::Status ValidateHostInput(const at::Tensor& host) {
  // Resizing the storage of `host` after capture, e.g. through another tensor
  // that shares it, can leave fewer bytes than the copy reads.
  const size_t storage_bytes = host.storage().nbytes();
  const size_t required_bytes =
      host.storage_offset() * host.element_size() + host.nbytes();
  TT_RET_CHECK(required_bytes <= storage_bytes, error::kFailedPrecondition)
      << "cannot replay a graph because the storage of a pinned CPU tensor "
         "that capture copied to the device was resized to "
      << storage_bytes << " bytes after capture, but the copy reads "
      << required_bytes << " bytes";
  TT_RET_CHECK(IsTpuPinnedPtr(host.storage().data_ptr().get()),
               error::kFailedPrecondition)
      << "cannot replay a graph because a CPU tensor that capture copied to "
         "the device is no longer pinned";
  return absl::OkStatus();
}

// Schedules the device transfer of the validated pinned CPU tensor `host`.
absl::StatusOr<DeviceBufferRef> ScheduleHostInput(
    const at::Tensor& host, const DeviceBufferRef& placeholder) {
  const void* const pinned_ptr = host.storage().data_ptr().get();
  HostToDeviceTransfer transfer = HostToDeviceTransfer::FromTensor(
      host.const_data_ptr(), pinned_ptr, placeholder.element_type(),
      placeholder.dimensions());
  TT_ASSIGN_OR_RETURN(DeviceBufferRef buffer,
                      ScheduleHostToDeviceTransfer(std::move(transfer)));
  if (buffer.is_transferring()) {
    HoldPinnedPointerUntil(pinned_ptr, buffer.GetReadyFuture());
  }
  return buffer;
}

}  // namespace

absl::StatusOr<CapturedGraphEvent> RecordCapturedGraphEvent(
    const c10::DeviceIndex device_index, const c10::StreamId stream_id) {
  const std::shared_ptr<GraphCaptureSession>& session =
      current_thread_capture.session();
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Checked by caller.
      session != nullptr && IsCurrentThreadCapturingGraph(), error::kInternal)
      << "no graph capture is in progress on this thread";
  if (device_index != session->stream.device_index ||
      !IsStreamCapturedByCurrentThread(device_index, stream_id)) {
    return TT_ERROR(error::kFailedPrecondition)
           << "cannot record an event on an uncaptured stream while capturing "
              "a graph";
  }
  const auto queue_it = session->stream_to_queue.find(stream_id);
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=IsStreamCapturedByCurrentThread checked
      queue_it != session->stream_to_queue.end(), error::kInternal)
      << "enrolled capture stream is missing from stream_to_queue";
  const uint32_t queue_id = queue_it->second;
  FlushEnrolledQueueDeferredOps(*session, queue_id);
  EnsureClockSize(session->queues[queue_id].clock, session->queues.size());
  const uint32_t event_id = static_cast<uint32_t>(session->sync_events.size());
  session->sync_events.push_back(CapturedSyncEventInfo{
      .recorded_queue_id = queue_id,
      .clock_snapshot = session->queues[queue_id].clock,
  });
  session->segments.push_back(RecordEventCaptureSegment{
      .raw_event_id = event_id,
      .queue_id = queue_id,
  });
  return CapturedGraphEvent{
      .session = session,
      .event_id = event_id,
  };
}

absl::Status WaitOnCapturedGraphEvent(const CapturedGraphEvent& event,
                                      const c10::DeviceIndex device_index,
                                      const c10::StreamId stream_id) {
  if (IsStreamCapturedByAnotherThread(device_index, stream_id)) {
    return TT_ERROR(error::kFailedPrecondition)
           << "cannot make a stream wait on an event while another thread is "
              "capturing a graph on the stream";
  }
  const std::shared_ptr<GraphCaptureSession>& session =
      current_thread_capture.session();
  if (session == nullptr || !IsCurrentThreadCapturingGraph()) {
    return TT_ERROR(error::kFailedPrecondition)
           << "cannot wait on an event recorded during graph capture outside "
              "that capture";
  }
  const std::shared_ptr<GraphCaptureSession> event_session =
      event.session.lock();
  if (event_session != session) {
    if (IsStreamCapturedByCurrentThread(device_index, stream_id)) {
      return InvalidateCurrentThreadGraphCapture(
          TT_ERROR(error::kFailedPrecondition)
          << "cannot make a stream wait on an event while capturing a graph on "
             "the stream");
    }
    return TT_ERROR(error::kFailedPrecondition)
           << "cannot wait on an event recorded during graph capture outside "
              "that capture";
  }
  if (device_index != session->stream.device_index) {
    return InvalidateCurrentThreadGraphCapture(
        TT_ERROR(  // ERROR_COV_INFEASIBLE=Requires >= 2 TPU devices.
            error::kFailedPrecondition)
        << "cannot fork graph capture onto a stream on device "
        << static_cast<int>(device_index) << " when capture began on device "
        << static_cast<int>(session->stream.device_index));
  }
  if (stream_id == 0) {
    return InvalidateCurrentThreadGraphCapture(
        TT_ERROR(error::kFailedPrecondition)
        << "cannot fork graph capture onto the default stream");
  }

  uint32_t queue_id = 0;
  if (const auto it = session->stream_to_queue.find(stream_id);
      it != session->stream_to_queue.end()) {
    queue_id = it->second;
    FlushEnrolledQueueDeferredOps(*session, queue_id);
  } else {
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=TOCTOU race with concurrent capture.
        TryReserveStreamGraphCapture(device_index, stream_id),
        error::kFailedPrecondition)
        << "cannot capture a graph on a stream that another thread is "
           "capturing a graph on";
    absl::Cleanup end_reservation = [device_index, stream_id] {
      EndStreamGraphCapture(device_index, stream_id);
    };
    TT_RETURN_IF_ERROR(FlushStreamForGraphReplay(device_index, stream_id));
    const uint64_t forked_capture_id =
        ActivateStreamGraphCapture(device_index, stream_id);
    std::move(end_reservation).Cancel();

    queue_id = static_cast<uint32_t>(session->queues.size());
    session->queues.push_back(CapturedQueueState{
        .stream_id = stream_id,
        .stream_capture_id = forked_capture_id,
        .core_pinning_mode = GetCorePinningMode(device_index, stream_id),
    });
    session->stream_to_queue.emplace(stream_id, queue_id);
  }

  CapturedQueueState& dst_q = session->queues[queue_id];
  EnsureClockSize(dst_q.clock, session->queues.size());

  const CapturedSyncEventInfo& sync_info = session->sync_events[event.event_id];
  for (size_t i = 0; i < sync_info.clock_snapshot.size(); ++i) {
    dst_q.clock[i] = std::max(dst_q.clock[i], sync_info.clock_snapshot[i]);
  }
  if (queue_id != sync_info.recorded_queue_id) {
    session->segments.push_back(WaitEventCaptureSegment{
        .raw_event_id = event.event_id,
        .queue_id = queue_id,
    });
  }
  return absl::OkStatus();
}

TpuGraphImpl::TpuGraphImpl(const at::GraphImplArgs& args)
    : keep_graph_(args.keep_graph) {
  RegisterCaptureExecutableHook(&CapturePrecompiledExecutableOnCurrentThread);
  RegisterCaptureHostInputHook(&CaptureHostInputOnCurrentThread);
  RegisterCaptureStorageWriteHook(&CaptureStorageWriteOnCurrentThread);
}

TpuGraphImpl::~TpuGraphImpl() {
  std::shared_ptr<GraphCaptureSession> capture;
  {
    absl::MutexLock lock(mu_);
    capture = std::move(capture_);
  }
  if (capture == nullptr) {
    return;
  }
  if (current_thread_capture.session() == capture) {
    AbortGraphCapture(std::move(capture));
    return;
  }
  ABSL_LOG_IF(WARNING, !capture->owner_exited.load(std::memory_order_acquire))
      << "destroying a graph that another thread is capturing; that thread "
         "ends the capture when it begins another one";
  for (const CapturedQueueState& q : capture->queues) {
    InvalidateStreamGraphCaptureIfId(
        capture->stream.device_index, q.stream_id, q.stream_capture_id,
        TT_ERROR(  // ERROR_COV_INFEASIBLE=no graph reports the error
            error::kFailedPrecondition)
            << "the graph was destroyed during capture");
  }
  GetOrphanedGraphCaptures().Add(std::move(capture));
  MaybeEndOrphanedGraphCaptures();
}

void TpuGraphImpl::capture_begin(at::MempoolId_t pool,
                                 at::GraphCaptureMode capture_mode) {
  absl::MutexLock lock(mu_);
  // Whatever the capture mode, capture records the operations that the
  // capturing thread issues on the capture stream (see tpu_graph.h).
  switch (capture_mode) {
    case at::GraphCaptureMode::Default:
    case at::GraphCaptureMode::Global:
    case at::GraphCaptureMode::ThreadLocal:
    case at::GraphCaptureMode::Relaxed:
      break;
    default:
      TT_CHECK_THROW(  // ERROR_COV_INFEASIBLE=Python validates enum values.
          false, error::kInvalidArgument)
          << "invalid GraphCaptureMode value: "
          << static_cast<int>(capture_mode);
  }
  TT_CHECK_THROW(!(pool.first != 0 && pool.second != 0),
                 error::kInvalidArgument)
      << "expected at most one of pool.first and pool.second to be nonzero, "
         "got ("
      << pool.first << ", " << pool.second << ")";
  TT_CHECK_THROW(GetEagerMode() != EagerMode::kInternalCompileFxGraph,
                 error::kFailedPrecondition)
      << "cannot capture a graph while tracing an FX graph";
  TT_CHECK_THROW(capture_ == nullptr, error::kFailedPrecondition)
      << "graph capture is already in progress";
  // Like CUDAGraph, once capture_begin() assigns a pool, reset() is required
  // before capturing again, even if capture_end() failed.
  TT_CHECK_THROW(
      !capture_ended_ && mempool_id_.first == 0 && mempool_id_.second == 0,
      error::kFailedPrecondition)
      << "this Graph instance already owns a captured graph; call reset() or "
         "create a new Graph instance before capturing again";
  // Abort the current thread's own orphaned capture first (even if its owner
  // is still alive so HasOrphanedGraphCaptures() is false), then clean up any
  // exited-owner orphans via the lock-free fast path in
  // EndOrphanedGraphCaptures().
  if (const std::shared_ptr<GraphCaptureSession>& owned =
          current_thread_capture.session();
      owned != nullptr) {
    GetOrphanedGraphCaptures().EndSessionIfOrphaned(owned);
  }
  EndOrphanedGraphCaptures();
  if (current_thread_capture.session() != nullptr &&
      !IsCurrentThreadCapturingGraph()) {
    // Reconcile TLS if ClearAllStreams() cleared an earlier capture's stream.
    AbortGraphCapture(current_thread_capture.session());
  }
  TT_CHECK_THROW(!IsCurrentThreadCapturingGraph(), error::kFailedPrecondition)
      << "nested graph capture on the same thread is not supported";

  const DeviceStreamId stream = GetCurrentDeviceStreamId();
  // Stream 0 is the default stream of every device.
  TT_CHECK_THROW(stream.stream_id != 0, error::kFailedPrecondition)
      << "graphs must be captured on a non-default stream (after capture, "
         "they can be replayed on the default stream)";

  // Reserves the stream before flushing it, so that other threads cannot use
  // it until capture ends.
  TT_CHECK_THROW(
      TryReserveStreamGraphCapture(stream.device_index, stream.stream_id),
      error::kFailedPrecondition)
      << "cannot capture a graph on a stream that another thread is capturing "
         "a graph on";
  absl::Cleanup end_reservation = [stream] {
    EndStreamGraphCapture(stream.device_index, stream.stream_id);
  };
  // Initializes the default generator of the capture device before capture
  // begins, as initializing its state tensor transfers from host memory.
  TT_THROW_IF_ERROR(GetDefaultDeviceGenerator(stream.device_index).status());
  // Flush and materialize any pending work on the capture stream before
  // starting graph capture so pre-existing deferred ops do not leak into the
  // captured graph.
  TT_ASSIGN_OR_THROW(EventSnapshot snapshot,
                     MaterializeStream(stream.device_index, stream.stream_id,
                                       MaterializationReason::kExplicitSync,
                                       GraphSplitMode::kSplitGraph));
  TT_THROW_IF_ERROR(snapshot.Synchronize());
  const uint64_t stream_capture_id =
      ActivateStreamGraphCapture(stream.device_index, stream.stream_id);
  std::move(end_reservation).Cancel();
  // Nothing below can fail.
  capture_device_index_ = stream.device_index;
  capture_stream_id_ = stream.stream_id;
  SetCurrentThreadGraphCaptureStream(stream);
  // The autograd engine runs the backward ops of TPU tensors on a per-device
  // thread unless multithreading is disabled, while only the capturing thread
  // records operations. Backward passes must run on the capturing thread for
  // capture to record the gradients they compute.
  c10::AutogradState& autograd_state = c10::AutogradState::get_tls_state();
  capture_ = std::make_shared<GraphCaptureSession>();
  capture_->stream = stream;
  capture_->storage = BeginGraphCaptureStorageTracking(stream);
  capture_->queues = {CapturedQueueState{
      .stream_id = stream.stream_id,
      .stream_capture_id = stream_capture_id,
      .core_pinning_mode =
          GetCorePinningMode(stream.device_index, stream.stream_id),
      .latest_step = 0,
      .clock = {0},
  }};
  capture_->stream_to_queue = {{stream.stream_id, 0}};
  capture_->autograd_multithreading_was_enabled =
      autograd_state.get_multithreading_enabled();
  autograd_state.set_multithreading_enabled(false);
  current_thread_capture.set_session(capture_);
  if (pool.first != 0 || pool.second != 0) {
    mempool_id_ = pool;
  } else {
    mempool_id_ = AllocateGraphMempoolId();
  }
  compilation_context_ = GetCompilationContext();
}

bool TpuGraphImpl::IsCapturedByCurrentThreadLocked() const {
  return capture_ != nullptr && current_thread_capture.session() == capture_;
}

TpuGraphImpl::ArgSource TpuGraphImpl::ResolveCapturedBufferLocked(
    const DeviceBufferRef& buffer, const CapturedGraphStorages& captured,
    SourceMap& sources, const uint32_t host_queue_id) {
  if (const auto it = sources.find(buffer); it != sources.end()) {
    return it->second;
  }
  const InputRef input_ref{.input_idx = inputs_.size()};
  if (const auto storage_it = captured.placeholder_to_storage.find(buffer);
      storage_it != captured.placeholder_to_storage.end()) {
    inputs_.push_back(
        StorageInput{.storage = storage_it->second, .placeholder = buffer});
  } else if (const auto host_it =
                 captured.placeholder_to_host_tensor.find(buffer);
             host_it != captured.placeholder_to_host_tensor.end()) {
    inputs_.push_back(HostInput{
        .host = host_it->second,
        .placeholder = buffer,
        .queue_id = host_queue_id,
    });
  } else {
    return buffer;
  }
  sources.emplace(buffer, input_ref);
  return input_ref;
}

TpuGraphImpl::CapturedStage TpuGraphImpl::BuildCapturedStageLocked(
    size_t stage_idx, std::unique_ptr<Traversal> traversal,
    const CapturedGraphStorages& captured, SourceMap& sources) {
  CapturedStage stage;
  stage.arg_sources.reserve(traversal->arguments().size());
  for (const DeviceBufferRef& arg : traversal->arguments()) {
    stage.arg_sources.push_back(
        ResolveCapturedBufferLocked(arg, captured, sources));
  }

  const auto& outputs = traversal->outputs();
  stage.output_shapes.reserve(outputs.size());
  for (size_t out_idx = 0; out_idx < outputs.size(); ++out_idx) {
    const DeviceBufferRef& out_ref = outputs[out_idx];
    stage.output_shapes.emplace_back(CopyIntVector(out_ref.dimensions()),
                                     out_ref.element_type());
    sources.emplace(
        out_ref, StageOutputRef{.stage_idx = stage_idx, .output_idx = out_idx});
  }

  stage.traversal = std::move(traversal);
  return stage;
}

TpuGraphImpl::CapturedStage TpuGraphImpl::BuildPrecompiledCapturedStageLocked(
    const size_t stage_idx, SharedLoadedExecutableWithMetadata executable,
    const absl::Span<const DeviceBufferRef> arguments,
    const absl::Span<const DeviceBufferRef> outputs,
    const std::string_view task_name, const CapturedGraphStorages& captured,
    SourceMap& sources) {
  CapturedStage stage;
  stage.precompiled_executable = std::move(executable);
  stage.task_name = std::string(task_name);
  stage.arg_sources.reserve(arguments.size());
  for (const DeviceBufferRef& arg : arguments) {
    stage.arg_sources.push_back(
        ResolveCapturedBufferLocked(arg, captured, sources));
  }
  stage.output_shapes.reserve(outputs.size());
  for (size_t out_idx = 0; out_idx < outputs.size(); ++out_idx) {
    const DeviceBufferRef& out_ref = outputs[out_idx];
    stage.output_shapes.push_back(out_ref.shape());
    sources.emplace(
        out_ref, StageOutputRef{.stage_idx = stage_idx, .output_idx = out_idx});
  }
  return stage;
}

namespace {

std::vector<CaptureSegment> ExpandAtomicCaptureSegments(
    std::vector<CaptureSegment> raw_segments) {
  // Expand eager segments at hard OpSplitMode boundaries and keep a leading
  // eager slot at index 0 on queue 0 to materialize any standalone constant
  // buffers consumed directly by precompiled executables, forked streams, or
  // storage writes.
  std::vector<CaptureSegment> atomic_segments;
  atomic_segments.push_back(
      EagerCaptureSegment{.queue_id = 0, .step = 0, .clock = {0}});
  for (CaptureSegment& segment : raw_segments) {
    auto* eager = std::get_if<EagerCaptureSegment>(&segment);
    if (eager == nullptr) {
      atomic_segments.push_back(std::move(segment));
      continue;
    }
    std::vector<EagerCaptureSegment> split =
        SplitEagerSegmentAtOpBoundaries(std::move(*eager));
    for (EagerCaptureSegment& subsegment : split) {
      if (atomic_segments.size() == 1 && subsegment.queue_id == 0 &&
          std::get<EagerCaptureSegment>(atomic_segments[0])
              .deferred_ops.empty()) {
        atomic_segments[0] = std::move(subsegment);
      } else {
        atomic_segments.push_back(std::move(subsegment));
      }
    }
  }
  return atomic_segments;
}

struct ProducerLoc {
  uint32_t queue_id = 0;
  uint64_t step = 0;
};
using ProducerLocMap =
    absl::flat_hash_map<const DeviceBufferList*, ProducerLoc>;

ProducerLocMap BuildSegmentProducerLocations(
    absl::Span<const CaptureSegment> atomic_segments) {
  ProducerLocMap producer_locs;
  for (const CaptureSegment& segment : atomic_segments) {
    if (const auto* eager = std::get_if<EagerCaptureSegment>(&segment)) {
      for (const SharedDeviceBufferList& node : eager->deferred_ops) {
        if (!node->is_constant()) {
          producer_locs.emplace(
              node.get(),
              ProducerLoc{.queue_id = eager->queue_id, .step = eager->step});
        }
      }
    } else if (const auto* precompiled =
                   std::get_if<PrecompiledCaptureSegment>(&segment)) {
      for (const DeviceBufferRef& out : precompiled->outputs) {
        producer_locs.emplace(out.device_buffer_list().get(),
                              ProducerLoc{.queue_id = precompiled->queue_id,
                                          .step = precompiled->step});
      }
    } else if (const auto* host_seg =
                   std::get_if<HostCopyCaptureSegment>(&segment)) {
      producer_locs.emplace(
          host_seg->placeholder.device_buffer_list().get(),
          ProducerLoc{.queue_id = host_seg->queue_id, .step = host_seg->step});
    }
  }
  return producer_locs;
}

bool IsBufferCausallyVisible(const ProducerLocMap& producer_locs,
                             const DeviceBufferRef& ref, uint32_t consumer_q,
                             absl::Span<const uint64_t> consumer_clock) {
  const auto it = producer_locs.find(ref.device_buffer_list().get());
  if (it == producer_locs.end() || it->second.queue_id == consumer_q) {
    return true;
  }
  return it->second.queue_id < consumer_clock.size() &&
         consumer_clock[it->second.queue_id] >= it->second.step;
}

bool EagerInputsCausallyVisible(const ProducerLocMap& producer_locs,
                                const EagerCaptureSegment& eager) {
  for (const SharedDeviceBufferList& node : eager.deferred_ops) {
    const std::shared_ptr<DeferredOp> op = node->deferred_op();
    if (op == nullptr) {
      continue;
    }
    for (const DeviceBufferRef& input : op->inputs()) {
      if (!IsBufferCausallyVisible(producer_locs, input, eager.queue_id,
                                   eager.clock)) {
        return false;
      }
    }
  }
  return true;
}

bool SegmentInputsCausallyVisible(const ProducerLocMap& producer_locs,
                                  const CaptureSegment& segment) {
  if (const auto* eager = std::get_if<EagerCaptureSegment>(&segment)) {
    return EagerInputsCausallyVisible(producer_locs, *eager);
  }
  if (const auto* precompiled =
          std::get_if<PrecompiledCaptureSegment>(&segment)) {
    for (const DeviceBufferRef& arg : precompiled->arguments) {
      if (!IsBufferCausallyVisible(producer_locs, arg, precompiled->queue_id,
                                   precompiled->clock)) {
        return false;
      }
    }
  }
  return true;
}

bool HasUnsynchronizedCrossStreamDep(
    absl::Span<const CaptureSegment> atomic_segments) {
  const ProducerLocMap producer_locs =
      BuildSegmentProducerLocations(atomic_segments);
  for (const CaptureSegment& segment : atomic_segments) {
    if (!SegmentInputsCausallyVisible(producer_locs, segment)) {
      return true;
    }
  }
  return false;
}

enum class ConstantMaterialization {
  kInlineOk,
  kPhysicalBuffer,
};

struct SegmentLivenessResult {
  std::vector<std::vector<SharedDeviceBufferList>> eager_must_materialize;
  absl::flat_hash_set<DeviceBufferRef> needed_host_placeholders;
};

struct SegmentLivenessTracker {
  const CapturedGraphStorages* absl_nonnull captured;
  absl::flat_hash_map<const DeviceBufferList*, SharedDeviceBufferList>
      needed_ops;
  absl::flat_hash_map<const DeviceBufferList*, SharedDeviceBufferList>
      needed_constants;
  absl::flat_hash_set<DeviceBufferRef> needed_host_placeholders;

  void MarkNeeded(const DeviceBufferRef& ref, ConstantMaterialization mode) {
    if (!ref.is_deferred()) {
      if (captured->placeholder_to_host_tensor.contains(ref)) {
        needed_host_placeholders.insert(ref);
      }
      return;
    }
    const SharedDeviceBufferList& list = ref.device_buffer_list();
    if (!list->is_constant()) {
      needed_ops.try_emplace(list.get(), list);
    } else if (mode == ConstantMaterialization::kPhysicalBuffer) {
      needed_constants.try_emplace(list.get(), list);
    }
  }
};

void PropagateEagerSegmentLiveness(
    const EagerCaptureSegment& eager, SegmentLivenessTracker& tracker,
    std::vector<SharedDeviceBufferList>& must_materialize) {
  absl::flat_hash_set<const DeviceBufferList*> segment_defs;
  segment_defs.reserve(eager.deferred_ops.size());
  for (const SharedDeviceBufferList& node : eager.deferred_ops) {
    segment_defs.insert(node.get());
    if (tracker.needed_ops.erase(node.get()) > 0) {
      must_materialize.push_back(node);
    }
  }
  for (const SharedDeviceBufferList& node : eager.deferred_ops) {
    const std::shared_ptr<DeferredOp> op = node->deferred_op();
    if (op == nullptr) {
      continue;
    }
    for (const DeviceBufferRef& input : op->inputs()) {
      if (segment_defs.contains(input.device_buffer_list().get())) {
        continue;
      }
      const ConstantMaterialization mode =
          (eager.queue_id != 0 && input.is_deferred() &&
           input.device_buffer_list()->is_constant())
              ? ConstantMaterialization::kPhysicalBuffer
              : ConstantMaterialization::kInlineOk;
      tracker.MarkNeeded(input, mode);
    }
  }
}

void AppendSortedConstantsToMaterialize(
    absl::flat_hash_map<const DeviceBufferList*, SharedDeviceBufferList>
        needed_constants,
    std::vector<SharedDeviceBufferList>& first_materialize) {
  if (needed_constants.empty()) {
    return;
  }
  std::vector<SharedDeviceBufferList> constants;
  constants.reserve(needed_constants.size());
  for (auto& [_, list] : needed_constants) {
    constants.push_back(std::move(list));
  }
  absl::c_sort(constants, [](const SharedDeviceBufferList& a,
                             const SharedDeviceBufferList& b) {
    return a->creation_index() < b->creation_index();
  });
  first_materialize.insert(first_materialize.end(),
                           std::make_move_iterator(constants.begin()),
                           std::make_move_iterator(constants.end()));
}

SegmentLivenessResult ComputeSegmentLiveness(
    absl::Span<const CaptureSegment> atomic_segments,
    const CapturedGraphStorages& captured) {
  // Propagate liveness backward from final storage writes across precompiled,
  // multi-stream, and eager segment boundaries so every cross-segment
  // intermediate is materialized while intra-segment intermediates remain
  // fused.
  SegmentLivenessTracker tracker{.captured = &captured};
  for (const CapturedStorageWrite& write : captured.writes) {
    tracker.MarkNeeded(write.final_buffer,
                       ConstantMaterialization::kPhysicalBuffer);
  }

  std::vector<std::vector<SharedDeviceBufferList>> eager_must_materialize(
      atomic_segments.size());
  for (size_t rev_idx = atomic_segments.size(); rev_idx > 0; --rev_idx) {
    const size_t seg_idx = rev_idx - 1;
    if (const auto* precompiled =
            std::get_if<PrecompiledCaptureSegment>(&atomic_segments[seg_idx])) {
      for (const DeviceBufferRef& arg : precompiled->arguments) {
        tracker.MarkNeeded(arg, ConstantMaterialization::kPhysicalBuffer);
      }
    } else if (const auto* eager = std::get_if<EagerCaptureSegment>(
                   &atomic_segments[seg_idx])) {
      PropagateEagerSegmentLiveness(*eager, tracker,
                                    eager_must_materialize[seg_idx]);
    }
  }

  AppendSortedConstantsToMaterialize(std::move(tracker.needed_constants),
                                     eager_must_materialize[0]);
  return SegmentLivenessResult{
      .eager_must_materialize = std::move(eager_must_materialize),
      .needed_host_placeholders = std::move(tracker.needed_host_placeholders),
  };
}

struct SyncEventRemap {
  std::vector<std::optional<uint32_t>> remapped_ids;
  std::vector<bool> keep_segment;
  uint32_t active_count = 0;
};

void MarkBackwardSegmentReachability(const CaptureSegment& segment,
                                     const size_t seg_idx,
                                     std::vector<bool>& queue_reaches_exit,
                                     std::vector<uint32_t>& live_waiter_counts,
                                     std::vector<bool>& keep_segment) {
  if (const auto* wait_seg = std::get_if<WaitEventCaptureSegment>(&segment)) {
    if (queue_reaches_exit[wait_seg->queue_id]) {
      ++live_waiter_counts[wait_seg->raw_event_id];
    } else {
      keep_segment[seg_idx] = false;
    }
    return;
  }
  if (const auto* rec_seg = std::get_if<RecordEventCaptureSegment>(&segment)) {
    if (live_waiter_counts[rec_seg->raw_event_id] > 0) {
      queue_reaches_exit[rec_seg->queue_id] = true;
    } else {
      keep_segment[seg_idx] = false;
    }
  }
}

// Prunes `WaitEventCaptureSegment`s and `RecordEventCaptureSegment`s that do
// not causally reach queue 0 (such as empty forked streams that perform no
// operations), and compactly remaps the remaining active sync event IDs.
SyncEventRemap PruneAndRemapSyncEvents(
    absl::Span<const CaptureSegment> atomic_segments, const size_t num_queues,
    const size_t num_raw_events) {
  SyncEventRemap remap;
  remap.remapped_ids.resize(num_raw_events);
  remap.keep_segment.assign(atomic_segments.size(), true);
  if (num_raw_events == 0) {
    return remap;
  }

  std::vector<bool> queue_reaches_exit(num_queues, false);
  if (num_queues > 0) {
    queue_reaches_exit[0] = true;
  }
  std::vector<uint32_t> live_waiter_counts(num_raw_events, 0);
  for (size_t rev_idx = atomic_segments.size(); rev_idx > 0; --rev_idx) {
    const size_t seg_idx = rev_idx - 1;
    MarkBackwardSegmentReachability(atomic_segments[seg_idx], seg_idx,
                                    queue_reaches_exit, live_waiter_counts,
                                    remap.keep_segment);
  }

  for (size_t e = 0; e < num_raw_events; ++e) {
    if (live_waiter_counts[e] > 0) {
      remap.remapped_ids[e] = remap.active_count++;
    }
  }
  return remap;
}

std::vector<SharedLoadedExecutableWithMetadata>
CollectCompiledTraversalExecutables(CompiledTraversal& compiled) {
  std::vector<SharedLoadedExecutableWithMetadata> executables;
  if (compiled.compiled_kernel.dynamic_kernel_adapter.has_value() &&
      compiled.compiled_kernel.dynamic_kernel_adapter->preamble.valid()) {
    TT_ASSIGN_OR_THROW(
        SharedLoadedExecutableWithMetadata preamble,
        compiled.compiled_kernel.dynamic_kernel_adapter->preamble.get());
    executables.push_back(std::move(preamble));
  }
  TT_ASSIGN_OR_THROW(SharedLoadedExecutableWithMetadata fixed_shape_kernel,
                     compiled.compiled_kernel.fixed_shape_kernel.get());
  executables.push_back(std::move(fixed_shape_kernel));
  if (compiled.compiled_kernel.dynamic_kernel_adapter.has_value() &&
      compiled.compiled_kernel.dynamic_kernel_adapter->postamble.valid()) {
    TT_ASSIGN_OR_THROW(
        SharedLoadedExecutableWithMetadata postamble,
        compiled.compiled_kernel.dynamic_kernel_adapter->postamble.get());
    executables.push_back(std::move(postamble));
  }
  return executables;
}

std::vector<DeviceBufferRef> RunCompiledStageExecutables(
    absl::Span<const SharedLoadedExecutableWithMetadata> executables,
    std::vector<DeviceBufferRef> args, absl::Span<const Shape> output_shapes,
    std::string_view task_name) {
  for (size_t exec_idx = 0; exec_idx + 1 < executables.size(); ++exec_idx) {
    const BufferDonationPolicy donation_policy =
        exec_idx == 0 ? BufferDonationPolicy::kSuppress
                      : BufferDonationPolicy::kAllow;
    TT_ASSIGN_OR_THROW(std::vector<DeviceBufferRef> next_args,
                       EnqueueExecutable(executables[exec_idx], std::move(args),
                                         task_name, donation_policy));
    args = std::move(next_args);
  }
  const BufferDonationPolicy final_donation =
      executables.size() == 1 ? BufferDonationPolicy::kSuppress
                              : BufferDonationPolicy::kAllow;
  TT_ASSIGN_OR_THROW(
      std::vector<DeviceBufferRef> outputs,
      EnqueueExecutable(executables.back(), std::move(args), output_shapes,
                        task_name, final_donation));
  return outputs;
}

}  // namespace

struct TpuGraphImpl::CaptureFinalizeContext {
  std::vector<CaptureSegment> atomic_segments;
  SegmentLivenessResult liveness;
  SyncEventRemap sync_remap;
  SkinnySparseCoreOffload skinny_offload;
  const CapturedGraphStorages* absl_nonnull captured;
  SourceMap sources;
};

void TpuGraphImpl::AppendCapturedSegmentLocked(size_t seg_idx,
                                               CaptureFinalizeContext& ctx) {
  if (!ctx.sync_remap.keep_segment[seg_idx]) {
    return;
  }
  CaptureSegment& segment = ctx.atomic_segments[seg_idx];
  if (auto* eager = std::get_if<EagerCaptureSegment>(&segment)) {
    const absl::Span<const SharedDeviceBufferList> must_materialize =
        ctx.liveness.eager_must_materialize[seg_idx];
    if (eager->deferred_ops.empty() && must_materialize.empty()) {
      return;
    }
    const PrepareTraversalsOptions traversal_options{
        .graph_split_mode = GraphSplitMode::kFullGraph,
        .core_pinning_mode = queues_[eager->queue_id].core_pinning_mode,
        .skinny_sparse_core_offload_mode = ctx.skinny_offload,
    };
    std::vector<absl_nonnull std::unique_ptr<Traversal>> traversals =
        PrepareTraversals(std::move(eager->deferred_ops), must_materialize,
                          traversal_options);
    for (std::unique_ptr<Traversal>& traversal : traversals) {
      const size_t stage_idx = captured_stages_.size();
      captured_stages_.push_back(BuildCapturedStageLocked(
          stage_idx, std::move(traversal), *ctx.captured, ctx.sources));
      timeline_.push_back(StageTimelineItem{
          .stage_idx = stage_idx,
          .queue_id = eager->queue_id,
      });
    }
    return;
  }
  if (auto* precompiled = std::get_if<PrecompiledCaptureSegment>(&segment)) {
    const size_t stage_idx = captured_stages_.size();
    captured_stages_.push_back(BuildPrecompiledCapturedStageLocked(
        stage_idx, std::move(precompiled->executable), precompiled->arguments,
        precompiled->outputs, precompiled->task_name, *ctx.captured,
        ctx.sources));
    timeline_.push_back(StageTimelineItem{
        .stage_idx = stage_idx,
        .queue_id = precompiled->queue_id,
    });
    return;
  }
  if (const auto* host_seg = std::get_if<HostCopyCaptureSegment>(&segment)) {
    if (!ctx.liveness.needed_host_placeholders.contains(
            host_seg->placeholder)) {
      return;
    }
    const ArgSource src = ResolveCapturedBufferLocked(
        host_seg->placeholder, *ctx.captured, ctx.sources, host_seg->queue_id);
    timeline_.push_back(HostCopyTimelineItem{
        .input_idx = std::get<InputRef>(src).input_idx,
        .queue_id = host_seg->queue_id,
    });
    return;
  }
  if (const auto* rec_seg = std::get_if<RecordEventCaptureSegment>(&segment)) {
    if (const std::optional<uint32_t> sync_id =
            ctx.sync_remap.remapped_ids[rec_seg->raw_event_id];
        sync_id.has_value()) {
      timeline_.push_back(RecordEventTimelineItem{
          .sync_event_idx = *sync_id,
          .queue_id = rec_seg->queue_id,
      });
    }
    return;
  }
  const auto& wait_seg = std::get<WaitEventCaptureSegment>(segment);
  if (const std::optional<uint32_t> sync_id =
          ctx.sync_remap.remapped_ids[wait_seg.raw_event_id];
      sync_id.has_value()) {
    timeline_.push_back(WaitEventTimelineItem{
        .sync_event_idx = *sync_id,
        .queue_id = wait_seg.queue_id,
    });
  }
}

void TpuGraphImpl::FinishCaptureEndLocked() {
  const CapturedGraphStorages captured =
      EndGraphCaptureStorageTracking(*capture_->storage);
  // Ends the capture before clearing the storages, so that capture does not
  // record the operations that clear them.
  EndGraphCapture(*capture_);
  std::vector<CaptureSegment> raw_segments = std::move(capture_->segments);
  std::vector<CapturedQueueState> raw_queues = std::move(capture_->queues);
  std::vector<CapturedSyncEventInfo> raw_sync_events =
      std::move(capture_->sync_events);
  capture_.reset();

  std::vector<CaptureSegment> atomic_segments =
      ExpandAtomicCaptureSegments(std::move(raw_segments));
  if (HasUnsynchronizedCrossStreamDep(atomic_segments)) {
    ClearCapturedDeferredStorages(captured, StorageClearMode::kAborted)
        .IgnoreError();  // IGNORE_ERROR_OK=raising sync error below
    TT_CHECK_THROW(false, error::kFailedPrecondition)
        << "cross-stream tensor dependency during graph capture requires "
           "synchronizing streams via Event.record() and Stream.wait_event()";
    return;
  }
  TT_THROW_IF_ERROR(ClearCapturedDeferredStorages(captured));

  SegmentLivenessResult liveness =
      ComputeSegmentLiveness(atomic_segments, captured);
  SyncEventRemap sync_remap = PruneAndRemapSyncEvents(
      atomic_segments, raw_queues.size(), raw_sync_events.size());
  CaptureFinalizeContext ctx{
      .atomic_segments = std::move(atomic_segments),
      .liveness = std::move(liveness),
      .sync_remap = std::move(sync_remap),
      .skinny_offload = GetSkinnySparseCoreOffloadMode(),
      .captured = &captured,
  };

  queues_.clear();
  queues_.reserve(raw_queues.size());
  for (const CapturedQueueState& q : raw_queues) {
    queues_.push_back(CapturedQueue{
        .stream_id = q.stream_id,
        .core_pinning_mode = q.core_pinning_mode,
    });
  }
  num_sync_events_ = ctx.sync_remap.active_count;
  timeline_.clear();
  inputs_.clear();
  captured_stages_.clear();

  for (size_t seg_idx = 0; seg_idx < ctx.atomic_segments.size(); ++seg_idx) {
    AppendCapturedSegmentLocked(seg_idx, ctx);
  }

  writes_.clear();
  writes_.reserve(captured.writes.size());
  for (const CapturedStorageWrite& write : captured.writes) {
    writes_.push_back(StorageWrite{
        .source = ResolveCapturedBufferLocked(write.final_buffer, captured,
                                              ctx.sources),
        .target = write.storage,
        .shape = Shape(CopyIntVector(write.final_buffer.dimensions()),
                       write.final_buffer.element_type()),
        .size_bytes = PhysicalByteSize(write.final_buffer)});
  }

  has_captured_graph_ = true;
  if (!keep_graph_) {
    InstantiateLocked();
  }
  capture_ended_ = true;
}

void TpuGraphImpl::capture_end() {
  // Ends exited-owner orphaned captures once this capture ends and `mu_` is
  // released (using the lock-free fast path when no orphans exist, and without
  // aborting an unrelated live orphan on early throw).
  const absl::Cleanup end_orphaned_captures = [] {
    MaybeEndOrphanedGraphCaptures();
  };
  absl::MutexLock lock(mu_);
  if (capture_ == nullptr) {
    TT_CHECK_THROW(false, error::kFailedPrecondition)
        << "capture_end() called without a matching capture_begin()";
    return;
  }
  TT_CHECK_THROW(IsCapturedByCurrentThreadLocked(), error::kFailedPrecondition)
      << "capture must end on the thread it began on";
  // Like CUDA graph capture, capture continues after this error, so that it can
  // still end on the capture stream.
  const auto [end_device_index, end_stream_id] = GetCurrentDeviceStreamId();
  TT_CHECK_THROW(end_device_index == capture_device_index_ &&
                     end_stream_id == capture_stream_id_,
                 error::kFailedPrecondition)
      << "capture must end on the same device and stream it began on";

  for (const CapturedQueueState& q : capture_->queues) {
    if (!IsStreamCapturedByCurrentThread(capture_device_index_, q.stream_id)) {
      AbortGraphCapture(std::move(capture_));
      TT_CHECK_THROW(  // ERROR_COV_INFEASIBLE=Internal test stream reset only.
          false, error::kFailedPrecondition)
          << "cannot end graph capture because the capture stream state was "
             "cleared";
      return;
    }
  }

  for (const CapturedQueueState& q : capture_->queues) {
    const absl::Status capture_error =
        GetStreamGraphCaptureError(capture_device_index_, q.stream_id);
    if (!capture_error.ok()) {
      AbortGraphCapture(std::move(capture_));
      TT_CHECK_THROW(false, error::kFailedPrecondition)
          << "graph capture failed because of an earlier error during capture: "
          << capture_error.message();
      return;
    }
  }

  for (uint32_t q = 1; q < capture_->queues.size(); ++q) {
    FlushEnrolledQueueDeferredOps(*capture_, q);
  }

  EnsureClockSize(capture_->queues[0].clock, capture_->queues.size());
  for (uint32_t q = 1; q < capture_->queues.size(); ++q) {
    if (capture_->queues[0].clock[q] < capture_->queues[q].latest_step) {
      AbortGraphCapture(std::move(capture_));
      TT_CHECK_THROW(false, error::kFailedPrecondition)
          << "all forked streams must join back to the capture stream before "
             "capture_end()";
      return;
    }
  }

  if (const absl::Status rng_status =
          FinalizeCurrentThreadGraphCaptureGenerators();
      !rng_status.ok()) {
    AbortGraphCapture(std::move(capture_));
    TT_THROW_IF_ERROR(rng_status);
    return;
  }
  FlushEnrolledQueueDeferredOps(*capture_, 0);
  FinishCaptureEndLocked();
}

void TpuGraphImpl::instantiate() {
  absl::MutexLock lock(mu_);
  TT_CHECK_THROW(capture_ended_, error::kFailedPrecondition)
      << "capture_end() must be called before instantiate()";
  if (instantiated_) {
    TT_CHECK_THROW(has_captured_graph_, error::kFailedPrecondition)
        << "instantiate() cannot be called explicitly because the captured "
           "graph was already instantiated and discarded (pass keep_graph=True "
           "or call enable_debug_mode() before capture)";
  }
  InstantiateLocked();
}

void TpuGraphImpl::InstantiateLocked() {
  ResetExecutionGraphStateLocked();
  const CompilationSpec& compilation_spec =
      compilation_context_->compilation_specs().at(
          CompilationMode::kFastRuntime);
  std::unique_ptr<mlir::MLIRContext> mlir_context;

  // Executables compile in the background, so starting all eager compilations
  // before waiting for any compiles the stages concurrently.
  std::vector<std::optional<CompiledTraversal>> compiled_traversals(
      captured_stages_.size());
  for (size_t stage_idx = 0; stage_idx < captured_stages_.size(); ++stage_idx) {
    const CapturedStage& stage = captured_stages_[stage_idx];
    if (stage.traversal == nullptr) {
      continue;
    }
    if (mlir_context == nullptr) {
      mlir_context = MakeMlirContext();
    }
    TT_ASSIGN_OR_THROW(CompiledTraversal compiled,
                       CompileCapturedTraversal(*stage.traversal, *mlir_context,
                                                compilation_spec));
    compiled_traversals[stage_idx] = std::move(compiled);
  }

  std::vector<CompiledStage> compiled_stages;
  compiled_stages.reserve(captured_stages_.size());
  for (size_t stage_idx = 0; stage_idx < captured_stages_.size(); ++stage_idx) {
    const CapturedStage& stage = captured_stages_[stage_idx];
    if (stage.traversal != nullptr) {
      CompiledTraversal& compiled = *compiled_traversals[stage_idx];
      compiled_stages.push_back(CompiledStage{
          .executables = CollectCompiledTraversalExecutables(compiled),
          .arg_sources = stage.arg_sources,
          .output_shapes = stage.output_shapes,
          .task_name =
              absl::StrCat("tpu_graph_", compiled.compilation_cache_key),
      });
    } else {
      std::vector<SharedLoadedExecutableWithMetadata> executables{
          SharedLoadedExecutableWithMetadata(stage.precompiled_executable)};
      compiled_stages.push_back(CompiledStage{
          .executables = std::move(executables),
          .arg_sources = stage.arg_sources,
          .output_shapes = stage.output_shapes,
          .task_name = stage.task_name.empty()
                           ? absl::StrCat("tpu_graph_precompiled_", stage_idx)
                           : stage.task_name,
      });
    }
  }
  compiled_stages_ = std::move(compiled_stages);

  if (!keep_graph_) {
    captured_stages_.clear();
    has_captured_graph_ = false;
  }
  instantiated_ = true;
}

std::vector<std::optional<DeviceBufferRef>>
TpuGraphImpl::ValidateAndStageStorageInputsLocked() const {
  std::vector<std::optional<DeviceBufferRef>> staged(inputs_.size());
  for (size_t i = 0; i < inputs_.size(); ++i) {
    if (const auto* storage_input = std::get_if<StorageInput>(&inputs_[i])) {
      TT_ASSIGN_OR_THROW(
          staged[i],
          ReadStorageInput(storage_input->storage, storage_input->placeholder));
    } else {
      TT_THROW_IF_ERROR(
          ValidateHostInput(std::get<HostInput>(inputs_[i]).host));
    }
  }

  for (const StorageWrite& write : writes_) {
    TT_THROW_IF_ERROR(ValidateStorageWritable(write.target));
    TT_ASSIGN_OR_THROW(const DeviceBufferRef target_buffer,
                       GetBaseBuffer(write.target));
    const size_t target_bytes = PhysicalByteSize(target_buffer);
    TT_CHECK_THROW(target_bytes == write.size_bytes, error::kFailedPrecondition)
        << "cannot replay a graph because an output tensor storage was resized "
        << "from " << write.size_bytes << " to " << target_bytes
        << " bytes after capture";
  }
  return staged;
}

namespace {

bool AreAllShapesStatic(absl::Span<const xla::Shape> shapes) {
  for (const xla::Shape& shape : shapes) {
    if (!shape.is_static()) {
      return false;
    }
  }
  return true;
}

bool HasPinnedHostOutputMemoryKind(
    const xla::PjRtLoadedExecutable& executable) {
  const absl::StatusOr<std::vector<std::vector<std::string_view>>>
      output_memory_kinds = executable.GetOutputMemoryKinds();
  if (!output_memory_kinds.ok()) {
    return true;
  }
  if (output_memory_kinds->empty()) {
    return false;
  }
  for (const std::string_view kind : output_memory_kinds->front()) {
    if (kind == "pinned_host") {
      return true;
    }
  }
  return false;
}

const void* GetStorageSlotKey(const c10::Storage& storage) {
  return storage.data_ptr().get();
}

void MaterializeDeferredStagedInputs(
    absl::Span<const std::optional<DeviceBufferRef>> staged_inputs) {
  std::vector<DeviceBufferRef> deferred_inputs;
  for (const std::optional<DeviceBufferRef>& input : staged_inputs) {
    if (input.has_value() && input->is_deferred()) {
      deferred_inputs.push_back(*input);
    }
  }
  if (!deferred_inputs.empty()) {
    TT_THROW_IF_ERROR(Materialize(
        deferred_inputs, MaterializationReason::kCompileModeExecution));
  }
}

struct IndexedBufferUpdate {
  size_t index = 0;
  DeviceBufferRef buffer;
};

struct IndexedHostPtrUpdate {
  size_t index = 0;
  const void* ptr = nullptr;
};

}  // namespace

struct TpuGraphImpl::GraphBufferBinding {
  xla::PjRtBuffer* absl_nonnull ptr;
  GraphBufferOwnership ownership = GraphBufferOwnership::kExternal;
};

struct TpuGraphImpl::PendingSlotBinding {
  size_t arg_idx = 0;
  size_t target_idx = 0;
};

struct TpuGraphImpl::StageBuildArgs {
  std::vector<xla::PjRtBuffer*> inputs;
  std::vector<GraphBufferOwnership> input_ownerships;
  std::vector<const xla::Shape*> known_shapes;
  std::vector<PendingSlotBinding> pending_storage_input_slots;
  std::vector<PendingSlotBinding> pending_direct_write_input_slots;
};

struct TpuGraphImpl::TailWriteSource {
  GraphBufferBinding binding;
  std::optional<size_t> external_storage_input_idx;
};

struct TpuGraphImpl::ExecutionGraphBuildState {
  PjRtExecutionGraphBuilder builder;
  bool use_multi_queue = false;
  std::vector<uint32_t> builder_queue_ids;
  std::vector<uint32_t> builder_sync_event_ids;
  std::vector<xla::PjRtBuffer*> raw_storage_input_ptrs;
  absl::flat_hash_set<const void*> input_storage_slots;
  absl::flat_hash_set<const void*> written_storage_slots;
  absl::flat_hash_map<const void*, size_t> write_slot_counts;
  std::vector<std::vector<std::vector<size_t>>> stage_output_write_indices;
  std::vector<bool> is_direct_stage_output;
  std::vector<std::vector<std::optional<size_t>>> direct_write_for_stage_output;
  std::vector<std::optional<GraphBufferBinding>> input_graph_bindings;
  std::vector<std::optional<GraphBufferBinding>> passthrough_input_bindings;
  std::vector<std::vector<std::optional<GraphBufferBinding>>>
      stage_output_bindings;
  std::vector<std::optional<DeviceBufferRef>> bound_storage_inputs;
  std::vector<std::vector<GraphSlotRef>> input_bound_slots;
  std::vector<std::vector<size_t>> input_consumer_stages;
  std::vector<const void*> bound_host_ptrs;
  std::vector<uint32_t> host_copy_node_ids;
  std::vector<DeviceBufferRef> bound_constant_refs;
  std::vector<std::optional<DeviceBufferRef>> persistent_outputs;
  std::vector<std::vector<GraphSlotRef>> write_bound_slots;
  std::vector<absl_nonnull std::unique_ptr<xla::PjRtBuffer>> scratch_buffers;

  ExecutionGraphBuildState(PjRtExecutionGraphBuilder graph_builder,
                           size_t num_queues, uint32_t num_sync_events,
                           size_t num_inputs, size_t num_stages,
                           size_t num_writes)
      : builder(std::move(graph_builder)),
        builder_queue_ids(num_queues, 0),
        builder_sync_event_ids(num_sync_events, 0),
        raw_storage_input_ptrs(num_inputs, nullptr),
        stage_output_write_indices(num_stages),
        is_direct_stage_output(num_writes, false),
        direct_write_for_stage_output(num_stages),
        input_graph_bindings(num_inputs),
        passthrough_input_bindings(num_inputs),
        stage_output_bindings(num_stages),
        bound_storage_inputs(num_inputs),
        input_bound_slots(num_inputs),
        input_consumer_stages(num_inputs),
        bound_host_ptrs(num_inputs, nullptr),
        host_copy_node_ids(num_inputs, 0),
        persistent_outputs(num_writes),
        write_bound_slots(num_writes) {}
};

struct TpuGraphImpl::ExecutionGraphReplayState {
  std::vector<PjRtGraphBufferPatch> buffer_patches;
  std::vector<PjRtGraphHostPointerPatch> host_patches;
  std::vector<DeviceBufferRef> newly_retired;
  std::vector<IndexedBufferUpdate> updated_storage_inputs;
  std::vector<IndexedHostPtrUpdate> updated_host_ptrs;
  std::vector<IndexedBufferUpdate> updated_outputs;
  absl::flat_hash_set<size_t> stages_needing_layout_validation;
};

bool TpuGraphImpl::IsInputSupportedInExecutionGraph(const Input& input) {
  if (const auto* storage_input = std::get_if<StorageInput>(&input)) {
    return !storage_input->placeholder.is_pinned_host();
  }
  const auto& host_input = std::get<HostInput>(input);
  return host_input.host.nbytes() > 0 &&
         !host_input.placeholder.is_pinned_host() &&
         host_input.placeholder.element_type() != mlir::ElementType::F4E2M1FN;
}

bool TpuGraphImpl::IsStageSupportedInExecutionGraph(
    const CompiledStage& stage) {
  if (stage.executables.size() != 1) {
    return false;
  }
  const SharedLoadedExecutableWithMetadata& executable = stage.executables[0];
  if (executable->unbounded_dynamic_execution_metadata().has_value()) {
    return false;
  }
  const absl::Span<const xla::Shape> output_device_shapes =
      executable->output_device_shapes();
  if (output_device_shapes.size() != stage.output_shapes.size() ||
      !AreAllShapesStatic(output_device_shapes)) {
    return false;
  }
  if (HasPinnedHostOutputMemoryKind(*executable->GetLoadedExecutable())) {
    return false;
  }
  return QueryExecutableGraphSupport(*executable->GetLoadedExecutable())
      .is_supported;
}

bool TpuGraphImpl::CanLowerToExecutionGraphLocked() const {
  if (!IsExecutionGraphExtensionAvailable()) {
    return false;
  }
  for (const Input& input : inputs_) {
    if (!IsInputSupportedInExecutionGraph(input)) {
      return false;
    }
  }
  for (const CompiledStage& stage : compiled_stages_) {
    if (!IsStageSupportedInExecutionGraph(stage)) {
      return false;
    }
  }
  return true;
}

absl::StatusOr<bool> TpuGraphImpl::StageGraphInputBuffersLocked(
    absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
    ExecutionGraphBuildState& state) const {
  for (size_t i = 0; i < inputs_.size(); ++i) {
    if (!staged_inputs[i].has_value()) {
      continue;
    }
    if (staged_inputs[i]->is_pinned_host()) {
      return false;
    }
    TT_ASSIGN_OR_RETURN(state.raw_storage_input_ptrs[i],
                        staged_inputs[i]->AwaitBuffer());
  }
  return true;
}

bool TpuGraphImpl::ShouldUseMultiQueueExecutionGraphLocked(
    const QueueTargetPolicy target_policy) const {
  if (queues_.size() <= 1) {
    return false;
  }
  if (target_policy == QueueTargetPolicy::kUseStreamPinning &&
      absl::c_any_of(
          absl::MakeConstSpan(queues_).subspan(1), [](const CapturedQueue& q) {
            return q.core_pinning_mode == CorePinningMode::kSparseCore;
          })) {
    return true;
  }
  return absl::c_any_of(timeline_, [](const TimelineItem& item) {
    return std::holds_alternative<HostCopyTimelineItem>(item);
  });
}

bool TpuGraphImpl::InitGraphQueuesAndSyncEventsLocked(
    const QueueTargetPolicy target_policy,
    ExecutionGraphBuildState& state) const {
  // Coalesce multi-stream TensorCore-only compute DAGs onto queue 0 (in
  // validated topological `timeline_` order) so hardware continuation batching
  // executes the entire graph as a single resident `ProgramGraph` without
  // host-side sync-event barriers; retain separate queues only when SparseCore
  // MPMD pinning or host-to-device DMA overlap can execute concurrently.
  state.use_multi_queue =
      ShouldUseMultiQueueExecutionGraphLocked(target_policy);
  if (!state.use_multi_queue) {
    return true;
  }
  for (size_t q = 1; q < queues_.size(); ++q) {
    const CorePinningMode target_mode =
        target_policy == QueueTargetPolicy::kUseStreamPinning
            ? queues_[q].core_pinning_mode
            : CorePinningMode::kUnpinned;
    const absl::StatusOr<uint32_t> q_id_or =
        state.builder.CreateQueue(target_mode);
    if (!q_id_or.ok()) {
      ABSL_VLOG(1) << "[TpuGraphImpl] CreateQueue rejected: "
                   << q_id_or.status();
      return false;
    }
    state.builder_queue_ids[q] = *q_id_or;
  }
  for (uint32_t e = 0; e < num_sync_events_; ++e) {
    const absl::StatusOr<uint32_t> ev_id_or =
        state.builder.CreateSyncEvent(GraphSyncEventScope::kInternal);
    if (!ev_id_or.ok()) {
      ABSL_VLOG(1) << "[TpuGraphImpl] CreateSyncEvent rejected: "
                   << ev_id_or.status();
      return false;
    }
    state.builder_sync_event_ids[e] = *ev_id_or;
  }
  return true;
}

void TpuGraphImpl::AnalyzeGraphStorageSlotsLocked(
    ExecutionGraphBuildState& state) const {
  for (const Input& input : inputs_) {
    if (const auto* storage_input = std::get_if<StorageInput>(&input)) {
      state.input_storage_slots.insert(
          GetStorageSlotKey(storage_input->storage));
    }
  }
  for (size_t s = 0; s < compiled_stages_.size(); ++s) {
    state.stage_output_write_indices[s].resize(
        compiled_stages_[s].output_shapes.size());
  }
  for (size_t w = 0; w < writes_.size(); ++w) {
    const void* const slot_key = GetStorageSlotKey(writes_[w].target);
    state.written_storage_slots.insert(slot_key);
    ++state.write_slot_counts[slot_key];
    if (const auto* stage_ref =
            std::get_if<StageOutputRef>(&writes_[w].source)) {
      state
          .stage_output_write_indices[stage_ref->stage_idx]
                                     [stage_ref->output_idx]
          .push_back(w);
    }
  }
}

bool TpuGraphImpl::IsInputReferencedByWriteLocked(const size_t inp_idx) const {
  for (const StorageWrite& write : writes_) {
    const auto* input_ref = std::get_if<InputRef>(&write.source);
    if (input_ref != nullptr && input_ref->input_idx == inp_idx) {
      return true;
    }
  }
  return false;
}

absl::Status TpuGraphImpl::BindGraphHostInputLocked(
    const size_t inp_idx, const HostInput& host_input,
    ExecutionGraphBuildState& state) const {
  const xla::PrimitiveType xla_type =
      ConvertTo<xla::PrimitiveType>(host_input.placeholder.element_type());
  TT_ASSIGN_OR_RETURN(absl_nonnull std::unique_ptr<xla::PjRtBuffer> scratch,
                      CreateUninitializedPjRtBufferWithDefaultLayout(
                          xla_type, host_input.placeholder.dimensions()));
  xla::PjRtBuffer* const scratch_ptr = scratch.get();
  state.scratch_buffers.push_back(std::move(scratch));
  const GraphBufferBinding binding{
      .ptr = scratch_ptr,
      .ownership = GraphBufferOwnership::kInternalScratch,
  };
  state.input_graph_bindings[inp_idx] = binding;
  state.passthrough_input_bindings[inp_idx] = binding;
  return absl::OkStatus();
}

absl::StatusOr<bool> TpuGraphImpl::BindGraphStorageInputLocked(
    const size_t inp_idx, const StorageInput& storage_input,
    const DeviceBufferRef& staged_ref, ExecutionGraphBuildState& state) const {
  state.bound_storage_inputs[inp_idx] = staged_ref;
  xla::PjRtBuffer* const raw_ptr = state.raw_storage_input_ptrs[inp_idx];
  const GraphBufferBinding external_binding{
      .ptr = raw_ptr,
      .ownership = GraphBufferOwnership::kExternal,
  };
  state.input_graph_bindings[inp_idx] = external_binding;

  const bool needs_snapshot = IsInputReferencedByWriteLocked(inp_idx) &&
                              state.written_storage_slots.contains(
                                  GetStorageSlotKey(storage_input.storage)) &&
                              staged_ref.size_bytes() > 0;
  if (!needs_snapshot) {
    state.passthrough_input_bindings[inp_idx] = external_binding;
    return true;
  }

  // Snapshot read-write pass-through inputs (such as tensor swaps) into
  // internal scratch before tail commits overwrite their storage.
  TT_ASSIGN_OR_RETURN(
      absl_nonnull std::unique_ptr<xla::PjRtBuffer> snap_buf,
      CreateUninitializedPjRtBuffer(raw_ptr->on_device_shape()));
  xla::PjRtBuffer* const snap_ptr = snap_buf.get();
  state.scratch_buffers.push_back(std::move(snap_buf));
  const absl::StatusOr<uint32_t> snap_node_id_or =
      state.builder.AddDeviceToDeviceCopyNode({
          .queue_id = 0,
          .src_buffer = raw_ptr,
          .src_ownership = GraphBufferOwnership::kExternal,
          .dst_buffer = snap_ptr,
          .dst_ownership = GraphBufferOwnership::kInternalScratch,
      });
  if (!snap_node_id_or.ok()) {
    ABSL_VLOG(1) << "[TpuGraphImpl] AddDeviceToDeviceCopyNode rejected: "
                 << snap_node_id_or.status();
    return false;
  }
  state.input_bound_slots[inp_idx].push_back(GraphSlotRef{
      .node_id = *snap_node_id_or,
      .slot_kind = GraphBufferSlotKind::kInput,
      .slot_index = 0,
  });
  state.passthrough_input_bindings[inp_idx] = GraphBufferBinding{
      .ptr = snap_ptr,
      .ownership = GraphBufferOwnership::kInternalScratch,
  };
  return true;
}

absl::StatusOr<bool> TpuGraphImpl::BindAllGraphInputsLocked(
    absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
    ExecutionGraphBuildState& state) const {
  for (size_t inp_idx = 0; inp_idx < inputs_.size(); ++inp_idx) {
    if (const auto* host_input = std::get_if<HostInput>(&inputs_[inp_idx])) {
      TT_RETURN_IF_ERROR(BindGraphHostInputLocked(inp_idx, *host_input, state));
      continue;
    }
    const auto& storage_input = std::get<StorageInput>(inputs_[inp_idx]);
    TT_ASSIGN_OR_RETURN(const bool ok, BindGraphStorageInputLocked(
                                           inp_idx, storage_input,
                                           *staged_inputs[inp_idx], state));
    if (!ok) {
      return false;
    }
  }
  return true;
}

bool TpuGraphImpl::CanWriteDirectlyFromStageLocked(
    const size_t write_idx, const ExecutionGraphBuildState& state) const {
  const auto* stage_ref =
      std::get_if<StageOutputRef>(&writes_[write_idx].source);
  if (stage_ref == nullptr || writes_[write_idx].size_bytes == 0) {
    return false;
  }
  const void* const target_slot = GetStorageSlotKey(writes_[write_idx].target);
  if (state.input_storage_slots.contains(target_slot)) {
    return false;
  }
  const auto count_it = state.write_slot_counts.find(target_slot);
  return state.stage_output_write_indices[stage_ref->stage_idx]
                                         [stage_ref->output_idx]
                                             .size() == 1 &&
         count_it != state.write_slot_counts.end() && count_it->second == 1;
}

absl::Status TpuGraphImpl::AllocateDirectStageOutputsLocked(
    ExecutionGraphBuildState& state) const {
  for (size_t s = 0; s < compiled_stages_.size(); ++s) {
    state.direct_write_for_stage_output[s].resize(
        compiled_stages_[s].output_shapes.size());
  }
  for (size_t w = 0; w < writes_.size(); ++w) {
    if (!CanWriteDirectlyFromStageLocked(w, state)) {
      continue;
    }
    const auto& stage_ref = std::get<StageOutputRef>(writes_[w].source);
    const xla::Shape& out_device_shape =
        compiled_stages_[stage_ref.stage_idx]
            .executables[0]
            ->output_device_shapes()[stage_ref.output_idx];
    TT_ASSIGN_OR_RETURN(absl_nonnull std::unique_ptr<xla::PjRtBuffer> out_pjrt,
                        CreateUninitializedPjRtBuffer(out_device_shape));
    TT_ASSIGN_OR_RETURN(
        DeviceBufferRef out_ref,
        DeviceBufferList::CreateMaterialized(std::move(out_pjrt)));
    state.persistent_outputs[w] = std::move(out_ref);
    state.is_direct_stage_output[w] = true;
    state.direct_write_for_stage_output[stage_ref.stage_idx]
                                       [stage_ref.output_idx] = w;
  }
  return absl::OkStatus();
}

absl::StatusOr<bool> TpuGraphImpl::AppendSingleStageArgLocked(
    const size_t stage_idx, const size_t arg_idx, const ArgSource& source,
    absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
    StageBuildArgs& stage_args, ExecutionGraphBuildState& state) const {
  if (const auto* input_ref = std::get_if<InputRef>(&source)) {
    const size_t inp_idx = input_ref->input_idx;
    const GraphBufferBinding& binding = *state.input_graph_bindings[inp_idx];
    stage_args.inputs.push_back(binding.ptr);
    stage_args.input_ownerships.push_back(binding.ownership);
    if (!staged_inputs[inp_idx].has_value()) {
      stage_args.known_shapes.push_back(&binding.ptr->on_device_shape());
      return true;
    }
    stage_args.known_shapes.push_back(
        staged_inputs[inp_idx]->known_device_shape());
    stage_args.pending_storage_input_slots.push_back(
        PendingSlotBinding{.arg_idx = arg_idx, .target_idx = inp_idx});
    std::vector<size_t>& consumers = state.input_consumer_stages[inp_idx];
    if (consumers.empty() || consumers.back() != stage_idx) {
      consumers.push_back(stage_idx);
    }
    return true;
  }

  if (const auto* stage_ref = std::get_if<StageOutputRef>(&source)) {
    const GraphBufferBinding& producer =
        *state.stage_output_bindings[stage_ref->stage_idx]
                                    [stage_ref->output_idx];
    stage_args.inputs.push_back(producer.ptr);
    stage_args.input_ownerships.push_back(producer.ownership);
    stage_args.known_shapes.push_back(
        &compiled_stages_[stage_ref->stage_idx]
             .executables[0]
             ->output_device_shapes()[stage_ref->output_idx]);
    if (const std::optional<size_t> direct_w =
            state.direct_write_for_stage_output[stage_ref->stage_idx]
                                               [stage_ref->output_idx];
        direct_w.has_value()) {
      stage_args.pending_direct_write_input_slots.push_back(
          PendingSlotBinding{.arg_idx = arg_idx, .target_idx = *direct_w});
    }
    return true;
  }

  const auto& const_ref = std::get<DeviceBufferRef>(source);
  if (const_ref.is_pinned_host()) {
    return false;
  }
  TT_ASSIGN_OR_RETURN(xla::PjRtBuffer * const_ptr, const_ref.AwaitBuffer());
  state.bound_constant_refs.push_back(const_ref);
  stage_args.inputs.push_back(const_ptr);
  stage_args.input_ownerships.push_back(GraphBufferOwnership::kExternal);
  stage_args.known_shapes.push_back(const_ref.known_device_shape());
  return true;
}

absl::Status TpuGraphImpl::AllocateStageOutputBindingsLocked(
    const size_t stage_idx, absl::Span<const xla::Shape> out_device_shapes,
    std::vector<xla::PjRtBuffer*>& stage_outputs,
    std::vector<GraphBufferOwnership>& stage_output_ownerships,
    ExecutionGraphBuildState& state) const {
  stage_outputs.reserve(out_device_shapes.size());
  stage_output_ownerships.reserve(out_device_shapes.size());
  state.stage_output_bindings[stage_idx].resize(out_device_shapes.size());

  for (size_t out_idx = 0; out_idx < out_device_shapes.size(); ++out_idx) {
    if (const std::optional<size_t> direct_w =
            state.direct_write_for_stage_output[stage_idx][out_idx];
        direct_w.has_value()) {
      TT_ASSIGN_OR_RETURN(xla::PjRtBuffer * out_ptr,
                          state.persistent_outputs[*direct_w]->AwaitBuffer());
      stage_outputs.push_back(out_ptr);
      stage_output_ownerships.push_back(GraphBufferOwnership::kExternal);
      state.stage_output_bindings[stage_idx][out_idx] = GraphBufferBinding{
          .ptr = out_ptr,
          .ownership = GraphBufferOwnership::kExternal,
      };
      continue;
    }
    TT_ASSIGN_OR_RETURN(
        absl_nonnull std::unique_ptr<xla::PjRtBuffer> scratch_out,
        CreateUninitializedPjRtBuffer(out_device_shapes[out_idx]));
    xla::PjRtBuffer* const scratch_ptr = scratch_out.get();
    state.scratch_buffers.push_back(std::move(scratch_out));
    stage_outputs.push_back(scratch_ptr);
    stage_output_ownerships.push_back(GraphBufferOwnership::kInternalScratch);
    state.stage_output_bindings[stage_idx][out_idx] = GraphBufferBinding{
        .ptr = scratch_ptr,
        .ownership = GraphBufferOwnership::kInternalScratch,
    };
  }
  return absl::OkStatus();
}

void TpuGraphImpl::RecordStageSlotBindings(const uint32_t exec_node_id,
                                           const size_t stage_idx,
                                           const size_t num_outputs,
                                           const StageBuildArgs& stage_args,
                                           ExecutionGraphBuildState& state) {
  for (const PendingSlotBinding& slot :
       stage_args.pending_storage_input_slots) {
    state.input_bound_slots[slot.target_idx].push_back(GraphSlotRef{
        .node_id = exec_node_id,
        .slot_kind = GraphBufferSlotKind::kInput,
        .slot_index = slot.arg_idx,
    });
  }
  for (const PendingSlotBinding& slot :
       stage_args.pending_direct_write_input_slots) {
    state.write_bound_slots[slot.target_idx].push_back(GraphSlotRef{
        .node_id = exec_node_id,
        .slot_kind = GraphBufferSlotKind::kInput,
        .slot_index = slot.arg_idx,
    });
  }
  for (size_t out_idx = 0; out_idx < num_outputs; ++out_idx) {
    if (const std::optional<size_t> direct_w =
            state.direct_write_for_stage_output[stage_idx][out_idx];
        direct_w.has_value()) {
      state.write_bound_slots[*direct_w].push_back(GraphSlotRef{
          .node_id = exec_node_id,
          .slot_kind = GraphBufferSlotKind::kOutput,
          .slot_index = out_idx,
      });
    }
  }
}

absl::StatusOr<bool> TpuGraphImpl::AddSingleStageToGraphLocked(
    const size_t stage_idx, const uint32_t builder_queue_id,
    absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
    ExecutionGraphBuildState& state) const {
  const CompiledStage& stage = compiled_stages_[stage_idx];
  const SharedLoadedExecutableWithMetadata& executable = stage.executables[0];

  StageBuildArgs stage_args;
  stage_args.inputs.reserve(stage.arg_sources.size());
  stage_args.input_ownerships.reserve(stage.arg_sources.size());
  stage_args.known_shapes.reserve(stage.arg_sources.size());

  for (size_t arg_idx = 0; arg_idx < stage.arg_sources.size(); ++arg_idx) {
    TT_ASSIGN_OR_RETURN(const bool ok,
                        AppendSingleStageArgLocked(
                            stage_idx, arg_idx, stage.arg_sources[arg_idx],
                            staged_inputs, stage_args, state));
    if (!ok) {
      return false;
    }
  }

  // Surface user-facing layout mismatch errors rather than falling back.
  TT_RETURN_IF_ERROR(ValidateArgumentLayouts(*executable, stage_args.inputs,
                                             stage_args.known_shapes));

  const absl::Span<const xla::Shape> out_device_shapes =
      executable->output_device_shapes();
  std::vector<xla::PjRtBuffer*> stage_outputs;
  std::vector<GraphBufferOwnership> stage_output_ownerships;
  TT_RETURN_IF_ERROR(AllocateStageOutputBindingsLocked(
      stage_idx, out_device_shapes, stage_outputs, stage_output_ownerships,
      state));

  const absl::StatusOr<uint32_t> exec_node_id_or =
      state.builder.AddExecutableNode({
          .queue_id = builder_queue_id,
          .executable = executable->GetLoadedExecutable(),
          .inputs = stage_args.inputs,
          .outputs = stage_outputs,
          .input_ownerships = stage_args.input_ownerships,
          .output_ownerships = stage_output_ownerships,
      });
  if (!exec_node_id_or.ok()) {
    ABSL_VLOG(1) << "[TpuGraphImpl] AddExecutableNode rejected: "
                 << exec_node_id_or.status();
    return false;
  }

  RecordStageSlotBindings(*exec_node_id_or, stage_idx, out_device_shapes.size(),
                          stage_args, state);
  return true;
}

absl::StatusOr<bool> TpuGraphImpl::AddTimelineItemToGraphLocked(
    const TimelineItem& item,
    absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
    ExecutionGraphBuildState& state) const {
  if (const auto* host_item = std::get_if<HostCopyTimelineItem>(&item)) {
    const size_t inp_idx = host_item->input_idx;
    const auto& host_input = std::get<HostInput>(inputs_[inp_idx]);
    const void* const host_ptr = host_input.host.const_data_ptr();
    const absl::StatusOr<uint32_t> h2d_node_id_or =
        state.builder.AddHostToDeviceCopyNode({
            .queue_id = state.builder_queue_ids[host_item->queue_id],
            .src_host_ptr = host_ptr,
            .dst_buffer = state.input_graph_bindings[inp_idx]->ptr,
            .dst_ownership = GraphBufferOwnership::kInternalScratch,
        });
    if (!h2d_node_id_or.ok()) {
      ABSL_VLOG(1) << "[TpuGraphImpl] AddHostToDeviceCopyNode rejected: "
                   << h2d_node_id_or.status();
      return false;
    }
    state.bound_host_ptrs[inp_idx] = host_ptr;
    state.host_copy_node_ids[inp_idx] = *h2d_node_id_or;
    return true;
  }
  if (const auto* rec_item = std::get_if<RecordEventTimelineItem>(&item)) {
    if (!state.use_multi_queue) {
      return true;
    }
    const absl::Status status = state.builder.RecordSyncEvent(
        state.builder_queue_ids[rec_item->queue_id],
        state.builder_sync_event_ids[rec_item->sync_event_idx]);
    if (!status.ok()) {
      ABSL_VLOG(1) << "[TpuGraphImpl] RecordSyncEvent rejected: " << status;
      return false;
    }
    return true;
  }
  if (const auto* wait_item = std::get_if<WaitEventTimelineItem>(&item)) {
    if (!state.use_multi_queue) {
      return true;
    }
    const absl::Status status = state.builder.WaitSyncEvent(
        state.builder_queue_ids[wait_item->queue_id],
        state.builder_sync_event_ids[wait_item->sync_event_idx]);
    if (!status.ok()) {
      ABSL_VLOG(1) << "[TpuGraphImpl] WaitSyncEvent rejected: " << status;
      return false;
    }
    return true;
  }

  const auto& stage_item = std::get<StageTimelineItem>(item);
  return AddSingleStageToGraphLocked(
      stage_item.stage_idx, state.builder_queue_ids[stage_item.queue_id],
      staged_inputs, state);
}

absl::StatusOr<std::optional<TpuGraphImpl::TailWriteSource>>
TpuGraphImpl::ResolveTailWriteSourceLocked(
    const size_t write_idx,
    absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
    ExecutionGraphBuildState& state) const {
  const ArgSource& source = writes_[write_idx].source;
  if (const auto* stage_ref = std::get_if<StageOutputRef>(&source)) {
    return TailWriteSource{
        .binding = *state.stage_output_bindings[stage_ref->stage_idx]
                                               [stage_ref->output_idx],
    };
  }
  if (const auto* input_ref = std::get_if<InputRef>(&source)) {
    const GraphBufferBinding& binding =
        *state.passthrough_input_bindings[input_ref->input_idx];
    std::optional<size_t> external_idx;
    if (binding.ownership == GraphBufferOwnership::kExternal &&
        staged_inputs[input_ref->input_idx].has_value()) {
      external_idx = input_ref->input_idx;
    }
    return TailWriteSource{
        .binding = binding,
        .external_storage_input_idx = external_idx,
    };
  }

  const auto& const_ref = std::get<DeviceBufferRef>(source);
  if (const_ref.is_pinned_host()) {
    return std::optional<TailWriteSource>();
  }
  TT_ASSIGN_OR_RETURN(xla::PjRtBuffer * const_ptr, const_ref.AwaitBuffer());
  state.bound_constant_refs.push_back(const_ref);
  return TailWriteSource{
      .binding =
          GraphBufferBinding{
              .ptr = const_ptr,
              .ownership = GraphBufferOwnership::kExternal,
          },
  };
}

absl::StatusOr<bool> TpuGraphImpl::BindSingleTailWriteLocked(
    const size_t write_idx,
    absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
    ExecutionGraphBuildState& state) const {
  if (state.is_direct_stage_output[write_idx]) {
    return true;
  }
  if (writes_[write_idx].size_bytes == 0) {
    const xla::PrimitiveType xla_type =
        ConvertTo<xla::PrimitiveType>(writes_[write_idx].shape.dtype());
    TT_ASSIGN_OR_RETURN(absl_nonnull std::unique_ptr<xla::PjRtBuffer> empty,
                        CreateUninitializedPjRtBufferWithDefaultLayout(
                            xla_type, writes_[write_idx].shape.dimensions()));
    TT_ASSIGN_OR_RETURN(state.persistent_outputs[write_idx],
                        DeviceBufferList::CreateMaterialized(std::move(empty)));
    return true;
  }

  TT_ASSIGN_OR_RETURN(
      const std::optional<TailWriteSource> tail_source,
      ResolveTailWriteSourceLocked(write_idx, staged_inputs, state));
  if (!tail_source.has_value()) {
    return false;
  }

  TT_ASSIGN_OR_RETURN(absl_nonnull std::unique_ptr<xla::PjRtBuffer> dst_pjrt,
                      CreateUninitializedPjRtBuffer(
                          tail_source->binding.ptr->on_device_shape()));
  xla::PjRtBuffer* const dst_ptr = dst_pjrt.get();
  TT_ASSIGN_OR_RETURN(
      state.persistent_outputs[write_idx],
      DeviceBufferList::CreateMaterialized(std::move(dst_pjrt)));
  const absl::StatusOr<uint32_t> copy_node_id_or =
      state.builder.AddDeviceToDeviceCopyNode({
          .queue_id = 0,
          .src_buffer = tail_source->binding.ptr,
          .src_ownership = tail_source->binding.ownership,
          .dst_buffer = dst_ptr,
          .dst_ownership = GraphBufferOwnership::kExternal,
      });
  if (!copy_node_id_or.ok()) {
    ABSL_VLOG(1) << "[TpuGraphImpl] AddDeviceToDeviceCopyNode rejected: "
                 << copy_node_id_or.status();
    return false;
  }
  const uint32_t copy_node_id = *copy_node_id_or;
  state.write_bound_slots[write_idx].push_back(GraphSlotRef{
      .node_id = copy_node_id,
      .slot_kind = GraphBufferSlotKind::kOutput,
      .slot_index = 0,
  });
  if (tail_source->external_storage_input_idx.has_value()) {
    state.input_bound_slots[*tail_source->external_storage_input_idx].push_back(
        GraphSlotRef{
            .node_id = copy_node_id,
            .slot_kind = GraphBufferSlotKind::kInput,
            .slot_index = 0,
        });
  }
  return true;
}

void TpuGraphImpl::CommitBuiltExecutionGraphLocked(
    BuiltExecutionGraph built, ExecutionGraphBuildState state) {
  std::vector<DeviceBufferRef> unwrapped_persistent_outputs;
  unwrapped_persistent_outputs.reserve(writes_.size());
  for (std::optional<DeviceBufferRef>& out : state.persistent_outputs) {
    unwrapped_persistent_outputs.push_back(std::move(*out));
  }

  bound_storage_inputs_ = std::move(state.bound_storage_inputs);
  input_bound_slots_ = std::move(state.input_bound_slots);
  input_consumer_stages_ = std::move(state.input_consumer_stages);
  bound_host_ptrs_ = std::move(state.bound_host_ptrs);
  host_copy_node_ids_ = std::move(state.host_copy_node_ids);
  bound_constant_refs_ = std::move(state.bound_constant_refs);
  persistent_outputs_ = std::move(unwrapped_persistent_outputs);
  write_bound_slots_ = std::move(state.write_bound_slots);
  scratch_buffers_ = std::move(state.scratch_buffers);
  exec_graph_ = std::move(built.graph);
  exec_graph_state_ = ExecutionGraphState::kReady;
}

absl::StatusOr<TpuGraphImpl::GraphBuildResult>
TpuGraphImpl::TryBuildExecutionGraphLocked(
    const absl::Span<const std::optional<DeviceBufferRef>> staged_inputs) {
  TT_ASSIGN_OR_RETURN(const GraphBuildResult result,
                      TryBuildExecutionGraphWithTargetPolicyLocked(
                          staged_inputs, QueueTargetPolicy::kUseStreamPinning));
  if (result == GraphBuildResult::kBuilt) {
    return GraphBuildResult::kBuilt;
  }
  const bool has_pinned_secondary_queue =
      queues_.size() > 1 &&
      absl::c_any_of(absl::MakeConstSpan(queues_).subspan(1),
                     [](const CapturedQueue& q) {
                       return q.core_pinning_mode != CorePinningMode::kUnpinned;
                     });
  if (!has_pinned_secondary_queue) {
    return GraphBuildResult::kUnsupported;
  }
  return TryBuildExecutionGraphWithTargetPolicyLocked(
      staged_inputs, QueueTargetPolicy::kForceDefault);
}

absl::StatusOr<TpuGraphImpl::GraphBuildResult>
TpuGraphImpl::TryBuildExecutionGraphWithTargetPolicyLocked(
    const absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
    const QueueTargetPolicy target_policy) {
  absl::StatusOr<PjRtExecutionGraphBuilder> builder_or =
      PjRtExecutionGraphBuilder::Create();
  if (!builder_or.ok()) {
    ABSL_VLOG(1) << "[TpuGraphImpl] Execution graph builder unavailable: "
                 << builder_or.status();
    return GraphBuildResult::kUnsupported;
  }

  ExecutionGraphBuildState state(*std::move(builder_or), queues_.size(),
                                 num_sync_events_, inputs_.size(),
                                 compiled_stages_.size(), writes_.size());
  TT_ASSIGN_OR_RETURN(const bool inputs_staged,
                      StageGraphInputBuffersLocked(staged_inputs, state));
  if (!inputs_staged) {
    return GraphBuildResult::kUnsupported;
  }
  if (!InitGraphQueuesAndSyncEventsLocked(target_policy, state)) {
    return GraphBuildResult::kUnsupported;
  }

  AnalyzeGraphStorageSlotsLocked(state);
  TT_ASSIGN_OR_RETURN(const bool inputs_bound,
                      BindAllGraphInputsLocked(staged_inputs, state));
  if (!inputs_bound) {
    return GraphBuildResult::kUnsupported;
  }

  TT_RETURN_IF_ERROR(AllocateDirectStageOutputsLocked(state));

  for (const TimelineItem& item : timeline_) {
    TT_ASSIGN_OR_RETURN(const bool item_added, AddTimelineItemToGraphLocked(
                                                   item, staged_inputs, state));
    if (!item_added) {
      return GraphBuildResult::kUnsupported;
    }
  }

  for (size_t w = 0; w < writes_.size(); ++w) {
    TT_ASSIGN_OR_RETURN(const bool write_bound,
                        BindSingleTailWriteLocked(w, staged_inputs, state));
    if (!write_bound) {
      return GraphBuildResult::kUnsupported;
    }
  }

  absl::StatusOr<BuiltExecutionGraph> built_or =
      std::move(state.builder).Build();
  if (!built_or.ok()) {
    ABSL_VLOG(1) << "[TpuGraphImpl] Execution graph Build() rejected: "
                 << built_or.status();
    return GraphBuildResult::kUnsupported;
  }

  CommitBuiltExecutionGraphLocked(*std::move(built_or), std::move(state));
  return GraphBuildResult::kBuilt;
}

void TpuGraphImpl::AppendInputBufferPatchesLocked(
    const size_t inp_idx, xla::PjRtBuffer* absl_nonnull const new_ptr,
    const DeviceBufferRef& old_ref, ExecutionGraphReplayState& state) const {
  for (const size_t stage_idx : input_consumer_stages_[inp_idx]) {
    state.stages_needing_layout_validation.insert(stage_idx);
  }
  for (const GraphSlotRef& slot : input_bound_slots_[inp_idx]) {
    state.buffer_patches.push_back(PjRtGraphBufferPatch{
        .node_id = slot.node_id,
        .slot_kind = slot.slot_kind,
        .slot_index = slot.slot_index,
        .new_buffer = new_ptr,
    });
  }
  state.newly_retired.push_back(old_ref);
}

absl::StatusOr<bool> TpuGraphImpl::PatchChangedStorageInputLocked(
    const size_t inp_idx, const DeviceBufferRef& new_ref,
    ExecutionGraphReplayState& state) const {
  const DeviceBufferRef& old_ref = *bound_storage_inputs_[inp_idx];
  if (new_ref == old_ref) {
    return true;
  }
  if (new_ref.is_pinned_host()) {
    return false;
  }
  TT_ASSIGN_OR_RETURN(xla::PjRtBuffer * new_ptr, new_ref.AwaitBuffer());
  TT_ASSIGN_OR_RETURN(xla::PjRtBuffer * old_ptr, old_ref.AwaitBuffer());
  state.updated_storage_inputs.push_back(
      IndexedBufferUpdate{.index = inp_idx, .buffer = new_ref});
  if (new_ptr != old_ptr) {
    AppendInputBufferPatchesLocked(inp_idx, new_ptr, old_ref, state);
  }
  return true;
}

absl::StatusOr<bool> TpuGraphImpl::CollectInputReplayPatchesLocked(
    absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
    ExecutionGraphReplayState& state) const {
  for (size_t inp_idx = 0; inp_idx < inputs_.size(); ++inp_idx) {
    if (const auto* host_input = std::get_if<HostInput>(&inputs_[inp_idx])) {
      const void* const current_ptr = host_input->host.const_data_ptr();
      if (current_ptr != bound_host_ptrs_[inp_idx]) {
        state.host_patches.push_back(PjRtGraphHostPointerPatch{
            .node_id = host_copy_node_ids_[inp_idx],
            .new_host_ptr = current_ptr,
        });
        state.updated_host_ptrs.push_back(
            IndexedHostPtrUpdate{.index = inp_idx, .ptr = current_ptr});
      }
      continue;
    }
    TT_ASSIGN_OR_RETURN(const bool ok,
                        PatchChangedStorageInputLocked(
                            inp_idx, *staged_inputs[inp_idx], state));
    if (!ok) {
      return false;
    }
  }
  return true;
}

absl::Status TpuGraphImpl::ResolveReplayStageArgForLayoutLocked(
    const ArgSource& source, const LoadedExecutableWithMetadata& executable,
    absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
    std::vector<xla::PjRtBuffer*>& stage_inputs,
    std::vector<const xla::Shape*>& known_shapes) const {
  if (const auto* input_ref = std::get_if<InputRef>(&source)) {
    const size_t inp_idx = input_ref->input_idx;
    if (!staged_inputs[inp_idx].has_value()) {
      const xla::Shape& param_shape =
          executable.parameter_device_shapes()[stage_inputs.size()];
      stage_inputs.push_back(nullptr);
      known_shapes.push_back(&param_shape);
      return absl::OkStatus();
    }
    TT_ASSIGN_OR_RETURN(xla::PjRtBuffer * ptr,
                        staged_inputs[inp_idx]->AwaitBuffer());
    stage_inputs.push_back(ptr);
    known_shapes.push_back(staged_inputs[inp_idx]->known_device_shape());
    return absl::OkStatus();
  }

  if (const auto* stage_ref = std::get_if<StageOutputRef>(&source)) {
    stage_inputs.push_back(nullptr);
    known_shapes.push_back(
        &compiled_stages_[stage_ref->stage_idx]
             .executables[0]
             ->output_device_shapes()[stage_ref->output_idx]);
    return absl::OkStatus();
  }

  const auto& const_ref = std::get<DeviceBufferRef>(source);
  TT_ASSIGN_OR_RETURN(xla::PjRtBuffer * ptr, const_ref.AwaitBuffer());
  stage_inputs.push_back(ptr);
  known_shapes.push_back(const_ref.known_device_shape());
  return absl::OkStatus();
}

absl::Status TpuGraphImpl::ValidateSingleStageLayoutForReplayLocked(
    const size_t stage_idx,
    absl::Span<const std::optional<DeviceBufferRef>> staged_inputs) const {
  const CompiledStage& stage = compiled_stages_[stage_idx];
  const SharedLoadedExecutableWithMetadata& executable = stage.executables[0];
  std::vector<xla::PjRtBuffer*> stage_inputs;
  std::vector<const xla::Shape*> known_shapes;
  stage_inputs.reserve(stage.arg_sources.size());
  known_shapes.reserve(stage.arg_sources.size());
  for (const ArgSource& source : stage.arg_sources) {
    TT_RETURN_IF_ERROR(ResolveReplayStageArgForLayoutLocked(
        source, *executable, staged_inputs, stage_inputs, known_shapes));
  }
  return ValidateArgumentLayouts(*executable, stage_inputs, known_shapes);
}

int64_t TpuGraphImpl::CountInternalOutputListRefsLocked(
    const size_t write_idx, const bool target_holds_current,
    absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
    const ExecutionGraphReplayState& state) const {
  const SharedDeviceBufferList& target_list =
      persistent_outputs_[write_idx].device_buffer_list();
  const void* const write_slot = GetStorageSlotKey(writes_[write_idx].target);
  int64_t expected_refs = target_holds_current ? 2 : 1;

  for (size_t inp_idx = 0; inp_idx < inputs_.size(); ++inp_idx) {
    const auto* storage_input = std::get_if<StorageInput>(&inputs_[inp_idx]);
    if (storage_input == nullptr ||
        GetStorageSlotKey(storage_input->storage) != write_slot) {
      continue;
    }
    if (staged_inputs[inp_idx].has_value() &&
        staged_inputs[inp_idx]->device_buffer_list() == target_list) {
      ++expected_refs;
    }
    if (bound_storage_inputs_[inp_idx].has_value() &&
        bound_storage_inputs_[inp_idx]->device_buffer_list() == target_list) {
      ++expected_refs;
    }
  }
  for (const IndexedBufferUpdate& upd : state.updated_storage_inputs) {
    const auto* storage_input = std::get_if<StorageInput>(&inputs_[upd.index]);
    if (storage_input != nullptr &&
        GetStorageSlotKey(storage_input->storage) == write_slot &&
        upd.buffer.device_buffer_list() == target_list) {
      ++expected_refs;
    }
  }
  return expected_refs;
}

bool TpuGraphImpl::HasExternalOutputAliasesLocked(
    const size_t write_idx,
    absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
    const ExecutionGraphReplayState& state) const {
  if (c10::impl::cow::is_cow_data_ptr(writes_[write_idx].target.data_ptr())) {
    return true;
  }
  const DeviceBufferRef& current_out = persistent_outputs_[write_idx];
  bool target_holds_current = false;
  {
    const absl::StatusOr<DeviceBufferRef> target_base =
        PeekBaseBuffer(writes_[write_idx].target);
    target_holds_current = target_base.ok() && *target_base == current_out;
  }
  const int64_t expected_live_ptrs = target_holds_current ? 1 : 0;
  if (current_out.live_data_ptrs() > expected_live_ptrs) {
    return true;
  }
  const int64_t expected_refs = CountInternalOutputListRefsLocked(
      write_idx, target_holds_current, staged_inputs, state);
  return current_out.device_buffer_list().use_count() > expected_refs;
}

absl::Status TpuGraphImpl::AllocateFreshOutputPatchLocked(
    const size_t write_idx, ExecutionGraphReplayState& state) const {
  const DeviceBufferRef& current_out = persistent_outputs_[write_idx];
  TT_ASSIGN_OR_RETURN(xla::PjRtBuffer * old_out_ptr, current_out.AwaitBuffer());
  TT_ASSIGN_OR_RETURN(
      absl_nonnull std::unique_ptr<xla::PjRtBuffer> fresh_pjrt,
      CreateUninitializedPjRtBuffer(old_out_ptr->on_device_shape()));
  xla::PjRtBuffer* const fresh_ptr = fresh_pjrt.get();
  TT_ASSIGN_OR_RETURN(
      DeviceBufferRef fresh_ref,
      DeviceBufferList::CreateMaterialized(std::move(fresh_pjrt)));
  for (const GraphSlotRef& slot : write_bound_slots_[write_idx]) {
    state.buffer_patches.push_back(PjRtGraphBufferPatch{
        .node_id = slot.node_id,
        .slot_kind = slot.slot_kind,
        .slot_index = slot.slot_index,
        .new_buffer = fresh_ptr,
    });
  }
  state.newly_retired.push_back(current_out);
  state.updated_outputs.push_back(
      IndexedBufferUpdate{.index = write_idx, .buffer = std::move(fresh_ref)});
  return absl::OkStatus();
}

bool TpuGraphImpl::ApplyReplayPatchesLocked(ExecutionGraphReplayState& state) {
  if (state.buffer_patches.empty() && state.host_patches.empty()) {
    for (IndexedBufferUpdate& upd : state.updated_storage_inputs) {
      bound_storage_inputs_[upd.index] = std::move(upd.buffer);
    }
    return true;
  }

  absl::StatusOr<xla::Future<void>> update_done =
      exec_graph_->UpdateNodeBuffers(state.buffer_patches, state.host_patches);
  if (!update_done.ok()) {
    return false;
  }
  for (IndexedBufferUpdate& upd : state.updated_storage_inputs) {
    bound_storage_inputs_[upd.index] = std::move(upd.buffer);
  }
  for (const IndexedHostPtrUpdate& upd : state.updated_host_ptrs) {
    bound_host_ptrs_[upd.index] = upd.ptr;
  }
  for (IndexedBufferUpdate& upd : state.updated_outputs) {
    persistent_outputs_[upd.index] = std::move(upd.buffer);
  }
  if (!state.newly_retired.empty()) {
    retired_buffers_.push_back(RetiredBufferEntry{
        .release_future = *std::move(update_done),
        .buffers = std::move(state.newly_retired),
    });
  }
  return true;
}

absl::Status TpuGraphImpl::CommitExecutionGraphOutputsLocked(
    const c10::StreamId replay_stream_id,
    const xla::Future<void>& done_future) {
  for (const Input& input : inputs_) {
    if (const auto* host_input = std::get_if<HostInput>(&input)) {
      HoldPinnedPointerUntil(host_input->host.storage().data_ptr().get(),
                             done_future);
    }
  }
  for (size_t w = 0; w < writes_.size(); ++w) {
    if (writes_[w].size_bytes > 0) {
      persistent_outputs_[w].RecordInPlaceWrite(done_future);
    }
    TT_RETURN_IF_ERROR(
        AssignBufferToStorage(persistent_outputs_[w], writes_[w].target));
  }
  internal::ReattachStreamCompletionFuture(capture_device_index_,
                                           replay_stream_id, done_future);
  if (GetEagerMode() == EagerMode::kDeferNeverAndLaunchBlocking) {
    TT_RETURN_IF_ERROR(done_future.Await());
  }
  return absl::OkStatus();
}

absl::StatusOr<TpuGraphImpl::GraphReplayResult>
TpuGraphImpl::ExecuteGraphReplayLocked(
    const absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
    const c10::StreamId replay_stream_id) {
  // Flush pending eager ops on `replay_stream_id` before inspecting output
  // `use_count()` so same-stream deferred consumers release their temporary
  // `DeviceBufferRef` holds prior to the copy-on-write check.
  TT_RETURN_IF_ERROR(
      FlushStreamForGraphReplay(capture_device_index_, replay_stream_id));

  std::erase_if(retired_buffers_, [](const RetiredBufferEntry& entry) {
    return entry.release_future.IsKnownReady();
  });

  ExecutionGraphReplayState state;
  TT_ASSIGN_OR_RETURN(const bool inputs_patched,
                      CollectInputReplayPatchesLocked(staged_inputs, state));
  if (!inputs_patched) {
    return GraphReplayResult::kNeedsRebuild;
  }

  for (const size_t stage_idx : state.stages_needing_layout_validation) {
    TT_RETURN_IF_ERROR(
        ValidateSingleStageLayoutForReplayLocked(stage_idx, staged_inputs));
  }

  for (size_t w = 0; w < writes_.size(); ++w) {
    if (!write_bound_slots_[w].empty() &&
        HasExternalOutputAliasesLocked(w, staged_inputs, state)) {
      TT_RETURN_IF_ERROR(AllocateFreshOutputPatchLocked(w, state));
    }
  }

  if (!ApplyReplayPatchesLocked(state)) {
    return GraphReplayResult::kNeedsRebuild;
  }

  TT_ASSIGN_OR_RETURN(PjRtGraphExecuteResult exec_result,
                      exec_graph_->Execute());
  TT_RETURN_IF_ERROR(CommitExecutionGraphOutputsLocked(
      replay_stream_id, exec_result.done_future));
  return GraphReplayResult::kReplayed;
}

DeviceBufferRef TpuGraphImpl::ResolveSingleArg(
    const ArgSource& source,
    absl::Span<const std::optional<DeviceBufferRef>> resolved_inputs,
    const std::vector<std::vector<DeviceBufferRef>>& stage_outputs) {
  if (const auto* input_ref = std::get_if<InputRef>(&source)) {
    return *resolved_inputs[input_ref->input_idx];
  }
  if (const auto* stage_ref = std::get_if<StageOutputRef>(&source)) {
    return stage_outputs[stage_ref->stage_idx][stage_ref->output_idx];
  }
  return std::get<DeviceBufferRef>(source);
}

std::vector<DeviceBufferRef> TpuGraphImpl::ResolveStageArgs(
    const CompiledStage& stage,
    absl::Span<const std::optional<DeviceBufferRef>> resolved_inputs,
    const std::vector<std::vector<DeviceBufferRef>>& stage_outputs) {
  std::vector<DeviceBufferRef> args;
  args.reserve(stage.arg_sources.size());
  std::vector<DeviceBufferRef> deferred_inputs;
  for (const ArgSource& source : stage.arg_sources) {
    DeviceBufferRef arg_ref =
        ResolveSingleArg(source, resolved_inputs, stage_outputs);
    if (arg_ref.is_deferred()) {
      deferred_inputs.push_back(arg_ref);
    }
    args.push_back(std::move(arg_ref));
  }
  if (!deferred_inputs.empty()) {
    TT_THROW_IF_ERROR(Materialize(
        deferred_inputs, MaterializationReason::kCompileModeExecution));
  }
  return args;
}

void TpuGraphImpl::ReplayViaEnqueueExecutableLocked(
    std::vector<std::optional<DeviceBufferRef>> staged_inputs) const {
  std::vector<std::optional<DeviceBufferRef>> resolved_inputs =
      std::move(staged_inputs);
  std::vector<std::vector<DeviceBufferRef>> stage_outputs(
      compiled_stages_.size());

  for (const TimelineItem& item : timeline_) {
    if (const auto* host_item = std::get_if<HostCopyTimelineItem>(&item)) {
      const size_t inp_idx = host_item->input_idx;
      const auto& host_input = std::get<HostInput>(inputs_[inp_idx]);
      TT_ASSIGN_OR_THROW(
          DeviceBufferRef buffer,
          ScheduleHostInput(host_input.host, host_input.placeholder));
      resolved_inputs[inp_idx] = std::move(buffer);
      continue;
    }
    const auto* stage_item = std::get_if<StageTimelineItem>(&item);
    if (stage_item == nullptr) {
      continue;
    }
    const size_t stage_idx = stage_item->stage_idx;
    const CompiledStage& stage = compiled_stages_[stage_idx];
    std::vector<DeviceBufferRef> args =
        ResolveStageArgs(stage, resolved_inputs, stage_outputs);
    stage_outputs[stage_idx] =
        RunCompiledStageExecutables(stage.executables, std::move(args),
                                    stage.output_shapes, stage.task_name);
  }

  for (const StorageWrite& write : writes_) {
    TT_THROW_IF_ERROR(AssignBufferToStorage(
        ResolveSingleArg(write.source, resolved_inputs, stage_outputs),
        write.target));
  }
}

void TpuGraphImpl::TryEnsureExecutionGraphBuiltLocked(
    absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
    const c10::StreamId replay_stream_id) {
  if (!CanLowerToExecutionGraphLocked()) {
    exec_graph_state_ = ExecutionGraphState::kUnsupported;
    return;
  }
  TT_THROW_IF_ERROR(
      FlushStreamForGraphReplay(capture_device_index_, replay_stream_id));
  TT_ASSIGN_OR_THROW(const GraphBuildResult build_result,
                     TryBuildExecutionGraphLocked(staged_inputs));
  if (build_result == GraphBuildResult::kUnsupported) {
    ResetExecutionGraphStateLocked();
    exec_graph_state_ = ExecutionGraphState::kUnsupported;
  }
}

bool TpuGraphImpl::TryReplayViaExecutionGraphLocked(
    absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
    const c10::StreamId replay_stream_id) {
  if (exec_graph_state_ == ExecutionGraphState::kUnsupported) {
    return false;
  }
  MaterializeDeferredStagedInputs(staged_inputs);
  if (exec_graph_state_ == ExecutionGraphState::kNotBuilt) {
    TryEnsureExecutionGraphBuiltLocked(staged_inputs, replay_stream_id);
  }
  if (exec_graph_state_ != ExecutionGraphState::kReady) {
    return false;
  }

  TT_ASSIGN_OR_THROW(const GraphReplayResult replay_result,
                     ExecuteGraphReplayLocked(staged_inputs, replay_stream_id));
  if (replay_result == GraphReplayResult::kReplayed) {
    return true;
  }

  // A pure-copy storage input changed on-device layout; rebuild once with
  // the new layout before falling back.
  ResetExecutionGraphStateLocked();
  TT_THROW_IF_ERROR(
      FlushStreamForGraphReplay(capture_device_index_, replay_stream_id));
  TT_ASSIGN_OR_THROW(const GraphBuildResult rebuild_result,
                     TryBuildExecutionGraphLocked(staged_inputs));
  if (rebuild_result == GraphBuildResult::kBuilt) {
    TT_ASSIGN_OR_THROW(
        const GraphReplayResult retry_result,
        ExecuteGraphReplayLocked(staged_inputs, replay_stream_id));
    if (retry_result == GraphReplayResult::kReplayed) {
      return true;
    }
  }
  ResetExecutionGraphStateLocked();
  exec_graph_state_ = ExecutionGraphState::kUnsupported;
  return false;
}

void TpuGraphImpl::replay() {
  MaybeEndOrphanedGraphCaptures();
  if (IsCurrentThreadCapturingGraph()) {
    TT_THROW_IF_ERROR(InvalidateCurrentThreadGraphCapture(
        TT_ERROR(error::kFailedPrecondition)
        << "cannot replay a graph while capturing a graph"));
  }
  absl::MutexLock lock(mu_);
  TT_CHECK_THROW(capture_ended_, error::kFailedPrecondition)
      << "cannot replay a graph without a preceding successful capture";
  // Like a CUDA graph, the graph replays on the current stream of the device it
  // was captured on, whatever the current device.
  const c10::DeviceGuard device_guard(
      c10::Device(c10::DeviceType::PrivateUse1, capture_device_index_));
  const c10::StreamId replay_stream_id =
      GetCurrentStreamId(capture_device_index_);
  if (IsStreamCapturedByAnotherThread(capture_device_index_,
                                      replay_stream_id)) {
    TT_THROW_IF_ERROR(StreamCapturedByAnotherThreadError());
  }
  if (!instantiated_) {
    InstantiateLocked();
  }

  // Validates every input and write target before scheduling any host-to-device
  // transfer, so a failed replay leaves both streams and tensors unchanged.
  std::vector<std::optional<DeviceBufferRef>> staged_inputs =
      ValidateAndStageStorageInputsLocked();
  if (TryReplayViaExecutionGraphLocked(staged_inputs, replay_stream_id)) {
    return;
  }
  ReplayViaEnqueueExecutableLocked(std::move(staged_inputs));
}

void TpuGraphImpl::reset() {
  bool ended_orphan = false;
  {
    absl::MutexLock lock(mu_);
    if (capture_ != nullptr) {
      if (IsCapturedByCurrentThreadLocked()) {
        AbortGraphCapture(std::move(capture_));
      } else {
        TT_CHECK_THROW(capture_->owner_exited.load(std::memory_order_acquire),
                       error::kFailedPrecondition)
            << "cannot reset a graph that another thread is capturing";
        // Moves the session to OrphanedGraphCaptures and ends it outside `mu_`.
        GetOrphanedGraphCaptures().Add(std::move(capture_));
        ended_orphan = true;
      }
    }
    ClearCapturedGraphLocked();
  }
  if (ended_orphan) {
    MaybeEndOrphanedGraphCaptures();
  }
}

void TpuGraphImpl::ResetExecutionGraphStateLocked() {
  // Destroy `exec_graph_` first so no bound external or scratch `PjRtBuffer` is
  // freed while `PJRT_ExecutionGraph` still references it.
  exec_graph_.reset();
  for (RetiredBufferEntry& entry : retired_buffers_) {
    if (!entry.release_future.IsKnownReady()) {
      entry.release_future.Await().IgnoreError();  // IGNORE_ERROR_OK=cleanup
    }
  }
  retired_buffers_.clear();
  scratch_buffers_.clear();
  write_bound_slots_.clear();
  persistent_outputs_.clear();
  bound_constant_refs_.clear();
  host_copy_node_ids_.clear();
  bound_host_ptrs_.clear();
  input_consumer_stages_.clear();
  input_bound_slots_.clear();
  bound_storage_inputs_.clear();
  exec_graph_state_ = ExecutionGraphState::kNotBuilt;
}

void TpuGraphImpl::ClearCapturedGraphLocked() {
  ResetExecutionGraphStateLocked();
  capture_ended_ = false;
  has_captured_graph_ = false;
  instantiated_ = false;
  mempool_id_ = {0, 0};
  compilation_context_.reset();
  queues_.clear();
  num_sync_events_ = 0;
  timeline_.clear();
  inputs_.clear();
  writes_.clear();
  captured_stages_.clear();
  compiled_stages_.clear();
}

at::MempoolId_t TpuGraphImpl::pool() const {
  absl::MutexLock lock(mu_);
  TT_CHECK_THROW(capture_ended_, error::kFailedPrecondition)
      << "pool() called without a preceding successful capture";
  return mempool_id_;
}

void TpuGraphImpl::enable_debug_mode() {
  absl::MutexLock lock(mu_);
  // Like a CUDA graph, debug mode keeps the captured graph after capture, as
  // keep_graph=True does, so that it can be dumped.
  keep_graph_ = true;
}

void TpuGraphImpl::PopulateStageMlirTextsLocked() {
  std::unique_ptr<mlir::MLIRContext> mlir_context;
  for (CapturedStage& stage : captured_stages_) {
    if (!stage.mlir_text.empty()) {
      continue;
    }
    if (stage.traversal != nullptr) {
      if (mlir_context == nullptr) {
        mlir_context = MakeMlirContext();
      }
      TT_ASSIGN_OR_THROW(stage.mlir_text, BuildCapturedTraversalMlirText(
                                              *stage.traversal, *mlir_context));
    } else if (stage.precompiled_executable != nullptr) {
      const absl::StatusOr<std::vector<std::shared_ptr<xla::HloModule>>>
          hlo_modules = stage.precompiled_executable->GetLoadedExecutable()
                            ->GetHloModules();
      if (hlo_modules.ok() && !hlo_modules->empty()) {
        stage.mlir_text = absl::StrCat(
            "// Precompiled executable: ", (*hlo_modules)[0]->name(), "\n",
            (*hlo_modules)[0]->ToString());
      } else {
        stage.mlir_text = absl::StrCat(
            "// Precompiled executable: ",
            stage.precompiled_executable->GetExecutable()->name(), "\n");
      }
    }
  }
}

void TpuGraphImpl::debug_dump(const std::string& path) {
  absl::MutexLock lock(mu_);
  TT_CHECK_THROW(capture_ended_, error::kFailedPrecondition)
      << "debug_dump() called without a preceding successful capture";
  if (!has_captured_graph_) {
    TT_WARN(WarningCategory::kTorchTpu,
            "debug_dump() called without enable_debug_mode() or "
            "keep_graph=True; no graph dump produced");
    return;
  }

  PopulateStageMlirTextsLocked();

  std::ofstream dump_file(path);
  TT_CHECK_THROW(dump_file.is_open(), error::kInvalidArgument)
      << "failed to open debug_dump path: " << path;
  for (size_t stage_idx = 0; stage_idx < captured_stages_.size(); ++stage_idx) {
    if (stage_idx > 0) {
      dump_file << "\n// ----- Stage " << stage_idx << " -----\n";
    }
    dump_file << captured_stages_[stage_idx].mlir_text;
  }
  dump_file.close();
  TT_CHECK_THROW(dump_file.good(), error::kInternal)
      << "failed to write debug_dump path: " << path;
}

#else  // !TT_TORCH_VERSION_GE(2, 12)

absl::StatusOr<CapturedGraphEvent> RecordCapturedGraphEvent(
    c10::DeviceIndex /*device_index*/, c10::StreamId /*stream_id*/) {
  return TT_ERROR(  // ERROR_COV_INFEASIBLE=PyTorch >= 2.12 in CI.
             error::kFailedPrecondition)
         << "graph capture requires PyTorch >= 2.12";
}

absl::Status WaitOnCapturedGraphEvent(const CapturedGraphEvent& /*event*/,
                                      c10::DeviceIndex /*device_index*/,
                                      c10::StreamId /*stream_id*/) {
  return TT_ERROR(  // ERROR_COV_INFEASIBLE=PyTorch >= 2.12 in CI.
             error::kFailedPrecondition)
         << "graph capture requires PyTorch >= 2.12";
}

#endif  // TT_TORCH_VERSION_GE(2, 12)

void RegisterTpuGraphImpl() {
#if TT_TORCH_VERSION_GE(2, 12)
  RegisterCaptureExecutableHook(&CapturePrecompiledExecutableOnCurrentThread);
  RegisterCaptureHostInputHook(&CaptureHostInputOnCurrentThread);
  RegisterCaptureStorageWriteHook(&CaptureStorageWriteOnCurrentThread);
#endif
}

}  // namespace torch_tpu

#if TT_TORCH_VERSION_GE(2, 12)
namespace at {  // NON_TORCH_TPU_OK=REGISTER_GRAPH_IMPL must be in namespace at.
REGISTER_GRAPH_IMPL(TPU, torch_tpu::TpuGraphImpl)
REGISTER_GRAPH_IMPL(PRIVATEUSEONE, torch_tpu::TpuGraphImpl)
}  // namespace at
#endif  // TT_TORCH_VERSION_GE(2, 12)
