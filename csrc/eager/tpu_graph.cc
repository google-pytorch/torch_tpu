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
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/base/thread_annotations.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/absl_check.h"
#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "csrc/common/macro_utils.h"
#include "mlir/IR/MLIRContext.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#if TT_TORCH_VERSION_GE(2, 12)
#include "ATen/core/GraphImplInterface.h"
#endif
#include "ATen/core/TensorBody.h"
#include "c10/core/Allocator.h"
#include "c10/core/Device.h"
#include "c10/core/DeviceGuard.h"
#include "c10/core/Storage.h"
#include "c10/core/Stream.h"
#include "c10/core/impl/COW.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/compilation.h"
#include "csrc/common/compilation_spec.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/layout_utils.h"
#include "csrc/common/shape.h"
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
#include "csrc/eager/graph_capture_storage.h"
#include "csrc/eager/host_allocator.h"
#include "csrc/eager/materialize.h"
#include "csrc/eager/split_traversal.h"
#include "csrc/eager/structured_log_buffer.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/eager/traversal.h"
#include "csrc/eager/traversal_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/stride/stride_helper.h"
#include "csrc/pjrt/pjrt_execute.h"
#include "csrc/pjrt/pjrt_execution_graph.h"
#include "csrc/pjrt/pjrt_state.h"
#include "csrc/pjrt/pjrt_transfer.h"
#include "torch/headeronly/core/DeviceType.h"
#include "xla/future.h"
#include "xla/hlo/ir/hlo_input_output_alias_config.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/layout.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/shape.h"
#include "xla/tsl/platform/env.h"
#include "xla/xla_data.pb.h"

namespace torch_tpu {

#if TT_TORCH_VERSION_GE(2, 12)  // See tpu_graph.h.

namespace {

struct CapturedQueueState {
  CorePinningMode core_pinning_mode = CorePinningMode::kUnpinned;
  uint64_t latest_step = 0;
  std::vector<uint64_t> clock;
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

using CaptureSegment =
    std::variant<EagerCaptureSegment, PrecompiledCaptureSegment,
                 HostCopyCaptureSegment>;

struct ProducerLoc {
  uint32_t queue_id = 0;
  uint64_t step = 0;
};

struct StorageReadCheck {
  uint64_t write_id = 0;
  uint32_t queue_id = 0;
  std::vector<uint64_t> clock;
};

struct WrittenBufferCheck {
  DeviceBufferRef buffer;
  uint32_t queue_id = 0;
  std::vector<uint64_t> clock;
};

// Records all output buffers produced by drained `CompiledExecution` tasks so
// `ClearCapturedDeferredStorages()` can clear created storages holding them.
void CollectCapturedExecutableOutputs(
    absl::Span<const StreamWork> drained_streams,
    CapturedGraphStorages& captured) {
  for (const StreamWork& sw : drained_streams) {
    for (const CapturedWorkItem& item : sw.work_items) {
      if (const auto* compiled = std::get_if<CompiledExecution>(&item)) {
        for (const DeviceBufferRef& out : compiled->outputs()) {
          captured.captured_executable_outputs.insert(out);
        }
      }
    }
  }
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
  TT_RET_CHECK(buffer.is_pinned_host() == placeholder.is_pinned_host(),
               error::kFailedPrecondition)
      << "cannot replay a graph because an input tensor's host-pinning "
         "placement changed after capture";
  // The stages were compiled for the placeholder's on-device layout; fail
  // before any stage runs if the input's layout changed (normalizing default
  // layouts and optional CustomLayout fields via XLA layout resolution). Each
  // stage's `ExecutionTask` also validates argument layouts
  // (`ArgumentLayoutValidation::kValidate`) as a backstop.
  if (buffer.dimensions() == placeholder.dimensions() &&
      buffer.element_type() == placeholder.element_type()) {
    if (buffer.shape().layout() != placeholder.shape().layout()) {
      TT_ASSIGN_OR_RETURN(
          const std::vector<xla::Layout> resolved_layouts,
          ResolveXlaLayouts({buffer.shape(), placeholder.shape()}));
      TT_RET_CHECK(resolved_layouts[0] == resolved_layouts[1],
                   error::kFailedPrecondition)
          << "cannot replay a graph because an input tensor's on-device layout "
             "changed after capture";
    }
    return buffer;
  }
  // Writing through a view of a different shape or element type can replace
  // the base buffer of a storage with one of that shape or element type.
  const absl::Span<const int64_t> sizes = placeholder.dimensions();
  TT_ASSIGN_OR_RETURN(
      DeviceBufferRef view_ref,
      CreateViewDeviceBufferRef(
          std::move(buffer),
          TpuLayout{.sizes = CopyIntVector(sizes),
                    .strides = CalculateStridesContiguous(sizes),
                    .storage_offset = 0,
                    .element_type = placeholder.element_type()},
          /*view_is_conj=*/false, DonateBase::kDoNotDonate));
  if (placeholder.shape().layout().has_value()) {
    view_ref.set_layout(*placeholder.shape().layout());
  }
  return view_ref;
}

struct EndedCaptureSession {
  CapturedGraphStorages captured;
  std::vector<StreamWork> drained_streams;
};

// Ends storage tracking, drains captured stream work, and clears process-wide
// capture state (if `capture_id` is still active).
EndedCaptureSession EndCaptureSessionImpl(DeviceStreamId stream,
                                          uint64_t capture_id) {
  EndedCaptureSession ended;
  DiscardActiveGraphCaptureGenerators(capture_id);
  // Drain stream work before ending storage tracking so discarded non-`Out`
  // tensors kept alive only in `state_->created` still keep their `DeferredOp`
  // weak references valid when draining `StreamState` (pure host-side deferred
  // constants still have zero steps and do not enqueue device work).
  if (GetActiveGraphCaptureId() == capture_id) {
    ended.drained_streams = DrainCapturedDeviceWork(stream.device_index);
  }
  ended.captured = EndGraphCaptureStorageTracking(capture_id);
  // Collect executable outputs and clear active capture state only if this
  // session is still the active capture (e.g. not cleared by
  // `ClearAllStreams()`).
  if (GetActiveGraphCaptureId() == capture_id) {
    CollectCapturedExecutableOutputs(ended.drained_streams, ended.captured);
    EndActiveGraphCapture();
  }
  return ended;
}

bool HasCapturedCowStorage(const CapturedGraphStorages& captured) {
  for (const CapturedStorageWrite& write : captured.writes) {
    if (c10::impl::cow::is_cow_data_ptr(write.storage.data_ptr())) {
      return true;
    }
  }
  for (const auto& [placeholder, storage] : captured.placeholder_to_storage) {
    if (c10::impl::cow::is_cow_data_ptr(storage.data_ptr())) {
      return true;
    }
  }
  return false;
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

// Schedules the device transfer of the validated pinned CPU tensor `host` using
// the capture-time `layout` rather than any ambient replay-time
// `LayoutContextState`.
absl::StatusOr<DeviceBufferRef> ScheduleHostInput(
    const at::Tensor& host, const DeviceBufferRef& placeholder,
    const std::optional<std::shared_ptr<const xla::Layout>>& layout) {
  const void* const pinned_ptr = host.storage().data_ptr().get();
  // `HostToDeviceTransfer` retains `pinned_ptr` until transfer completion in
  // both `RunAfter` and `StartTransfer` (and FP4 unpacks synchronously).
  HostToDeviceTransfer transfer = HostToDeviceTransfer::FromTensorWithLayout(
      host.const_data_ptr(), pinned_ptr, placeholder.element_type(),
      placeholder.dimensions(), layout);
  return ScheduleHostToDeviceTransfer(std::move(transfer));
}

}  // namespace

void TpuGraphImpl::AbortGraphCapture(const GraphCaptureSession& session) {
  const EndedCaptureSession ended =
      EndCaptureSessionImpl(session.stream, session.capture_id);
  // The callers either cannot raise or raise a more relevant error.
  ClearCapturedDeferredStorages(ended.captured, StorageClearMode::kAborted)
      .IgnoreError();  // IGNORE_ERROR_OK=see above
}

TpuGraphImpl::TpuGraphImpl(const at::GraphImplArgs& args)
    : keep_graph_(args.keep_graph) {
  TT_WARN_ONCE(
      WarningCategory::kExperimentalApi,
      "torch.accelerator.Graph on TPU is experimental and subject to change.");
}

TpuGraphImpl::~TpuGraphImpl() {
  std::optional<GraphCaptureSession> capture;
  {
    absl::MutexLock lock(mu_);
    capture = std::exchange(capture_, std::nullopt);
    ResetExecutionGraphStateLocked();
  }
  if (capture.has_value()) {
    AbortGraphCapture(*capture);
  }
}

bool TpuGraphImpl::HasBuiltExecutionGraphForTesting() const {
  absl::MutexLock lock(mu_);
  return exec_graph_state_ == ExecutionGraphState::kReady &&
         exec_graph_ != nullptr;
}

absl::Status TpuGraphImpl::CommitExecutionGraphOutputsForTesting(
    const c10::StreamId replay_stream_id,
    const xla::Future<void>& done_future) {
  absl::MutexLock lock(mu_);
  return CommitExecutionGraphOutputsLocked(replay_stream_id, done_future);
}

void TpuGraphImpl::capture_begin(at::MempoolId_t pool,
                                 at::GraphCaptureMode capture_mode) {
  TranslateTtErrorToC10Error(&TpuGraphImpl::CaptureBeginImpl, this, pool,
                             capture_mode);
}

void TpuGraphImpl::CaptureBeginImpl(at::MempoolId_t pool,
                                    at::GraphCaptureMode capture_mode) {
  absl::MutexLock lock(mu_);
  if (capture_mode == at::GraphCaptureMode::ThreadLocal ||
      capture_mode == at::GraphCaptureMode::Relaxed) {
    TT_WARN(WarningCategory::kTorchTpu,
            "TPU graph capture is process-wide; non-global capture_mode "
            "behaves like global mode");
  }
  if (pool.first != 0 || pool.second != 0) {
    TT_WARN_ONCE(WarningCategory::kTorchTpu,
                 "custom graph memory pools are not supported on TPU; "
                 "ignoring pool argument");
  }
  TT_CHECK_THROW(GetEagerMode() != EagerMode::kInternalCompileFxGraph,
                 error::kFailedPrecondition)
      << "cannot capture a graph while tracing an FX graph";
  TT_CHECK_THROW(!capture_.has_value(), error::kFailedPrecondition)
      << "graph capture is already in progress";
  // Like CUDAGraph, once capture_begin() starts, reset() is required before
  // capturing again, even if capture_end() failed.
  TT_CHECK_THROW(!capture_ended_ && !has_attempted_capture_,
                 error::kFailedPrecondition)
      << "this Graph instance already owns a captured graph; call reset() or "
         "create a new Graph instance before capturing again";
  TT_CHECK_THROW(!IsGraphCaptureActive(), error::kFailedPrecondition)
      << "cannot begin a graph capture while another graph capture is in "
         "progress";

  const DeviceStreamId stream = GetCurrentDeviceStreamId();
  // Stream 0 is the default stream of every device.
  TT_CHECK_THROW(stream.stream_id != 0, error::kFailedPrecondition)
      << "graphs must be captured on a non-default stream (after capture, "
         "they can be replayed on the default stream)";

  // Initialize default generators for all addressable TPU devices before
  // capture begins, as initializing their state tensors transfers from host
  // memory and `torch.tpu.default_generators` sees initialized generators for
  // all devices.
  TT_THROW_IF_ERROR(InitializeAllDefaultDeviceGenerators());
  // Flush and synchronize all streams on the active device before starting
  // graph capture so pre-existing deferred ops do not leak into the captured
  // graph.
  TT_ASSIGN_OR_THROW(std::vector<EventSnapshot> snapshots,
                     MaterializeDevice(stream.device_index,
                                       MaterializationReason::kExplicitSync,
                                       GraphSplitMode::kSplitGraph));
  for (const EventSnapshot& snapshot : snapshots) {
    TT_THROW_IF_ERROR(snapshot.Synchronize());
  }

  // Resolve compilation context before activating capture because
  // `GetCompilationContext()` may throw during initialization.
  std::shared_ptr<const CompilationContext> compilation_context =
      GetCompilationContext();

  const std::optional<uint64_t> capture_id = TryBeginActiveGraphCapture(stream);
  TT_CHECK_THROW(  // ERROR_COV_INFEASIBLE=checked above; race only
      capture_id.has_value(), error::kFailedPrecondition)
      << "cannot begin a graph capture while another graph capture is in "
         "progress";
  // Nothing below can fail.
  capture_device_index_ = stream.device_index;
  BeginGraphCaptureStorageTracking(stream, *capture_id);
  capture_.emplace(GraphCaptureSession{
      .stream = stream,
      .capture_id = *capture_id,
      .capturing_thread_id = std::this_thread::get_id(),
  });
  has_attempted_capture_ = true;
  compilation_context_ = std::move(compilation_context);
}

TpuGraphImpl::ArgSource TpuGraphImpl::ResolveCapturedBufferLocked(
    const DeviceBufferRef& buffer, const CapturedGraphStorages& captured,
    SourceMap& sources) {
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
    std::optional<std::shared_ptr<const xla::Layout>> host_layout;
    if (buffer.shape().layout().has_value()) {
      host_layout = std::make_shared<const xla::Layout>(
          ToXlaLayout(*buffer.shape().layout()));
    }
    inputs_.push_back(HostInput{
        .host = host_it->second,
        .placeholder = buffer,
        .layout = std::move(host_layout),
    });
  } else {
    return PinnedDeviceBufferRef(buffer);
  }
  sources.emplace(buffer, input_ref);
  return input_ref;
}

TpuGraphImpl::Stage TpuGraphImpl::BuildCapturedStageLocked(
    size_t stage_idx, std::unique_ptr<Traversal> traversal,
    const CapturedGraphStorages& captured, SourceMap& sources) {
  Stage stage;
  stage.arg_sources.reserve(traversal->arguments().size());
  for (const DeviceBufferRef& arg : traversal->arguments()) {
    stage.arg_sources.push_back(
        ResolveCapturedBufferLocked(arg, captured, sources));
  }

  const auto& outputs = traversal->outputs();
  for (size_t out_idx = 0; out_idx < outputs.size(); ++out_idx) {
    sources.emplace(outputs[out_idx], StageOutputRef{.stage_idx = stage_idx,
                                                     .output_idx = out_idx});
  }

  stage.traversal = std::move(traversal);
  return stage;
}

TpuGraphImpl::Stage TpuGraphImpl::BuildPrecompiledCapturedStageLocked(
    const size_t stage_idx, SharedLoadedExecutableWithMetadata executable,
    const absl::Span<const DeviceBufferRef> arguments,
    const absl::Span<const DeviceBufferRef> outputs,
    const std::string_view task_name, const CapturedGraphStorages& captured,
    SourceMap& sources) {
  Stage stage;
  stage.executable = std::move(executable);
  stage.task_name = task_name.empty()
                        ? absl::StrCat("tpu_graph_precompiled_", stage_idx)
                        : std::string(task_name);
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

struct StitchedCaptureWork {
  std::vector<CapturedQueueState> queues;
  std::vector<CaptureSegment> raw_segments;
  absl::flat_hash_map<uint64_t, ProducerLoc> storage_write_locs;
  std::vector<StorageReadCheck> storage_reads;
  std::vector<WrittenBufferCheck> written_buffer_checks;
};

struct StreamStitchState {
  StitchedCaptureWork result;
  absl::flat_hash_map<EventSnapshot, uint32_t> event_to_id;
  std::vector<bool> event_emitted;
  std::vector<std::vector<uint64_t>> sync_clocks;
};

// Reorders `drained_streams` so `root_stream_id` is queue 0 and all secondary
// streams follow in ascending stream-ID order.
std::vector<StreamWork> OrderDrainedStreams(
    const c10::DeviceIndex device_index, const c10::StreamId root_stream_id,
    std::vector<StreamWork> drained_streams) {
  std::vector<StreamWork> ordered;
  ordered.reserve(drained_streams.size() + 1);
  std::optional<size_t> root_idx;
  for (size_t i = 0; i < drained_streams.size(); ++i) {
    if (drained_streams[i].stream_id == root_stream_id) {
      root_idx = i;
      ordered.push_back(std::move(drained_streams[i]));
      break;
    }
  }
  if (!root_idx.has_value()) {
    ordered.push_back(StreamWork{
        .stream_id = root_stream_id,
        .core_pinning_mode = GetCorePinningMode(device_index, root_stream_id),
    });
  }
  for (size_t i = 0; i < drained_streams.size(); ++i) {
    if (i != root_idx) {
      ordered.push_back(std::move(drained_streams[i]));
    }
  }
  return ordered;
}

uint64_t AdvanceQueueStep(const uint32_t q, CapturedQueueState& qs) {
  ++qs.latest_step;
  qs.clock[q] = qs.latest_step;
  return qs.latest_step;
}

absl::flat_hash_map<EventSnapshot, uint32_t> AssignRawEventIds(
    const absl::Span<const StreamWork> ordered) {
  absl::flat_hash_map<EventSnapshot, uint32_t> event_to_id;
  for (const StreamWork& sw : ordered) {
    for (const CapturedWorkItem& item : sw.work_items) {
      if (const auto* snap = std::get_if<SnapshotRequest>(&item)) {
        const uint32_t raw_id = static_cast<uint32_t>(event_to_id.size());
        event_to_id.emplace(snap->snapshot_to_start, raw_id);
      }
    }
  }
  return event_to_id;
}

bool TryProcessCrossStreamWait(const uint32_t q, const CrossStreamWait& wait,
                               StreamStitchState& stitch) {
  const auto it = stitch.event_to_id.find(wait);
  ABSL_CHECK(it != stitch.event_to_id.end())  // CRASH_OK
      << "CrossStreamWait during capture references an unrecorded "
         "EventSnapshot. This is a TorchTPU bug.";
  const uint32_t raw_id = it->second;
  if (!stitch.event_emitted[raw_id]) {
    return false;
  }
  CapturedQueueState& dst_q = stitch.result.queues[q];
  const std::vector<uint64_t>& clock_snapshot = stitch.sync_clocks[raw_id];
  for (size_t i = 0; i < clock_snapshot.size(); ++i) {
    dst_q.clock[i] = std::max(dst_q.clock[i], clock_snapshot[i]);
  }
  return true;
}

void ProcessReadyCapturedItem(const uint32_t q, CapturedWorkItem& item,
                              StreamStitchState& stitch) {
  CapturedQueueState& qs = stitch.result.queues[q];
  if (const auto* snap = std::get_if<SnapshotRequest>(&item)) {
    const uint32_t raw_id = stitch.event_to_id.at(snap->snapshot_to_start);
    stitch.sync_clocks[raw_id] = qs.clock;
    stitch.event_emitted[raw_id] = true;
    return;
  }
  if (auto* eager = std::get_if<EagerExecution>(&item)) {
    if (!eager->must_execute.empty()) {
      const uint64_t step = AdvanceQueueStep(q, qs);
      stitch.result.raw_segments.push_back(EagerCaptureSegment{
          .deferred_ops = std::move(eager->must_execute),
          .queue_id = q,
          .step = step,
          .clock = qs.clock,
      });
    }
    return;
  }
  if (auto* compiled = std::get_if<CompiledExecution>(&item)) {
    TT_ASSIGN_OR_THROW(SharedLoadedExecutableWithMetadata executable,
                       compiled->compiled_kernel().fixed_shape_kernel.get());
    const uint64_t step = AdvanceQueueStep(q, qs);
    stitch.result.raw_segments.push_back(PrecompiledCaptureSegment{
        .executable = std::move(executable),
        .arguments = std::vector<DeviceBufferRef>(compiled->arguments().begin(),
                                                  compiled->arguments().end()),
        .outputs = std::vector<DeviceBufferRef>(compiled->outputs().begin(),
                                                compiled->outputs().end()),
        .task_name = compiled->name(),
        .queue_id = q,
        .step = step,
        .clock = qs.clock,
    });
    return;
  }
  if (auto* host_copy = std::get_if<CapturedHostCopy>(&item)) {
    const uint64_t step = AdvanceQueueStep(q, qs);
    stitch.result.raw_segments.push_back(HostCopyCaptureSegment{
        .placeholder = std::move(host_copy->placeholder),
        .queue_id = q,
        .step = step,
        .clock = qs.clock,
    });
    return;
  }
  if (auto* write_marker = std::get_if<StorageWriteMarker>(&item)) {
    const uint64_t step = AdvanceQueueStep(q, qs);
    stitch.result.storage_write_locs.emplace(
        write_marker->write_id, ProducerLoc{.queue_id = q, .step = step});
    stitch.result.written_buffer_checks.push_back(WrittenBufferCheck{
        .buffer = std::move(write_marker->written_buffer),
        .queue_id = q,
        .clock = qs.clock,
    });
    if (write_marker->overwritten_buffer.has_value()) {
      stitch.result.written_buffer_checks.push_back(WrittenBufferCheck{
          .buffer = std::move(*write_marker->overwritten_buffer),
          .queue_id = q,
          .clock = qs.clock,
      });
    }
    return;
  }
  const auto& read_marker = std::get<StorageReadMarker>(item);
  stitch.result.storage_reads.push_back(StorageReadCheck{
      .write_id = read_marker.write_id,
      .queue_id = q,
      .clock = qs.clock,
  });
}

bool AdvanceQueueCursor(const uint32_t q, StreamWork& sw, size_t& cursor,
                        StreamStitchState& stitch) {
  bool progressed = false;
  while (cursor < sw.work_items.size()) {
    CapturedWorkItem& item = sw.work_items[cursor];
    if (const auto* wait = std::get_if<CrossStreamWait>(&item)) {
      if (!TryProcessCrossStreamWait(q, *wait, stitch)) {
        break;
      }
    } else {
      ProcessReadyCapturedItem(q, item, stitch);
    }
    ++cursor;
    progressed = true;
  }
  return progressed;
}

// Stitches per-stream `work_queue_` timelines drained from `events_queue` into
// a single causally ordered sequence of `CaptureSegment`s using the recorded
// `SnapshotRequest` / `CrossStreamWait` event dependencies.
StitchedCaptureWork StitchDrainedStreams(
    const c10::DeviceIndex device_index, const c10::StreamId root_stream_id,
    std::vector<StreamWork> drained_streams) {
  std::vector<StreamWork> ordered = OrderDrainedStreams(
      device_index, root_stream_id, std::move(drained_streams));
  const size_t num_queues = ordered.size();

  StreamStitchState stitch;
  stitch.result.queues.reserve(num_queues);
  for (const StreamWork& sw : ordered) {
    stitch.result.queues.push_back(CapturedQueueState{
        .core_pinning_mode = sw.core_pinning_mode,
        .latest_step = 0,
        .clock = std::vector<uint64_t>(num_queues, 0),
    });
  }
  stitch.event_to_id = AssignRawEventIds(ordered);
  const size_t num_raw_events = stitch.event_to_id.size();
  stitch.event_emitted.assign(num_raw_events, false);
  stitch.sync_clocks.resize(num_raw_events);

  std::vector<size_t> cursors(num_queues, 0);
  bool progressed = true;
  while (progressed) {
    progressed = false;
    for (uint32_t q = 0; q < num_queues; ++q) {
      progressed |= AdvanceQueueCursor(q, ordered[q], cursors[q], stitch);
    }
  }

  for (size_t q = 0; q < num_queues; ++q) {
    ABSL_CHECK_EQ(cursors[q], ordered[q].work_items.size())  // CRASH_OK
        << "Cycle detected while stitching captured stream queues. "
           "This is a TorchTPU bug.";
  }
  return std::move(stitch.result);
}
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

bool IsProducerLocCausallyVisible(
    const ProducerLoc producer_loc, const uint32_t consumer_q,
    const absl::Span<const uint64_t> consumer_clock) {
  if (producer_loc.queue_id == consumer_q) {
    return true;
  }
  return producer_loc.queue_id < consumer_clock.size() &&
         consumer_clock[producer_loc.queue_id] >= producer_loc.step;
}

bool IsBufferCausallyVisible(const ProducerLocMap& producer_locs,
                             const DeviceBufferRef& ref,
                             const uint32_t consumer_q,
                             const absl::Span<const uint64_t> consumer_clock) {
  const auto it = producer_locs.find(ref.device_buffer_list().get());
  if (it == producer_locs.end()) {
    return true;
  }
  return IsProducerLocCausallyVisible(it->second, consumer_q, consumer_clock);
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
    const absl::Span<const CaptureSegment> atomic_segments,
    const absl::flat_hash_map<uint64_t, ProducerLoc>& storage_write_locs,
    const absl::Span<const StorageReadCheck> storage_reads,
    const absl::Span<const WrittenBufferCheck> written_buffer_checks) {
  const ProducerLocMap producer_locs =
      BuildSegmentProducerLocations(atomic_segments);
  for (const CaptureSegment& segment : atomic_segments) {
    if (!SegmentInputsCausallyVisible(producer_locs, segment)) {
      return true;
    }
  }
  for (const StorageReadCheck& read : storage_reads) {
    const auto it = storage_write_locs.find(read.write_id);
    if (it != storage_write_locs.end() &&
        !IsProducerLocCausallyVisible(it->second, read.queue_id, read.clock)) {
      return true;
    }
  }
  for (const WrittenBufferCheck& check : written_buffer_checks) {
    if (!IsBufferCausallyVisible(producer_locs, check.buffer, check.queue_id,
                                 check.clock)) {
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

void MarkLiveOpInputsNeeded(
    const DeferredOp& op,
    const absl::flat_hash_set<const DeviceBufferList*>& segment_defs,
    absl::flat_hash_set<const DeviceBufferList*>& intra_segment_needed,
    SegmentLivenessTracker& tracker) {
  for (const DeviceBufferRef& input : op.inputs()) {
    const SharedDeviceBufferList& list = input.device_buffer_list();
    if (segment_defs.contains(list.get())) {
      intra_segment_needed.insert(list.get());
      continue;
    }
    tracker.MarkNeeded(input, ConstantMaterialization::kInlineOk);
  }
}

void PropagateEagerSegmentLiveness(
    EagerCaptureSegment& eager, SegmentLivenessTracker& tracker,
    std::vector<SharedDeviceBufferList>& must_materialize) {
  const size_t num_ops = eager.deferred_ops.size();
  absl::flat_hash_set<const DeviceBufferList*> segment_defs;
  segment_defs.reserve(num_ops);
  for (const SharedDeviceBufferList& node : eager.deferred_ops) {
    segment_defs.insert(node.get());
  }

  // Walk backward so dead temporaries and their dead input subgraphs are
  // pruned instead of forcing unused inputs or host copies into the graph.
  std::vector<bool> keep(num_ops, false);
  std::vector<bool> materialize(num_ops, false);
  absl::flat_hash_set<const DeviceBufferList*> intra_segment_needed;
  for (size_t rev = num_ops; rev > 0; --rev) {
    const size_t idx = rev - 1;
    const SharedDeviceBufferList& node = eager.deferred_ops[idx];
    const bool needed_externally = tracker.needed_ops.erase(node.get()) > 0;
    const bool needed_internally = intra_segment_needed.contains(node.get());
    const std::shared_ptr<DeferredOp> op = node->deferred_op();
    const bool side_effecting =
        op != nullptr && IsSideEffectingOp(op->op_name());
    if (!needed_externally && !needed_internally && !side_effecting) {
      continue;
    }
    keep[idx] = true;
    materialize[idx] = needed_externally;
    if (op != nullptr) {
      MarkLiveOpInputsNeeded(*op, segment_defs, intra_segment_needed, tracker);
    }
  }

  std::vector<SharedDeviceBufferList> live_ops;
  live_ops.reserve(num_ops);
  for (size_t idx = 0; idx < num_ops; ++idx) {
    if (!keep[idx]) {
      continue;
    }
    if (materialize[idx]) {
      must_materialize.push_back(eager.deferred_ops[idx]);
    }
    live_ops.push_back(std::move(eager.deferred_ops[idx]));
  }
  eager.deferred_ops = std::move(live_ops);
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
    absl::Span<CaptureSegment> atomic_segments,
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
    } else if (auto* eager = std::get_if<EagerCaptureSegment>(
                   &atomic_segments[seg_idx])) {
      PropagateEagerSegmentLiveness(*eager, tracker,
                                    eager_must_materialize[seg_idx]);
    }
  }

  ABSL_DCHECK(tracker.needed_ops.empty())
      << "A deferred op required by the captured graph was not produced by "
         "any captured eager segment. This is a TorchTPU bug.";
  AppendSortedConstantsToMaterialize(std::move(tracker.needed_constants),
                                     eager_must_materialize[0]);
  return SegmentLivenessResult{
      .eager_must_materialize = std::move(eager_must_materialize),
      .needed_host_placeholders = std::move(tracker.needed_host_placeholders),
  };
}

}  // namespace

struct TpuGraphImpl::CaptureFinalizeContext {
  absl::Span<const CapturedQueueState> queues;
  std::vector<CaptureSegment> atomic_segments;
  SegmentLivenessResult liveness;
  SkinnySparseCoreOffload skinny_offload;
  const CapturedGraphStorages* absl_nonnull captured;
  SourceMap sources;
};

void TpuGraphImpl::AppendEagerSegmentLocked(const size_t seg_idx,
                                            CaptureFinalizeContext& ctx) {
  auto& eager = std::get<EagerCaptureSegment>(ctx.atomic_segments[seg_idx]);
  const absl::Span<const SharedDeviceBufferList> must_materialize =
      ctx.liveness.eager_must_materialize[seg_idx];
  if (eager.deferred_ops.empty() && must_materialize.empty()) {
    return;
  }
  const PrepareTraversalsOptions traversal_options{
      .graph_split_mode = GraphSplitMode::kFullGraph,
      .core_pinning_mode = ctx.queues[eager.queue_id].core_pinning_mode,
      .skinny_sparse_core_offload_mode = ctx.skinny_offload,
  };
  std::vector<absl_nonnull std::unique_ptr<Traversal>> traversals =
      PrepareTraversals(std::move(eager.deferred_ops), must_materialize,
                        traversal_options);
  for (std::unique_ptr<Traversal>& traversal : traversals) {
    const size_t stage_idx = stages_.size();
    stages_.push_back(BuildCapturedStageLocked(stage_idx, std::move(traversal),
                                               *ctx.captured, ctx.sources));
    timeline_.push_back(StageTimelineItem{.stage_idx = stage_idx});
  }
}

void TpuGraphImpl::AppendCapturedSegmentLocked(const size_t seg_idx,
                                               CaptureFinalizeContext& ctx) {
  CaptureSegment& segment = ctx.atomic_segments[seg_idx];
  if (std::holds_alternative<EagerCaptureSegment>(segment)) {
    AppendEagerSegmentLocked(seg_idx, ctx);
    return;
  }
  if (auto* precompiled = std::get_if<PrecompiledCaptureSegment>(&segment)) {
    const size_t stage_idx = stages_.size();
    stages_.push_back(BuildPrecompiledCapturedStageLocked(
        stage_idx, std::move(precompiled->executable), precompiled->arguments,
        precompiled->outputs, precompiled->task_name, *ctx.captured,
        ctx.sources));
    timeline_.push_back(StageTimelineItem{.stage_idx = stage_idx});
    return;
  }
  if (const auto* host_seg = std::get_if<HostCopyCaptureSegment>(&segment)) {
    if (!ctx.liveness.needed_host_placeholders.contains(
            host_seg->placeholder)) {
      return;
    }
    const ArgSource src = ResolveCapturedBufferLocked(
        host_seg->placeholder, *ctx.captured, ctx.sources);
    timeline_.push_back(
        HostCopyTimelineItem{.input_idx = std::get<InputRef>(src).input_idx});
    return;
  }
}

void TpuGraphImpl::FinishCaptureEndLocked() {
  const GraphCaptureSession session = *capture_;
  capture_.reset();
  EndedCaptureSession ended =
      EndCaptureSessionImpl(session.stream, session.capture_id);

  // If stitching, validating, clearing deferred storages, or compiling throws,
  // poison created storages (including precompiled executable outputs) and
  // clear partial graph state while keeping `has_attempted_capture_` set so
  // `reset()` is still required before recapturing.
  absl::Cleanup cleanup_on_failure =
      [this, &ended]() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
        ClearCapturedDeferredStorages(ended.captured,
                                      StorageClearMode::kAborted)
            .IgnoreError();  // IGNORE_ERROR_OK=re-throwing primary error.
        ClearCapturedGraphDataLocked();
      };

  // Reject tensors that were lazily cloned (`torch._lazy_clone`) during
  // capture: replay would materialize the original storage away from the clone.
  TT_CHECK_THROW(!HasCapturedCowStorage(ended.captured),
                 error::kPythonNotImplementedError)
      << "cannot capture a graph that lazily clones a tensor";

  StitchedCaptureWork stitched =
      StitchDrainedStreams(capture_device_index_, session.stream.stream_id,
                           std::move(ended.drained_streams));

  for (uint32_t q = 1; q < stitched.queues.size(); ++q) {
    TT_CHECK_THROW(
        stitched.queues[0].clock[q] >= stitched.queues[q].latest_step,
        error::kFailedPrecondition)
        << "all forked streams must join back to the capture stream before "
           "capture_end()";
  }

  std::vector<CaptureSegment> atomic_segments =
      ExpandAtomicCaptureSegments(std::move(stitched.raw_segments));
  TT_CHECK_THROW(!HasUnsynchronizedCrossStreamDep(
                     atomic_segments, stitched.storage_write_locs,
                     stitched.storage_reads, stitched.written_buffer_checks),
                 error::kFailedPrecondition)
      << "cross-stream tensor dependency during graph capture requires "
         "synchronizing streams via Event.record() and Stream.wait_event()";

  SegmentLivenessResult liveness =
      ComputeSegmentLiveness(absl::MakeSpan(atomic_segments), ended.captured);
  CaptureFinalizeContext ctx{
      .queues = stitched.queues,
      .atomic_segments = std::move(atomic_segments),
      .liveness = std::move(liveness),
      .skinny_offload = GetSkinnySparseCoreOffloadMode(),
      .captured = &ended.captured,
  };

  has_multi_queue_or_pinned_stream_ =
      ctx.queues.size() > 1 ||
      absl::c_any_of(ctx.queues, [](const CapturedQueueState& queue) {
        return queue.core_pinning_mode != CorePinningMode::kUnpinned;
      });
  timeline_.clear();
  inputs_.clear();
  stages_.clear();

  // Build stages before clearing deferred storages so deferred outputs still
  // reflect their captured state.
  for (size_t seg_idx = 0; seg_idx < ctx.atomic_segments.size(); ++seg_idx) {
    AppendCapturedSegmentLocked(seg_idx, ctx);
  }
  TT_THROW_IF_ERROR(
      ClearCapturedDeferredStorages(ended.captured, StorageClearMode::kNormal));

  writes_.clear();
  writes_.reserve(ended.captured.writes.size());
  for (const CapturedStorageWrite& write : ended.captured.writes) {
    writes_.push_back(StorageWrite{
        .source = ResolveCapturedBufferLocked(write.final_buffer,
                                              ended.captured, ctx.sources),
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
  std::move(cleanup_on_failure).Cancel();
}

void TpuGraphImpl::capture_end() {
  TranslateTtErrorToC10Error(&TpuGraphImpl::CaptureEndImpl, this);
}

void TpuGraphImpl::CaptureEndImpl() {
  absl::MutexLock lock(mu_);
  TT_CHECK_THROW(capture_.has_value(), error::kFailedPrecondition)
      << "cannot call capture_end() without a matching capture_begin()";
  // Like CUDA graph capture, capture continues after a thread or stream
  // mismatch so that it can still end on the capturing thread and stream.
  TT_CHECK_THROW(std::this_thread::get_id() == capture_->capturing_thread_id,
                 error::kFailedPrecondition)
      << "capture must end on the same thread it began on";
  const auto [end_device_index, end_stream_id] = GetCurrentDeviceStreamId();
  TT_CHECK_THROW(end_device_index == capture_->stream.device_index &&
                     end_stream_id == capture_->stream.stream_id,
                 error::kFailedPrecondition)
      << "capture must end on the same device and stream it began on";

  if (GetActiveGraphCaptureId() != capture_->capture_id) {
    AbortGraphCapture(*capture_);
    capture_.reset();
    TT_THROW_IF_ERROR(
        TT_ERROR(  // ERROR_COV_INFEASIBLE=Internal test stream reset only.
            error::kFailedPrecondition)
        << "cannot end graph capture because the capture stream state was "
           "cleared");
  }

  const absl::Status capture_error = GetActiveGraphCaptureError();
  if (!capture_error.ok()) {
    AbortGraphCapture(*capture_);
    capture_.reset();
    TT_THROW_IF_ERROR(
        TT_ERROR(error::kFailedPrecondition)
        << "graph capture failed because of an earlier error during capture: "
        << capture_error.message());
  }

  if (const absl::Status rng_status = FinalizeActiveGraphCaptureGenerators();
      !rng_status.ok()) {
    AbortGraphCapture(*capture_);
    capture_.reset();
    TT_THROW_IF_ERROR(rng_status);
    return;
  }

  FinishCaptureEndLocked();
}

void TpuGraphImpl::instantiate() {
  TranslateTtErrorToC10Error(&TpuGraphImpl::InstantiateImpl, this);
}

void TpuGraphImpl::InstantiateImpl() {
  absl::MutexLock lock(mu_);
  TT_CHECK_THROW(capture_ended_, error::kFailedPrecondition)
      << "cannot call instantiate() before capture_end()";
  if (instantiated_) {
    TT_CHECK_THROW(has_captured_graph_, error::kFailedPrecondition)
        << "cannot call instantiate() explicitly because the captured graph "
           "was already instantiated and discarded (pass keep_graph=True or "
           "call enable_debug_mode() before capture_end())";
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
      stages_.size());
  for (size_t stage_idx = 0; stage_idx < stages_.size(); ++stage_idx) {
    const Stage& stage = stages_[stage_idx];
    if (stage.traversal == nullptr) {
      ABSL_DCHECK(stage.executable.has_value())
          << "A captured eager stage lost its traversal before "
             "instantiation. This is a TorchTPU bug.";
      continue;
    }
    if (mlir_context == nullptr) {
      mlir_context = MakeMlirContext();
    }
    TT_ASSIGN_OR_THROW(
        CompiledTraversal compiled,
        VerifyAndCompileTraversal(*stage.traversal, *mlir_context,
                                  compilation_spec, /*out_mlir_text=*/nullptr,
                                  UnboundedKernelPolicy::kDisallow));
    compiled_traversals[stage_idx] = std::move(compiled);
  }

  struct CompiledStageKernel {
    SharedLoadedExecutableWithMetadata executable;
    std::string task_name;
  };
  std::vector<std::optional<CompiledStageKernel>> compiled_kernels(
      stages_.size());
  for (size_t stage_idx = 0; stage_idx < stages_.size(); ++stage_idx) {
    if (!compiled_traversals[stage_idx].has_value()) {
      continue;
    }
    CompiledTraversal& compiled = *compiled_traversals[stage_idx];
    TT_CHECK_THROW(  // ERROR_COV_INFEASIBLE=Captured placeholders reject
                     // bounded-dynamic inputs, MarkDynamic fails during
                     // capture, precompiled outputs carry no
                     // BoundedDynamicDimensions, and
                     // UnboundedKernelPolicy::kDisallow blocks unbounded
                     // dynamic kernels.
        !compiled.compiled_kernel.dynamic_kernel_adapter.has_value() &&
            !compiled.compiled_kernel.is_unbounded_dynamic,
        error::kPythonNotImplementedError)
        << "graphs with dynamically-shaped tensors are not supported yet";
    TT_ASSIGN_OR_THROW(SharedLoadedExecutableWithMetadata executable,
                       compiled.compiled_kernel.fixed_shape_kernel.get());
    compiled_kernels[stage_idx] = CompiledStageKernel{
        .executable = std::move(executable),
        .task_name = absl::StrCat("tpu_graph_", compiled.compilation_cache_key),
    };
  }

  for (size_t stage_idx = 0; stage_idx < stages_.size(); ++stage_idx) {
    if (compiled_kernels[stage_idx].has_value()) {
      stages_[stage_idx].executable =
          std::move(compiled_kernels[stage_idx]->executable);
      stages_[stage_idx].task_name =
          std::move(compiled_kernels[stage_idx]->task_name);
    }
    if (!keep_graph_) {
      stages_[stage_idx].traversal.reset();
    }
  }
  if (!keep_graph_) {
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

bool AreAllShapesStatic(const absl::Span<const xla::Shape> shapes) {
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

bool HasInputOutputAlias(const xla::PjRtLoadedExecutable& executable) {
  const absl::StatusOr<std::vector<std::shared_ptr<xla::HloModule>>>
      hlo_modules = executable.GetHloModules();
  if (!hlo_modules.ok()) {
    return true;
  }
  for (const std::shared_ptr<xla::HloModule>& module : *hlo_modules) {
    if (module != nullptr &&
        module->input_output_alias_config().OutputHasAnyAlias()) {
      return true;
    }
  }
  return false;
}

const void* GetStorageSlotKey(const c10::Storage& storage) {
  return storage.data_ptr().get();
}

void CountPinnedOutputRef(const DeviceBufferRef& current_out,
                          const DeviceBufferRef& ref, int64_t& list_refs,
                          int64_t& live_ptrs) {
  if (ref.device_buffer_list() != current_out.device_buffer_list()) {
    return;
  }
  ++list_refs;
  if (ref == current_out) {
    ++live_ptrs;
  }
}

void MaterializeDeferredStagedInputs(
    const absl::Span<const std::optional<DeviceBufferRef>> staged_inputs) {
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
  PinnedDeviceBufferRef buffer;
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
  // Declared first so `pjrt_client` outlives `scratch_buffers` and all bound
  // buffers if build fails after `PjrtBackend::Shutdown()`.
  std::shared_ptr<xla::PjRtClient> pjrt_client;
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
  std::vector<std::optional<PinnedDeviceBufferRef>> bound_storage_inputs;
  std::vector<std::vector<GraphSlotRef>> input_bound_slots;
  std::vector<std::vector<size_t>> input_consumer_stages;
  std::vector<const void*> bound_host_ptrs;
  std::vector<uint32_t> host_copy_node_ids;
  std::vector<PinnedDeviceBufferRef> bound_constant_refs;
  std::vector<std::optional<PinnedDeviceBufferRef>> persistent_outputs;
  std::vector<std::vector<GraphSlotRef>> write_bound_slots;
  std::vector<absl_nonnull std::unique_ptr<xla::PjRtBuffer>> scratch_buffers;
  // Declared last so C++ reverse-order destruction tears down `builder` before
  // any bound `PJRT_Buffer*` owners above (required by
  // `PJRT_ExecutionGraph_Extension`).
  PjRtExecutionGraphBuilder builder;

  ExecutionGraphBuildState(std::shared_ptr<xla::PjRtClient> client,
                           PjRtExecutionGraphBuilder graph_builder,
                           size_t num_inputs, size_t num_stages,
                           size_t num_writes)
      : pjrt_client(std::move(client)),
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
        write_bound_slots(num_writes),
        builder(std::move(graph_builder)) {}
};

struct TpuGraphImpl::ExecutionGraphReplayState {
  std::vector<PjRtGraphBufferPatch> buffer_patches;
  std::vector<PjRtGraphHostPointerPatch> host_patches;
  std::vector<PinnedDeviceBufferRef> newly_retired;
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
  // Custom capture-time host layouts fall back to `ScheduleHostInput()`, which
  // converts host bytes into the target device layout.
  return host_input.host.nbytes() > 0 &&
         !host_input.placeholder.is_pinned_host() &&
         !host_input.placeholder.shape().layout().has_value() &&
         host_input.placeholder.element_type() != mlir::ElementType::F4E2M1FN;
}

namespace {

bool AreStageOutputShapesStaticAndMatching(
    const absl::Span<const Shape> stage_output_shapes,
    const absl::Span<const xla::Shape> output_device_shapes) {
  for (size_t i = 0; i < stage_output_shapes.size(); ++i) {
    const Shape& out_shape = stage_output_shapes[i];
    if (out_shape.on_device_shape_is_dynamic() ||
        !out_shape.dynamic_dimensions().empty() ||
        absl::MakeConstSpan(out_shape.dimensions()) !=
            output_device_shapes[i].dimensions()) {
      return false;
    }
  }
  return true;
}

// Resolves `ref` to its underlying `PjRtBuffer*` if both its metadata and
// runtime on-device shape are static, returning `nullptr` so callers can fall
// back for one replay without poisoning the execution graph.
absl::StatusOr<xla::PjRtBuffer* absl_nullable>
AwaitStaticDeviceBufferForExecutionGraph(const DeviceBufferRef& ref) {
  if (ref.on_device_shape_is_dynamic() || !ref.dynamic_dimensions().empty()) {
    return nullptr;
  }
  if (const xla::Shape* const known_shape = ref.known_device_shape();
      known_shape != nullptr && known_shape->is_dynamic()) {
    return nullptr;
  }
  TT_ASSIGN_OR_RETURN(xla::PjRtBuffer* const buffer, ref.AwaitBuffer());
  if (buffer->on_device_shape().is_dynamic()) {
    return nullptr;
  }
  return buffer;
}

}  // namespace

bool TpuGraphImpl::IsStageSupportedInExecutionGraph(const Stage& stage) {
  if (!stage.executable.has_value()) {
    return false;
  }
  const SharedLoadedExecutableWithMetadata& executable = *stage.executable;
  if (executable->unbounded_dynamic_execution_metadata().has_value()) {
    return false;
  }
  const absl::Span<const xla::Shape> param_device_shapes =
      executable->parameter_device_shapes();
  if (param_device_shapes.size() != stage.arg_sources.size() ||
      !AreAllShapesStatic(param_device_shapes)) {
    return false;
  }
  const absl::Span<const xla::Shape> output_device_shapes =
      executable->output_device_shapes();
  if (output_device_shapes.size() != executable->output_shapes().size() ||
      (!stage.output_shapes.empty() &&
       output_device_shapes.size() != stage.output_shapes.size()) ||
      !AreAllShapesStatic(output_device_shapes) ||
      !AreStageOutputShapesStaticAndMatching(stage.output_shapes,
                                             output_device_shapes)) {
    return false;
  }
  if (HasPinnedHostOutputMemoryKind(*executable->GetLoadedExecutable())) {
    return false;
  }
  // Resident execution graphs bind distinct output buffers per node rather
  // than aliasing inputs in place; fall back to `EnqueueExecutable` with
  // `BufferDonationPolicy::kSuppress` for executables with HLO aliases.
  if (HasInputOutputAlias(*executable->GetLoadedExecutable())) {
    return false;
  }
  return QueryExecutableGraphSupport(*executable->GetLoadedExecutable())
      .is_supported;
}

bool TpuGraphImpl::CanLowerToExecutionGraphLocked() const {
  if (!IsExecutionGraphExtensionAvailable()) {
    return false;
  }
  // Multi-queue and pinned-core execution graph lowering is added in the
  // follow-up CL; keep multi-stream / pinned-core captures on causal fallback
  // replay here.
  if (has_multi_queue_or_pinned_stream_) {
    return false;
  }
  for (const Input& input : inputs_) {
    if (!IsInputSupportedInExecutionGraph(input)) {
      return false;
    }
  }
  for (const Stage& stage : stages_) {
    if (!IsStageSupportedInExecutionGraph(stage)) {
      return false;
    }
  }
  return true;
}

absl::StatusOr<TpuGraphImpl::GraphBuildResult>
TpuGraphImpl::StageGraphInputBuffersLocked(
    const absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
    ExecutionGraphBuildState& state) const {
  for (size_t i = 0; i < inputs_.size(); ++i) {
    if (!staged_inputs[i].has_value()) {
      continue;
    }
    // `IsInputSupportedInExecutionGraph` rejects pinned-host placeholders and
    // `ReadStorageInput` rejects changing host-pinning placement after capture.
    ABSL_DCHECK(!staged_inputs[i]->is_pinned_host());
    TT_ASSIGN_OR_RETURN(
        xla::PjRtBuffer* const input_ptr,
        AwaitStaticDeviceBufferForExecutionGraph(*staged_inputs[i]));
    if (input_ptr == nullptr) {
      return GraphBuildResult::kFallbackOnce;
    }
    state.raw_storage_input_ptrs[i] = input_ptr;
  }
  return GraphBuildResult::kBuilt;
}

void TpuGraphImpl::AnalyzeGraphStorageSlotsLocked(
    ExecutionGraphBuildState& state) const {
  for (const Input& input : inputs_) {
    if (const auto* storage_input = std::get_if<StorageInput>(&input)) {
      state.input_storage_slots.insert(
          GetStorageSlotKey(storage_input->storage));
    }
  }
  for (size_t s = 0; s < stages_.size(); ++s) {
    state.stage_output_write_indices[s].resize(
        (*stages_[s].executable)->output_device_shapes().size());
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

absl::StatusOr<bool> TpuGraphImpl::BindGraphHostInputLocked(
    const size_t inp_idx, const HostInput& host_input,
    ExecutionGraphBuildState& state) const {
  const xla::PrimitiveType xla_type =
      ConvertTo<xla::PrimitiveType>(host_input.placeholder.element_type());
  TT_ASSIGN_OR_RETURN(absl_nonnull std::unique_ptr<xla::PjRtBuffer> scratch,
                      CreateUninitializedPjRtBufferWithDefaultLayout(
                          xla_type, host_input.placeholder.dimensions()));
  xla::PjRtBuffer* const scratch_ptr = scratch.get();
  state.scratch_buffers.push_back(std::move(scratch));
  const void* const host_ptr = host_input.host.const_data_ptr();
  const absl::StatusOr<uint32_t> h2d_node_id =
      state.builder.AddHostToDeviceCopyNode({
          .queue_id = 0,
          .src_host_ptr = host_ptr,
          .dst_buffer = scratch_ptr,
          .dst_ownership = GraphBufferOwnership::kInternalScratch,
      });
  if (!h2d_node_id.ok()) {
    ABSL_VLOG(1) << "[TpuGraphImpl] AddHostToDeviceCopyNode rejected: "
                 << h2d_node_id.status();
    return false;
  }
  state.bound_host_ptrs[inp_idx] = host_ptr;
  state.host_copy_node_ids[inp_idx] = *h2d_node_id;
  const GraphBufferBinding binding{
      .ptr = scratch_ptr,
      .ownership = GraphBufferOwnership::kInternalScratch,
  };
  state.input_graph_bindings[inp_idx] = binding;
  state.passthrough_input_bindings[inp_idx] = binding;
  return true;
}

absl::StatusOr<bool> TpuGraphImpl::BindGraphStorageInputLocked(
    const size_t inp_idx, const StorageInput& storage_input,
    const DeviceBufferRef& staged_ref, ExecutionGraphBuildState& state) const {
  state.bound_storage_inputs[inp_idx].emplace(staged_ref);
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
  const absl::StatusOr<uint32_t> snap_node_id =
      state.builder.AddDeviceToDeviceCopyNode({
          .queue_id = 0,
          .src_buffer = raw_ptr,
          .src_ownership = GraphBufferOwnership::kExternal,
          .dst_buffer = snap_ptr,
          .dst_ownership = GraphBufferOwnership::kInternalScratch,
      });
  if (!snap_node_id.ok()) {
    ABSL_VLOG(1) << "[TpuGraphImpl] AddDeviceToDeviceCopyNode rejected: "
                 << snap_node_id.status();
    return false;
  }
  state.input_bound_slots[inp_idx].push_back(GraphSlotRef{
      .node_id = *snap_node_id,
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
    const absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
    ExecutionGraphBuildState& state) const {
  for (size_t inp_idx = 0; inp_idx < inputs_.size(); ++inp_idx) {
    if (const auto* host_input = std::get_if<HostInput>(&inputs_[inp_idx])) {
      TT_ASSIGN_OR_RETURN(
          const bool ok, BindGraphHostInputLocked(inp_idx, *host_input, state));
      if (!ok) {
        return false;
      }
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
  for (size_t s = 0; s < stages_.size(); ++s) {
    state.direct_write_for_stage_output[s].resize(
        (*stages_[s].executable)->output_device_shapes().size());
  }
  for (size_t w = 0; w < writes_.size(); ++w) {
    if (!CanWriteDirectlyFromStageLocked(w, state)) {
      continue;
    }
    const auto& stage_ref = std::get<StageOutputRef>(writes_[w].source);
    const xla::Shape& out_device_shape =
        (*stages_[stage_ref.stage_idx].executable)
            ->output_device_shapes()[stage_ref.output_idx];
    TT_ASSIGN_OR_RETURN(absl_nonnull std::unique_ptr<xla::PjRtBuffer> out_pjrt,
                        CreateUninitializedPjRtBuffer(out_device_shape));
    TT_ASSIGN_OR_RETURN(
        DeviceBufferRef out_ref,
        DeviceBufferList::CreateMaterialized(std::move(out_pjrt)));
    state.persistent_outputs[w].emplace(std::move(out_ref));
    state.is_direct_stage_output[w] = true;
    state.direct_write_for_stage_output[stage_ref.stage_idx]
                                       [stage_ref.output_idx] = w;
  }
  return absl::OkStatus();
}

absl::StatusOr<bool> TpuGraphImpl::AppendSingleStageArgLocked(
    const size_t stage_idx, const size_t arg_idx, const ArgSource& source,
    const absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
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
        &(*stages_[stage_ref->stage_idx].executable)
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

  const DeviceBufferRef& const_ref =
      std::get<PinnedDeviceBufferRef>(source).get();
  if (const_ref.is_pinned_host()) {
    return false;
  }
  TT_ASSIGN_OR_RETURN(xla::PjRtBuffer * const_ptr, const_ref.AwaitBuffer());
  state.bound_constant_refs.emplace_back(const_ref);
  stage_args.inputs.push_back(const_ptr);
  stage_args.input_ownerships.push_back(GraphBufferOwnership::kExternal);
  stage_args.known_shapes.push_back(const_ref.known_device_shape());
  return true;
}

absl::Status TpuGraphImpl::AllocateStageOutputBindingsLocked(
    const size_t stage_idx,
    const absl::Span<const xla::Shape> out_device_shapes,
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
      TT_ASSIGN_OR_RETURN(
          xla::PjRtBuffer * out_ptr,
          (*state.persistent_outputs[*direct_w])->AwaitBuffer());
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
    const size_t stage_idx,
    const absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
    ExecutionGraphBuildState& state) const {
  const Stage& stage = stages_[stage_idx];
  const SharedLoadedExecutableWithMetadata& executable = *stage.executable;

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

  const absl::StatusOr<uint32_t> exec_node_id =
      state.builder.AddExecutableNode({
          .queue_id = 0,
          .executable = executable->GetLoadedExecutable(),
          .inputs = stage_args.inputs,
          .outputs = stage_outputs,
          .input_ownerships = stage_args.input_ownerships,
          .output_ownerships = stage_output_ownerships,
      });
  if (!exec_node_id.ok()) {
    ABSL_VLOG(1) << "[TpuGraphImpl] AddExecutableNode rejected: "
                 << exec_node_id.status();
    return false;
  }

  RecordStageSlotBindings(*exec_node_id, stage_idx, out_device_shapes.size(),
                          stage_args, state);
  return true;
}

absl::StatusOr<std::optional<TpuGraphImpl::TailWriteSource>>
TpuGraphImpl::ResolveTailWriteSourceLocked(
    const size_t write_idx,
    const absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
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

  const DeviceBufferRef& const_ref =
      std::get<PinnedDeviceBufferRef>(source).get();
  if (const_ref.is_pinned_host()) {
    return std::optional<TailWriteSource>();
  }
  TT_ASSIGN_OR_RETURN(xla::PjRtBuffer * const_ptr, const_ref.AwaitBuffer());
  state.bound_constant_refs.emplace_back(const_ref);
  return TailWriteSource{
      .binding = GraphBufferBinding{
          .ptr = const_ptr,
          .ownership = GraphBufferOwnership::kExternal,
      },
  };
}

absl::StatusOr<bool> TpuGraphImpl::BindSingleTailWriteLocked(
    const size_t write_idx,
    const absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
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
    TT_ASSIGN_OR_RETURN(DeviceBufferRef empty_ref,
                        DeviceBufferList::CreateMaterialized(std::move(empty)));
    state.persistent_outputs[write_idx].emplace(std::move(empty_ref));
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
      DeviceBufferRef dst_ref,
      DeviceBufferList::CreateMaterialized(std::move(dst_pjrt)));
  state.persistent_outputs[write_idx].emplace(std::move(dst_ref));
  const absl::StatusOr<uint32_t> copy_node_id =
      state.builder.AddDeviceToDeviceCopyNode({
          .queue_id = 0,
          .src_buffer = tail_source->binding.ptr,
          .src_ownership = tail_source->binding.ownership,
          .dst_buffer = dst_ptr,
          .dst_ownership = GraphBufferOwnership::kExternal,
      });
  if (!copy_node_id.ok()) {
    ABSL_VLOG(1) << "[TpuGraphImpl] AddDeviceToDeviceCopyNode rejected: "
                 << copy_node_id.status();
    return false;
  }
  state.write_bound_slots[write_idx].push_back(GraphSlotRef{
      .node_id = *copy_node_id,
      .slot_kind = GraphBufferSlotKind::kOutput,
      .slot_index = 0,
  });
  if (tail_source->external_storage_input_idx.has_value()) {
    state.input_bound_slots[*tail_source->external_storage_input_idx].push_back(
        GraphSlotRef{
            .node_id = *copy_node_id,
            .slot_kind = GraphBufferSlotKind::kInput,
            .slot_index = 0,
        });
  }
  return true;
}

void TpuGraphImpl::CommitBuiltExecutionGraphLocked(
    BuiltExecutionGraph built, ExecutionGraphBuildState state) {
  std::vector<PinnedDeviceBufferRef> unwrapped_persistent_outputs;
  unwrapped_persistent_outputs.reserve(writes_.size());
  for (std::optional<PinnedDeviceBufferRef>& out : state.persistent_outputs) {
    unwrapped_persistent_outputs.push_back(std::move(*out));
  }

  pjrt_client_ = std::move(state.pjrt_client);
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
  absl::StatusOr<PjRtExecutionGraphBuilder> builder =
      PjRtExecutionGraphBuilder::Create();
  if (!builder.ok()) {
    ABSL_VLOG(1) << "[TpuGraphImpl] Execution graph builder unavailable: "
                 << builder.status();
    return GraphBuildResult::kUnsupported;
  }
  TT_ASSIGN_OR_RETURN(std::shared_ptr<xla::PjRtClient> pjrt_client,
                      PjrtBackend::GetInstance().GetSharedClient());

  ExecutionGraphBuildState state(std::move(pjrt_client), *std::move(builder),
                                 inputs_.size(), stages_.size(),
                                 writes_.size());
  TT_ASSIGN_OR_RETURN(const GraphBuildResult stage_inputs_result,
                      StageGraphInputBuffersLocked(staged_inputs, state));
  if (stage_inputs_result != GraphBuildResult::kBuilt) {
    return stage_inputs_result;
  }

  AnalyzeGraphStorageSlotsLocked(state);
  TT_ASSIGN_OR_RETURN(const bool inputs_bound,
                      BindAllGraphInputsLocked(staged_inputs, state));
  if (!inputs_bound) {
    return GraphBuildResult::kUnsupported;
  }

  TT_RETURN_IF_ERROR(AllocateDirectStageOutputsLocked(state));

  for (size_t s = 0; s < stages_.size(); ++s) {
    TT_ASSIGN_OR_RETURN(const bool stage_added,
                        AddSingleStageToGraphLocked(s, staged_inputs, state));
    if (!stage_added) {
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

  absl::StatusOr<BuiltExecutionGraph> built = std::move(state.builder).Build();
  if (!built.ok()) {
    ABSL_VLOG(1) << "[TpuGraphImpl] Execution graph Build() rejected: "
                 << built.status();
    return GraphBuildResult::kUnsupported;
  }

  CommitBuiltExecutionGraphLocked(*std::move(built), std::move(state));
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
  state.newly_retired.emplace_back(old_ref);
}

absl::StatusOr<bool> TpuGraphImpl::PatchChangedStorageInputLocked(
    const size_t inp_idx, const DeviceBufferRef& new_ref,
    ExecutionGraphReplayState& state) const {
  const DeviceBufferRef& old_ref = bound_storage_inputs_[inp_idx]->get();
  if (new_ref == old_ref) {
    return true;
  }
  ABSL_DCHECK(!new_ref.is_pinned_host());
  TT_ASSIGN_OR_RETURN(xla::PjRtBuffer* const new_ptr,
                      AwaitStaticDeviceBufferForExecutionGraph(new_ref));
  if (new_ptr == nullptr) {
    return false;
  }
  TT_ASSIGN_OR_RETURN(xla::PjRtBuffer * old_ptr, old_ref.AwaitBuffer());
  state.updated_storage_inputs.push_back(IndexedBufferUpdate{
      .index = inp_idx, .buffer = PinnedDeviceBufferRef(new_ref)});
  if (new_ptr != old_ptr) {
    AppendInputBufferPatchesLocked(inp_idx, new_ptr, old_ref, state);
  }
  return true;
}

absl::StatusOr<bool> TpuGraphImpl::CollectInputReplayPatchesLocked(
    const absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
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
    const absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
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
        &(*stages_[stage_ref->stage_idx].executable)
             ->output_device_shapes()[stage_ref->output_idx]);
    return absl::OkStatus();
  }

  const DeviceBufferRef& const_ref =
      std::get<PinnedDeviceBufferRef>(source).get();
  TT_ASSIGN_OR_RETURN(xla::PjRtBuffer * ptr, const_ref.AwaitBuffer());
  stage_inputs.push_back(ptr);
  known_shapes.push_back(const_ref.known_device_shape());
  return absl::OkStatus();
}

absl::Status TpuGraphImpl::ValidateSingleStageLayoutForReplayLocked(
    const size_t stage_idx,
    const absl::Span<const std::optional<DeviceBufferRef>> staged_inputs)
    const {
  const Stage& stage = stages_[stage_idx];
  const SharedLoadedExecutableWithMetadata& executable = *stage.executable;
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

bool TpuGraphImpl::MatchesWriteSlotLocked(const size_t inp_idx,
                                          const void* const write_slot) const {
  const auto* storage_input = std::get_if<StorageInput>(&inputs_[inp_idx]);
  return storage_input != nullptr &&
         GetStorageSlotKey(storage_input->storage) == write_slot;
}

TpuGraphImpl::InternalOutputRefCounts
TpuGraphImpl::CountInternalOutputRefsLocked(
    const size_t write_idx, const TargetBufferMatch target_match,
    const absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
    const ExecutionGraphReplayState& state) const {
  const DeviceBufferRef& current_out = persistent_outputs_[write_idx].get();
  const SharedDeviceBufferList& target_list = current_out.device_buffer_list();
  const void* const write_slot = GetStorageSlotKey(writes_[write_idx].target);
  const int64_t base_count =
      target_match == TargetBufferMatch::kCurrent ? 2 : 1;
  InternalOutputRefCounts counts{.list_refs = base_count,
                                 .live_ptrs = base_count};

  for (size_t inp_idx = 0; inp_idx < inputs_.size(); ++inp_idx) {
    if (!MatchesWriteSlotLocked(inp_idx, write_slot)) {
      continue;
    }
    if (staged_inputs[inp_idx].has_value() &&
        staged_inputs[inp_idx]->device_buffer_list() == target_list) {
      ++counts.list_refs;
    }
    if (bound_storage_inputs_[inp_idx].has_value()) {
      CountPinnedOutputRef(current_out, bound_storage_inputs_[inp_idx]->get(),
                           counts.list_refs, counts.live_ptrs);
    }
  }
  for (const IndexedBufferUpdate& upd : state.updated_storage_inputs) {
    if (MatchesWriteSlotLocked(upd.index, write_slot)) {
      CountPinnedOutputRef(current_out, upd.buffer.get(), counts.list_refs,
                           counts.live_ptrs);
    }
  }
  return counts;
}

bool TpuGraphImpl::HasExternalOutputAliasesLocked(
    const size_t write_idx,
    const absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
    const ExecutionGraphReplayState& state) const {
  // Eager `_lazy_clone()` wraps `target`'s `DataPtr` in a shared COW context
  // without incrementing `live_data_ptrs()` or `use_count()`; always allocate
  // a fresh output buffer so replay preserves the lazy clone.
  if (c10::impl::cow::is_cow_data_ptr(writes_[write_idx].target.data_ptr())) {
    return true;
  }
  const DeviceBufferRef& current_out = persistent_outputs_[write_idx].get();
  const absl::StatusOr<xla::PjRtBuffer*> out_ptr = current_out.AwaitBuffer();
  if (!out_ptr.ok() || (*out_ptr)->IsDeleted()) {
    return true;
  }
  TargetBufferMatch target_match = TargetBufferMatch::kReplaced;
  {
    const absl::StatusOr<DeviceBufferRef> target_base =
        PeekBaseBuffer(writes_[write_idx].target);
    if (target_base.ok() && *target_base == current_out) {
      target_match = TargetBufferMatch::kCurrent;
    }
  }
  const InternalOutputRefCounts expected = CountInternalOutputRefsLocked(
      write_idx, target_match, staged_inputs, state);
  return current_out.live_data_ptrs() > expected.live_ptrs ||
         current_out.device_buffer_list().use_count() > expected.list_refs;
}

absl::Status TpuGraphImpl::AllocateFreshOutputPatchLocked(
    const size_t write_idx, ExecutionGraphReplayState& state) const {
  const DeviceBufferRef& current_out = persistent_outputs_[write_idx].get();
  const xla::Shape* out_shape = current_out.known_device_shape();
  if (out_shape == nullptr) {
    TT_ASSIGN_OR_RETURN(xla::PjRtBuffer* const old_out_ptr,
                        current_out.AwaitBuffer());
    out_shape = &old_out_ptr->on_device_shape();
  }
  TT_ASSIGN_OR_RETURN(absl_nonnull std::unique_ptr<xla::PjRtBuffer> fresh_pjrt,
                      CreateUninitializedPjRtBuffer(*out_shape));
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
  state.newly_retired.emplace_back(current_out);
  state.updated_outputs.push_back(IndexedBufferUpdate{
      .index = write_idx,
      .buffer = PinnedDeviceBufferRef(std::move(fresh_ref))});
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
      persistent_outputs_[w]->RecordInPlaceWrite(done_future, replay_stream_id);
    }
    AssignBufferToStorage(persistent_outputs_[w].get(), writes_[w].target);
  }
  const xla::Future<void> wrapped_done_future = WrapXlaErrorFuture(
      done_future, /*context=*/"failed to execute execution graph");
  if (GetEagerMode() == EagerMode::kDeferNeverAndLaunchBlocking) {
    TT_RETURN_IF_ERROR(wrapped_done_future.Await());
  } else {
    internal::MarkStreamActive(capture_device_index_, replay_stream_id,
                               wrapped_done_future);
  }
  return absl::OkStatus();
}

absl::StatusOr<TpuGraphImpl::GraphReplayResult>
TpuGraphImpl::ExecuteGraphReplayLocked(
    const absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
    const c10::StreamId replay_stream_id) {
  std::erase_if(retired_buffers_, [](const RetiredBufferEntry& entry) {
    return entry.release_future.IsKnownReady();
  });

  ExecutionGraphReplayState state;
  TT_ASSIGN_OR_RETURN(const bool inputs_patched,
                      CollectInputReplayPatchesLocked(staged_inputs, state));
  if (!inputs_patched) {
    return GraphReplayResult::kFallbackOnce;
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
  last_execute_done_future_ = exec_result.done_future;
  TT_RETURN_IF_ERROR(CommitExecutionGraphOutputsLocked(
      replay_stream_id, exec_result.done_future));
  return GraphReplayResult::kReplayed;
}

void TpuGraphImpl::ReplayViaEnqueueExecutableLocked(
    std::vector<std::optional<DeviceBufferRef>> staged_inputs) const {
  MaterializeStageInputsLocked(staged_inputs);
  std::vector<std::vector<DeviceBufferRef>> stage_outputs(stages_.size());
  for (const TimelineItem& item : timeline_) {
    if (const auto* host_item = std::get_if<HostCopyTimelineItem>(&item)) {
      const size_t inp_idx = host_item->input_idx;
      const auto& host_input = std::get<HostInput>(inputs_[inp_idx]);
      TT_ASSIGN_OR_THROW(
          DeviceBufferRef buffer,
          ScheduleHostInput(host_input.host, host_input.placeholder,
                            host_input.layout));
      staged_inputs[inp_idx] = std::move(buffer);
      continue;
    }
    const auto& stage_item = std::get<StageTimelineItem>(item);
    const size_t stage_idx = stage_item.stage_idx;
    const Stage& stage = stages_[stage_idx];
    std::vector<DeviceBufferRef> args =
        ResolveStageArgs(stage, staged_inputs, stage_outputs);
    TT_ASSIGN_OR_THROW(
        std::vector<DeviceBufferRef> outputs,
        stage.output_shapes.empty()
            ? EnqueueExecutable(*stage.executable, std::move(args),
                                stage.task_name,
                                BufferDonationPolicy::kSuppress)
            : EnqueueExecutable(*stage.executable, std::move(args),
                                stage.output_shapes, stage.task_name,
                                BufferDonationPolicy::kSuppress));
    stage_outputs[stage_idx] = std::move(outputs);
  }
  ApplyWritesLocked(staged_inputs, stage_outputs);
}

void TpuGraphImpl::CollectDeferredArgSource(
    const ArgSource& source,
    const absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
    std::vector<bool>& seen_input,
    std::vector<DeviceBufferRef>& deferred_inputs) {
  if (const auto* input_ref = std::get_if<InputRef>(&source)) {
    if (seen_input[input_ref->input_idx]) {
      return;
    }
    seen_input[input_ref->input_idx] = true;
    if (staged_inputs[input_ref->input_idx].has_value() &&
        staged_inputs[input_ref->input_idx]->is_deferred()) {
      deferred_inputs.push_back(*staged_inputs[input_ref->input_idx]);
    }
    return;
  }
  if (const auto* pinned = std::get_if<PinnedDeviceBufferRef>(&source);
      pinned != nullptr && pinned->get().is_deferred()) {
    deferred_inputs.push_back(pinned->get());
  }
}

void TpuGraphImpl::MaterializeStageInputsLocked(
    const absl::Span<const std::optional<DeviceBufferRef>> staged_inputs)
    const {
  std::vector<DeviceBufferRef> deferred_inputs;
  std::vector<bool> seen_input(staged_inputs.size(), false);
  for (const Stage& stage : stages_) {
    for (const ArgSource& source : stage.arg_sources) {
      CollectDeferredArgSource(source, staged_inputs, seen_input,
                               deferred_inputs);
    }
  }
  if (!deferred_inputs.empty()) {
    TT_THROW_IF_ERROR(Materialize(
        deferred_inputs, MaterializationReason::kCompileModeExecution));
  }
}

DeviceBufferRef TpuGraphImpl::ResolveSingleArg(
    const ArgSource& source,
    absl::Span<const std::optional<DeviceBufferRef>> resolved_inputs,
    const std::vector<std::vector<DeviceBufferRef>>& stage_outputs) {
  if (const auto* input_ref = std::get_if<InputRef>(&source)) {
    ABSL_CHECK(resolved_inputs[input_ref->input_idx].has_value())  // CRASH_OK
        << "Expected resolved input " << input_ref->input_idx
        << " to be populated before resolving graph arguments. This is a "
           "TorchTPU bug.";
    return *resolved_inputs[input_ref->input_idx];
  }
  if (const auto* stage_ref = std::get_if<StageOutputRef>(&source)) {
    return stage_outputs[stage_ref->stage_idx][stage_ref->output_idx];
  }
  return std::get<PinnedDeviceBufferRef>(source).get();
}

std::vector<DeviceBufferRef> TpuGraphImpl::ResolveStageArgs(
    const Stage& stage,
    absl::Span<const std::optional<DeviceBufferRef>> resolved_inputs,
    const std::vector<std::vector<DeviceBufferRef>>& stage_outputs) {
  std::vector<DeviceBufferRef> args;
  args.reserve(stage.arg_sources.size());
  for (const ArgSource& source : stage.arg_sources) {
    args.push_back(ResolveSingleArg(source, resolved_inputs, stage_outputs));
  }
  return args;
}

void TpuGraphImpl::ApplyWritesLocked(
    const absl::Span<const std::optional<DeviceBufferRef>> resolved_inputs,
    const std::vector<std::vector<DeviceBufferRef>>& stage_outputs) const {
  for (const StorageWrite& write : writes_) {
    AssignBufferToStorage(
        ResolveSingleArg(write.source, resolved_inputs, stage_outputs),
        write.target);
  }
}

TpuGraphImpl::GraphBuildResult TpuGraphImpl::TryEnsureExecutionGraphBuiltLocked(
    const absl::Span<const std::optional<DeviceBufferRef>> staged_inputs) {
  TT_ASSIGN_OR_THROW(const GraphBuildResult build_result,
                     TryBuildExecutionGraphLocked(staged_inputs));
  if (build_result != GraphBuildResult::kBuilt) {
    ResetExecutionGraphStateLocked();
    if (build_result == GraphBuildResult::kUnsupported) {
      exec_graph_state_ = ExecutionGraphState::kUnsupported;
    }
  }
  return build_result;
}

bool TpuGraphImpl::TryReplayViaExecutionGraphLocked(
    const absl::Span<const std::optional<DeviceBufferRef>> staged_inputs) {
  if (exec_graph_state_ == ExecutionGraphState::kUnsupported) {
    return false;
  }
  if (exec_graph_state_ == ExecutionGraphState::kNotBuilt &&
      !CanLowerToExecutionGraphLocked()) {
    exec_graph_state_ = ExecutionGraphState::kUnsupported;
    return false;
  }
  MaterializeDeferredStagedInputs(staged_inputs);
  const c10::StreamId replay_stream_id =
      GetCurrentStreamId(capture_device_index_);
  // Flush pending eager ops on `replay_stream_id` once before building or
  // inspecting output `use_count()` so same-stream deferred consumers release
  // their temporary `DeviceBufferRef` holds prior to the aliasing check.
  TT_THROW_IF_ERROR(
      FlushStreamForGraphReplay(capture_device_index_, replay_stream_id));

  if (exec_graph_state_ == ExecutionGraphState::kNotBuilt &&
      TryEnsureExecutionGraphBuiltLocked(staged_inputs) !=
          GraphBuildResult::kBuilt) {
    return false;
  }

  TT_ASSIGN_OR_THROW(const GraphReplayResult replay_result,
                     ExecuteGraphReplayLocked(staged_inputs, replay_stream_id));
  if (replay_result == GraphReplayResult::kReplayed) {
    return true;
  }
  if (replay_result == GraphReplayResult::kFallbackOnce) {
    return false;
  }

  // A pure-copy storage input changed on-device layout; rebuild once with
  // the new layout before falling back.
  ResetExecutionGraphStateLocked();
  TT_ASSIGN_OR_THROW(const GraphBuildResult rebuild_result,
                     TryBuildExecutionGraphLocked(staged_inputs));
  if (rebuild_result == GraphBuildResult::kBuilt) {
    TT_ASSIGN_OR_THROW(
        const GraphReplayResult retry_result,
        ExecuteGraphReplayLocked(staged_inputs, replay_stream_id));
    if (retry_result == GraphReplayResult::kReplayed) {
      return true;
    }
    if (retry_result == GraphReplayResult::kFallbackOnce) {
      return false;
    }
  }
  ResetExecutionGraphStateLocked();
  if (rebuild_result != GraphBuildResult::kFallbackOnce) {
    exec_graph_state_ = ExecutionGraphState::kUnsupported;
  }
  return false;
}

void TpuGraphImpl::replay() {
  TranslateTtErrorToC10Error(&TpuGraphImpl::ReplayImpl, this);
}

void TpuGraphImpl::ReplayImpl() {
  absl::MutexLock lock(mu_);
  TT_CHECK_THROW(capture_ended_, error::kFailedPrecondition)
      << "cannot replay a graph without a preceding successful capture";
  TT_CHECK_THROW(GetEagerMode() != EagerMode::kInternalCompileFxGraph,
                 error::kFailedPrecondition)
      << "cannot replay a graph while tracing an FX graph";
  if (IsGraphCaptureActive()) {
    TT_THROW_IF_ERROR(InvalidateActiveGraphCapture(
        TT_ERROR(error::kFailedPrecondition)
        << "cannot replay a graph while capturing a graph"));
  }
  // Like a CUDA graph, the graph replays on the current stream of the device it
  // was captured on, whatever the current device.
  const c10::DeviceGuard device_guard(
      c10::Device(c10::DeviceType::PrivateUse1, capture_device_index_));
  if (!instantiated_) {
    InstantiateLocked();
  }

  // Validates every input and write target before scheduling any host-to-device
  // transfer, so a replay that fails validation leaves both streams and tensors
  // unchanged.
  std::vector<std::optional<DeviceBufferRef>> staged_inputs =
      ValidateAndStageStorageInputsLocked();
  if (TryReplayViaExecutionGraphLocked(staged_inputs)) {
    return;
  }
  ReplayViaEnqueueExecutableLocked(std::move(staged_inputs));
}

void TpuGraphImpl::reset() {
  TranslateTtErrorToC10Error(&TpuGraphImpl::ResetImpl, this);
}

void TpuGraphImpl::ResetImpl() {
  absl::MutexLock lock(mu_);
  if (capture_.has_value()) {
    TT_CHECK_THROW(std::this_thread::get_id() == capture_->capturing_thread_id,
                   error::kFailedPrecondition)
        << "cannot reset a graph being captured on another thread";
    AbortGraphCapture(*capture_);
    capture_.reset();
  }
  ClearCapturedGraphLocked();
}

void TpuGraphImpl::ResetExecutionGraphStateLocked() {
  // Destroy `exec_graph_` first so no bound external or scratch `PjRtBuffer` is
  // freed while `PJRT_ExecutionGraph` still references it, then await the
  // last replay and any pending retirements before releasing bound state.
  exec_graph_.reset();
  if (last_execute_done_future_.has_value()) {
    if (!last_execute_done_future_->IsKnownReady()) {
      last_execute_done_future_->Await()
          .IgnoreError();  // IGNORE_ERROR_OK=cleanup
    }
    last_execute_done_future_.reset();
  }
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
  pjrt_client_.reset();
  exec_graph_state_ = ExecutionGraphState::kNotBuilt;
}

void TpuGraphImpl::ClearCapturedGraphDataLocked() {
  ResetExecutionGraphStateLocked();
  capture_ended_ = false;
  has_multi_queue_or_pinned_stream_ = false;
  has_captured_graph_ = false;
  instantiated_ = false;
  compilation_context_.reset();
  timeline_.clear();
  inputs_.clear();
  writes_.clear();
  stages_.clear();
}

void TpuGraphImpl::ClearCapturedGraphLocked() {
  ClearCapturedGraphDataLocked();
  has_attempted_capture_ = false;
}

at::MempoolId_t TpuGraphImpl::pool() const {
  return TranslateTtErrorToC10Error(&TpuGraphImpl::PoolImpl, this);
}

at::MempoolId_t TpuGraphImpl::PoolImpl() const {
  absl::MutexLock lock(mu_);
  TT_CHECK_THROW(capture_ended_, error::kFailedPrecondition)
      << "cannot call pool() without a preceding successful capture";
  return {0, 0};
}

void TpuGraphImpl::enable_debug_mode() {
  absl::MutexLock lock(mu_);
  // Like a CUDA graph, debug mode keeps the captured graph after capture, as
  // keep_graph=True does, so that it can be dumped.
  keep_graph_ = true;
}

namespace {

[[nodiscard]] std::string PrecompiledStageDebugText(
    const SharedLoadedExecutableWithMetadata& executable,
    const std::string_view task_name) {
  const absl::StatusOr<std::vector<std::shared_ptr<xla::HloModule>>>
      hlo_modules = executable->GetLoadedExecutable()->GetHloModules();
  if (hlo_modules.ok() && !hlo_modules->empty()) {
    return absl::StrCat(
        "// Precompiled executable: ", (*hlo_modules)[0]->name(), "\n",
        (*hlo_modules)[0]->ToString());
  }
  const auto* const exec = executable->GetExecutable();
  return absl::StrCat("// Precompiled executable: ",
                      exec != nullptr ? exec->name() : task_name, "\n");
}

}  // namespace

std::string TpuGraphImpl::BuildDebugDumpTextLocked() const {
  if (stages_.empty()) {
    return "";
  }
  std::unique_ptr<mlir::MLIRContext> mlir_context;
  std::string dump;
  for (size_t stage_idx = 0; stage_idx < stages_.size(); ++stage_idx) {
    const Stage& stage = stages_[stage_idx];
    std::string stage_text;
    if (stage.traversal != nullptr) {
      if (mlir_context == nullptr) {
        mlir_context = MakeMlirContext();
      }
      TT_ASSIGN_OR_THROW(
          stage_text, BuildTraversalMlirText(*stage.traversal, *mlir_context));
    } else if (stage.executable.has_value()) {
      stage_text =
          PrecompiledStageDebugText(*stage.executable, stage.task_name);
    }
    if (stages_.size() > 1) {
      absl::StrAppend(&dump, stage_idx == 0 ? "" : "\n// -----\n", "// Stage ",
                      stage_idx, " of ", stages_.size(), "\n");
    }
    absl::StrAppend(&dump, stage_text);
  }
  return dump;
}

void TpuGraphImpl::debug_dump(const std::string& path) {
  TranslateTtErrorToC10Error(&TpuGraphImpl::DebugDumpImpl, this, path);
}

void TpuGraphImpl::DebugDumpImpl(const std::string& path) {
  std::string dump;
  {
    absl::MutexLock lock(mu_);
    TT_CHECK_THROW(capture_ended_, error::kFailedPrecondition)
        << "cannot call debug_dump() without a preceding successful capture";
    if (!has_captured_graph_) {
      TT_WARN(WarningCategory::kTorchTpu,
              "debug_dump() requires keep_graph=True or enable_debug_mode() "
              "before capture_end(); no graph dump produced");
      return;
    }
    dump = BuildDebugDumpTextLocked();
  }

  const absl::Status write_status =
      tsl::WriteStringToFile(tsl::Env::Default(), path, dump);
  TT_CHECK_THROW(write_status.ok(), error::kInvalidArgument).SetIsUserMessage()
      << "cannot write debug_dump() path '" << path
      << "': " << write_status.message();
}

#endif  // TT_TORCH_VERSION_GE(2, 12)

void RegisterTpuGraphImpl() {}

}  // namespace torch_tpu

#if TT_TORCH_VERSION_GE(2, 12)
namespace at {  // NON_TORCH_TPU_OK=REGISTER_GRAPH_IMPL must be in namespace at.
REGISTER_GRAPH_IMPL(TPU, torch_tpu::TpuGraphImpl)
}  // namespace at
#endif  // TT_TORCH_VERSION_GE(2, 12)
