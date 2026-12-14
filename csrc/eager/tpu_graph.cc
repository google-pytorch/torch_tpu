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
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "csrc/common/macro_utils.h"
#include "mlir/IR/MLIRContext.h"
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
#include "csrc/pjrt/pjrt_transfer.h"
#include "torch/headeronly/core/DeviceType.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/layout.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/tsl/platform/env.h"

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
  }
  if (capture.has_value()) {
    AbortGraphCapture(*capture);
  }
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
    writes_.push_back(
        StorageWrite{.source = ResolveCapturedBufferLocked(
                         write.final_buffer, ended.captured, ctx.sources),
                     .target = write.storage,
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

void TpuGraphImpl::CollectDeferredArgSource(
    const ArgSource& source,
    absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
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
    absl::Span<const std::optional<DeviceBufferRef>> staged_inputs) const {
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
  std::vector<std::optional<DeviceBufferRef>> resolved_inputs =
      ValidateAndStageStorageInputsLocked();
  MaterializeStageInputsLocked(resolved_inputs);
  std::vector<std::vector<DeviceBufferRef>> stage_outputs(stages_.size());
  for (const TimelineItem& item : timeline_) {
    if (const auto* host_item = std::get_if<HostCopyTimelineItem>(&item)) {
      const size_t inp_idx = host_item->input_idx;
      const auto& host_input = std::get<HostInput>(inputs_[inp_idx]);
      TT_ASSIGN_OR_THROW(
          DeviceBufferRef buffer,
          ScheduleHostInput(host_input.host, host_input.placeholder,
                            host_input.layout));
      resolved_inputs[inp_idx] = std::move(buffer);
      continue;
    }
    const auto& stage_item = std::get<StageTimelineItem>(item);
    const size_t stage_idx = stage_item.stage_idx;
    const Stage& stage = stages_[stage_idx];
    std::vector<DeviceBufferRef> args =
        ResolveStageArgs(stage, resolved_inputs, stage_outputs);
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
  ApplyWritesLocked(resolved_inputs, stage_outputs);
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

void TpuGraphImpl::ClearCapturedGraphDataLocked() {
  capture_ended_ = false;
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
