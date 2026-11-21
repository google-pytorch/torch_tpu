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

#ifndef TORCH_TPU_CSRC_EAGER_TPU_GRAPH_H_
#define TORCH_TPU_CSRC_EAGER_TPU_GRAPH_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/macro_utils.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#if TT_TORCH_VERSION_GE(2, 12)
#include "ATen/core/GraphImplInterface.h"
#endif
#include "ATen/core/TensorBody.h"
#include "c10/core/Allocator.h"
#include "c10/core/Device.h"
#include "c10/core/Storage.h"
#include "c10/core/Stream.h"
#include "csrc/common/compilation.h"
#include "csrc/common/compilation_spec.h"
#include "csrc/common/shape.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/eager/traversal.h"
#include "csrc/pjrt/pjrt_execution_graph.h"
#include "xla/future.h"
#include "xla/pjrt/pjrt_client.h"

namespace torch_tpu {

// The state of a graph capture in progress (see tpu_graph.cc).
struct GraphCaptureSession;

// Symbolic synchronization event recorded on an enrolled stream during graph
// capture, used to fork secondary streams and join them back into the root
// capture stream.
struct CapturedGraphEvent {
  std::weak_ptr<GraphCaptureSession> session;
  uint32_t event_id = 0;
};

// Records a symbolic event on `(device_index, stream_id)` within the current
// thread's active graph capture. Fails without invalidating capture if
// `(device_index, stream_id)` is not enrolled in the capture.
absl::StatusOr<CapturedGraphEvent> RecordCapturedGraphEvent(
    c10::DeviceIndex device_index, c10::StreamId stream_id);

// Makes `(device_index, stream_id)` wait on `event`, enrolling a non-default
// secondary stream on the capture device into the active graph capture on its
// first wait.
absl::Status WaitOnCapturedGraphEvent(const CapturedGraphEvent& event,
                                      c10::DeviceIndex device_index,
                                      c10::StreamId stream_id);

#if TT_TORCH_VERSION_GE(2, 12)  // PyTorch 2.12 added torch.accelerator.Graph.

// Implements `torch.accelerator.Graph` on TPU.
//
// Capture and compilation:
// - Records deferred ops, precompiled `torch.compile` executables, and
//   multi-stream fork-join DAGs issued by the capturing thread on a
//   non-default root capture stream (plus secondary streams enrolled via
//   `Event.record()` / `Stream.wait_event()` / `Stream.wait_stream()`) and
//   compiles eager segments as full graphs (`GraphSplitMode::kFullGraph`,
//   splitting only at hard `OpSplitMode`, precompiled executable, or cross-
//   stream synchronization boundaries). Enrolled streams report
//   `is_capturing() == True` until capture ends.
// - Capture ownership is thread-local: issuing ops on an uncaptured stream
//   fails without invalidating capture; all forked streams must causally join
//   back into the root capture stream before `capture_end()`, and capture must
//   begin and end on the same thread and root stream.
// - Operations incompatible with capture (e.g. device synchronization)
//   invalidate the capture so `capture_end()` fails; `reset()` is required
//   before capturing again.
// - `pool()` currently tracks a unique pool ID (or the user-supplied pool) for
//   API parity without aliasing PJRT device buffers across graphs.
// - `enable_debug_mode()` enables `keep_graph` so the captured graph is kept
//   for `debug_dump()`, and this setting persists across `reset()`.
//
// Storages and replay:
// - First reads of pre-existing tensor storages capture placeholders so every
//   replay reads their runtime contents anew; pinned CPU-to-TPU non-blocking
//   copies likewise capture replay-time host inputs.
// - Every replay overwrites captured output storages (both pre-existing and
//   live captured-created storages) and skips `torch._assert_async()` checks.
// - Strong references to accessed storages are retained until `reset()` or
//   destruction; replay fails if any accessed storage was resized after
//   capture.
// - Accessing a generator during capture isolates its state from other threads
//   until capture ends.
//
// Thread safety:
// - Methods on a `TpuGraphImpl` instance are serialized by `mu_`.
// - Concurrent threads accessing the capture stream or captured tensors raise
//   instead of interfering; destroying an active graph on another thread
//   orphans its capture until the owner thread starts a new capture or exits,
//   at which point the next stream/tensor entry point aborts it.
class TpuGraphImpl final : public at::GraphImplInterface {
 public:
  explicit TpuGraphImpl(const at::GraphImplArgs& args = {});
  ~TpuGraphImpl() override;

  TpuGraphImpl(const TpuGraphImpl&) = delete;
  TpuGraphImpl& operator=(const TpuGraphImpl&) = delete;

  void capture_begin(at::MempoolId_t pool,
                     at::GraphCaptureMode capture_mode) override;
  void capture_end() override;
  void instantiate() override;
  void replay() override;
  void reset() override;
  at::MempoolId_t pool() const override;
  void enable_debug_mode() override;
  void debug_dump(const std::string& path) override;

 private:
  // The index of an input in `inputs_`.
  struct InputRef {
    size_t input_idx = 0;
  };

  struct StageOutputRef {
    size_t stage_idx = 0;
    size_t output_idx = 0;
  };

  // The source of a buffer used by a replay: the contents of an input at the
  // start of the replay, an output of a stage, or a constant buffer.
  using ArgSource = std::variant<InputRef, StageOutputRef, DeviceBufferRef>;

  // A tensor storage that existed before capture and was read by the graph.
  struct StorageInput {
    c10::Storage storage;
    // The placeholder that stands for the contents of `storage` in the
    // captured stages.
    DeviceBufferRef placeholder;
  };

  // A pinned CPU tensor that capture copied to the device.
  struct HostInput {
    at::Tensor host;  // UNINITIALIZED_TENSOR_OK=set on construction
    // The placeholder that stands for the contents of `host` in the captured
    // stages.
    DeviceBufferRef placeholder;
    uint32_t queue_id = 0;
  };

  using Input = std::variant<StorageInput, HostInput>;

  struct CapturedQueue {
    c10::StreamId stream_id = 0;
    CorePinningMode core_pinning_mode = CorePinningMode::kUnpinned;
  };

  struct HostCopyTimelineItem {
    size_t input_idx = 0;
    uint32_t queue_id = 0;
  };

  struct StageTimelineItem {
    size_t stage_idx = 0;
    uint32_t queue_id = 0;
  };

  struct RecordEventTimelineItem {
    uint32_t sync_event_idx = 0;
    uint32_t queue_id = 0;
  };

  struct WaitEventTimelineItem {
    uint32_t sync_event_idx = 0;
    uint32_t queue_id = 0;
  };

  using TimelineItem =
      std::variant<HostCopyTimelineItem, StageTimelineItem,
                   RecordEventTimelineItem, WaitEventTimelineItem>;

  // A tensor storage that every replay overwrites with the buffer from
  // `source`.
  struct StorageWrite {
    ArgSource source;
    c10::Storage target;
    Shape shape{Dimensions{}, mlir::ElementType::F32};
    // The size of the buffer from `source`.
    size_t size_bytes = 0;
  };

  struct CapturedStage {
    std::unique_ptr<Traversal> traversal;
    // Non-null when this stage records a precompiled `torch.compile`
    // executable rather than an eager `Traversal`.
    absl_nullable std::shared_ptr<const LoadedExecutableWithMetadata>
        precompiled_executable;
    std::vector<ArgSource> arg_sources;
    std::vector<Shape> output_shapes;
    std::string task_name;
    // The serialized MLIR or HLO of the stage, populated lazily by
    // debug_dump().
    std::string mlir_text;
  };

  struct CompiledStage {
    // Usually holds a single fixed-shape executable; bounded-dynamic eager
    // traversals additionally include preamble/postamble adapter executables.
    std::vector<SharedLoadedExecutableWithMetadata> executables;
    std::vector<ArgSource> arg_sources;
    std::vector<Shape> output_shapes;
    std::string task_name;
  };

  enum class ExecutionGraphState {
    kNotBuilt,
    kReady,
    kUnsupported,
  };

  enum class GraphBuildResult {
    kBuilt,
    kUnsupported,
  };

  enum class QueueTargetPolicy {
    kUseStreamPinning,
    kForceDefault,
  };

  enum class GraphReplayResult {
    kReplayed,
    kNeedsRebuild,
  };

  struct GraphSlotRef {
    uint32_t node_id = 0;
    GraphBufferSlotKind slot_kind = GraphBufferSlotKind::kInput;
    size_t slot_index = 0;
  };

  struct RetiredBufferEntry {
    xla::Future<void> release_future;
    std::vector<DeviceBufferRef> buffers;
  };

  struct GraphBufferBinding;
  struct PendingSlotBinding;
  struct StageBuildArgs;
  struct TailWriteSource;
  struct CaptureFinalizeContext;
  struct ExecutionGraphBuildState;
  struct ExecutionGraphReplayState;

  // Maps the buffers used during capture to their sources at replay time.
  using SourceMap = absl::flat_hash_map<DeviceBufferRef, ArgSource>;

  // Returns whether the current thread owns the capture in progress.
  bool IsCapturedByCurrentThreadLocked() const ABSL_SHARED_LOCKS_REQUIRED(mu_);
  // Destroys `exec_graph_` before releasing any bound external or scratch
  // buffers.
  void ResetExecutionGraphStateLocked() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  // Clears the captured graph.
  void ClearCapturedGraphLocked() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  // Compiles captured stages into PJRT executables.
  void InstantiateLocked() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  // Returns the source at replay time of `buffer`, a buffer used during
  // capture. Adds the input storage or pinned CPU tensor that `buffer` stands
  // for to `inputs_` on its first use.
  ArgSource ResolveCapturedBufferLocked(const DeviceBufferRef& buffer,
                                        const CapturedGraphStorages& captured,
                                        SourceMap& sources,
                                        uint32_t host_queue_id = 0)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  CapturedStage BuildCapturedStageLocked(size_t stage_idx,
                                         std::unique_ptr<Traversal> traversal,
                                         const CapturedGraphStorages& captured,
                                         SourceMap& sources)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  CapturedStage BuildPrecompiledCapturedStageLocked(
      size_t stage_idx, SharedLoadedExecutableWithMetadata executable,
      absl::Span<const DeviceBufferRef> arguments,
      absl::Span<const DeviceBufferRef> outputs, std::string_view task_name,
      const CapturedGraphStorages& captured, SourceMap& sources)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  void AppendCapturedSegmentLocked(size_t seg_idx, CaptureFinalizeContext& ctx)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  void FinishCaptureEndLocked() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  // Validates all input and output storages before any host-to-device transfer
  // or stream flush, returning staged `DeviceBufferRef`s for `StorageInput`s
  // and `std::nullopt` for `HostInput`s.
  std::vector<std::optional<DeviceBufferRef>>
  ValidateAndStageStorageInputsLocked() const ABSL_SHARED_LOCKS_REQUIRED(mu_);
  // Returns whether the instantiated stages and inputs satisfy static
  // `PjRtExecutionGraph` requirements.
  static bool IsInputSupportedInExecutionGraph(const Input& input);
  static bool IsStageSupportedInExecutionGraph(const CompiledStage& stage);
  bool CanLowerToExecutionGraphLocked() const ABSL_SHARED_LOCKS_REQUIRED(mu_);
  absl::StatusOr<bool> StageGraphInputBuffersLocked(
      absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
      ExecutionGraphBuildState& state) const ABSL_SHARED_LOCKS_REQUIRED(mu_);
  [[nodiscard]] bool ShouldUseMultiQueueExecutionGraphLocked(
      QueueTargetPolicy target_policy) const ABSL_SHARED_LOCKS_REQUIRED(mu_);
  bool InitGraphQueuesAndSyncEventsLocked(QueueTargetPolicy target_policy,
                                          ExecutionGraphBuildState& state) const
      ABSL_SHARED_LOCKS_REQUIRED(mu_);
  void AnalyzeGraphStorageSlotsLocked(ExecutionGraphBuildState& state) const
      ABSL_SHARED_LOCKS_REQUIRED(mu_);
  bool IsInputReferencedByWriteLocked(size_t inp_idx) const
      ABSL_SHARED_LOCKS_REQUIRED(mu_);
  absl::Status BindGraphHostInputLocked(size_t inp_idx,
                                        const HostInput& host_input,
                                        ExecutionGraphBuildState& state) const
      ABSL_SHARED_LOCKS_REQUIRED(mu_);
  absl::StatusOr<bool> BindGraphStorageInputLocked(
      size_t inp_idx, const StorageInput& storage_input,
      const DeviceBufferRef& staged_ref, ExecutionGraphBuildState& state) const
      ABSL_SHARED_LOCKS_REQUIRED(mu_);
  absl::StatusOr<bool> BindAllGraphInputsLocked(
      absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
      ExecutionGraphBuildState& state) const ABSL_SHARED_LOCKS_REQUIRED(mu_);
  bool CanWriteDirectlyFromStageLocked(
      size_t write_idx, const ExecutionGraphBuildState& state) const
      ABSL_SHARED_LOCKS_REQUIRED(mu_);
  absl::Status AllocateDirectStageOutputsLocked(
      ExecutionGraphBuildState& state) const ABSL_SHARED_LOCKS_REQUIRED(mu_);
  absl::StatusOr<bool> AppendSingleStageArgLocked(
      size_t stage_idx, size_t arg_idx, const ArgSource& source,
      absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
      StageBuildArgs& stage_args, ExecutionGraphBuildState& state) const
      ABSL_SHARED_LOCKS_REQUIRED(mu_);
  absl::Status AllocateStageOutputBindingsLocked(
      size_t stage_idx, absl::Span<const xla::Shape> out_device_shapes,
      std::vector<xla::PjRtBuffer*>& stage_outputs,
      std::vector<GraphBufferOwnership>& stage_output_ownerships,
      ExecutionGraphBuildState& state) const ABSL_SHARED_LOCKS_REQUIRED(mu_);
  static void RecordStageSlotBindings(uint32_t exec_node_id, size_t stage_idx,
                                      size_t num_outputs,
                                      const StageBuildArgs& stage_args,
                                      ExecutionGraphBuildState& state);
  absl::StatusOr<bool> AddSingleStageToGraphLocked(
      size_t stage_idx, uint32_t builder_queue_id,
      absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
      ExecutionGraphBuildState& state) const ABSL_SHARED_LOCKS_REQUIRED(mu_);
  absl::StatusOr<bool> AddTimelineItemToGraphLocked(
      const TimelineItem& item,
      absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
      ExecutionGraphBuildState& state) const ABSL_SHARED_LOCKS_REQUIRED(mu_);
  absl::StatusOr<std::optional<TailWriteSource>> ResolveTailWriteSourceLocked(
      size_t write_idx,
      absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
      ExecutionGraphBuildState& state) const ABSL_SHARED_LOCKS_REQUIRED(mu_);
  absl::StatusOr<bool> BindSingleTailWriteLocked(
      size_t write_idx,
      absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
      ExecutionGraphBuildState& state) const ABSL_SHARED_LOCKS_REQUIRED(mu_);
  void CommitBuiltExecutionGraphLocked(BuiltExecutionGraph built,
                                       ExecutionGraphBuildState state)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  // Builds `exec_graph_` using materialized `staged_inputs`. Returns non-OK
  // status on runtime input validation or allocation errors, or `kUnsupported`
  // when a graph builder precondition triggers fallback to `EnqueueExecutable`.
  absl::StatusOr<GraphBuildResult> TryBuildExecutionGraphLocked(
      absl::Span<const std::optional<DeviceBufferRef>> staged_inputs)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  absl::StatusOr<GraphBuildResult> TryBuildExecutionGraphWithTargetPolicyLocked(
      absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
      QueueTargetPolicy target_policy) ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  void AppendInputBufferPatchesLocked(size_t inp_idx,
                                      xla::PjRtBuffer* absl_nonnull new_ptr,
                                      const DeviceBufferRef& old_ref,
                                      ExecutionGraphReplayState& state) const
      ABSL_SHARED_LOCKS_REQUIRED(mu_);
  absl::StatusOr<bool> PatchChangedStorageInputLocked(
      size_t inp_idx, const DeviceBufferRef& new_ref,
      ExecutionGraphReplayState& state) const ABSL_SHARED_LOCKS_REQUIRED(mu_);
  absl::StatusOr<bool> CollectInputReplayPatchesLocked(
      absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
      ExecutionGraphReplayState& state) const ABSL_SHARED_LOCKS_REQUIRED(mu_);
  absl::Status ResolveReplayStageArgForLayoutLocked(
      const ArgSource& source, const LoadedExecutableWithMetadata& executable,
      absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
      std::vector<xla::PjRtBuffer*>& stage_inputs,
      std::vector<const xla::Shape*>& known_shapes) const
      ABSL_SHARED_LOCKS_REQUIRED(mu_);
  absl::Status ValidateSingleStageLayoutForReplayLocked(
      size_t stage_idx,
      absl::Span<const std::optional<DeviceBufferRef>> staged_inputs) const
      ABSL_SHARED_LOCKS_REQUIRED(mu_);
  int64_t CountInternalOutputListRefsLocked(
      size_t write_idx, bool target_holds_current,
      absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
      const ExecutionGraphReplayState& state) const
      ABSL_SHARED_LOCKS_REQUIRED(mu_);
  bool HasExternalOutputAliasesLocked(
      size_t write_idx,
      absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
      const ExecutionGraphReplayState& state) const
      ABSL_SHARED_LOCKS_REQUIRED(mu_);
  absl::Status AllocateFreshOutputPatchLocked(
      size_t write_idx, ExecutionGraphReplayState& state) const
      ABSL_SHARED_LOCKS_REQUIRED(mu_);
  bool ApplyReplayPatchesLocked(ExecutionGraphReplayState& state)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  absl::Status CommitExecutionGraphOutputsLocked(
      c10::StreamId replay_stream_id, const xla::Future<void>& done_future)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  // Executes one replay through `exec_graph_`, returning `kNeedsRebuild` only
  // if an incompatible pure-copy buffer layout change requires rebuilding.
  absl::StatusOr<GraphReplayResult> ExecuteGraphReplayLocked(
      absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
      c10::StreamId replay_stream_id) ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  void TryEnsureExecutionGraphBuiltLocked(
      absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
      c10::StreamId replay_stream_id) ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  bool TryReplayViaExecutionGraphLocked(
      absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
      c10::StreamId replay_stream_id) ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  void ReplayViaEnqueueExecutableLocked(
      std::vector<std::optional<DeviceBufferRef>> staged_inputs) const
      ABSL_SHARED_LOCKS_REQUIRED(mu_);
  static DeviceBufferRef ResolveSingleArg(
      const ArgSource& source,
      absl::Span<const std::optional<DeviceBufferRef>> resolved_inputs,
      const std::vector<std::vector<DeviceBufferRef>>& stage_outputs);
  static std::vector<DeviceBufferRef> ResolveStageArgs(
      const CompiledStage& stage,
      absl::Span<const std::optional<DeviceBufferRef>> resolved_inputs,
      const std::vector<std::vector<DeviceBufferRef>>& stage_outputs);
  // Serializes the MLIR of captured stages whose `mlir_text` is not yet
  // populated.
  void PopulateStageMlirTextsLocked() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  mutable absl::Mutex mu_;
  bool keep_graph_ ABSL_GUARDED_BY(mu_) = false;
  bool capture_ended_ ABSL_GUARDED_BY(mu_) = false;
  // Whether the captured stages are kept after capture, for `debug_dump()` or
  // a later `instantiate()`.
  bool has_captured_graph_ ABSL_GUARDED_BY(mu_) = false;
  bool instantiated_ ABSL_GUARDED_BY(mu_) = false;
  // Non-null while a capture that this graph began is in progress. The thread
  // that owns the capture shares it, so that the state of the capture outlives
  // the graph if another thread destroys the graph during capture.
  std::shared_ptr<GraphCaptureSession> capture_ ABSL_GUARDED_BY(mu_);
  c10::DeviceIndex capture_device_index_ ABSL_GUARDED_BY(mu_) = 0;
  c10::StreamId capture_stream_id_ ABSL_GUARDED_BY(mu_) = 0;
  at::MempoolId_t mempool_id_ ABSL_GUARDED_BY(mu_){0, 0};
  std::shared_ptr<const CompilationContext> compilation_context_
      ABSL_GUARDED_BY(mu_);
  std::vector<CapturedQueue> queues_ ABSL_GUARDED_BY(mu_);
  uint32_t num_sync_events_ ABSL_GUARDED_BY(mu_) = 0;
  std::vector<TimelineItem> timeline_ ABSL_GUARDED_BY(mu_);
  std::vector<Input> inputs_ ABSL_GUARDED_BY(mu_);
  std::vector<StorageWrite> writes_ ABSL_GUARDED_BY(mu_);
  std::vector<CapturedStage> captured_stages_ ABSL_GUARDED_BY(mu_);
  std::vector<CompiledStage> compiled_stages_ ABSL_GUARDED_BY(mu_);

  // Resident PJRT execution graph state. Bound external and scratch buffers
  // MUST be declared before `exec_graph_` so `~TpuGraphImpl()` destroys
  // `exec_graph_` before freeing any bound `xla::PjRtBuffer`s.
  ExecutionGraphState exec_graph_state_ ABSL_GUARDED_BY(mu_) =
      ExecutionGraphState::kNotBuilt;
  std::vector<std::optional<DeviceBufferRef>> bound_storage_inputs_
      ABSL_GUARDED_BY(mu_);
  std::vector<std::vector<GraphSlotRef>> input_bound_slots_
      ABSL_GUARDED_BY(mu_);
  std::vector<std::vector<size_t>> input_consumer_stages_ ABSL_GUARDED_BY(mu_);
  std::vector<const void*> bound_host_ptrs_ ABSL_GUARDED_BY(mu_);
  std::vector<uint32_t> host_copy_node_ids_ ABSL_GUARDED_BY(mu_);
  std::vector<DeviceBufferRef> bound_constant_refs_ ABSL_GUARDED_BY(mu_);
  std::vector<DeviceBufferRef> persistent_outputs_ ABSL_GUARDED_BY(mu_);
  std::vector<std::vector<GraphSlotRef>> write_bound_slots_
      ABSL_GUARDED_BY(mu_);
  std::vector<absl_nonnull std::unique_ptr<xla::PjRtBuffer>> scratch_buffers_
      ABSL_GUARDED_BY(mu_);
  std::vector<RetiredBufferEntry> retired_buffers_ ABSL_GUARDED_BY(mu_);
  std::unique_ptr<PjRtExecutionGraph> exec_graph_ ABSL_GUARDED_BY(mu_);
};

#endif  // TT_TORCH_VERSION_GE(2, 12)

// Ensures TpuGraphImpl is linked and registered with at::GraphImplRegistry
// when building against PyTorch 2.12 or later.
void RegisterTpuGraphImpl();

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_EAGER_TPU_GRAPH_H_
