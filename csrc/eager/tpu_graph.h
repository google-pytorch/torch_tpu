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
#include <thread>  // NOLINT(build/c++11)
#include <variant>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "csrc/common/macro_utils.h"
#if TT_TORCH_VERSION_GE(2, 12)
#include "ATen/core/GraphImplInterface.h"
#endif
#include "ATen/core/TensorBody.h"
#include "c10/core/Allocator.h"
#include "c10/core/Device.h"
#include "c10/core/Storage.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/compilation.h"
#include "csrc/common/shape.h"
#include "csrc/eager/current_stream.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/events_queue.h"
#include "csrc/eager/graph_capture_storage.h"
#include "csrc/eager/traversal.h"
#include "xla/layout.h"

namespace torch_tpu {

#if TT_TORCH_VERSION_GE(2, 12)  // PyTorch 2.12 added torch.accelerator.Graph.

// Implements `torch.accelerator.Graph` on TPU.
//
// Capture and compilation:
// - Records deferred ops, precompiled `torch.compile` executables, and
//   multi-stream fork-join DAGs issued during graph capture on a non-default
//   root capture stream (plus secondary streams enrolled via
//   `Stream.wait_event()` / `Stream.wait_stream()`) in any eager mode and
//   compile eager segments as full graphs (`GraphSplitMode::kFullGraph`,
//   splitting only at hard `OpSplitMode`, precompiled executable,
//   `Event.record()`, or cross-stream synchronization boundaries; an
//   unobserved `Event.record()` flushes pending eager work and introduces a
//   segment boundary even if no stream waits on it). Enrolled streams report
//   `is_capturing() == True` until capture ends.
// - Capture is process-wide: at most one graph capture may be active per
//   process, and no other thread may concurrently execute TPU ops while
//   capture is active (PyTorch's autograd device worker thread runs backward
//   ops serially on the capture stream while the capturing thread waits).
//   Non-global capture modes (`ThreadLocal`, `Relaxed`) warn and behave like
//   global mode. Issuing ops on an uncaptured stream fails without invalidating
//   capture; all forked streams must causally join back into the root capture
//   stream before `capture_end()`, and capture must begin and end on the same
//   thread, device, and root stream.
// - Unlike CUDA (which permits unsynchronized cross-stream tensor accesses with
//   runtime race semantics), TPU graph capture validates causal vector clocks
//   across all enrolled streams at `capture_end()` and fails if an input to a
//   captured op or precompiled executable, a pinned host copy, or a generator
//   state written on one stream is read on another, or if collective
//   communications run across streams, without a causal `Event.record()` /
//   `Stream.wait_event()` chain. Direct storage mutations are validated in
//   follow-up storage tracking.
// - Replay executes stitched multi-stream segments serialized onto a single
//   host replay timeline, and cross-stream synchronization boundaries break
//   eager XLA fusion across the boundary.
//   TODO(cbasile): Lower multi-queue timelines onto concurrent PJRT execution-
//   graph queues instead of serializing stitched segments.
// - Operations incompatible with capture (e.g. materialization, stream/device
//   synchronization, or replaying another graph) invalidate the capture so
//   `capture_end()` fails; `reset()` is required before capturing again.
// - Custom memory pools are not supported on TPU: passing a non-zero `pool` to
//   `capture_begin()` warns once and is ignored, and `pool()` always returns
//   `{0, 0}`.
// - `enable_debug_mode()` enables `keep_graph` (persisting across `reset()`),
//   deferring compilation from `capture_end()` to the first `replay()` or
//   `instantiate()` and retaining captured stages so `debug_dump(path)` can
//   write StableHLO MLIR for eager stages and HLO for precompiled stages (one
//   module per stage). `keep_graph=True` or `enable_debug_mode()` must be set
//   before `capture_end()`.
//
// Storages and replay:
// - First reads of pre-existing tensor storages capture placeholders so every
//   replay reads their runtime contents anew; likewise, live non-blocking
//   copies from pinned CPU tensors are scheduled asynchronously at their
//   captured timeline positions during replay (as on CUDA, the host must not
//   mutate them until the replay's transfers complete).
// - Every replay overwrites captured output storages (both pre-existing and
//   live capture-created storages), executes precompiled stages with input
//   buffer donation suppressed so captured inputs remain valid across replays,
//   and skips `torch._assert_async()` checks (unlike CUDA, which evaluates
//   device assertions on every replay).
// - Strong references to accessed storages and captured pinned CPU tensors are
//   retained until `reset()` or destruction; constant write sources are pinned
//   via `PinnedDeviceBufferRef` so post-replay eager in-place ops cannot
//   auto-donate them. Replay fails if any accessed storage or captured pinned
//   CPU tensor's storage was resized, if a captured CPU tensor was unpinned,
//   or if an input's host-pinning placement or on-device layout changed after
//   capture.
// - Accessing a generator during capture isolates its state from other threads
//   until capture ends and advances its device-resident offset across replays
//   (unless reseeded outside capture). Unlike CUDA, eager RNG ops accumulate
//   Philox step offsets during capture (applied once on `capture_end()`), so
//   concurrent eager RNG draws on forked branches do not create cross-stream
//   tensor dependencies; however, precompiled `@torch.compile` RNG kernels
//   write updated device RNG state tensors that must be causally synchronized
//   across streams. Helpers that save and restore full RNG state tensors (such
//   as `torch.utils.checkpoint(..., preserve_rng_state=True)` and `fork_rng`)
//   are not supported inside capture because reading or setting generator
//   states raises during capture.
//
// Thread safety:
// - Methods on a `TpuGraphImpl` instance are serialized by `mu_`.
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
  struct GraphCaptureSession {
    // The root stream that the capture records operations from.
    DeviceStreamId stream;
    // Monotonic capture ID matching `GetActiveGraphCaptureId()`.
    uint64_t capture_id = 0;
    // Thread that began the capture.
    std::thread::id capturing_thread_id;
  };

  // The index of an input in `inputs_`.
  struct InputRef {
    size_t input_idx = 0;
  };

  struct StageOutputRef {
    size_t stage_idx = 0;
    size_t output_idx = 0;
  };

  // The source of a buffer used by a replay: the contents of an input at the
  // start of the replay, an output of a stage, or a pinned constant buffer.
  using ArgSource =
      std::variant<InputRef, StageOutputRef, PinnedDeviceBufferRef>;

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
    // Cached capture-time XLA layout converted from `placeholder.shape()`, or
    // `std::nullopt` for the default device layout.
    std::optional<std::shared_ptr<const xla::Layout>> layout;
  };

  using Input = std::variant<StorageInput, HostInput>;

  // A host-to-device copy from `HostInput` at `input_idx` executed at its
  // captured timeline position.
  struct HostCopyTimelineItem {
    size_t input_idx = 0;
  };

  // A compiled or eager-traversal execution of `Stage` at `stage_idx`.
  struct StageTimelineItem {
    size_t stage_idx = 0;
  };

  // An ordered replay step (either a pinned host copy or a stage execution).
  using TimelineItem = std::variant<HostCopyTimelineItem, StageTimelineItem>;

  // A tensor storage that every replay overwrites with the buffer from
  // `source`.
  struct StorageWrite {
    ArgSource source;
    c10::Storage target;
    // The size of the buffer from `source`.
    size_t size_bytes = 0;
  };

  // A single compiled or pending stage of the captured graph.
  // - Eager stages hold a non-null `traversal` until discarded on
  //   instantiation when `!keep_graph_`, and populate `executable` at
  //   instantiation.
  // - Precompiled stages have a null `traversal` and populate `executable` at
  //   `capture_end()`.
  struct Stage {
    absl_nullable std::unique_ptr<Traversal> traversal;
    std::optional<SharedLoadedExecutableWithMetadata> executable;
    std::vector<ArgSource> arg_sources;
    // Explicit output shapes for precompiled stages (preserving dynamic output
    // shape overrides from `compiled_mode.cc`). Empty for eager stages, which
    // derive output shapes and compiled layouts from `executable`.
    std::vector<Shape> output_shapes;
    std::string task_name;
  };

  // Maps the buffers used during capture to their sources at replay time.
  using SourceMap = absl::flat_hash_map<DeviceBufferRef, ArgSource>;

  static void AbortGraphCapture(const GraphCaptureSession& session);
  void ClearCapturedGraphDataLocked() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  void ClearCapturedGraphLocked() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  void CaptureBeginImpl(at::MempoolId_t pool,
                        at::GraphCaptureMode capture_mode);
  void CaptureEndImpl();
  void InstantiateImpl();
  void ReplayImpl();
  void ResetImpl();
  at::MempoolId_t PoolImpl() const;
  // Compiles captured stages into PJRT executables.
  void InstantiateLocked() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  // Registers `HostInput` for a `HostCopyCaptureSegment` placeholder into
  // `inputs_` and `sources`, returning its `InputRef`.
  InputRef RegisterHostInputLocked(const DeviceBufferRef& placeholder,
                                   const CapturedGraphStorages& captured,
                                   SourceMap& sources)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  // Returns the source at replay time of `buffer`, a buffer used during
  // capture. Adds the input storage that `buffer` stands for to `inputs_` on
  // its first use; `HostCopyCaptureSegment` placeholders must already be
  // registered in `sources`.
  ArgSource ResolveCapturedBufferLocked(const DeviceBufferRef& buffer,
                                        const CapturedGraphStorages& captured,
                                        SourceMap& sources)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  Stage BuildCapturedStageLocked(size_t stage_idx,
                                 std::unique_ptr<Traversal> traversal,
                                 const CapturedGraphStorages& captured,
                                 SourceMap& sources)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  [[nodiscard]] Stage BuildPrecompiledCapturedStageLocked(
      size_t stage_idx, SharedLoadedExecutableWithMetadata executable,
      absl::Span<const DeviceBufferRef> arguments,
      absl::Span<const DeviceBufferRef> outputs, std::string_view task_name,
      const CapturedGraphStorages& captured, SourceMap& sources)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  // Stitches, validates, prunes, and compiles `drained_streams` into `stages_`
  // and `timeline_`, registering any read inputs in `inputs_`.
  void BuildCapturedStagesLocked(std::vector<StreamWork> drained_streams,
                                 c10::StreamId root_stream_id,
                                 const CapturedGraphStorages& captured,
                                 SourceMap& sources)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  void FinishCaptureEndLocked() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  // Validates all input and output storages before any host-to-device transfer
  // or stream flush, returning staged `DeviceBufferRef`s for `StorageInput`s
  // and `std::nullopt` for `HostInput`s.
  [[nodiscard]] std::vector<std::optional<DeviceBufferRef>>
  ValidateAndStageStorageInputsLocked() const ABSL_SHARED_LOCKS_REQUIRED(mu_);
  // Enqueues materialization once for all deferred buffers consumed by stages
  // so multi-stage replays do not insert redundant graph breaks.
  void MaterializeStageInputsLocked(
      absl::Span<const std::optional<DeviceBufferRef>> staged_inputs) const
      ABSL_SHARED_LOCKS_REQUIRED(mu_);
  static void CollectDeferredArgSource(
      const ArgSource& source,
      absl::Span<const std::optional<DeviceBufferRef>> staged_inputs,
      std::vector<bool>& seen_input,
      std::vector<DeviceBufferRef>& deferred_inputs);
  static DeviceBufferRef ResolveSingleArg(
      const ArgSource& source,
      absl::Span<const std::optional<DeviceBufferRef>> resolved_inputs,
      const std::vector<std::vector<DeviceBufferRef>>& stage_outputs);
  static std::vector<DeviceBufferRef> ResolveStageArgs(
      const Stage& stage,
      absl::Span<const std::optional<DeviceBufferRef>> resolved_inputs,
      const std::vector<std::vector<DeviceBufferRef>>& stage_outputs);
  void ApplyWritesLocked(
      absl::Span<const std::optional<DeviceBufferRef>> resolved_inputs,
      const std::vector<std::vector<DeviceBufferRef>>& stage_outputs) const
      ABSL_SHARED_LOCKS_REQUIRED(mu_);
  void DebugDumpImpl(const std::string& path);
  static void AppendHostCopyDebugMarker(const HostCopyTimelineItem& host_item,
                                        std::string& dump);
  [[nodiscard]] static std::string StageDebugText(
      const Stage& stage, std::unique_ptr<mlir::MLIRContext>& mlir_context);
  // Serializes the StableHLO MLIR of all retained captured eager stages, the
  // HLO of precompiled stages, and interleaved host-copy timeline markers.
  std::string BuildDebugDumpTextLocked() const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  mutable absl::Mutex mu_;
  bool keep_graph_ ABSL_GUARDED_BY(mu_) = false;
  bool capture_ended_ ABSL_GUARDED_BY(mu_) = false;
  // Whether the captured stages are kept after capture, for `debug_dump()` or
  // a later `instantiate()`.
  bool has_captured_graph_ ABSL_GUARDED_BY(mu_) = false;
  bool instantiated_ ABSL_GUARDED_BY(mu_) = false;
  // Populated while a capture that this graph began is in progress.
  std::optional<GraphCaptureSession> capture_ ABSL_GUARDED_BY(mu_);
  c10::DeviceIndex capture_device_index_ ABSL_GUARDED_BY(mu_) = 0;
  // Set once `capture_begin()` starts and cleared only by `reset()`, so even a
  // failed `capture_end()` requires `reset()` before capturing again.
  bool has_attempted_capture_ ABSL_GUARDED_BY(mu_) = false;
  std::shared_ptr<const CompilationContext> compilation_context_
      ABSL_GUARDED_BY(mu_);
  // Ordered sequence of host copies and stages to execute on replay.
  std::vector<TimelineItem> timeline_ ABSL_GUARDED_BY(mu_);
  std::vector<Input> inputs_ ABSL_GUARDED_BY(mu_);
  std::vector<StorageWrite> writes_ ABSL_GUARDED_BY(mu_);
  std::vector<Stage> stages_ ABSL_GUARDED_BY(mu_);
};

#endif  // TT_TORCH_VERSION_GE(2, 12)

// Ensures TpuGraphImpl is linked and registered with at::GraphImplRegistry
// when building against PyTorch 2.12 or later.
void RegisterTpuGraphImpl();

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_EAGER_TPU_GRAPH_H_
