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

#ifndef TORCH_TPU_CSRC_PJRT_PJRT_EXECUTION_GRAPH_H_
#define TORCH_TPU_CSRC_PJRT_PJRT_EXECUTION_GRAPH_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/common/cache_key.h"
#include "xla/future.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/shape.h"
#include "xla/xla_data.pb.h"

namespace torch_tpu {

// Result of querying whether a compiled `xla::PjRtLoadedExecutable` can execute
// as a node inside a device-resident PJRT execution graph without per-launch
// host rendezvous.
struct ExecutableGraphSupport {
  bool is_supported = false;
  std::string unsupported_reason;
};

// Visibility scope of a synchronization event inside a `PjRtExecutionGraph`.
enum class GraphSyncEventScope {
  // Signaled and waited on strictly inside the execution graph.
  kInternal,
  // May have zero internal waiters and be exported as a completion future on
  // replay.
  kExternal,
};

// Ownership classification of a `PjRtBuffer` bound to an execution graph node.
enum class GraphBufferOwnership {
  // Boundary buffer visible outside the graph; PJRT synchronizes its buffer
  // locks and definition events across graph launches and external
  // reads/writes.
  kExternal,
  // Graph-private scratch buffer never read or written outside the graph,
  // allowing the runtime to skip per-replay PJRT buffer lock acquisition.
  kInternalScratch,
};

// Identifies whether a `PjRtGraphBufferPatch` replaces a node input or output
// buffer slot.
enum class GraphBufferSlotKind {
  kInput,
  kOutput,
};

// Describes an in-place replacement of an external (`kExternal`) buffer slot on
// an existing execution graph node.
struct PjRtGraphBufferPatch {
  uint32_t node_id = 0;
  GraphBufferSlotKind slot_kind = GraphBufferSlotKind::kInput;
  size_t slot_index = 0;
  xla::PjRtBuffer* absl_nullable new_buffer = nullptr;
};

// Describes an in-place replacement of the host source pointer on an existing
// host-to-device copy node.
struct PjRtGraphHostPointerPatch {
  uint32_t node_id = 0;
  const void* absl_nullable new_host_ptr = nullptr;
};

// Returns true if the active PJRT backend exposes
// `PJRT_ExecutionGraph_Extension` with all required entry points.
[[nodiscard]] bool IsExecutionGraphExtensionAvailable();

// Returns whether `executable` can execute inside a `PjRtExecutionGraph`, along
// with a diagnostic reason when unsupported.
[[nodiscard]] ExecutableGraphSupport QueryExecutableGraphSupport(
    const xla::PjRtLoadedExecutable& executable);

// Allocates an uninitialized `PjRtBuffer` in the default memory space of the
// active PJRT device with `on_device_shape` (using `on_device_shape.layout()`
// when present, or the plugin's default device layout otherwise).
absl::StatusOr<absl_nonnull std::unique_ptr<xla::PjRtBuffer>>
CreateUninitializedPjRtBuffer(const xla::Shape& on_device_shape);

// Allocates an uninitialized `PjRtBuffer` in the default memory space of the
// active PJRT device using the plugin's default device layout for
// `(element_type, dimensions)`.
absl::StatusOr<absl_nonnull std::unique_ptr<xla::PjRtBuffer>>
CreateUninitializedPjRtBufferWithDefaultLayout(
    xla::PrimitiveType element_type, absl::Span<const int64_t> dimensions);

// Options for a single `PjRtExecutionGraph::Execute` launch.
struct PjRtGraphExecuteOptions {
  int32_t launch_id = 0;
  uint64_t rng_seed = 0;
  absl::Span<const uint32_t> exported_sync_event_ids;
};

// Completion futures returned by `PjRtExecutionGraph::Execute`.
struct PjRtGraphExecuteResult {
  xla::Future<void> done_future;
  std::vector<xla::Future<void>> exported_event_futures;
};

// Thread-safe RAII wrapper around a compiled `PJRT_ExecutionGraph` handle.
//
// Retains shared ownership of the creating `xla::PjRtClient` so the underlying
// `PJRT_ExecutionGraph` is always destroyed before its `PJRT_Client`. External
// (`GraphBufferOwnership::kExternal`) `PjRtBuffer`s bound to the graph must
// remain alive for the lifetime of the graph or until patched out via
// `UpdateNodeBuffers()` and its returned future completes.
class PjRtExecutionGraph {
 public:
  PjRtExecutionGraph(const PjRtExecutionGraph&) = delete;
  PjRtExecutionGraph& operator=(const PjRtExecutionGraph&) = delete;
  PjRtExecutionGraph(PjRtExecutionGraph&&) noexcept;
  PjRtExecutionGraph& operator=(PjRtExecutionGraph&&) noexcept;
  ~PjRtExecutionGraph();

  // Patches external input/output buffer slots and/or host copy source pointers
  // without rebuilding the graph. Updates order after prior `Execute()` calls
  // and before subsequent `Execute()` calls on this graph. Any replaced
  // `PjRtBuffer` must remain alive until the returned future completes.
  absl::StatusOr<xla::Future<void>> UpdateNodeBuffers(
      absl::Span<const PjRtGraphBufferPatch> buffer_patches,
      absl::Span<const PjRtGraphHostPointerPatch> host_pointer_patches = {});

  // Enqueues one replay of the execution graph onto the bound TPU device and
  // returns futures that resolve when device execution (and any requested
  // exported sync events) complete.
  absl::StatusOr<PjRtGraphExecuteResult> Execute(
      const PjRtGraphExecuteOptions& options = {});

 private:
  friend class PjRtExecutionGraphBuilder;
  struct Impl;

  explicit PjRtExecutionGraph(std::unique_ptr<Impl> impl);

  std::unique_ptr<Impl> impl_;
};

// Output of `PjRtExecutionGraphBuilder::Build()`.
struct BuiltExecutionGraph {
  absl_nonnull std::unique_ptr<PjRtExecutionGraph> graph;
  xla::Future<void> ready_future;
};

// Non-thread-safe builder that records executable, copy, and cross-queue
// synchronization nodes and compiles them into a `PjRtExecutionGraph`.
//
// Queue 0 is pre-created with `CorePinningMode::kUnpinned`. Any additional
// queues allocated with `CreateQueue()` that record work must causally fork
// from queue 0 and join back into queue 0 via sync events before `Build()`.
class PjRtExecutionGraphBuilder {
 public:
  // Specification for an executable launch node.
  struct ExecutableNodeSpec {
    uint32_t queue_id = 0;
    const xla::PjRtLoadedExecutable* absl_nullable executable = nullptr;
    absl::Span<xla::PjRtBuffer* absl_nullable const> inputs;
    absl::Span<xla::PjRtBuffer* absl_nullable const> outputs;
    // Optional per-slot ownership flags. When empty, all slots default to
    // `GraphBufferOwnership::kExternal`.
    absl::Span<const GraphBufferOwnership> input_ownerships;
    absl::Span<const GraphBufferOwnership> output_ownerships;
    absl::Span<const uint32_t> wait_sync_events;
    absl::Span<const uint32_t> signal_sync_events;
    int32_t launch_id = 0;
  };

  // Specification for a host-to-device DMA/linearization copy node.
  struct HostToDeviceCopyNodeSpec {
    uint32_t queue_id = 0;
    const void* absl_nullable src_host_ptr = nullptr;
    // Optional host element type and dimensions; when `PRIMITIVE_TYPE_INVALID`,
    // defaults to `dst_buffer`'s element type and logical dimensions.
    xla::PrimitiveType element_type = xla::PRIMITIVE_TYPE_INVALID;
    absl::Span<const int64_t> dimensions;
    // Optional per-dimension byte strides; when empty, assumes compact
    // major-to-minor host layout.
    absl::Span<const int64_t> byte_strides;
    xla::PjRtBuffer* absl_nullable dst_buffer = nullptr;
    GraphBufferOwnership dst_ownership = GraphBufferOwnership::kExternal;
    absl::Span<const uint32_t> wait_sync_events;
    absl::Span<const uint32_t> signal_sync_events;
  };

  // Specification for an in-place device-to-device buffer copy node.
  struct DeviceToDeviceCopyNodeSpec {
    uint32_t queue_id = 0;
    xla::PjRtBuffer* absl_nullable src_buffer = nullptr;
    GraphBufferOwnership src_ownership = GraphBufferOwnership::kExternal;
    xla::PjRtBuffer* absl_nullable dst_buffer = nullptr;
    GraphBufferOwnership dst_ownership = GraphBufferOwnership::kExternal;
    absl::Span<const uint32_t> wait_sync_events;
    absl::Span<const uint32_t> signal_sync_events;
  };

  // Creates a new execution graph builder bound to the active PJRT device.
  static absl::StatusOr<PjRtExecutionGraphBuilder> Create();

  PjRtExecutionGraphBuilder(const PjRtExecutionGraphBuilder&) = delete;
  PjRtExecutionGraphBuilder& operator=(const PjRtExecutionGraphBuilder&) =
      delete;
  PjRtExecutionGraphBuilder(PjRtExecutionGraphBuilder&&) noexcept;
  PjRtExecutionGraphBuilder& operator=(PjRtExecutionGraphBuilder&&) noexcept;
  ~PjRtExecutionGraphBuilder();

  // Allocates a secondary virtual execution queue pinned to `core_pinning_mode`
  // and returns its non-zero `queue_id`.
  absl::StatusOr<uint32_t> CreateQueue(CorePinningMode core_pinning_mode);

  // Allocates a symbolic sync event and returns its `sync_event_id`.
  absl::StatusOr<uint32_t> CreateSyncEvent(
      GraphSyncEventScope scope = GraphSyncEventScope::kInternal);

  // Records `sync_event_id` at the current tail of `queue_id`.
  absl::Status RecordSyncEvent(uint32_t queue_id, uint32_t sync_event_id);

  // Enqueues a wait on `sync_event_id` onto `queue_id`.
  absl::Status WaitSyncEvent(uint32_t queue_id, uint32_t sync_event_id);

  // Appends an executable launch node and returns its `node_id`.
  absl::StatusOr<uint32_t> AddExecutableNode(const ExecutableNodeSpec& spec);

  // Appends a host-to-device copy node and returns its `node_id`.
  absl::StatusOr<uint32_t> AddHostToDeviceCopyNode(
      const HostToDeviceCopyNodeSpec& spec);

  // Appends a device-to-device copy node and returns its `node_id`.
  absl::StatusOr<uint32_t> AddDeviceToDeviceCopyNode(
      const DeviceToDeviceCopyNodeSpec& spec);

  // Validates the recorded DAG, preloads referenced executables on device, and
  // builds a `PjRtExecutionGraph`, consuming this builder.
  absl::StatusOr<BuiltExecutionGraph> Build() &&;

 private:
  struct Impl;

  explicit PjRtExecutionGraphBuilder(std::unique_ptr<Impl> impl);

  std::unique_ptr<Impl> impl_;
};

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_PJRT_PJRT_EXECUTION_GRAPH_H_
