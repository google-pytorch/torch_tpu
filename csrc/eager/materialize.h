/*
 * Copyright 2025 Google LLC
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

#ifndef TORCH_TPU_CSRC_EAGER_MATERIALIZE_H_
#define TORCH_TPU_CSRC_EAGER_MATERIALIZE_H_

#include <optional>
#include <string_view>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "c10/core/Device.h"
#include "c10/core/Stream.h"
#include "csrc/common/compilation.h"
#include "csrc/common/shape.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/events_queue.h"
#include "csrc/eager/split_traversal.h"
#include "csrc/eager/structured_log_buffer.h"
#include "csrc/pjrt/pjrt_execute.h"
#include "csrc/pjrt/pjrt_transfer.h"

// When an aten op is dispatched, we always create a DeviceBufferList to contain
// the result. This DeviceBufferList will contain a DeferredOp, which describes
// the MLIR necessary to compute the return value of the aten function.
//
// At some point in the future, we may need the actual data for one or more
// tensors/buffers in the DeviceBufferList; this process is called
// materialization, and the behavior depends on the previous state.
//   - If the DeviceBufferList was alread fully materialized, no-op.
//   - If the DeviceBufferList has a DeferredOp, then that DeferredOp will be
//     compiled (or retrieved from the cache) and executed, and the
//     DeviceBufferList will be updated to hold the results.
//   - Compiled mode placeholder buffers cannot be materialized, as they
//     represent data that does not exist during compilation. It is an error to
//     call Materialize during the compilation phase of torch.compile.

namespace torch_tpu {

// Executes all deferred nodes in the list, and updates them in place.  No-op
// for nodes that are already materialized.
// Optional parameter mode can be set to false to avoid splitting the op graph
// traversal and, hence, compile it as a whole. Returns an error if any of the
// nodes are placeholder buffers, or if any leaf input in the traversed graph is
// a placeholder.
absl::Status Materialize(absl::Span<const SharedDeviceBufferList> nodes,
                         MaterializationReason reason,
                         GraphSplitMode mode = GraphSplitMode::kSplitGraph);

// Materializes all of the buffers and connected leaf nodes in-place.
// This materializes all DeviceBufferLists referenced which are not already
// materialized; no-op for all materialized DeviceBufferLists.
// Errors if any of the buffers are placeholders.
absl::Status Materialize(absl::Span<const DeviceBufferRef> buffer_refs,
                         MaterializationReason reason,
                         GraphSplitMode mode = GraphSplitMode::kSplitGraph);

// Materializes the given node in-place. Delegates to the span overload.
inline absl::Status Materialize(
    const SharedDeviceBufferList& node, MaterializationReason reason,
    GraphSplitMode mode = GraphSplitMode::kSplitGraph) {
  return Materialize(absl::Span<const SharedDeviceBufferList>(&node, 1), reason,
                     mode);
}

// Materializes the given buffer in-place. Delegates to the span overload.
inline absl::Status Materialize(
    const DeviceBufferRef& buffer_ref, MaterializationReason reason,
    GraphSplitMode mode = GraphSplitMode::kSplitGraph) {
  return Materialize(absl::Span<const DeviceBufferRef>(&buffer_ref, 1), reason,
                     mode);
}

// Enqueues an executable for materialization using
// `executable->output_shapes()` (converting each `xla::Shape` inline without
// allocating a `std::vector<Shape>`), or using explicit `output_shapes` when
// runtime output shape overrides apply. These outputs will be materialized,
// i.e. will hold PjRtBuffers, but these PjRtBuffers will not be ready until the
// executable reaches the front of the materialization queue, is Executed, and
// the execution completes.
absl::StatusOr<std::vector<DeviceBufferRef>> EnqueueExecutable(
    SharedLoadedExecutableWithMetadata executable,
    std::vector<DeviceBufferRef> arguments, std::string_view task_name = "",
    BufferDonationPolicy donation_policy = BufferDonationPolicy::kAllow);
absl::StatusOr<std::vector<DeviceBufferRef>> EnqueueExecutable(
    SharedLoadedExecutableWithMetadata executable,
    std::vector<DeviceBufferRef> arguments,
    absl::Span<const Shape> output_shapes, std::string_view task_name = "",
    BufferDonationPolicy donation_policy = BufferDonationPolicy::kAllow);

// Hook invoked by `EnqueueExecutable` when the current thread is capturing a
// `torch.accelerator.Graph`, recording the precompiled executable instead of
// launching it eagerly.
using CaptureExecutableHook = absl::Status (*)(
    SharedLoadedExecutableWithMetadata executable,
    std::vector<DeviceBufferRef> arguments,
    absl::Span<const DeviceBufferRef> outputs, c10::DeviceIndex device_index,
    c10::StreamId stream_id, std::string_view task_name);

// Registers the callback invoked by `EnqueueExecutable` during graph capture.
void RegisterCaptureExecutableHook(CaptureExecutableHook hook);

// Ensures all deferred ops, background materialization/execution tasks, and
// stream event waits queued on `(device_index, stream_id)` have been host-side
// enqueued onto PJRT before `TpuGraphImpl` directly enqueues a resident
// execution graph replay. Fast no-op when the stream and worker are idle.
absl::Status FlushStreamForGraphReplay(c10::DeviceIndex device_index,
                                       c10::StreamId stream_id);

// Shuts down the materialization worker and joins its threads.
void ShutDownMaterializationState();

// Materializes all live tensors on the given stream.
// This is an async operation; after the live tensor state has been evaluated,
// and all work on the stream has been enqueued for materialization, the
// snapshot is returned and can be queried or awaited to determine when the
// materialization is complete.
absl::StatusOr<EventSnapshot> MaterializeStream(
    c10::DeviceIndex device_index, c10::StreamId stream_id,
    MaterializationReason reason,
    GraphSplitMode mode = GraphSplitMode::kSplitGraph,
    absl::Span<const SharedDeviceBufferList> must_materialize = {});

// Like MaterializeStream, except it atomically returns `std::nullopt` without
// materializing when the current thread captures a graph or another thread
// reserved or is capturing `(device_index, stream_id)`.
absl::StatusOr<std::optional<EventSnapshot>>
MaterializeStreamIfNotCapturedByAnotherThread(
    c10::DeviceIndex device_index, c10::StreamId stream_id,
    MaterializationReason reason,
    GraphSplitMode mode = GraphSplitMode::kSplitGraph);

// Materializes all live tensors on the current stream.
// This is an async operation; after the live tensor state has been evaluated,
// and all work on the stream has been enqueued for materialization, the
// snapshot is returned and can be queried or awaited to determine when the
// materialization is complete.
absl::StatusOr<EventSnapshot> MaterializeCurrentStream(
    MaterializationReason reason,
    GraphSplitMode mode = GraphSplitMode::kSplitGraph,
    absl::Span<const SharedDeviceBufferList> must_materialize = {});

// Materializes all live tensors on the given device.
// This is an async operation; after the live tensor state has been evaluated,
// and all work on the device has been enqueued for materialization, one
// snapshot is returned for each stream on the device, and each stream can be
// queried or awaited to determine when the materialization is complete.
absl::StatusOr<std::vector<EventSnapshot>> MaterializeDevice(
    c10::DeviceIndex device_index, MaterializationReason reason,
    GraphSplitMode mode = GraphSplitMode::kSplitGraph,
    absl::Span<const SharedDeviceBufferList> must_materialize = {});

absl::Status EagerlyExecuteStream(
    c10::DeviceIndex device_index, c10::StreamId stream_id,
    MaterializationReason reason,
    GraphSplitMode mode = GraphSplitMode::kSplitGraph,
    absl::Span<const SharedDeviceBufferList> must_materialize = {});

// Like EagerlyExecuteStream, except it atomically skips execution when the
// current thread captures a graph or another thread reserved or is capturing
// `(device_index, stream_id)`.
absl::Status EagerlyExecuteStreamIfNotCapturedByAnotherThread(
    c10::DeviceIndex device_index, c10::StreamId stream_id,
    MaterializationReason reason,
    GraphSplitMode mode = GraphSplitMode::kSplitGraph);

absl::Status EagerlyExecuteCurrentStream(
    MaterializationReason reason,
    GraphSplitMode mode = GraphSplitMode::kSplitGraph,
    absl::Span<const SharedDeviceBufferList> must_materialize = {});

// Wakes the background materialization worker to process ready work already
// queued on `(device_index, stream_id)`.
void NotifyMaterializationWorker(c10::DeviceIndex device_index,
                                 c10::StreamId stream_id);

// Atomically schedules `transfer` and a completion snapshot on the current
// stream (materializing `must_materialize`), then waits for both the stream
// snapshot and `transfer` to finish before returning.
absl::Status ExecuteBlockingDeviceToHostTransfer(
    DeviceToHostTransfer transfer, MaterializationReason reason,
    GraphSplitMode mode = GraphSplitMode::kSplitGraph,
    absl::Span<const SharedDeviceBufferList> must_materialize = {});

// Returns the error for materializing tensors or synchronizing streams on a
// thread that is capturing a graph. Like a synchronization during the capture
// of a CUDA graph, it invalidates the capture.
absl::Status MaterializeWhileCapturingGraphError();

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_EAGER_MATERIALIZE_H_
