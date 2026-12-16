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

#include <string_view>
#include <vector>

#include "absl/container/flat_hash_set.h"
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
// runtime output shape overrides apply. Outside graph capture, outputs are
// scheduled for execution and hold PjRtBuffers once execution completes.
//
// While a `torch.accelerator.Graph` capture is active, the executable is
// recorded on the capture stream instead of being queued: deferred `arguments`
// stay deferred, outputs fail with `TensorAccessedByGraphCaptureError()` until
// the graph replays, and calls from any other stream fail with
// `kPythonNotImplementedError` without invalidating the capture.
// `donation_policy` controls whether PJRT may donate logical arguments marked
// `jax.buffer_donor`; graph replays pass `BufferDonationPolicy::kSuppress`.
// When `donation_policy` is `kAllow`, the executable still doesn't donate its
// parameters at `non_donatable_parameters`, even if it was compiled to.
absl::StatusOr<std::vector<DeviceBufferRef>> EnqueueExecutable(
    SharedLoadedExecutableWithMetadata executable,
    std::vector<DeviceBufferRef> arguments, std::string_view task_name = "",
    BufferDonationPolicy donation_policy = BufferDonationPolicy::kAllow,
    absl::flat_hash_set<int> non_donatable_parameters = {});
absl::StatusOr<std::vector<DeviceBufferRef>> EnqueueExecutable(
    SharedLoadedExecutableWithMetadata executable,
    std::vector<DeviceBufferRef> arguments,
    absl::Span<const Shape> output_shapes, std::string_view task_name = "",
    BufferDonationPolicy donation_policy = BufferDonationPolicy::kAllow,
    absl::flat_hash_set<int> non_donatable_parameters = {});

// Ensures all deferred ops, background materialization/execution tasks, and
// pending deferred transfer submissions queued on `(device_index, stream_id)`
// have been host-side enqueued onto PJRT before `TpuGraphImpl` directly
// enqueues a resident execution graph replay. Does not wait on unrelated
// blocked streams, and does not device-synchronize already-enqueued compute or
// transfers, with two exceptions: when a cross-stream wait
// (`wait_stream`/`wait_event`) or cross-stream data dependency is queued before
// a pending op or transfer on `(device_index, stream_id)`, or when an inbound
// D2H transfer (`DeviceToHostTransfer::RunAfter`) is still waiting on a
// cross-stream source buffer to materialize, it waits until that prerequisite
// completes so post-wait operations on this stream can submit to PJRT. Transfer
// failures are not returned synchronously here; they surface asynchronously via
// stream synchronization/materialization. Returns immediately lock-free when
// process-wide `pending_tasks_ == 0` and no stream state or pending work exists
// on `(device_index, stream_id)`.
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

// Flushes and synchronizes any pre-capture deferred ops, queued work, and
// cross-stream waits on an uncaptured stream before enrolling it into an active
// graph capture.
absl::Status FlushStreamBeforeGraphCapture(c10::DeviceIndex device_index,
                                           c10::StreamId stream_id);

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

absl::Status EagerlyExecuteCurrentStream(
    MaterializationReason reason,
    GraphSplitMode mode = GraphSplitMode::kSplitGraph,
    absl::Span<const SharedDeviceBufferList> must_materialize = {});

// Invalidates the active graph capture and returns the error for attempting to
// materialize tensors or synchronize streams while a graph capture is active.
absl::Status InvalidateGraphCaptureOnMaterialize();

namespace internal {

// Queries `ref`'s underlying execution ready future for `EventSnapshot`
// tracking without observing subsequent `RecordInPlaceWrite()` overlays.
[[nodiscard]] xla::Future<void> GetSnapshotDeviceReadyFuture(
    const DeviceBufferRef& ref);

}  // namespace internal

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_EAGER_MATERIALIZE_H_
