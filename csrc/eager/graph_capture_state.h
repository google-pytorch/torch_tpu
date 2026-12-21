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

#ifndef TORCH_TPU_CSRC_EAGER_GRAPH_CAPTURE_STATE_H_
#define TORCH_TPU_CSRC_EAGER_GRAPH_CAPTURE_STATE_H_

#include <cstdint>
#include <optional>

#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "csrc/eager/current_stream.h"

// Tracks the process-wide active `torch.accelerator.Graph` capture.
//
// Like CUDA graph capture, at most one graph capture may be underway in a
// process at a time. The active capture records its root stream (plus any
// secondary streams enrolled via `TryBeginStreamGraphCapture()`), a monotonic
// capture ID used to tag captured events, and the first error that invalidated
// the capture. Process-wide state and any recorded invalidation error persist
// across `EndStreamGraphCapture()` / `DrainCapturedDeviceWork()` until
// `EndActiveGraphCapture()`, and are reset atomically by `ClearAllStreams()`.
//
// To begin a capture, call `TryBeginActiveGraphCapture()` in `events_queue.h`.

namespace torch_tpu {

// Clears process-wide active graph capture state and its invalidation error.
// Callers drain or end stream capture state via `events_queue`.
void EndActiveGraphCapture();

// Returns the root stream of the active graph capture, or nullopt if no graph
// capture is active. A capture invalidated by an error remains active until it
// ends.
[[nodiscard]] std::optional<DeviceStreamId> GetActiveGraphCaptureStream();

// Returns whether a graph capture is currently active in this process.
[[nodiscard]] bool IsGraphCaptureActive();

// Returns whether synchronous host-side validation checks are allowed (false
// during FX graph tracing or manual-sync deferral on the calling thread, or
// while a graph capture is active anywhere in the process).
[[nodiscard]] bool AllowsHostSyncValidation();

// Returns whether optional host-side debug checks should run
// (`GetEnableDebugChecks() && AllowsHostSyncValidation()`).
[[nodiscard]] bool ShouldRunHostDebugChecks();

// Returns the monotonic ID of the active graph capture, or nullopt if no graph
// capture is active.
[[nodiscard]] std::optional<uint64_t> GetActiveGraphCaptureId();

// Returns `error`. If a graph capture is active and `error` is non-OK, also
// records `error` as the reason why the capture failed unless an earlier error
// already invalidated it. Does nothing when `error.ok()` or no capture is
// active.
absl::Status InvalidateActiveGraphCapture(absl::Status error);

// Returns the first error that invalidated the active graph capture, or OK if
// no error invalidated it or no capture is active.
absl::Status GetActiveGraphCaptureError();

// Returns `kPythonNotImplementedError`, without invalidating the capture, if
// `stream` is not `capture_stream`.
// TODO(cbasile): Support multi-stream fork-join graph capture once event-based
// stream enrollment lands.
absl::Status ValidateGraphCaptureStream(DeviceStreamId capture_stream,
                                        DeviceStreamId stream);

// Returns the error for using the contents of a tensor that a graph capture in
// progress read or wrote: until the capture ends, its contents are only known
// to the captured graph.
absl::Status TensorAccessedByGraphCaptureError();

namespace internal {

// Atomically checks that no process-wide graph capture is active, invokes
// `begin_stream_capture` while holding the active-capture mutex, and on success
// records `stream` as the active capture root and returns its new monotonic
// capture ID. Intended for `TryBeginActiveGraphCapture()` in `events_queue.cc`.
[[nodiscard]] std::optional<uint64_t> TryBeginActiveGraphCaptureWithLock(
    DeviceStreamId stream, absl::FunctionRef<bool()> begin_stream_capture);

// Invokes `clear_streams` and clears process-wide active graph capture state
// atomically under the active-capture mutex. Intended for `ClearAllStreams()`
// in `events_queue.cc`.
void ClearActiveGraphCaptureWithLock(absl::FunctionRef<void()> clear_streams);

// Registers a callback invoked (after releasing the active-capture mutex)
// whenever `ClearActiveGraphCaptureWithLock()` runs, receiving the capture ID
// that was active if any. Used by subscribers such as `graph_capture_storage`
// and `device_gen_impl` to reset capture tracking on `ClearAllStreams()`
// without introducing a BUILD cycle or inverting lock order.
void RegisterGraphCaptureClearHook(
    void (*hook)(std::optional<uint64_t> cleared_capture_id));

}  // namespace internal

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_EAGER_GRAPH_CAPTURE_STATE_H_
