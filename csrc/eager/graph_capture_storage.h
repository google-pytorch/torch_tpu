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

#ifndef TORCH_TPU_CSRC_EAGER_GRAPH_CAPTURE_STORAGE_H_
#define TORCH_TPU_CSRC_EAGER_GRAPH_CAPTURE_STORAGE_H_

#include <atomic>
#include <cstdint>
#include <optional>
#include <vector>

#include "ATen/core/TensorBody.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "c10/core/Allocator.h"
#include "c10/core/Device.h"
#include "c10/core/Storage.h"
#include "csrc/common/dimension_types.h"
#include "csrc/eager/current_stream.h"
#include "csrc/eager/device_buffer.h"

namespace torch_tpu {

// A tensor storage holding a buffer produced during graph capture.
struct CapturedStorageWrite {
  // Strong reference to the target storage, keeping its `c10::StorageImpl` and
  // `c10::DataPtr` slot alive so `ClearCapturedDeferredStorages()` and graph
  // replay can inspect and update the slot safely.
  c10::Storage storage;
  // Snapshot of the `DeviceBufferRef` held by `storage` at the end of capture.
  // Kept separately because `EndGraphCaptureStorageTracking()` restores
  // pre-existing storages back to their pre-capture buffers before returning
  // (and `ClearCapturedDeferredStorages()` overwrites capture-created storages
  // with empty buffers), so `storage`'s live slot no longer holds the captured
  // output.
  DeviceBufferRef final_buffer;
  // True if `storage` was created during capture.
  bool created = false;
};

// Summary of the tensor storages read or written during a graph capture.
//
// Capture "placeholders" installed here are pending-execution buffers
// (`DeviceBufferList::CreatePendingExecution`, error-marked until replaced at
// replay time) that stand in for a pre-existing storage's or pinned CPU host
// input's replay-time contents; they are distinct from
// `DeviceBufferRef::is_placeholder()` (FX/compile-mode
// `NoDataType::kPlaceholder`).
struct CapturedGraphStorages {
  // Maps each capture placeholder, installed on the first read of a storage
  // that existed before capture, to that storage.
  absl::flat_hash_map<DeviceBufferRef, c10::Storage> placeholder_to_storage;
  // Maps each placeholder buffer standing for the contents of a pinned CPU
  // tensor that capture copied to the device to that CPU tensor.
  absl::flat_hash_map<DeviceBufferRef, at::Tensor> placeholder_to_host_tensor;
  // Outputs of precompiled executables captured during graph capture. Not
  // populated by `EndGraphCaptureStorageTracking()`; `TpuGraphImpl` fills this
  // from drained `CompiledExecution` items so `ClearCapturedDeferredStorages()`
  // clears or poisons created storages holding them.
  absl::flat_hash_set<DeviceBufferRef> captured_executable_outputs;
  // Storages that existed before capture and were written during capture,
  // and storages created during capture that are still alive.
  std::vector<CapturedStorageWrite> writes;
};

// Begins tracking the tensor storages read and written for the process-wide
// `torch.accelerator.Graph` capture identified by `capture_id` on
// `capture_stream`. Tracking is active only while `GetActiveGraphCaptureId()`
// equals `capture_id`.
//
// While tracking, the first read of a storage that existed before capture
// replaces its buffer with an error-marked placeholder on `capture_stream`, so
// that the captured graph reads the storage's contents at replay time instead
// of baking in its current value, and anything that awaits the placeholder
// fails immediately rather than hanging. The first storage accessed through
// each slot, and every storage created during capture, is kept alive until
// tracking ends. Tracked reads, writes, `MakeDataPtr` allocations, and
// `ReplaceStorageDataPtr` replacements fail if the current stream or target
// device does not match `capture_stream`. Reading, writing, or replacing a
// copy-on-write storage, or replacing a storage that existed before capture,
// also fails. An explicit FX trace during capture does not track new storages,
// while tracked reads (except compile-mode placeholders), writes, and resizes
// of storages already tracked by the active capture are still rejected.
//
// Preconditions:
// - Tracking is process-wide: no other thread may concurrently create, read,
//   or write TPU tensors while a capture is in progress (PyTorch's autograd
//   device worker thread runs backward ops serially on the capture stream while
//   the capturing thread waits).
// - Non-owning (borrowing) `c10::DataPtr` slots are rejected during capture so
//   tracked storages cannot outlive their owning `DeviceBufferRef*` slot.
void BeginGraphCaptureStorageTracking(DeviceStreamId capture_stream,
                                      uint64_t capture_id);

// Ends tracking for `capture_id`, restores the original buffers of pre-existing
// storages, and returns the captured storages. Takes `capture_id` so a `Graph`
// that outlives `ResetEagerState()` in tests cannot end a subsequent capture;
// returns an empty result without modifying state if tracking for `capture_id`
// was not begun or has already ended.
CapturedGraphStorages EndGraphCaptureStorageTracking(uint64_t capture_id);

// Returns a placeholder for the contents of `host`, a pinned CPU tensor that
// the active graph capture copies to the TPU device `device_index`, so that
// every replay copies the contents that `host` has at replay time. Preserves
// `custom_layout` on the placeholder when provided. Returns an error if the
// copy is not on a capturing stream.
absl::StatusOr<DeviceBufferRef> CreateCapturedHostInput(
    const at::Tensor& host, c10::DeviceIndex device_index,
    std::optional<CustomLayout> custom_layout = std::nullopt);

enum class StorageClearMode { kNormal, kAborted };

// Replaces the buffers of storages created during capture that still hold a
// captured DeferredOp, placeholder, or un-fulfilled pending execution buffer.
// When `mode` is `kNormal`, replaces them with empty buffers on the storage's
// device (preserving layout and `is_pinned_host`) so they remain readable
// before the first replay; when `mode` is `kAborted`, marks them with an error
// buffer without dispatching empty fills. Must be called after the captured
// DeferredOps have been extracted from the capture stream.
absl::Status ClearCapturedDeferredStorages(
    const CapturedGraphStorages& captured, StorageClearMode mode);

// Returns an error if a graph capture is active in the process and `storage`
// existed before it began: capture cannot restore the original size of such a
// storage when it ends.
absl::Status ValidateStorageResizableDuringGraphCapture(
    const c10::Storage& storage);

// Returns an error if a graph capture is active in the process and `storage`
// cannot be read (see GetBaseBuffer()): in addition to the write restrictions
// below, a storage that capture has not accessed yet must not have a dynamic
// shape. Unlike an actual read, this doesn't install a placeholder.
absl::Status ValidateStorageReadableDuringGraphCapture(
    const c10::Storage& storage);

// Returns an error if a graph capture is active in the process and `storage`
// cannot be written (wrong capture stream, copy-on-write storage, non-owning
// storage, or a capture-tracked storage accessed from an FX sub-trace).
absl::Status ValidateStorageWritableDuringGraphCapture(
    const c10::Storage& storage);

// Returns true if a graph capture is active in the process and `storage` is
// already tracked by that capture (either as a pre-existing storage that has
// been accessed during capture or as a storage created during capture).
[[nodiscard]] bool IsStorageTrackedByActiveGraphCapture(
    const c10::Storage& storage);

// If a graph capture is active in the process and `buffer` is a capture input
// placeholder installed for a pre-existing storage, returns the buffer that
// the storage held before capture first accessed it; otherwise returns
// `std::nullopt`.
[[nodiscard]] std::optional<DeviceBufferRef>
GetCapturedPlaceholderInitialBuffer(const DeviceBufferRef& buffer);

// Access kind checked by `ValidateFxTraceStorageAccessDuringGraphCapture`.
enum class FxTraceStorageAccess {
  // Read access: rejects capture-tracked storages except compile-mode
  // placeholder buffers.
  kRead,
  // Write access: rejects all capture-tracked storages.
  kWrite,
};

// Validates that an FX sub-trace (`EagerMode::kInternalCompileFxGraph`)
// running during an active graph capture does not read or write a storage
// tracked by that capture.
absl::Status ValidateFxTraceStorageAccessDuringGraphCapture(
    const c10::Storage& storage, FxTraceStorageAccess access);

namespace internal {

// Controls how `ReadCapturedStorageSlot` interacts with an active graph
// capture.
enum class CaptureReadMode {
  // Validates capture invariants (stream, non-COW, owning slot) and replaces
  // pre-existing storages with a capture placeholder on first read.
  kTrackCapture,
  // Reads the storage's current `DeviceBufferRef` without validating capture
  // state or installing a placeholder (for metadata inspection and tests).
  kPeek,
};

// Fast-path flag so non-capturing tensor accesses avoid taking a mutex.
extern std::atomic<bool> g_capture_storage_tracking_active;

[[nodiscard]] inline bool IsGraphCaptureStorageTrackingActive() {
  return g_capture_storage_tracking_active.load(std::memory_order_acquire);
}

// Hooks invoked by `tensor_to_buffer` while capture storage tracking is active.
absl::StatusOr<DeviceBufferRef> ReadCapturedStorageSlot(
    const c10::Storage& storage, CaptureReadMode read_mode);
absl::StatusOr<std::optional<DeviceBufferRef>> TryWriteCapturedStorage(
    const c10::Storage& storage, DeviceBufferRef buffer_ref);
absl::Status ValidateMakeCapturedDataPtr(c10::DeviceIndex device_idx);
absl::Status ReplaceCapturedStorageDataPtr(const c10::Storage& storage,
                                           c10::DataPtr new_data_ptr);
void RecordCreatedCapturedStorage(const c10::Storage& storage);

// Restores pre-existing storages and clears any active capture storage tracking
// state. Intended for test cleanup in `ResetEagerState()`.
void ResetGraphCaptureStorageTrackingForTesting();

}  // namespace internal

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_EAGER_GRAPH_CAPTURE_STORAGE_H_
