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

#include "csrc/eager/graph_capture_storage.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "ATen/core/TensorBody.h"
#include "absl/algorithm/container.h"
#include "absl/base/attributes.h"
#include "absl/base/no_destructor.h"
#include "absl/base/optimization.h"
#include "absl/base/thread_annotations.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/absl_check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "c10/core/Allocator.h"
#include "c10/core/Device.h"
#include "c10/core/Storage.h"
#include "c10/core/StorageImpl.h"
#include "c10/core/impl/COW.h"
#include "csrc/common/device_type.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/layout_utils.h"
#include "csrc/common/shape.h"
#include "csrc/common/status_builder.h"
#include "csrc/common/utils.h"
#include "csrc/eager/current_stream.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/device_buffer_utils.h"
#include "csrc/eager/eager_mode.h"
#include "csrc/eager/events_queue.h"
#include "csrc/eager/graph_capture_state.h"
#include "csrc/eager/storage_slot.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/python_context.h"

namespace torch_tpu {
namespace internal {

ABSL_CONST_INIT std::atomic<bool> g_capture_storage_tracking_active{false};

}  // namespace internal

namespace {

absl::Status ValidateOwningStorageForCapture(const c10::Storage& storage) {
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Python callers only pass owning TPU
                 // DataPtrs from MakeDataPtr or MakeTensor.
      internal::IsOwningTpuDataPtr(storage.data_ptr()),
      error::kPythonNotImplementedError)
      << "cannot capture a graph over a tensor with non-owning storage";
  return absl::OkStatus();
}

bool ShouldClearCapturedCreatedBuffer(const DeviceBufferRef& final_buffer,
                                      const CapturedGraphStorages& captured) {
  if (final_buffer.is_deferred() ||
      captured.placeholder_to_storage.contains(final_buffer) ||
      captured.placeholder_to_host_tensor.contains(final_buffer) ||
      captured.captured_executable_outputs.contains(final_buffer)) {
    return true;
  }
  // Un-fulfilled pending execution buffers (not yet materialized/errored and
  // not an in-flight host transfer) would hang if awaited before replay.
  return final_buffer.is_materializing() && !final_buffer.is_materialized() &&
         !final_buffer.is_transferring();
}

void OnGraphCaptureCleared(std::optional<uint64_t> cleared_capture_id);

// A tensor storage that existed before graph capture and was read or written
// during capture.
struct PreexistingCapturedStorage {
  c10::Storage storage;
  // The DeviceBufferRef held by `storage` when capture first accessed it.
  DeviceBufferRef initial_buffer;
  // The placeholder installed on the first read of `storage`, if it was read
  // before being written.
  std::optional<DeviceBufferRef> placeholder;
};

struct StorageWriteOrigin {
  uint64_t write_id = 0;
  StreamId stream_id = 0;
  // Reader streams that already emitted a `StorageReadMarker` for `write_id`;
  // once emitted on a reader stream, repeated reads of the same write cannot
  // relax that stream's clock requirement.
  absl::InlinedVector<StreamId, 2> recorded_reader_streams;
};

// Tracks the tensor storages accessed during the process-wide active graph
// capture. Every tracked c10::StorageImpl is held by a strong reference until
// tracking ends, so that its address cannot be reused by a different storage.
struct GraphCaptureStorageState {
  uint64_t capture_id;
  DeviceStreamId capture_stream;
  // Pre-existing storages, in the order their slots were first accessed.
  std::vector<PreexistingCapturedStorage> preexisting;
  // Storages created during capture, in creation order. At the end of capture,
  // a storage referenced only from here was freed during capture.
  std::vector<c10::Storage> created;
  // Survives c10::DataPtr swaps by UntypedStorage.resize_().
  absl::flat_hash_set<const c10::StorageImpl*> created_impls;
  // Slots of `preexisting` and `created`, shared by aliasing storages.
  absl::flat_hash_set<const DeviceBufferRef*> tracked_slots;
  // Maps each capture input placeholder installed for a pre-existing storage to
  // the buffer that storage held before capture accessed it.
  absl::flat_hash_map<DeviceBufferRef, DeviceBufferRef>
      placeholder_to_initial_buffer;
  // Maps the placeholders standing for the contents of the pinned CPU tensors
  // that capture copied to the device to these tensors.
  absl::flat_hash_map<DeviceBufferRef, at::Tensor> host_inputs;
  // Monotonic ID and latest capturing stream for each tracked storage write
  // during capture (covering direct overwrites, `resize_()`, and `DataPtr`
  // replacements), used to catch unsynchronized cross-stream RAW and WAW
  // storage accesses without splitting surrounding deferred ops.
  // Write-after-read (WAR) is not tracked because writing a storage swaps its
  // `DeviceBufferRef` slot rather than mutating an earlier read's immutable
  // `DeviceBufferList` in place, so earlier reads keep their captured buffer
  // intact. This relies on replay runtimes (including multi-queue execution
  // graphs) never mutating a pre-existing storage's input buffer in place
  // concurrently with an earlier reader on another stream.
  uint64_t next_storage_write_id = 0;
  absl::flat_hash_map<const c10::StorageImpl*, StorageWriteOrigin>
      storage_last_write;
};

// Validates that both the thread's current stream and the active stream on
// `device_index` belong to the active graph capture.
absl::Status ValidateCaptureStreamForDevice(
    const GraphCaptureStorageState& state,
    const c10::DeviceIndex device_index) {
  TT_RETURN_IF_ERROR(ValidateGraphCaptureStream(state.capture_stream,
                                                GetCurrentDeviceStreamId()));
  if (device_index == state.capture_stream.device_index) {
    return absl::OkStatus();
  }
  const StreamId target_stream_id =
      (device_index >= 0 && device_index < kMaxDevices)
          ? GetCurrentStreamId(device_index)
          : 0;
  return ValidateGraphCaptureStream(
      state.capture_stream, DeviceStreamId{.device_index = device_index,
                                           .stream_id = target_stream_id});
}

// Serializes all mutations and reads of the active `GraphCaptureStorageState`
// and teardown restoration against concurrent threads.
class ActiveCaptureStorage {
 public:
  void Begin(const DeviceStreamId capture_stream, const uint64_t capture_id)
      ABSL_LOCKS_EXCLUDED(mu_) {
    [[maybe_unused]] static const bool kClearHookRegistered = [] {
      internal::RegisterGraphCaptureClearHook(&OnGraphCaptureCleared);
      return true;
    }();
    // Declared before `lock` so any stale buffers drop after unlocking.
    std::optional<GraphCaptureStorageState> stale_state;
    std::vector<DeviceBufferRef> dropped_buffers;
    absl::MutexLock lock(mu_);
    if (state_.has_value() && state_->capture_id != capture_id &&
        GetActiveGraphCaptureId() == capture_id) {
      RestoreAndClearLocked(stale_state, dropped_buffers);
    }
    ABSL_CHECK(!state_.has_value())  // CRASH_OK=only one capture may be active
        << "Graph capture storage tracking is already active. This is a "
           "TorchTPU bug.";
    ABSL_DCHECK(GetActiveGraphCaptureId() == capture_id);
    state_.emplace(GraphCaptureStorageState{.capture_id = capture_id,
                                            .capture_stream = capture_stream});
    internal::g_capture_storage_tracking_active.store(
        true, std::memory_order_release);
  }

  CapturedGraphStorages End(const uint64_t capture_id)
      ABSL_LOCKS_EXCLUDED(mu_) {
    CapturedGraphStorages captured;
    // Declared before `lock` so storages and buffers drop after unlocking.
    std::optional<GraphCaptureStorageState> ended;
    std::vector<DeviceBufferRef> dropped_buffers;
    absl::MutexLock lock(mu_);
    if (state_.has_value() && state_->capture_id == capture_id) {
      captured = CollectCapturedStoragesLocked();
      RestoreAndClearLocked(ended, dropped_buffers);
    }
    return captured;
  }

  void ResetForTesting() ABSL_LOCKS_EXCLUDED(mu_) {
    std::optional<GraphCaptureStorageState> ended;
    std::vector<DeviceBufferRef> dropped_buffers;
    absl::MutexLock lock(mu_);
    if (state_.has_value()) {
      RestoreAndClearLocked(ended, dropped_buffers);
    }
  }

  void ResetOnCaptureCleared(const std::optional<uint64_t> cleared_capture_id)
      ABSL_LOCKS_EXCLUDED(mu_) {
    std::optional<GraphCaptureStorageState> ended;
    std::vector<DeviceBufferRef> dropped_buffers;
    absl::MutexLock lock(mu_);
    if (!state_.has_value()) {
      return;
    }
    if ((cleared_capture_id.has_value() &&
         state_->capture_id == *cleared_capture_id) ||
        GetActiveGraphCaptureId() != state_->capture_id) {
      RestoreAndClearLocked(ended, dropped_buffers);
    }
  }

  absl::StatusOr<DeviceBufferRef> ReadStorageSlot(
      const c10::Storage& storage, const internal::CaptureReadMode read_mode)
      ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    if (read_mode != internal::CaptureReadMode::kTrackCapture ||
        !HasActiveCaptureLocked()) {
      return internal::GetStorageSlot(storage);
    }
    if (GetEagerMode() == EagerMode::kInternalCompileFxGraph) {
      // Reject reads of capture-tracked tensors during FX sub-traces, while
      // still allowing compile-mode placeholders (e.g. scan body operands)
      // created before entering `kInternalCompileFxGraph`.
      TT_RETURN_IF_ERROR(ValidateFxTraceStorageAccessLocked(
          storage, FxTraceStorageAccess::kRead));
      return internal::GetStorageSlot(storage);
    }
    TT_RETURN_IF_ERROR(ValidateStorageAccessPreconditionsLocked(
        storage, StorageAccessKind::kRead));
    const c10::DeviceIndex device_index = storage.device().index();
    DeviceBufferRef& slot = internal::GetStorageSlot(storage);
    if (!IsTrackedLocked(storage, slot)) {
      TT_ASSIGN_OR_RETURN(DeviceBufferRef placeholder,
                          CreateCaptureInputPlaceholderLocked(slot));
      TrackPreexistingLocked(storage, slot, placeholder);
      // `state_->preexisting.back().initial_buffer` still retains `slot`, so
      // `ReplaceSlotBuffer` does not destroy a buffer while holding `mu_`.
      internal::ReplaceSlotBuffer(slot, std::move(placeholder));
    }
    TT_RETURN_IF_ERROR(RecordCrossStreamStorageReadLocked(
        storage.unsafeGetStorageImpl(), device_index,
        GetCurrentStreamId(device_index)));
    return slot;
  }

  // If capture is active, validates and writes `buffer_ref` into `storage`'s
  // slot under `mu_` and returns `std::nullopt`. Otherwise returns `buffer_ref`
  // unconsumed so the caller can materialize COW outside `mu_`.
  absl::StatusOr<std::optional<DeviceBufferRef>> TryWriteDuringCapture(
      const c10::Storage& storage, DeviceBufferRef buffer_ref)
      ABSL_LOCKS_EXCLUDED(mu_) {
    std::optional<DeviceBufferRef> dropped_buffer;  // Drops after unlocking.
    absl::MutexLock lock(mu_);
    if (!HasActiveCaptureLocked()) {
      return std::move(buffer_ref);
    }
    if (GetEagerMode() == EagerMode::kInternalCompileFxGraph) {
      if (IsStorageTrackedLocked(storage)) {
        return TensorAccessedByGraphCaptureError();
      }
      return std::move(buffer_ref);
    }
    TT_RETURN_IF_ERROR(ValidateStorageAccessPreconditionsLocked(
        storage, StorageAccessKind::kWrite));
    const c10::DeviceIndex device_index = storage.device().index();
    DeviceBufferRef& slot = internal::GetStorageSlot(storage);
    if (!IsTrackedLocked(storage, slot)) {
      TrackPreexistingLocked(storage, slot, /*placeholder=*/std::nullopt);
    }
    TT_RETURN_IF_ERROR(
        RecordStorageWriteLocked(storage, device_index, &slot, buffer_ref));
    dropped_buffer.emplace(
        internal::ReplaceSlotBuffer(slot, std::move(buffer_ref)));
    return std::nullopt;
  }

  absl::Status ValidateMakeDataPtr(const c10::DeviceIndex device_idx)
      ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    if (IsActiveCaptureLocked()) {
      TT_RETURN_IF_ERROR(ValidateCaptureStreamForDevice(*state_, device_idx));
    }
    return absl::OkStatus();
  }

  absl::Status ValidateStorageResizable(const c10::Storage& storage)
      ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    if (!HasActiveCaptureLocked()) {
      return absl::OkStatus();
    }
    if (GetEagerMode() == EagerMode::kInternalCompileFxGraph) {
      if (IsStorageTrackedLocked(storage)) {
        return TensorAccessedByGraphCaptureError();
      }
      return absl::OkStatus();
    }
    return ValidateStorageResizableLocked(storage);
  }

  bool IsStorageTracked(const c10::Storage& storage) ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    return HasActiveCaptureLocked() && IsStorageTrackedLocked(storage);
  }

  std::optional<DeviceBufferRef> GetPlaceholderInitialBuffer(
      const DeviceBufferRef& buffer) ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    if (!HasActiveCaptureLocked()) {
      return std::nullopt;
    }
    const auto it = state_->placeholder_to_initial_buffer.find(buffer);
    if (it == state_->placeholder_to_initial_buffer.end()) {
      return std::nullopt;
    }
    return it->second;
  }

  absl::Status ValidateFxTraceStorageAccess(const c10::Storage& storage,
                                            const FxTraceStorageAccess access)
      ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    return ValidateFxTraceStorageAccessLocked(storage, access);
  }

  absl::Status ValidateNoOpStorageCopy(const c10::Storage& src_storage,
                                       const c10::Storage& dest_storage)
      ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    if (!HasActiveCaptureLocked()) {
      return absl::OkStatus();
    }
    if (GetEagerMode() == EagerMode::kInternalCompileFxGraph) {
      TT_RETURN_IF_ERROR(ValidateFxTraceStorageAccessLocked(
          src_storage, FxTraceStorageAccess::kRead));
      return ValidateFxTraceStorageAccessLocked(dest_storage,
                                                FxTraceStorageAccess::kWrite);
    }
    TT_RETURN_IF_ERROR(ValidateStorageAccessPreconditionsLocked(
        src_storage, StorageAccessKind::kRead));
    return ValidateStorageAccessPreconditionsLocked(dest_storage,
                                                    StorageAccessKind::kWrite);
  }

  absl::Status ReplaceCreatedStorageDataPtr(const c10::Storage& storage,
                                            c10::DataPtr new_data_ptr)
      ABSL_LOCKS_EXCLUDED(mu_) {
    // Declared before `lock` so the replaced `c10::DataPtr` (and any
    // underlying `DeviceBufferRef`/`PjRtBuffer`) drops after unlocking `mu_`.
    c10::DataPtr dropped_data_ptr;
    {
      absl::MutexLock lock(mu_);
      if (HasActiveCaptureLocked()) {
        if (GetEagerMode() == EagerMode::kInternalCompileFxGraph) {
          if (IsStorageTrackedLocked(storage)) {
            return TensorAccessedByGraphCaptureError();
          }
        } else {
          return ReplaceCreatedStorageDataPtrCapturedLocked(
              storage, std::move(new_data_ptr), dropped_data_ptr);
        }
      }
    }
    internal::SetDataPtrNoSwapClearingMaterializer(storage,
                                                   std::move(new_data_ptr));
    return absl::OkStatus();
  }

  absl::StatusOr<DeviceBufferRef> CreateHostInput(
      const at::Tensor& host, const c10::DeviceIndex device_index,
      std::optional<CustomLayout> custom_layout) ABSL_LOCKS_EXCLUDED(mu_) {
    std::optional<DeviceBufferRef> placeholder;
    {
      absl::MutexLock lock(mu_);
      TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Checked by caller.
          IsActiveCaptureLocked(), error::kInternal)
          << "no graph capture is in progress";
      TT_RETURN_IF_ERROR(ValidateCaptureStreamForDevice(*state_, device_index));
      const DeviceStreamId stream{
          .device_index = device_index,
          .stream_id = GetCurrentStreamId(device_index),
      };
      TT_ASSIGN_OR_RETURN(TpuLayout layout, ResolveTpuLayout(host));
      Shape placeholder_shape(std::move(layout.sizes), layout.element_type);
      if (custom_layout.has_value()) {
        placeholder_shape.set_layout(std::move(*custom_layout));
      }
      TT_ASSIGN_OR_RETURN(DeviceBufferRef created,
                          DeviceBufferList::CreatePendingExecution(
                              std::move(placeholder_shape), stream.device_index,
                              stream.stream_id));
      // Only the replays of the graph provide the contents of the placeholder.
      created.device_buffer_list()->SetAsError(
          TensorAccessedByGraphCaptureError());
      TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=capture_begin always enrolls
                     // capture_stream before creating host inputs.
          RecordCapturedHostCopy(created.device_index(), created.stream_id(),
                                 created),
          error::kInternal)
          << "capturing stream is not enrolled for host copy recording";
      state_->host_inputs.emplace(created, host);
      placeholder.emplace(std::move(created));
    }
    return std::move(*placeholder);
  }

  void RecordCreatedStorage(const c10::Storage& storage)
      ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    if (!IsActiveCaptureLocked()) {
      return;
    }
    state_->created_impls.insert(storage.unsafeGetStorageImpl());
    state_->tracked_slots.insert(&internal::GetStorageSlot(storage));
    state_->created.push_back(storage);
  }

 private:
  bool HasActiveCaptureLocked() const ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    return state_.has_value() &&
           GetActiveGraphCaptureId() == state_->capture_id;
  }

  bool IsActiveCaptureLocked() const ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    // An explicit FX sub-trace (e.g. tracing the combine function of a scan)
    // does not track new storages, so it neither records nor depends on
    // untracked storages.
    return HasActiveCaptureLocked() &&
           GetEagerMode() != EagerMode::kInternalCompileFxGraph;
  }

  absl::Status ValidateFxTraceStorageAccessLocked(
      const c10::Storage& storage, const FxTraceStorageAccess access) const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    if (!HasActiveCaptureLocked() ||
        GetEagerMode() != EagerMode::kInternalCompileFxGraph ||
        !IsStorageTrackedLocked(storage)) {
      return absl::OkStatus();
    }
    if (access == FxTraceStorageAccess::kRead) {
      const auto* const slot =
          static_cast<const DeviceBufferRef*>(storage.data_ptr().get());
      if (slot != nullptr && slot->is_placeholder()) {
        return absl::OkStatus();
      }
    }
    return TensorAccessedByGraphCaptureError();
  }

  bool IsStorageTrackedLocked(const c10::Storage& storage) const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    const auto* const slot =
        static_cast<const DeviceBufferRef*>(storage.data_ptr().get());
    return slot != nullptr
               ? IsTrackedLocked(storage, *slot)
               : state_->created_impls.contains(storage.unsafeGetStorageImpl());
  }
  absl::Status ValidateStorageResizableLocked(const c10::Storage& storage) const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    if (state_->created_impls.contains(storage.unsafeGetStorageImpl())) {
      return absl::OkStatus();
    }
    return TT_ERROR(error::kFailedPrecondition)
           << "cannot resize a tensor storage created before graph capture "
              "while capturing a graph";
  }

  bool IsTrackedLocked(const c10::Storage& storage,
                       const DeviceBufferRef& slot) const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    return state_->created_impls.contains(storage.unsafeGetStorageImpl()) ||
           state_->tracked_slots.contains(&slot);
  }

  absl::StatusOr<DeviceBufferRef> CreateCaptureInputPlaceholderLocked(
      const DeviceBufferRef& slot) const ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    TT_RET_CHECK(!MayHaveDynamicShapeInDeferredGraph(slot),
                 error::kPythonNotImplementedError)
        << "cannot capture a graph over a tensor with a dynamic shape";
    // Placeholders represent fixed-shape storage slots at replay time.
    Shape placeholder_shape(CopyIntVector(slot.dimensions()),
                            slot.element_type());
    if (slot.shape().layout().has_value()) {
      placeholder_shape.set_layout(*slot.shape().layout());
    }
    // Use `CreatePendingExecution` + `SetAsError` rather than
    // `CreatePlaceholder` (`NoDataType::kPlaceholder`):
    // - `kPlaceholder` is reserved for FX/torch.compile tracing; the eager
    //   runtime rejects it with internal compiled-mode errors
    //   (`Materialize()`, `ExecutionTask::FromExecutable()`) and prunes
    //   traversals depending on it (`FilterPlaceholderDependentTraversals`).
    // - `kPlaceholder` cannot be error-marked via `SetAsError()`, whereas we
    //   want awaiting this buffer to fail with
    //   `TensorAccessedByGraphCaptureError()`.
    // - `CreatePendingExecution` also accepts `placeholder_shape` (preserving
    //   custom layouts) and explicit `(device_index, stream_id)` overrides for
    //   `capture_stream`.
    TT_ASSIGN_OR_RETURN(
        DeviceBufferRef placeholder,
        DeviceBufferList::CreatePendingExecution(
            placeholder_shape, state_->capture_stream.device_index,
            state_->capture_stream.stream_id));
    placeholder.device_buffer_list()->SetAsError(
        TensorAccessedByGraphCaptureError());
    if (slot.is_pinned_host()) {
      placeholder.set_is_pinned_host();
    }
    return placeholder;
  }

  enum class StorageAccessKind { kRead, kWrite };

  absl::Status ValidateStorageAccessPreconditionsLocked(
      const c10::Storage& storage, const StorageAccessKind access) const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    TT_RETURN_IF_ERROR(
        ValidateCaptureStreamForDevice(*state_, storage.device().index()));
    TT_RET_CHECK(!c10::impl::cow::is_cow_data_ptr(storage.data_ptr()),
                 error::kPythonNotImplementedError)
        << (access == StorageAccessKind::kRead
                ? "cannot read a copy-on-write tensor storage while capturing "
                  "a graph"
                : "cannot write to a copy-on-write tensor storage while "
                  "capturing a graph");
    return ValidateOwningStorageForCapture(storage);
  }

  absl::Status RecordCrossStreamStorageReadLocked(
      const c10::StorageImpl* const storage_impl,
      const c10::DeviceIndex device_index, const StreamId reader_stream_id)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    const auto it = state_->storage_last_write.find(storage_impl);
    if (it != state_->storage_last_write.end() &&
        it->second.stream_id != reader_stream_id &&
        !absl::c_linear_search(it->second.recorded_reader_streams,
                               reader_stream_id)) {
      TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=only called on an enrolled active
                     // capture stream with `mu_` held.
          RecordCapturedWorkItem(
              device_index, reader_stream_id,
              StorageReadMarker{.write_id = it->second.write_id}),
          error::kInternal)
          << "capturing stream is not enrolled for storage read recording";
      it->second.recorded_reader_streams.push_back(reader_stream_id);
    }
    return absl::OkStatus();
  }

  absl::Status RecordStorageWriteLocked(
      const c10::Storage& storage, const c10::DeviceIndex device_index,
      const DeviceBufferRef* const old_slot,
      std::optional<DeviceBufferRef> written_buffer)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    const c10::StorageImpl* const storage_impl = storage.unsafeGetStorageImpl();
    const StreamId write_stream_id = GetCurrentStreamId(device_index);
    // Order cross-stream writes after the prior writer to preserve WAW causal
    // ordering.
    TT_RETURN_IF_ERROR(RecordCrossStreamStorageReadLocked(
        storage_impl, device_index, write_stream_id));
    StorageWriteMarker write_marker;
    if (!state_->storage_last_write.contains(storage_impl) &&
        old_slot != nullptr &&
        (!written_buffer.has_value() || *old_slot != *written_buffer) &&
        state_->created_impls.contains(storage_impl) &&
        !old_slot->is_constant()) {
      // Retain the overwritten created buffer (whose initial write had no
      // `storage_last_write` entry) until `capture_end()` checks visibility.
      write_marker.buffers.push_back(*old_slot);
    }
    const uint64_t write_id = state_->next_storage_write_id + 1;
    write_marker.write_id = write_id;
    if (written_buffer.has_value()) {
      write_marker.buffers.push_back(*std::move(written_buffer));
    }
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=only called on an enrolled active
                   // capture stream with `mu_` held.
        RecordCapturedWorkItem(device_index, write_stream_id,
                               std::move(write_marker)),
        error::kInternal)
        << "capturing stream is not enrolled for storage write recording";
    state_->next_storage_write_id = write_id;
    state_->storage_last_write[storage_impl] =
        StorageWriteOrigin{.write_id = write_id, .stream_id = write_stream_id};
    return absl::OkStatus();
  }

  absl::Status ReplaceCreatedStorageDataPtrCapturedLocked(
      const c10::Storage& storage, c10::DataPtr new_data_ptr,
      c10::DataPtr& dropped_data_ptr) ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    TT_RETURN_IF_ERROR(ValidateStorageResizableLocked(storage));
    const c10::DeviceIndex device_index = storage.device().index();
    TT_RETURN_IF_ERROR(ValidateCaptureStreamForDevice(*state_, device_index));
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Python resize callers call
                   // GetBaseBuffer first, which rejects COW storage
                   // during capture.
        !c10::impl::cow::is_cow_data_ptr(storage.data_ptr()) &&
            !c10::impl::cow::is_cow_data_ptr(new_data_ptr),
        error::kPythonNotImplementedError)
        << "cannot replace a copy-on-write tensor storage while "
           "capturing a graph";
    if (new_data_ptr.get() != nullptr) {
      TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Python callers only pass
                     // owning TPU DataPtrs on storage.device().
          new_data_ptr.device().type() == GetPrivateUse1DeviceType() &&
              new_data_ptr.device() == storage.device(),
          error::kInvalidArgument)
          << "expected replacement data_ptr to be on " << storage.device()
          << ", got " << new_data_ptr.device();
      TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Python callers only pass
                     // owning TPU DataPtrs from MakeDataPtr or
                     // MakeTensor.
          internal::IsOwningTpuDataPtr(new_data_ptr), error::kInvalidArgument)
          << "expected replacement data_ptr to be an owning TPU data_ptr";
    }
    const auto* const old_slot =
        static_cast<const DeviceBufferRef*>(storage.data_ptr().get());
    const bool old_slot_is_owning =
        internal::IsOwningTpuDataPtr(storage.data_ptr());
    const auto* const new_slot =
        static_cast<const DeviceBufferRef*>(new_data_ptr.get());
    std::optional<DeviceBufferRef> written_buffer;
    if (new_slot != nullptr) {
      written_buffer = *new_slot;
    }
    TT_RETURN_IF_ERROR(RecordStorageWriteLocked(
        storage, device_index, old_slot_is_owning ? old_slot : nullptr,
        std::move(written_buffer)));
    if (old_slot_is_owning && old_slot != nullptr) {
      state_->tracked_slots.erase(old_slot);
    }
    if (new_slot != nullptr) {
      state_->tracked_slots.insert(new_slot);
    }
    // Move out the existing `DataPtr` before `set_data_ptr_noswap` so its
    // deleter runs after `mu_` is released; `set_data_ptr_noswap` never
    // invokes `maybe_materialize()` (avoiding re-entering `mu_` via COW
    // materialization) and clears any stale materializer while keeping
    // `storage.data_ptr()` synchronized with `End()`.
    dropped_data_ptr = std::move(
        storage.unsafeGetStorageImpl()->_mutable_data_ptr_no_checks());
    internal::SetDataPtrNoSwapClearingMaterializer(storage,
                                                   std::move(new_data_ptr));
    return absl::OkStatus();
  }

  void TrackPreexistingLocked(const c10::Storage& storage,
                              const DeviceBufferRef& slot,
                              std::optional<DeviceBufferRef> placeholder)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    state_->tracked_slots.insert(&slot);
    if (placeholder.has_value()) {
      state_->placeholder_to_initial_buffer.emplace(*placeholder, slot);
    }
    state_->preexisting.push_back(
        PreexistingCapturedStorage{.storage = storage,
                                   .initial_buffer = slot,
                                   .placeholder = std::move(placeholder)});
  }

  CapturedGraphStorages CollectCapturedStoragesLocked()
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    CapturedGraphStorages captured;
    captured.placeholder_to_host_tensor = std::move(state_->host_inputs);
    for (const c10::Storage& storage : state_->created) {
      // A storage referenced only by `state_` was freed during capture unless
      // an external lazy-cloned COW alias (`torch._lazy_clone`) still shares
      // its slot via a separate `c10::StorageImpl`, and a storage whose
      // `c10::DataPtr` was moved away holds no buffer.
      if (storage.data_ptr().get() != nullptr &&
          (storage.use_count() > 1 ||
           c10::impl::cow::is_cow_data_ptr(storage.data_ptr()))) {
        captured.writes.push_back(CapturedStorageWrite{
            .storage = storage,
            .final_buffer = internal::GetStorageSlot(storage),
            .created = true});
      }
    }
    for (const PreexistingCapturedStorage& entry : state_->preexisting) {
      const DeviceBufferRef& slot = internal::GetStorageSlot(entry.storage);
      if (entry.placeholder.has_value()) {
        captured.placeholder_to_storage.emplace(*entry.placeholder,
                                                entry.storage);
      }
      if (!entry.placeholder.has_value() || slot != *entry.placeholder) {
        captured.writes.push_back(CapturedStorageWrite{
            .storage = entry.storage, .final_buffer = slot, .created = false});
      }
    }
    return captured;
  }

  void RestoreAndClearLocked(std::optional<GraphCaptureStorageState>& ended,
                             std::vector<DeviceBufferRef>& dropped_buffers)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    for (const PreexistingCapturedStorage& entry : state_->preexisting) {
      dropped_buffers.push_back(internal::ReplaceSlotBuffer(
          internal::GetStorageSlot(entry.storage), entry.initial_buffer));
    }
    ended = std::exchange(state_, std::nullopt);
    internal::g_capture_storage_tracking_active.store(
        false, std::memory_order_release);
  }

  // Lock ordering:
  // - `mu_` -> `ActiveGraphCapture::mu_` (via `GetActiveGraphCaptureId()`).
  // - `mu_` -> `StreamState::mu_` (via `ValidateGraphCaptureStream()` ->
  //   `IsStreamCapturing()` and `RecordCapturedWorkItem()`); `events_queue`
  //   never enters storage tracking.
  // - No concurrent TPU tensor access is permitted while capture is active, and
  //   all storage and buffer drops happen after releasing `mu_`.
  absl::Mutex mu_;
  std::optional<GraphCaptureStorageState> state_ ABSL_GUARDED_BY(mu_);
};

ActiveCaptureStorage& GetActiveCaptureStorage() {
  static absl::NoDestructor<ActiveCaptureStorage> storage;
  return *storage;
}

void OnGraphCaptureCleared(const std::optional<uint64_t> cleared_capture_id) {
  GetActiveCaptureStorage().ResetOnCaptureCleared(cleared_capture_id);
}

absl::StatusOr<DeviceBufferRef> MakeAbortedCaptureBuffer(
    const DeviceBufferRef& final_buffer, const absl::Status& aborted_error) {
  Shape poisoned_shape(CopyIntVector(final_buffer.dimensions()),
                       final_buffer.element_type());
  if (final_buffer.shape().layout().has_value()) {
    poisoned_shape.set_layout(*final_buffer.shape().layout());
  }
  TT_ASSIGN_OR_RETURN(
      DeviceBufferRef poisoned,
      DeviceBufferList::CreatePendingExecution(std::move(poisoned_shape),
                                               final_buffer.device_index(),
                                               final_buffer.stream_id()));
  if (final_buffer.is_pinned_host()) {
    poisoned.set_is_pinned_host();
  }
  poisoned.device_buffer_list()->SetAsError(aborted_error);
  return poisoned;
}

absl::StatusOr<DeviceBufferRef> MakeClearedEmptyBuffer(
    const c10::Storage& storage, const DeviceBufferRef& final_buffer) {
  const c10::Device storage_device = storage.device();
  const std::optional<DeviceIndex> prev_device =
      storage_device.has_index() && storage_device.index() >= 0
          ? std::optional<DeviceIndex>(
                ExchangeCurrentDeviceIndex(storage_device.index()))
          : std::nullopt;
  const absl::Cleanup restore_device = [prev_device] {
    if (prev_device.has_value()) {
      ExchangeCurrentDeviceIndex(*prev_device);
    }
  };
  TT_ASSIGN_OR_RETURN(
      DeviceBufferRef empty_buffer,
      CreateEmptyDeviceBufferRef(CopyIntVector(final_buffer.dimensions()),
                                 final_buffer.element_type()));
  if (final_buffer.shape().layout().has_value()) {
    empty_buffer.set_layout(*final_buffer.shape().layout());
  }
  if (final_buffer.is_pinned_host()) {
    empty_buffer.set_is_pinned_host();
  }
  return empty_buffer;
}

}  // namespace

void BeginGraphCaptureStorageTracking(const DeviceStreamId capture_stream,
                                      const uint64_t capture_id) {
  GetActiveCaptureStorage().Begin(capture_stream, capture_id);
}

CapturedGraphStorages EndGraphCaptureStorageTracking(
    const uint64_t capture_id) {
  return GetActiveCaptureStorage().End(capture_id);
}

absl::StatusOr<DeviceBufferRef> CreateCapturedHostInput(
    const at::Tensor& host, const c10::DeviceIndex device_index,
    std::optional<CustomLayout> custom_layout) {
  return GetActiveCaptureStorage().CreateHostInput(host, device_index,
                                                   std::move(custom_layout));
}

absl::Status ClearCapturedDeferredStorages(
    const CapturedGraphStorages& captured, const StorageClearMode mode) {
  // Build the aborted-capture status outside any op capturer and clear its
  // root op name so callers that later read the tensor do not see a stale
  // internal op prefix (e.g. `storage():`).
  const absl::Status aborted_error =
      mode == StorageClearMode::kAborted
          ? internal::SetRootOpNamePayload(
                TT_ERROR(error::kFailedPrecondition)
                    << "cannot use a tensor created during an aborted graph "
                       "capture",
                "")
          : absl::OkStatus();
  std::optional<ScopedPythonContextCapturer> alloc_capturer;
  if (mode == StorageClearMode::kNormal) {
    alloc_capturer.emplace(OpName::kTorchTpuStorageAllocate);
  }

  for (const CapturedStorageWrite& write : captured.writes) {
    const DeviceBufferRef& final_buffer = write.final_buffer;
    if (!write.created ||
        !ShouldClearCapturedCreatedBuffer(final_buffer, captured)) {
      continue;
    }
    // In aborted mode, replace the slot directly (without COW materialization)
    // so any lazy clone sharing this slot during capture also observes the
    // aborted error.
    TT_ASSIGN_OR_RETURN(
        DeviceBufferRef replacement,
        !aborted_error.ok()
            ? MakeAbortedCaptureBuffer(final_buffer, aborted_error)
            : MakeClearedEmptyBuffer(write.storage, final_buffer));
    internal::ReplaceSlotBuffer(internal::GetStorageSlot(write.storage),
                                std::move(replacement));
  }
  return absl::OkStatus();
}

absl::Status ValidateStorageResizableDuringGraphCapture(
    const c10::Storage& storage) {
  if (ABSL_PREDICT_TRUE(!internal::IsGraphCaptureStorageTrackingActive())) {
    return absl::OkStatus();
  }
  return GetActiveCaptureStorage().ValidateStorageResizable(storage);
}

bool IsStorageTrackedByActiveGraphCapture(const c10::Storage& storage) {
  if (ABSL_PREDICT_TRUE(!internal::IsGraphCaptureStorageTrackingActive())) {
    return false;
  }
  return GetActiveCaptureStorage().IsStorageTracked(storage);
}

std::optional<DeviceBufferRef> GetCapturedPlaceholderInitialBuffer(
    const DeviceBufferRef& buffer) {
  if (ABSL_PREDICT_TRUE(!internal::IsGraphCaptureStorageTrackingActive())) {
    return std::nullopt;
  }
  return GetActiveCaptureStorage().GetPlaceholderInitialBuffer(buffer);
}

absl::Status ValidateFxTraceStorageAccessDuringGraphCapture(
    const c10::Storage& storage, const FxTraceStorageAccess access) {
  if (ABSL_PREDICT_TRUE(!internal::IsGraphCaptureStorageTrackingActive())) {
    return absl::OkStatus();
  }
  return GetActiveCaptureStorage().ValidateFxTraceStorageAccess(storage,
                                                                access);
}

absl::Status ValidateNoOpStorageCopyDuringGraphCapture(
    const c10::Storage& src_storage, const c10::Storage& dest_storage) {
  if (ABSL_PREDICT_TRUE(!internal::IsGraphCaptureStorageTrackingActive())) {
    return absl::OkStatus();
  }
  return GetActiveCaptureStorage().ValidateNoOpStorageCopy(src_storage,
                                                           dest_storage);
}

namespace internal {

absl::StatusOr<DeviceBufferRef> ReadCapturedStorageSlot(
    const c10::Storage& storage, const CaptureReadMode read_mode) {
  return GetActiveCaptureStorage().ReadStorageSlot(storage, read_mode);
}

absl::StatusOr<std::optional<DeviceBufferRef>> TryWriteCapturedStorage(
    const c10::Storage& storage, DeviceBufferRef buffer_ref) {
  return GetActiveCaptureStorage().TryWriteDuringCapture(storage,
                                                         std::move(buffer_ref));
}

absl::Status ValidateMakeCapturedDataPtr(const c10::DeviceIndex device_idx) {
  return GetActiveCaptureStorage().ValidateMakeDataPtr(device_idx);
}

absl::Status ReplaceCapturedStorageDataPtr(const c10::Storage& storage,
                                           c10::DataPtr new_data_ptr) {
  return GetActiveCaptureStorage().ReplaceCreatedStorageDataPtr(
      storage, std::move(new_data_ptr));
}

void RecordCreatedCapturedStorage(const c10::Storage& storage) {
  GetActiveCaptureStorage().RecordCreatedStorage(storage);
}

void ResetGraphCaptureStorageTrackingForTesting() {
  GetActiveCaptureStorage().ResetForTesting();
}

}  // namespace internal

}  // namespace torch_tpu
