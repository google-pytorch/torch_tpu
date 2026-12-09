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

#include "absl/base/attributes.h"
#include "absl/base/no_destructor.h"
#include "absl/base/thread_annotations.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/absl_check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "c10/core/Device.h"
#include "c10/core/Storage.h"
#include "c10/core/StorageImpl.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/shape.h"
#include "csrc/common/status_builder.h"
#include "csrc/common/utils.h"
#include "csrc/eager/current_stream.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/device_buffer_utils.h"
#include "csrc/eager/graph_capture_state.h"
#include "csrc/eager/storage_slot.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/python_context.h"
#include "xla/shape.h"

namespace torch_tpu {
namespace internal {

ABSL_CONST_INIT std::atomic<bool> g_capture_storage_tracking_active{false};

}  // namespace internal

namespace {

// Returns the error for using the contents of a tensor that a graph capture in
// progress read or wrote: until the capture ends, its contents are only known
// to the captured graph.
absl::Status TensorAccessedByGraphCaptureError() {
  // Clear the creation-time root op name so callers that later await the
  // placeholder do not see an unrelated op prefix from when it was installed.
  return internal::SetRootOpNamePayload(
      TT_ERROR(  // ERROR_COV_INFEASIBLE=MaterializeSpan fails first during
                 // capture.
          error::kFailedPrecondition)
          << "cannot use a tensor accessed by a graph capture in progress",
      "");
}

absl::Status ValidateOwningStorageForCapture(const c10::Storage& storage) {
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Python callers only pass owning TPU
                 // DataPtrs from MakeDataPtr or MakeTensor.
      internal::IsOwningTpuDataPtr(storage.data_ptr()),
      error::kPythonNotImplementedError)
      << "cannot capture a graph over a tensor with non-owning storage";
  return absl::OkStatus();
}

bool HasDynamicShape(const DeviceBufferRef& buffer) {
  auto is_dynamic_direct = [](const DeviceBufferRef& ref) {
    if (ref.on_device_shape_is_dynamic() || !ref.dynamic_dimensions().empty()) {
      return true;
    }
    const xla::Shape* const known_shape = ref.known_device_shape();
    return known_shape != nullptr && known_shape->is_dynamic();
  };
  if (is_dynamic_direct(buffer)) {
    return true;
  }
  const std::shared_ptr<DeferredOp> root_deferred = buffer.deferred_op();
  if (root_deferred == nullptr) {
    return false;
  }
  std::vector<DeviceBufferRef> stack(root_deferred->inputs().begin(),
                                     root_deferred->inputs().end());
  absl::flat_hash_set<const DeviceBufferList*> visited{
      buffer.device_buffer_list().get()};
  while (!stack.empty()) {
    DeviceBufferRef cur = std::move(stack.back());
    stack.pop_back();
    if (is_dynamic_direct(cur)) {
      return true;
    }
    if (!visited.insert(cur.device_buffer_list().get()).second) {
      continue;
    }
    if (const std::shared_ptr<DeferredOp> deferred = cur.deferred_op();
        deferred != nullptr) {
      stack.insert(stack.end(), deferred->inputs().begin(),
                   deferred->inputs().end());
    }
  }
  return false;
}

bool ShouldClearCapturedCreatedBuffer(const DeviceBufferRef& final_buffer,
                                      const CapturedGraphStorages& captured) {
  if (final_buffer.is_deferred() ||
      captured.placeholder_to_storage.contains(final_buffer)) {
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
};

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

  absl::StatusOr<DeviceBufferRef> ReadStorageSlot(const c10::Storage& storage)
      ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    if (IsActiveCaptureLocked()) {
      TT_RETURN_IF_ERROR(ValidateOwningStorageForCapture(storage));
      DeviceBufferRef& slot = internal::GetStorageSlot(storage);
      if (!IsTrackedLocked(storage, slot)) {
        TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Requires a dynamic tensor before
                       // capture.
            !HasDynamicShape(slot), error::kPythonNotImplementedError)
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
        //   traversals depending on it
        //   (`FilterPlaceholderDependentTraversals`).
        // - `kPlaceholder` cannot be error-marked via `SetAsError()`, whereas
        //   we want awaiting this buffer to fail with
        //   `TensorAccessedByGraphCaptureError()`.
        // - `CreatePendingExecution` also accepts `placeholder_shape`
        //   (preserving custom layouts) and explicit
        //   `(device_index, stream_id)` overrides for `capture_stream`.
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
        TrackPreexistingLocked(storage, slot, placeholder);
        // `state_->preexisting.back().initial_buffer` still retains `slot`, so
        // `ReplaceSlotBuffer` does not destroy a buffer while holding `mu_`.
        internal::ReplaceSlotBuffer(slot, std::move(placeholder));
      }
      return slot;
    }
    return internal::GetStorageSlot(storage);
  }

  absl::Status WriteStorageSlot(const c10::Storage& storage,
                                DeviceBufferRef buffer_ref)
      ABSL_LOCKS_EXCLUDED(mu_) {
    std::optional<DeviceBufferRef> dropped_buffer;  // Drops after unlocking.
    absl::MutexLock lock(mu_);
    if (IsActiveCaptureLocked()) {
      TT_RETURN_IF_ERROR(ValidateOwningStorageForCapture(storage));
      DeviceBufferRef& slot = internal::GetStorageSlot(storage);
      if (!IsTrackedLocked(storage, slot)) {
        TrackPreexistingLocked(storage, slot, /*placeholder=*/std::nullopt);
      }
      dropped_buffer.emplace(
          internal::ReplaceSlotBuffer(slot, std::move(buffer_ref)));
      return absl::OkStatus();
    }
    dropped_buffer.emplace(internal::ReplaceSlotBuffer(
        internal::GetStorageSlot(storage), std::move(buffer_ref)));
    return absl::OkStatus();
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
  bool IsActiveCaptureLocked() const ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    return state_.has_value() &&
           GetActiveGraphCaptureId() == state_->capture_id;
  }

  bool IsTrackedLocked(const c10::Storage& storage,
                       const DeviceBufferRef& slot) const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    return state_->created_impls.contains(storage.unsafeGetStorageImpl()) ||
           state_->tracked_slots.contains(&slot);
  }

  void TrackPreexistingLocked(const c10::Storage& storage,
                              const DeviceBufferRef& slot,
                              std::optional<DeviceBufferRef> placeholder)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    state_->tracked_slots.insert(&slot);
    state_->preexisting.push_back(
        PreexistingCapturedStorage{.storage = storage,
                                   .initial_buffer = slot,
                                   .placeholder = std::move(placeholder)});
  }

  CapturedGraphStorages CollectCapturedStoragesLocked() const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    CapturedGraphStorages captured;
    for (const c10::Storage& storage : state_->created) {
      // A storage referenced only by `state_` was freed during capture, and a
      // storage whose c10::DataPtr was moved away holds no buffer.
      if (storage.use_count() > 1 && storage.data_ptr().get() != nullptr) {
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
  // - `mu_` -> `ActiveGraphCapture::mu_` (via `GetActiveGraphCaptureId()`); the
  //   latter only runs stream-state callbacks and never enters storage
  //   tracking.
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

}  // namespace

void BeginGraphCaptureStorageTracking(const DeviceStreamId capture_stream,
                                      const uint64_t capture_id) {
  GetActiveCaptureStorage().Begin(capture_stream, capture_id);
}

CapturedGraphStorages EndGraphCaptureStorageTracking(
    const uint64_t capture_id) {
  return GetActiveCaptureStorage().End(capture_id);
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
    if (!aborted_error.ok()) {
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
      internal::ReplaceSlotBuffer(internal::GetStorageSlot(write.storage),
                                  std::move(poisoned));
    } else {
      const c10::Device storage_device = write.storage.device();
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
      internal::ReplaceSlotBuffer(internal::GetStorageSlot(write.storage),
                                  std::move(empty_buffer));
    }
  }
  return absl::OkStatus();
}

namespace internal {

absl::StatusOr<DeviceBufferRef> ReadCapturedStorageSlot(
    const c10::Storage& storage) {
  return GetActiveCaptureStorage().ReadStorageSlot(storage);
}

absl::Status WriteCapturedStorageSlot(const c10::Storage& storage,
                                      DeviceBufferRef buffer_ref) {
  return GetActiveCaptureStorage().WriteStorageSlot(storage,
                                                    std::move(buffer_ref));
}

void RecordCreatedCapturedStorage(const c10::Storage& storage) {
  GetActiveCaptureStorage().RecordCreatedStorage(storage);
}

void ResetGraphCaptureStorageTrackingForTesting() {
  GetActiveCaptureStorage().ResetForTesting();
}

}  // namespace internal

}  // namespace torch_tpu
