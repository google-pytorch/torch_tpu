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

#ifndef TORCH_TPU_CSRC_EAGER_STORAGE_SLOT_H_
#define TORCH_TPU_CSRC_EAGER_STORAGE_SLOT_H_

#include <utility>

#include "c10/core/Allocator.h"
#include "c10/core/Storage.h"
#include "c10/core/StorageImpl.h"
#include "csrc/common/macro_utils.h"
#include "csrc/eager/device_buffer.h"

// Package-private helpers for the `DeviceBufferRef*` slot stored inside a TPU
// `c10::Storage`'s `c10::DataPtr`.

namespace torch_tpu::internal {

// Records that a DeviceBufferRef has one more c10::DataPtr using it.
void AddDataPtrAlias(const DeviceBufferRef& buffer_ref);

// `c10::DataPtr` deleter for an owning `DeviceBufferRef*` slot.
// The `DeviceBufferRef*` is used as both the data and context pointers of the
// `c10::DataPtr`, mirroring `std::unique_ptr` ownership.
void DeleteDeviceBufferRef(void* ctx_ptr);

// Returns true if `data_ptr` owns a non-null `DeviceBufferRef*` slot (i.e. it
// is neither null, copy-on-write, nor a non-owning borrowing alias).
[[nodiscard]] inline bool IsOwningTpuDataPtr(const c10::DataPtr& data_ptr) {
  return data_ptr.get() != nullptr &&
         data_ptr.get_deleter() == &DeleteDeviceBufferRef;
}

// Returns the DeviceBufferRef slot that `storage` holds via its `c10::DataPtr`.
[[nodiscard]] DeviceBufferRef& GetStorageSlot(const c10::Storage& storage);

// Replaces the DeviceBufferRef in `slot` with `new_ref` and returns the
// previous buffer so callers can drop it after releasing any mutex.
DeviceBufferRef ReplaceSlotBuffer(DeviceBufferRef& slot,
                                  DeviceBufferRef new_ref);

// Replaces `storage`'s `DataPtr` without invoking `maybe_materialize()`, and
// clears any stale materializer on PyTorch < 2.16 where `set_data_ptr_noswap()`
// does not clear `materialize_fn_`. Uses a dependent `StorageImplT*` pointer so
// builds against PyTorch 2.11 releases lacking `clear_materializer()` do not
// fail semantic checking in the discarded `if constexpr` branch.
template <typename StorageImplT = c10::StorageImpl>
void SetDataPtrNoSwapClearingMaterializer(const c10::Storage& storage,
                                          c10::DataPtr new_data_ptr) {
  storage.set_data_ptr_noswap(std::move(new_data_ptr));
#if !TT_TORCH_VERSION_GE(2, 16)
  if constexpr (requires(StorageImplT& impl) { impl.clear_materializer(); }) {
    StorageImplT* const impl = storage.unsafeGetStorageImpl();
    impl->clear_materializer();
  }
#endif
}

}  // namespace torch_tpu::internal

#endif  // TORCH_TPU_CSRC_EAGER_STORAGE_SLOT_H_
