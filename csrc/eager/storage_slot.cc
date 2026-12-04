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

#include "csrc/eager/storage_slot.h"

#include <utility>

#include "absl/log/absl_check.h"
#include "absl/log/absl_log.h"
#include "c10/core/Storage.h"
#include "csrc/eager/device_buffer.h"

namespace torch_tpu::internal {
namespace {

void RemoveDataPtrAlias(const DeviceBufferRef& buffer_ref) {
  ABSL_VLOG(3) << "[RemoveDataPtrAlias] Cleaning up DataPtr usage for "
               << buffer_ref.DebugString();
  buffer_ref.device_buffer_list()->DecrementLiveDataPtrs(buffer_ref.index());
}

}  // namespace

void AddDataPtrAlias(const DeviceBufferRef& buffer_ref) {
  buffer_ref.device_buffer_list()->IncrementLiveDataPtrs(buffer_ref.index());
}

void DeleteDeviceBufferRef(void* ctx_ptr) {
  DeviceBufferRef* const ref_ptr = static_cast<DeviceBufferRef*>(ctx_ptr);
  if (ref_ptr != nullptr) {
    RemoveDataPtrAlias(*ref_ptr);
  }
  delete ref_ptr;
}

DeviceBufferRef& GetStorageSlot(const c10::Storage& storage) {
  DeviceBufferRef* const slot =
      static_cast<DeviceBufferRef*>(storage.data_ptr().get());
  ABSL_CHECK(slot)  // CRASH_OK
      << "Tensor storage has a null DeviceBufferRef* via c10::DataPtr::get()."
         " This is a TorchTPU bug.";
  return *slot;
}

DeviceBufferRef ReplaceSlotBuffer(DeviceBufferRef& slot,
                                  DeviceBufferRef new_ref) {
  // Increment before decrementing so self-replacement (or replacing with
  // another index in the same DeviceBufferList) never transiently drops
  // `live_data_ptrs` to 0 (`is_stale()`).
  AddDataPtrAlias(new_ref);
  RemoveDataPtrAlias(slot);
  return std::exchange(slot, std::move(new_ref));
}

}  // namespace torch_tpu::internal
