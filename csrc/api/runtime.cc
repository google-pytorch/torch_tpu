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

#include "csrc/api/runtime.h"

#include <utility>

#include "ATen/detail/PrivateUse1HooksInterface.h"
#include "absl/base/attributes.h"
#include "absl/base/const_init.h"
#include "absl/base/thread_annotations.h"
#include "absl/status/status.h"
#include "absl/synchronization/mutex.h"
#include "c10/core/DeviceType.h"
#include "csrc/common/compilation_cache.h"
#include "csrc/common/device_type.h"
#include "csrc/common/error_utils.h"
#include "csrc/eager/materialize.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/eager/tpu_hooks.h"
#include "csrc/pjrt/pjrt_state.h"

namespace torch_tpu {
namespace {

ABSL_CONST_INIT absl::Mutex runtime_mutex(absl::kConstInit);
// Whether `Init()` set up the runtime, so that `Shutdown()` shuts it down.
bool owns_runtime ABSL_GUARDED_BY(runtime_mutex) = false;

}  // namespace

absl::Status Init() {
  const absl::MutexLock lock(runtime_mutex);
  // PyTorch takes the hooks of a backend only once. They are there after an
  // earlier call, or after `import torch_tpu`, which sets up the same runtime.
  if (at::isPrivateUse1HooksRegistered()) {
    return absl::OkStatus();
  }
  c10::register_privateuse1_backend(GetPrivateUse1DeviceDebugName());
  TT_RETURN_IF_ERROR(AddTpuHooks());
  RegisterTpuAllocator();
  // The fork checks of the Python module go through PyTorch's Python bindings.
  PjrtBackend::GetInstance().SetPjRtInitializationOptions(
      {.device_type = GetPrivateUse1DeviceDebugName()});
  CompilationCache::GetInstance().SetOptions({});
  owns_runtime = true;
  return absl::OkStatus();
}

void Shutdown() {
  const absl::MutexLock lock(runtime_mutex);
  if (!std::exchange(owns_runtime, false)) {
    return;
  }
  ShutDownMaterializationState();
  CompilationCache::ShutDown();
  PjrtBackend::GetInstance().Shutdown();
}

}  // namespace torch_tpu
