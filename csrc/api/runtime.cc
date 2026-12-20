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

#include <algorithm>
#include <exception>
#include <optional>
#include <string>
#include <vector>

#include "ATen/detail/PrivateUse1HooksInterface.h"
#include "absl/base/no_destructor.h"
#include "absl/base/thread_annotations.h"
#include "absl/functional/function_ref.h"
#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "absl/synchronization/mutex.h"
#include "c10/core/DeviceType.h"
#include "c10/util/Exception.h"
#include "csrc/api/runtime_internal.h"
#include "csrc/common/compilation_cache.h"
#include "csrc/common/device_type.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/libtpu_version.h"
#include "csrc/common/version.h"
#include "csrc/eager/materialize.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/eager/tpu_hooks.h"
#include "csrc/pjrt/pjrt_state.h"

namespace torch_tpu {
namespace {

struct RuntimeLifecycleState {
  absl::Mutex mutex;
  absl::CondVar shutdown_cv;
  bool initialized ABSL_GUARDED_BY(mutex) = false;
  bool shutting_down ABSL_GUARDED_BY(mutex) = false;
  int active_ops ABSL_GUARDED_BY(mutex) = 0;
  bool owns_runtime ABSL_GUARDED_BY(mutex) = false;
  bool ever_shut_down ABSL_GUARDED_BY(mutex) = false;
  std::vector<void (*)()> shutdown_hooks ABSL_GUARDED_BY(mutex);
};

RuntimeLifecycleState& GetRuntimeLifecycleState() {
  static absl::NoDestructor<RuntimeLifecycleState> state;
  return *state;
}

absl::Status ValidateRepeatedInit(const RuntimeOptions& options) {
  if (!options.libtpu_version.has_value()) {
    return absl::OkStatus();
  }
  const std::optional<std::string> current_ver = GetLibtpuVersionString();
  if (!current_ver.has_value()) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Covered by runtime_test.
               error::kInvalidArgument)
           << "expected unset libtpu_version matching already-initialized "
              "runtime, got '"
           << *options.libtpu_version << "'";
  }
  if (*current_ver != *options.libtpu_version) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Covered by runtime_test.
               error::kInvalidArgument)
           << "expected libtpu_version '" << *current_ver
           << "' matching already-initialized runtime, got '"
           << *options.libtpu_version << "'";
  }
  return absl::OkStatus();
}

absl::Status PrevalidateLibtpuVersion(const RuntimeOptions& options) {
  if (GetLibtpuVersionString().has_value()) {
    return ValidateRepeatedInit(options);
  }
  if (!options.libtpu_version.has_value() || options.libtpu_version->empty()) {
    return absl::OkStatus();
  }
  return Version::Parse(*options.libtpu_version).status();
}

absl::Status ApplyLibtpuVersion(const std::optional<std::string>& version) {
  if (!version.has_value()) {
    return absl::OkStatus();
  }
  try {
    SetLibtpuVersion(*version);
  } catch (const TtError& e) {
    return e.status();
  } catch (const std::exception& e) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Version parser throws TtError.
               error::kInvalidArgument)
           << e.what();
  }
  return absl::OkStatus();
}

}  // namespace

absl::Status Init(const RuntimeOptions& options) {
  RuntimeLifecycleState& state = GetRuntimeLifecycleState();
  absl::MutexLock lock(state.mutex);
  while (state.shutting_down) {
    state.shutdown_cv.Wait(&state.mutex);
  }
  if (state.ever_shut_down) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Covered by runtime_test.
               error::kFailedPrecondition)
           << "cannot initialize runtime after shutdown";
  }
  if (state.initialized) {
    return ValidateRepeatedInit(options);
  }

  // Validate options before claiming the process-global PrivateUse1 backend
  // name or committing libtpu version state so a rejected first Init() leaves
  // both singletons untouched.
  TT_RETURN_IF_ERROR(PrevalidateLibtpuVersion(options));

  // Register PrivateUse1 backend name (idempotent in c10 if already registered
  // with the same name).
  try {
    c10::register_privateuse1_backend(GetPrivateUse1DeviceDebugName());
  } catch (const c10::Error& e) {
    return WrapPyTorchError(e, error::kInvalidArgument,
                            "failed to register PrivateUse1 backend");
  } catch (const std::exception& e) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=C10 backend registration failure.
               error::kInvalidArgument)
           << e.what();
  }

  if (!GetLibtpuVersionString().has_value()) {
    TT_RETURN_IF_ERROR(ApplyLibtpuVersion(options.libtpu_version));
  }

  // RegisterPrivateUse1HooksInterface can only be called once per process.
  // When hooks were already registered externally (for example by Python
  // torch_tpu), preserve existing allocator, fork-safety, and cache options
  // and leave teardown to the external owner.
  if (!at::isPrivateUse1HooksRegistered()) {
    TT_RETURN_IF_ERROR(AddTpuHooks());
    RegisterTpuAllocator();
    PjrtBackend::GetInstance().SetPjRtInitializationOptions(
        {.device_type = GetPrivateUse1DeviceDebugName()});
    CompilationCache::GetInstance().SetOptions({});
    state.owns_runtime = true;
  }

  state.initialized = true;
  ABSL_VLOG(1) << "Initialized TorchTPU C++ runtime for device_type="
               << GetPrivateUse1DeviceDebugName();
  return absl::OkStatus();
}

void Shutdown() {
  RuntimeLifecycleState& state = GetRuntimeLifecycleState();
  std::vector<void (*)()> hooks_to_run;
  bool should_teardown_runtime = false;
  {
    absl::MutexLock lock(state.mutex);
    while (state.shutting_down) {
      state.shutdown_cv.Wait(&state.mutex);
    }
    if (!state.initialized) {
      return;
    }
    // Fail closed under `state.mutex` and wait for in-flight runtime operations
    // to finish before draining shutdown hooks or tearing down `PjrtBackend`.
    state.initialized = false;
    state.shutting_down = true;
    while (state.active_ops > 0) {
      state.shutdown_cv.Wait(&state.mutex);
    }
    should_teardown_runtime = state.owns_runtime;
    state.owns_runtime = false;
    if (should_teardown_runtime) {
      state.ever_shut_down = true;
    }
    hooks_to_run = state.shutdown_hooks;
  }

  for (void (*hook)() : hooks_to_run) {
    hook();
  }
  if (should_teardown_runtime) {
    ShutDownMaterializationState();
    CompilationCache::ShutDown();
    PjrtBackend::GetInstance().Shutdown();
  }

  {
    absl::MutexLock lock(state.mutex);
    state.shutting_down = false;
    state.shutdown_cv.SignalAll();
  }
}

namespace internal {

bool IsRuntimeInitialized() {
  RuntimeLifecycleState& state = GetRuntimeLifecycleState();
  absl::MutexLock lock(state.mutex);
  return state.initialized && !state.shutting_down;
}

std::optional<ScopedRuntimeOperation> ScopedRuntimeOperation::TryAcquire() {
  RuntimeLifecycleState& state = GetRuntimeLifecycleState();
  absl::MutexLock lock(state.mutex);
  if (!state.initialized || state.shutting_down) {
    return std::nullopt;
  }
  ++state.active_ops;
  return ScopedRuntimeOperation(/*active=*/true);
}

ScopedRuntimeOperation::~ScopedRuntimeOperation() {
  if (!active_) {
    return;
  }
  RuntimeLifecycleState& state = GetRuntimeLifecycleState();
  absl::MutexLock lock(state.mutex);
  --state.active_ops;
  if (state.active_ops == 0) {
    state.shutdown_cv.SignalAll();
  }
}

bool TryRunWithRuntimeLock(void (*shutdown_hook)(),
                           absl::FunctionRef<void()> fn) {
  RuntimeLifecycleState& state = GetRuntimeLifecycleState();
  absl::MutexLock lock(state.mutex);
  if (!state.initialized || state.shutting_down) {
    return false;
  }
  if (shutdown_hook != nullptr &&
      std::find(state.shutdown_hooks.begin(), state.shutdown_hooks.end(),
                shutdown_hook) == state.shutdown_hooks.end()) {
    state.shutdown_hooks.push_back(shutdown_hook);
  }
  fn();
  return true;
}

}  // namespace internal

}  // namespace torch_tpu
