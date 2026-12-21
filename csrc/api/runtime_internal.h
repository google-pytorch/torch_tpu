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

#ifndef TORCH_TPU_CSRC_API_RUNTIME_INTERNAL_H_
#define TORCH_TPU_CSRC_API_RUNTIME_INTERNAL_H_

#include <optional>
#include <utility>

#include "absl/functional/function_ref.h"

namespace torch_tpu::internal {

// Returns true if `torch_tpu::Init()` has succeeded and `torch_tpu::Shutdown()`
// has not yet started tearing down the runtime.
[[nodiscard]] bool IsRuntimeInitialized();

// Keeps `torch_tpu::Shutdown()` from running shutdown hooks or tearing down
// `PjrtBackend` while an initialization-dependent operation (such as
// `ProcessGroupTpu` construction) is in flight.
class [[nodiscard]] ScopedRuntimeOperation {
 public:
  static std::optional<ScopedRuntimeOperation> TryAcquire();

  ~ScopedRuntimeOperation();
  ScopedRuntimeOperation(const ScopedRuntimeOperation&) = delete;
  ScopedRuntimeOperation& operator=(const ScopedRuntimeOperation&) = delete;
  ScopedRuntimeOperation(ScopedRuntimeOperation&& other) noexcept
      : active_(std::exchange(other.active_, false)) {}
  ScopedRuntimeOperation& operator=(ScopedRuntimeOperation&&) = delete;

 private:
  explicit ScopedRuntimeOperation(bool active) : active_(active) {}
  bool active_ = false;
};

// Registers `shutdown_hook` (if non-null) and synchronously invokes `fn` while
// holding the runtime lifecycle mutex, provided the runtime is currently
// initialized and not shutting down. Returns true if `fn` ran, or false
// without invoking `fn` if the runtime is uninitialized or shutting down.
[[nodiscard]] bool TryRunWithRuntimeLock(void (*shutdown_hook)(),
                                         absl::FunctionRef<void()> fn);

}  // namespace torch_tpu::internal

#endif  // TORCH_TPU_CSRC_API_RUNTIME_INTERNAL_H_
