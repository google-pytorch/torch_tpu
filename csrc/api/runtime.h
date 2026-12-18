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

#ifndef TORCH_TPU_CSRC_API_RUNTIME_H_
#define TORCH_TPU_CSRC_API_RUNTIME_H_

#include <optional>
#include <string>

#include "absl/status/status.h"

namespace torch_tpu {

// Configuration options for initializing the Python-free TorchTPU C++ runtime.
struct RuntimeOptions {
  // Optional libtpu version string (if provided by the host process). When
  // unset, libtpu version gating treats all features as available unless set
  // elsewhere.
  std::optional<std::string> libtpu_version;
};

// Initializes the TorchTPU C++ runtime for the `"tpu"` PrivateUse1 device
// backend without requiring a Python interpreter.
//
// Safe and idempotent when called multiple times with a matching (or unset)
// `libtpu_version`. Returns `INVALID_ARGUMENT` if called again with a different
// `libtpu_version` before `Shutdown()`, and `FAILED_PRECONDITION` if called
// after `Shutdown()`.
absl::Status Init(const RuntimeOptions& options = {});

// Shuts down TorchTPU materialization, compilation cache, and PJRT backend
// state. Safe to call repeatedly or before initialization.
//
// Callers must destroy all live `AOTIModelPackageLoader` / runner instances and
// TPU `at::Tensor`s before calling `Shutdown()`, as they hold PJRT executables
// and device buffers owned by the backend being torn down.
void Shutdown();

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_API_RUNTIME_H_
