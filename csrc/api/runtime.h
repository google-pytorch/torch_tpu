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

#include "absl/status/status.h"

namespace torch_tpu {

// Sets up the "tpu" device of PyTorch in a process that doesn't import the
// `torch_tpu` Python module, for example a C++ server. This is experimental.
//
// The TPU itself is initialized on first use, from the same environment
// variables as in Python. Calling this again, or after `import torch_tpu`, does
// nothing.
absl::Status Init();

// Releases the TPU, if `Init()` set it up. Destroy every TPU tensor and package
// loader first. The process can't use the TPU again, even after `Init()`.
void Shutdown();

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_API_RUNTIME_H_
