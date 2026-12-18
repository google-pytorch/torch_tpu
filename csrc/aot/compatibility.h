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

#ifndef TORCH_TPU_CSRC_AOT_COMPATIBILITY_H_
#define TORCH_TPU_CSRC_AOT_COMPATIBILITY_H_

#include <cstdint>
#include <string>

#include "absl/status/status.h"
#include "absl/status/statusor.h"

namespace torch_tpu::aot {

// Environment and binary fingerprint metadata recorded when compiling an AOT
// executable and verified before loading a serialized PJRT executable.
struct RuntimeCompatibilityInfo {
  int torchtpu_binary_version = 0;
  std::string pjrt_version;
  std::string libtpu_version;
  std::string xla_flags;
  std::string libtpu_init_args;
  std::string target_device_kind;
  int64_t num_devices = 0;
};

// Collects compatibility metadata from the live PjrtBackend client and
// TorchTPU runtime.
absl::StatusOr<RuntimeCompatibilityInfo> CollectRuntimeCompatibilityInfo();

// Validates that `actual` matches `expected` across all security- and
// ABI-relevant fields. Reports all mismatches in a single error status.
absl::Status ValidateCompatibility(const RuntimeCompatibilityInfo& expected,
                                   const RuntimeCompatibilityInfo& actual);

}  // namespace torch_tpu::aot

#endif  // TORCH_TPU_CSRC_AOT_COMPATIBILITY_H_
