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

#ifndef TORCH_TPU_CSRC_AOT_AOT_TEST_UTILS_H_
#define TORCH_TPU_CSRC_AOT_AOT_TEST_UTILS_H_

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "csrc/aot/compatibility.h"
#include "torch/csrc/distributed/c10d/Store.hpp"
#include "xla/tsl/platform/subprocess.h"

namespace torch_tpu::aot {

struct ZipEntry {
  std::string name;
  std::string content;
};

struct CompiledTestModule {
  std::string pjrt_bytes;
  std::string stablehlo_bytecode;
  std::string unique_identifier;
  std::optional<std::array<int32_t, 3>> subslice_origin;
  std::optional<std::array<int32_t, 3>> subslice_bounds;
  std::vector<int64_t> compiled_device_assignment;  // INT_VEC_OK
};

// Recursively creates parent directories and writes `contents` to `path`.
absl::Status WriteFile(std::string_view path, std::string_view contents);

// Writes an uncompressed (STORE) ZIP archive readable by PyTorch's
// `AOTIModelPackageLoader` without external zip libraries or Python.
absl::Status WriteUncompressedZip(std::string_view zip_path,
                                  absl::Span<const ZipEntry> entries);

// Formats `RuntimeCompatibilityInfo` as a JSON object string.
[[nodiscard]] std::string BuildCompatJson(const RuntimeCompatibilityInfo& info);

// Packs a float span into a raw little-endian byte buffer (padded to 64 bytes).
[[nodiscard]] std::string FloatVectorBlob(absl::Span<const float> values);

// Parses StableHLO MLIR text, serializes portable bytecode, compiles on the
// live PJRT client (optionally with `custom_device_assignment`), and returns
// both serialized PJRT bytes, StableHLO bytes, and subslice/DA metadata.
absl::StatusOr<CompiledTestModule> CompileMlirForTest(
    std::string_view mlir_text,
    absl::Span<const int64_t> custom_device_assignment = {});

// Creates and returns a unique directory path under `base_dir`.
absl::StatusOr<std::string> CreateUniqueTempDir(std::string_view base_dir,
                                                std::string_view prefix,
                                                std::string_view suffix);

// Reserves `count` distinct ephemeral TCP ports via
// `tsl::net::PickUnusedPortOrDie()`.
[[nodiscard]] std::vector<int> PickDistinctUnusedPortsOrDie(int count);

// Synchronizes `world_size` ranks using `store` on a unique `phase` barrier.
void StoreBarrier(c10d::Store& store, int rank, int world_size,
                  std::string_view phase);

struct EnvVarOverride {
  std::string name;
  std::string value;
};

// Starts `program` as a child subprocess with stdout/stderr inherited, parent
// test runner output env vars stripped, and `env_overrides` applied.
absl::StatusOr<std::unique_ptr<tsl::SubProcess>> StartWorkerSubProcess(
    std::string_view program, absl::Span<const EnvVarOverride> env_overrides);

// Waits for all `workers` up to `timeout`. If any worker exits non-zero,
// terminates by signal, or the deadline expires, kills all remaining sibling
// workers and returns a non-OK status.
absl::Status ReapWorkerProcesses(
    absl::Span<const std::unique_ptr<tsl::SubProcess>> workers,
    absl::Duration timeout);

}  // namespace torch_tpu::aot

#endif  // TORCH_TPU_CSRC_AOT_AOT_TEST_UTILS_H_
