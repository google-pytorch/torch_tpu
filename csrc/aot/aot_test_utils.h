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

#include <string>
#include <string_view>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/aot/compatibility.h"

namespace torch_tpu::aot {

struct ZipEntry {
  std::string name;
  std::string content;
};

struct CompiledTestModule {
  std::string pjrt_bytes;
  std::string stablehlo_bytecode;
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
// live PJRT client, and returns both serialized PJRT bytes and StableHLO bytes.
absl::StatusOr<CompiledTestModule> CompileMlirForTest(
    std::string_view mlir_text);

// Creates and returns a unique directory path under `base_dir`.
absl::StatusOr<std::string> CreateUniqueTempDir(std::string_view base_dir,
                                                std::string_view prefix,
                                                std::string_view suffix);

}  // namespace torch_tpu::aot

#endif  // TORCH_TPU_CSRC_AOT_AOT_TEST_UTILS_H_
