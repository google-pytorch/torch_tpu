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

#ifndef TORCH_TPU_CSRC_AOT_MANIFEST_H_
#define TORCH_TPU_CSRC_AOT_MANIFEST_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/aot/compatibility.h"
#include "csrc/common/dimension_types.h"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu::aot {

inline constexpr int kManifestSchemaVersion = 1;

enum class CompatPolicy {
  kFailClosed,
  kRecompileFromStableHlo,
};

enum class ConstantKind {
  kParameter,
  kBuffer,
  kConstantTensor,
};

enum class PjrtInputKind {
  kConstant,
  kUserInput,
};

struct ConstantSpec {
  std::string name;
  std::string original_fqn;
  ConstantKind kind = ConstantKind::kParameter;
  at::ScalarType dtype = at::ScalarType::Undefined;
  Dimensions shape;
  uint64_t blob_offset = 0;
  uint64_t blob_nbytes = 0;
};

struct UserInputSpec {
  std::string name;
  at::ScalarType dtype = at::ScalarType::Undefined;
  Dimensions shape;
};

struct PjrtInputBinding {
  PjrtInputKind kind = PjrtInputKind::kUserInput;
  size_t index = 0;
};

struct BufferMutationSpec {
  size_t mlir_output_idx = 0;
  size_t constant_idx = 0;
};

struct UserInputMutationSpec {
  size_t mlir_output_idx = 0;
  size_t user_input_idx = 0;
};

enum class UserOutputSource {
  kMlirOutput,  // Logical output tensor from `mlir_outputs[mlir_output_idx]`.
  kMlirOutputView,  // Strided view of base storage
                    // `mlir_outputs[mlir_output_idx]`.
  kUserInputView,   // Strided view of `user_inputs[user_input_idx]` after
                    // write-back.
};

struct UserOutputSpec {
  UserOutputSource source = UserOutputSource::kMlirOutput;
  size_t mlir_output_idx = 0;
  size_t user_input_idx = 0;
  at::ScalarType dtype = at::ScalarType::Undefined;
  Dimensions shape;
  Dimensions stride;
  int64_t storage_offset = 0;
};

struct ProcessGroupSpec {
  std::string group_name;
  int64_t group_size = 0;
  // Optional world-rank partition across all subgroup instances (each entry has
  // length `group_size` and the union covers `[0, world_size)` with no
  // duplicates). Empty when compiled without explicit subgroup partitions.
  std::vector<Dimensions> subgroups;
  std::vector<Dimensions> partition_replica_groups;
};

struct SpmdSpec {
  bool deviceless = false;
  int64_t world_size = 0;
  int64_t num_partitions = 0;
  bool is_subslice = false;
  std::optional<std::array<int32_t, 3>> subslice_bounds;
  std::vector<int64_t> device_assignment;  // INT_VEC_OK
  bool device_assignment_permutation_invariant = false;
  std::vector<int64_t> partition_world_ranks;  // INT_VEC_OK
  std::vector<Dimensions> component_partition_world_ranks;
  std::string rank_weights_file_template;
  std::vector<ProcessGroupSpec> process_groups;
};

// Compiled executable and IO/execution metadata for one input-shape bucket
// inside a `TpuAotManifest`.
struct ShapeBucketSpec {
  std::string executable_file;
  std::string stablehlo_file;
  std::vector<UserInputSpec> user_inputs;
  std::vector<PjrtInputBinding> pjrt_inputs;
  bool updates_default_generator_state = false;
  size_t mlir_output_count = 0;
  std::vector<BufferMutationSpec> buffer_mutations;
  std::vector<UserInputMutationSpec> user_input_mutations;
  std::vector<UserOutputSpec> user_outputs;
  std::optional<SpmdSpec> spmd;
};

struct TpuAotManifest {
  int schema_version = 0;
  std::string model_name;
  CompatPolicy compat_policy = CompatPolicy::kFailClosed;
  std::string weights_blob_file;
  uint64_t weights_blob_size = 0;
  bool deviceless = false;
  RuntimeCompatibilityInfo compatibility;
  std::string in_spec;
  std::string out_spec;
  std::vector<ConstantSpec> constants;
  // True when the manifest specified `"buckets"` for multi-bucket shape
  // routing; false for legacy single-shape manifests (which populate a single
  // entry in `buckets`).
  bool has_shape_buckets = false;
  // Always non-empty after parsing: contains 1 entry for single-shape
  // manifests or N >= 1 entries for multi-bucket manifests sharing `constants`.
  std::vector<ShapeBucketSpec> buckets;
};

// Appends length-prefixed dimensions of `shape` into `signature`.
void AppendShapeToSignature(absl::Span<const int64_t> shape,
                            Dimensions& signature);

// Encodes all `user_inputs` shapes into a flat lookup key.
[[nodiscard]] Dimensions EncodeInputShapeSignature(
    absl::Span<const UserInputSpec> user_inputs);

// Formats the error message when no compiled bucket matches `actual_shapes`,
// truncating the supported buckets list to at most 8 entries.
[[nodiscard]] std::string FormatUnsupportedShapeBucketError(
    absl::Span<const absl::Span<const int64_t>> actual_shapes,
    absl::Span<const ShapeBucketSpec> buckets);

// Parses a canonical PyTorch dtype string (e.g. "float32", "bfloat16", "int64")
// into `at::ScalarType`.
absl::StatusOr<at::ScalarType> ParseScalarTypeName(std::string_view name);

// Computes the exact expected byte size for `(dtype, shape)` using
// overflow-safe arithmetic and validates shape invariants (non-negative dims;
// >= 1D without overflow when unpacking `float4_e2m1fn_x2`).
absl::StatusOr<uint64_t> ComputeExpectedTensorBytes(
    at::ScalarType dtype, absl::Span<const int64_t> shape);

// Computes the minimum contiguous base storage element count required to back
// the strided view described by `spec` (using overflow-safe arithmetic).
absl::StatusOr<int64_t> ComputeMinimumRequiredStorageElements(
    const UserOutputSpec& spec);

// Validates that `rel_path` is a non-empty relative artifact path without NUL
// bytes, backslashes, or parent-directory traversal escaping the package dir.
absl::Status ValidateRelativeArtifactPath(std::string_view rel_path);

// Strictly parses and validates a non-pickle `tpu_manifest.json` payload.
absl::StatusOr<TpuAotManifest> ParseTpuAotManifest(std::string_view json_text);

// Reads and validates a `tpu_manifest.json` file from disk.
absl::StatusOr<TpuAotManifest> LoadTpuAotManifestFromFile(
    std::string_view path);

}  // namespace torch_tpu::aot

#endif  // TORCH_TPU_CSRC_AOT_MANIFEST_H_
