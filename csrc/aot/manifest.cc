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

#include "csrc/aot/manifest.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/no_destructor.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/str_replace.h"
#include "absl/types/span.h"
#include "c10/core/ScalarType.h"
#include "csrc/aot/compatibility.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/utils.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/JSON.h"
#include "torch/headeronly/core/ScalarType.h"
#include "tsl/platform/path.h"
#include "xla/tsl/platform/env.h"

namespace torch_tpu::aot {
namespace {

enum class FieldRequirement {
  kRequired,
  kOptional,
};

absl::Status InvalidManifest(std::string_view message) {
  return TT_ERROR(error::kInvalidArgument).SetIsUserMessage() << message;
}

absl::StatusOr<std::string> GetStringField(const llvm::json::Object& obj,
                                           const llvm::StringRef key,
                                           const FieldRequirement req,
                                           const std::string default_val = "") {
  const llvm::json::Value* val = obj.get(key);
  if (val == nullptr ||
      (req == FieldRequirement::kOptional && val->getAsNull().has_value())) {
    if (req == FieldRequirement::kRequired) {
      return InvalidManifest(
          absl::StrCat("missing required string field '", key.str(), "'"));
    }
    return default_val;
  }
  const std::optional<llvm::StringRef> str = val->getAsString();
  if (!str.has_value()) {
    return InvalidManifest(
        absl::StrCat("field '", key.str(), "' must be a string"));
  }
  return str->str();
}

absl::StatusOr<int64_t> GetInt64Field(const llvm::json::Object& obj,
                                      const llvm::StringRef key,
                                      const FieldRequirement req,
                                      const int64_t default_val = 0) {
  const llvm::json::Value* val = obj.get(key);
  if (val == nullptr ||
      (req == FieldRequirement::kOptional && val->getAsNull().has_value())) {
    if (req == FieldRequirement::kRequired) {
      return InvalidManifest(
          absl::StrCat("missing required integer field '", key.str(), "'"));
    }
    return default_val;
  }
  const std::optional<int64_t> num = val->getAsInteger();
  if (!num.has_value()) {
    return InvalidManifest(
        absl::StrCat("field '", key.str(), "' must be an integer"));
  }
  return *num;
}

absl::StatusOr<uint64_t> GetUint64Field(const llvm::json::Object& obj,
                                        const llvm::StringRef key,
                                        const FieldRequirement req,
                                        const uint64_t default_val = 0) {
  const llvm::json::Value* val = obj.get(key);
  if (val == nullptr ||
      (req == FieldRequirement::kOptional && val->getAsNull().has_value())) {
    if (req == FieldRequirement::kRequired) {
      return InvalidManifest(absl::StrCat(
          "missing required unsigned integer field '", key.str(), "'"));
    }
    return default_val;
  }
  const std::optional<uint64_t> num = val->getAsUINT64();
  if (!num.has_value()) {
    return InvalidManifest(
        absl::StrCat("field '", key.str(), "' must be an integer >= 0"));
  }
  return *num;
}

absl::StatusOr<size_t> GetRequiredIndex(const llvm::json::Object& obj,
                                        const llvm::StringRef key) {
  TT_ASSIGN_OR_RETURN(const int64_t val,
                      GetInt64Field(obj, key, FieldRequirement::kRequired));
  if (val < 0) {
    return InvalidManifest(absl::StrCat("expected index for field '", key.str(),
                                        "' to be >= 0, got ", val));
  }
  return static_cast<size_t>(val);
}

absl::StatusOr<bool> GetOptionalBool(const llvm::json::Object& obj,
                                     const llvm::StringRef key,
                                     const bool default_val = false) {
  const llvm::json::Value* val = obj.get(key);
  if (val == nullptr || val->getAsNull().has_value()) {
    return default_val;
  }
  const std::optional<bool> b = val->getAsBoolean();
  if (!b.has_value()) {
    return InvalidManifest(
        absl::StrCat("field '", key.str(), "' must be a boolean"));
  }
  return *b;
}

absl::StatusOr<const llvm::json::Object*> GetRequiredObject(
    const llvm::json::Object& obj, const llvm::StringRef key) {
  const llvm::json::Value* val = obj.get(key);
  if (val == nullptr) {
    return InvalidManifest(
        absl::StrCat("missing required object field '", key.str(), "'"));
  }
  const llvm::json::Object* child = val->getAsObject();
  if (child == nullptr) {
    return InvalidManifest(
        absl::StrCat("field '", key.str(), "' must be an object"));
  }
  return child;
}

absl::StatusOr<const llvm::json::Array*> GetOptionalArray(
    const llvm::json::Object& obj, const llvm::StringRef key) {
  const llvm::json::Value* val = obj.get(key);
  if (val == nullptr || val->getAsNull().has_value()) {
    return nullptr;
  }
  const llvm::json::Array* arr = val->getAsArray();
  if (arr == nullptr) {
    return InvalidManifest(
        absl::StrCat("field '", key.str(), "' must be an array"));
  }
  return arr;
}

absl::StatusOr<Dimensions> ParseNonNegativeInt64Array(
    const llvm::json::Object& obj, const llvm::StringRef key) {
  const llvm::json::Value* val = obj.get(key);
  if (val == nullptr) {
    return InvalidManifest(
        absl::StrCat("missing required array field '", key.str(), "'"));
  }
  const llvm::json::Array* arr = val->getAsArray();
  if (arr == nullptr) {
    return InvalidManifest(
        absl::StrCat("field '", key.str(), "' must be an array"));
  }
  Dimensions result;
  result.reserve(arr->size());
  for (const llvm::json::Value& elem : *arr) {
    const std::optional<int64_t> dim = elem.getAsInteger();
    if (!dim.has_value()) {
      return InvalidManifest(
          absl::StrCat("elements in array '", key.str(), "' must be integers"));
    }
    if (*dim < 0) {
      return InvalidManifest(absl::StrCat("expected element in array '",
                                          key.str(), "' to be >= 0, got ",
                                          *dim));
    }
    result.push_back(*dim);
  }
  return result;
}

absl::StatusOr<CompatPolicy> ParseCompatPolicy(const std::string_view policy) {
  if (policy == "fail_closed") {
    return CompatPolicy::kFailClosed;
  }
  if (policy == "recompile_from_stablehlo") {
    return CompatPolicy::kRecompileFromStableHlo;
  }
  return InvalidManifest(
      absl::StrCat("unsupported compat_policy '", policy, "'"));
}

absl::StatusOr<ConstantKind> ParseConstantKind(const std::string_view kind) {
  if (kind == "parameter") {
    return ConstantKind::kParameter;
  }
  if (kind == "buffer") {
    return ConstantKind::kBuffer;
  }
  if (kind == "constant_tensor") {
    return ConstantKind::kConstantTensor;
  }
  return InvalidManifest(
      absl::StrCat("unsupported constant kind '", kind, "'"));
}

absl::StatusOr<PjrtInputKind> ParsePjrtInputKind(const std::string_view kind) {
  if (kind == "constant") {
    return PjrtInputKind::kConstant;
  }
  if (kind == "user_input") {
    return PjrtInputKind::kUserInput;
  }
  return InvalidManifest(
      absl::StrCat("unsupported pjrt input kind '", kind, "'"));
}

absl::StatusOr<RuntimeCompatibilityInfo> ParseCompatibility(
    const llvm::json::Object& obj) {
  RuntimeCompatibilityInfo info;
  TT_ASSIGN_OR_RETURN(const int64_t binary_ver,
                      GetInt64Field(obj, "torchtpu_binary_version",
                                    FieldRequirement::kRequired));
  if (binary_ver < 0 || binary_ver > std::numeric_limits<int>::max()) {
    return InvalidManifest(
        absl::StrCat("expected torchtpu_binary_version in [0, ",
                     std::numeric_limits<int>::max(), "], got ", binary_ver));
  }
  info.torchtpu_binary_version = static_cast<int>(binary_ver);
  TT_ASSIGN_OR_RETURN(
      info.pjrt_version,
      GetStringField(obj, "pjrt_version", FieldRequirement::kRequired));
  TT_ASSIGN_OR_RETURN(
      info.libtpu_version,
      GetStringField(obj, "libtpu_version", FieldRequirement::kOptional));
  TT_ASSIGN_OR_RETURN(
      info.xla_flags,
      GetStringField(obj, "xla_flags", FieldRequirement::kOptional));
  TT_ASSIGN_OR_RETURN(
      info.libtpu_init_args,
      GetStringField(obj, "libtpu_init_args", FieldRequirement::kOptional));
  TT_ASSIGN_OR_RETURN(
      info.target_device_kind,
      GetStringField(obj, "target_device_kind", FieldRequirement::kRequired));
  if (info.target_device_kind.empty()) {
    return InvalidManifest("target_device_kind must not be empty");
  }
  TT_ASSIGN_OR_RETURN(
      info.num_devices,
      GetInt64Field(obj, "num_devices", FieldRequirement::kRequired));
  if (info.num_devices < 1) {
    return InvalidManifest(absl::StrCat("expected num_devices to be >= 1, got ",
                                        info.num_devices));
  }
  return info;
}

absl::Status ValidateUserOutputLayout(const UserOutputSpec& spec) {
  TT_RETURN_IF_ERROR(
      ComputeExpectedTensorBytes(spec.dtype, spec.shape).status());
  if (spec.dtype == at::ScalarType::Float4_e2m1fn_x2) {
    if (spec.source == UserOutputSource::kMlirOutput) {
      if (!CanRestrideContiguousMetadataOnly(
              spec.dtype, spec.shape, spec.stride, spec.storage_offset)) {
        return InvalidManifest(
            "non-contiguous or offset float4_e2m1fn_x2 user_outputs layout is "
            "not supported");
      }
    } else if (FindFp4PackedDim(spec.shape, spec.stride) < 0) {
      return InvalidManifest(
          "float4_e2m1fn_x2 view output requires a valid stride-1 packed "
          "dimension");
    }
  }

  for (const int64_t dim : spec.shape) {
    if (dim == 0) {
      return absl::OkStatus();
    }
  }

  TT_ASSIGN_OR_RETURN(const int64_t min_numel,
                      ComputeMinimumRequiredStorageElements(spec));
  if (spec.dtype == at::ScalarType::Float4_e2m1fn_x2) {
    TT_RETURN_IF_ERROR(SafeMultiply(min_numel, int64_t{2}).status())
            .SetPrepend()
        << "user_outputs strided view extent: ";
  }
  const int64_t bitwidth = std::max<int64_t>(
      static_cast<int64_t>(c10::elementSize(spec.dtype)) * 8, 16);
  TT_RETURN_IF_ERROR(SafeMultiply(min_numel, bitwidth).status()).SetPrepend()
      << "user_outputs strided view extent: ";
  return absl::OkStatus();
}

absl::StatusOr<UserOutputSource> ParseUserOutputSource(
    const std::string_view value) {
  if (value == "mlir_output") {
    return UserOutputSource::kMlirOutput;
  }
  if (value == "mlir_output_view") {
    return UserOutputSource::kMlirOutputView;
  }
  if (value == "user_input_view") {
    return UserOutputSource::kUserInputView;
  }
  return InvalidManifest(
      absl::StrCat("unknown user_outputs source: '", value, "'"));
}

absl::StatusOr<ConstantSpec> ParseSingleConstant(
    const llvm::json::Object& item, const uint64_t weights_blob_size,
    absl::flat_hash_set<std::string>& seen_names,
    absl::flat_hash_set<std::string>& seen_fqns) {
  ConstantSpec spec;
  TT_ASSIGN_OR_RETURN(
      spec.name, GetStringField(item, "name", FieldRequirement::kRequired));
  TT_ASSIGN_OR_RETURN(
      spec.original_fqn,
      GetStringField(item, "original_fqn", FieldRequirement::kRequired));
  if (spec.name.empty() || spec.original_fqn.empty()) {
    return InvalidManifest("constant name and original_fqn must not be empty");
  }
  if (!seen_names.insert(spec.name).second) {
    return InvalidManifest(
        absl::StrCat("duplicate constant name '", spec.name, "'"));
  }
  if (!seen_fqns.insert(spec.original_fqn).second) {
    return InvalidManifest(absl::StrCat("duplicate constant original_fqn '",
                                        spec.original_fqn, "'"));
  }
  TT_ASSIGN_OR_RETURN(
      const std::string kind_str,
      GetStringField(item, "kind", FieldRequirement::kRequired));
  TT_ASSIGN_OR_RETURN(spec.kind, ParseConstantKind(kind_str));
  TT_ASSIGN_OR_RETURN(
      const std::string dtype_str,
      GetStringField(item, "dtype", FieldRequirement::kRequired));
  TT_ASSIGN_OR_RETURN(spec.dtype, ParseScalarTypeName(dtype_str));
  TT_ASSIGN_OR_RETURN(spec.shape, ParseNonNegativeInt64Array(item, "shape"));
  TT_ASSIGN_OR_RETURN(
      spec.blob_offset,
      GetUint64Field(item, "blob_offset", FieldRequirement::kRequired));
  TT_ASSIGN_OR_RETURN(
      spec.blob_nbytes,
      GetUint64Field(item, "blob_nbytes", FieldRequirement::kRequired));
  TT_ASSIGN_OR_RETURN(const uint64_t expected_nbytes,
                      ComputeExpectedTensorBytes(spec.dtype, spec.shape));
  if (spec.blob_nbytes != expected_nbytes) {
    return InvalidManifest(absl::StrCat(
        "expected blob_nbytes ", expected_nbytes, " for constant '", spec.name,
        "', got ", spec.blob_nbytes));
  }
  if (spec.blob_offset > weights_blob_size ||
      spec.blob_nbytes > weights_blob_size - spec.blob_offset) {
    return InvalidManifest(absl::StrCat(
        "constant '", spec.name, "' blob range [", spec.blob_offset, ", ",
        spec.blob_offset, "+", spec.blob_nbytes, ") exceeds weights_blob_size ",
        weights_blob_size));
  }
  return spec;
}

absl::Status ParseConstants(const llvm::json::Object& root,
                            const uint64_t weights_blob_size,
                            std::vector<ConstantSpec>& constants) {
  TT_ASSIGN_OR_RETURN(const llvm::json::Array* constants_arr,
                      GetOptionalArray(root, "constants"));
  if (constants_arr == nullptr) {
    return absl::OkStatus();
  }
  absl::flat_hash_set<std::string> seen_names;
  absl::flat_hash_set<std::string> seen_fqns;
  constants.reserve(constants_arr->size());
  for (const llvm::json::Value& val : *constants_arr) {
    const llvm::json::Object* item = val.getAsObject();
    if (item == nullptr) {
      return InvalidManifest("entries in 'constants' must be objects");
    }
    TT_ASSIGN_OR_RETURN(
        ConstantSpec spec,
        ParseSingleConstant(*item, weights_blob_size, seen_names, seen_fqns));
    constants.push_back(std::move(spec));
  }
  return absl::OkStatus();
}

absl::Status ParseUserInputs(const llvm::json::Object& root,
                             std::vector<UserInputSpec>& user_inputs) {
  TT_ASSIGN_OR_RETURN(const llvm::json::Array* inputs_arr,
                      GetOptionalArray(root, "user_inputs"));
  if (inputs_arr == nullptr) {
    return absl::OkStatus();
  }
  user_inputs.reserve(inputs_arr->size());
  for (const llvm::json::Value& val : *inputs_arr) {
    const llvm::json::Object* item = val.getAsObject();
    if (item == nullptr) {
      return InvalidManifest("entries in 'user_inputs' must be objects");
    }
    UserInputSpec spec;
    TT_ASSIGN_OR_RETURN(
        spec.name, GetStringField(*item, "name", FieldRequirement::kOptional));
    TT_ASSIGN_OR_RETURN(
        const std::string dtype_str,
        GetStringField(*item, "dtype", FieldRequirement::kRequired));
    TT_ASSIGN_OR_RETURN(spec.dtype, ParseScalarTypeName(dtype_str));
    TT_ASSIGN_OR_RETURN(spec.shape, ParseNonNegativeInt64Array(*item, "shape"));
    TT_RETURN_IF_ERROR(
        ComputeExpectedTensorBytes(spec.dtype, spec.shape).status());
    user_inputs.push_back(std::move(spec));
  }
  return absl::OkStatus();
}

absl::Status ParsePjrtInputs(const llvm::json::Object& root,
                             const size_t num_constants,
                             const size_t num_user_inputs,
                             std::vector<PjrtInputBinding>& pjrt_inputs) {
  TT_ASSIGN_OR_RETURN(const llvm::json::Array* pjrt_inputs_arr,
                      GetOptionalArray(root, "pjrt_inputs"));
  if (pjrt_inputs_arr == nullptr) {
    return absl::OkStatus();
  }
  pjrt_inputs.reserve(pjrt_inputs_arr->size());
  for (const llvm::json::Value& val : *pjrt_inputs_arr) {
    const llvm::json::Object* item = val.getAsObject();
    if (item == nullptr) {
      return InvalidManifest("entries in 'pjrt_inputs' must be objects");
    }
    PjrtInputBinding binding;
    TT_ASSIGN_OR_RETURN(
        const std::string kind_str,
        GetStringField(*item, "kind", FieldRequirement::kRequired));
    TT_ASSIGN_OR_RETURN(binding.kind, ParsePjrtInputKind(kind_str));
    TT_ASSIGN_OR_RETURN(binding.index, GetRequiredIndex(*item, "index"));
    if (binding.kind == PjrtInputKind::kConstant &&
        binding.index >= num_constants) {
      return InvalidManifest(absl::StrCat("pjrt_inputs constant index ",
                                          binding.index, " out of bounds [0, ",
                                          num_constants, ")"));
    }
    if (binding.kind == PjrtInputKind::kUserInput &&
        binding.index >= num_user_inputs) {
      return InvalidManifest(absl::StrCat("pjrt_inputs user_input index ",
                                          binding.index, " out of bounds [0, ",
                                          num_user_inputs, ")"));
    }
    pjrt_inputs.push_back(binding);
  }
  return absl::OkStatus();
}

absl::Status ParseBufferMutations(
    const llvm::json::Object& root, const size_t mlir_output_count,
    const size_t num_constants,
    std::vector<BufferMutationSpec>& buffer_mutations) {
  TT_ASSIGN_OR_RETURN(const llvm::json::Array* buf_muts_arr,
                      GetOptionalArray(root, "buffer_mutations"));
  if (buf_muts_arr == nullptr) {
    return absl::OkStatus();
  }
  buffer_mutations.reserve(buf_muts_arr->size());
  for (const llvm::json::Value& val : *buf_muts_arr) {
    const llvm::json::Object* item = val.getAsObject();
    if (item == nullptr) {
      return InvalidManifest("entries in 'buffer_mutations' must be objects");
    }
    BufferMutationSpec mut;
    TT_ASSIGN_OR_RETURN(mut.mlir_output_idx,
                        GetRequiredIndex(*item, "mlir_output_idx"));
    TT_ASSIGN_OR_RETURN(mut.constant_idx,
                        GetRequiredIndex(*item, "constant_idx"));
    if (mut.mlir_output_idx >= mlir_output_count) {
      return InvalidManifest(
          absl::StrCat("buffer_mutations mlir_output_idx ", mut.mlir_output_idx,
                       " out of bounds [0, ", mlir_output_count, ")"));
    }
    if (mut.constant_idx >= num_constants) {
      return InvalidManifest(
          absl::StrCat("buffer_mutations constant_idx ", mut.constant_idx,
                       " out of bounds [0, ", num_constants, ")"));
    }
    buffer_mutations.push_back(mut);
  }
  return absl::OkStatus();
}

absl::Status ParseUserInputMutations(
    const llvm::json::Object& root, const size_t mlir_output_count,
    const size_t num_user_inputs,
    std::vector<UserInputMutationSpec>& user_input_mutations) {
  TT_ASSIGN_OR_RETURN(const llvm::json::Array* user_muts_arr,
                      GetOptionalArray(root, "user_input_mutations"));
  if (user_muts_arr == nullptr) {
    return absl::OkStatus();
  }
  user_input_mutations.reserve(user_muts_arr->size());
  for (const llvm::json::Value& val : *user_muts_arr) {
    const llvm::json::Object* item = val.getAsObject();
    if (item == nullptr) {
      return InvalidManifest(
          "entries in 'user_input_mutations' must be objects");
    }
    UserInputMutationSpec mut;
    TT_ASSIGN_OR_RETURN(mut.mlir_output_idx,
                        GetRequiredIndex(*item, "mlir_output_idx"));
    TT_ASSIGN_OR_RETURN(mut.user_input_idx,
                        GetRequiredIndex(*item, "user_input_idx"));
    if (mut.mlir_output_idx >= mlir_output_count) {
      return InvalidManifest(absl::StrCat(
          "user_input_mutations mlir_output_idx ", mut.mlir_output_idx,
          " out of bounds [0, ", mlir_output_count, ")"));
    }
    if (mut.user_input_idx >= num_user_inputs) {
      return InvalidManifest(absl::StrCat(
          "user_input_mutations user_input_idx ", mut.user_input_idx,
          " out of bounds [0, ", num_user_inputs, ")"));
    }
    user_input_mutations.push_back(mut);
  }
  return absl::OkStatus();
}

absl::StatusOr<UserOutputSpec> ParseSingleUserOutput(
    const llvm::json::Object& item, const size_t mlir_output_count,
    const absl::Span<const UserInputSpec> user_inputs) {
  UserOutputSpec spec;
  TT_ASSIGN_OR_RETURN(
      const std::string source_str,
      GetStringField(item, "source", FieldRequirement::kOptional,
                     "mlir_output"));
  TT_ASSIGN_OR_RETURN(spec.source, ParseUserOutputSource(source_str));
  if (spec.source == UserOutputSource::kUserInputView) {
    TT_ASSIGN_OR_RETURN(spec.user_input_idx,
                        GetRequiredIndex(item, "user_input_idx"));
    if (spec.user_input_idx >= user_inputs.size()) {
      return InvalidManifest(
          absl::StrCat("user_outputs user_input_idx ", spec.user_input_idx,
                       " out of bounds [0, ", user_inputs.size(), ")"));
    }
  } else {
    TT_ASSIGN_OR_RETURN(spec.mlir_output_idx,
                        GetRequiredIndex(item, "mlir_output_idx"));
    if (spec.mlir_output_idx >= mlir_output_count) {
      return InvalidManifest(
          absl::StrCat("user_outputs mlir_output_idx ", spec.mlir_output_idx,
                       " out of bounds [0, ", mlir_output_count, ")"));
    }
  }
  TT_ASSIGN_OR_RETURN(
      const std::string dtype_str,
      GetStringField(item, "dtype", FieldRequirement::kRequired));
  TT_ASSIGN_OR_RETURN(spec.dtype, ParseScalarTypeName(dtype_str));
  TT_ASSIGN_OR_RETURN(spec.shape, ParseNonNegativeInt64Array(item, "shape"));
  TT_ASSIGN_OR_RETURN(spec.stride, ParseNonNegativeInt64Array(item, "stride"));
  if (spec.stride.size() != spec.shape.size()) {
    return InvalidManifest(absl::StrCat("expected user_outputs stride length ",
                                        spec.shape.size(), ", got ",
                                        spec.stride.size()));
  }
  TT_ASSIGN_OR_RETURN(
      spec.storage_offset,
      GetInt64Field(item, "storage_offset", FieldRequirement::kOptional, 0));
  if (spec.storage_offset < 0) {
    return InvalidManifest(absl::StrCat(
        "expected storage_offset to be >= 0, got ", spec.storage_offset));
  }
  TT_RETURN_IF_ERROR(ValidateUserOutputLayout(spec));
  if (spec.source == UserOutputSource::kUserInputView) {
    const UserInputSpec& base_input = user_inputs[spec.user_input_idx];
    if (spec.dtype != base_input.dtype) {
      return InvalidManifest(
          absl::StrCat("user_input_view dtype mismatch for user input ",
                       spec.user_input_idx));
    }
    TT_ASSIGN_OR_RETURN(const int64_t required_elems,
                        ComputeMinimumRequiredStorageElements(spec));
    TT_ASSIGN_OR_RETURN(
        const uint64_t base_bytes,
        ComputeExpectedTensorBytes(base_input.dtype, base_input.shape));
    const uint64_t base_numel =
        base_bytes / static_cast<uint64_t>(c10::elementSize(base_input.dtype));
    if (static_cast<uint64_t>(required_elems) > base_numel) {
      return InvalidManifest(
          absl::StrCat("user_input_view requires ", required_elems,
                       " elements, exceeding user input ", spec.user_input_idx,
                       " size ", base_numel));
    }
  }
  return spec;
}

absl::Status ParseUserOutputs(const llvm::json::Object& root,
                              const size_t mlir_output_count,
                              const absl::Span<const UserInputSpec> user_inputs,
                              std::vector<UserOutputSpec>& user_outputs) {
  TT_ASSIGN_OR_RETURN(const llvm::json::Array* outputs_arr,
                      GetOptionalArray(root, "user_outputs"));
  if (outputs_arr == nullptr) {
    return absl::OkStatus();
  }
  user_outputs.reserve(outputs_arr->size());
  for (const llvm::json::Value& val : *outputs_arr) {
    const llvm::json::Object* item = val.getAsObject();
    if (item == nullptr) {
      return InvalidManifest("entries in 'user_outputs' must be objects");
    }
    TT_ASSIGN_OR_RETURN(
        UserOutputSpec spec,
        ParseSingleUserOutput(*item, mlir_output_count, user_inputs));
    user_outputs.push_back(std::move(spec));
  }
  return absl::OkStatus();
}

absl::Status ValidateRankWeightsTemplate(std::string_view tmpl,
                                         std::string_view weights_blob_file) {
  if (!absl::StrContains(tmpl, "{rank}")) {
    return InvalidManifest(absl::StrCat(
        "expected rank_weights_file_template to contain '{rank}', got '", tmpl,
        "'"));
  }
  if (!weights_blob_file.empty()) {
    return InvalidManifest(
        "rank_weights_file_template cannot be combined with non-empty "
        "weights_blob_file");
  }
  return ValidateRelativeArtifactPath(
      absl::StrReplaceAll(tmpl, {{"{rank}", "0"}}));
}

absl::StatusOr<std::optional<std::array<int32_t, 3>>> ParseSubsliceBounds(
    const llvm::json::Object& obj, const bool is_subslice,
    const int64_t num_partitions) {
  TT_ASSIGN_OR_RETURN(const llvm::json::Array* bounds_arr,
                      GetOptionalArray(obj, "subslice_bounds"));
  if (bounds_arr == nullptr) {
    if (is_subslice) {
      return InvalidManifest(
          "spmd.subslice_bounds is required when spmd.is_subslice is true");
    }
    return std::nullopt;
  }
  if (!is_subslice) {
    return InvalidManifest(
        "spmd.subslice_bounds cannot be set when spmd.is_subslice is false");
  }
  if (bounds_arr->size() != 3) {
    return InvalidManifest(absl::StrCat(
        "expected spmd.subslice_bounds length 3, got ", bounds_arr->size()));
  }
  std::array<int32_t, 3> bounds{};
  for (size_t i = 0; i < 3; ++i) {
    const std::optional<int64_t> dim = (*bounds_arr)[i].getAsInteger();
    if (!dim.has_value()) {
      return InvalidManifest(
          "elements in 'spmd.subslice_bounds' must be integers");
    }
    if (*dim <= 0 || *dim > std::numeric_limits<int32_t>::max()) {
      return InvalidManifest(absl::StrCat(
          "expected spmd.subslice_bounds element in int32 > 0, got ", *dim));
    }
    bounds[i] = static_cast<int32_t>(*dim);
  }
  int64_t chip_count = 1;
  for (const int32_t dim : bounds) {
    if (dim > num_partitions / chip_count) {
      return InvalidManifest(
          absl::StrCat("spmd.subslice_bounds exceeds spmd.num_partitions (",
                       num_partitions, ")"));
    }
    chip_count *= dim;
  }
  if (num_partitions % chip_count != 0) {
    return InvalidManifest(absl::StrCat(
        "spmd.subslice_bounds product (", chip_count,
        ") must divide spmd.num_partitions (", num_partitions, ")"));
  }
  return bounds;
}

absl::StatusOr<Dimensions> ParseSingleDisjointGroup(
    const llvm::json::Array& group_arr, int64_t total_size,
    std::string_view context, absl::flat_hash_set<int64_t>& seen) {
  Dimensions group;
  group.reserve(group_arr.size());
  for (const llvm::json::Value& idx_val : group_arr) {
    const std::optional<int64_t> idx = idx_val.getAsInteger();
    if (!idx.has_value()) {
      return InvalidManifest(
          absl::StrCat("elements in '", context, "' must be integers"));
    }
    if (*idx < 0 || *idx >= total_size) {
      return InvalidManifest(absl::StrCat("expected ", context,
                                          " element in [0, ", total_size,
                                          "), got ", *idx));
    }
    if (!seen.insert(*idx).second) {
      return InvalidManifest(
          absl::StrCat("duplicate index ", *idx, " in ", context));
    }
    group.push_back(*idx);
  }
  return group;
}

absl::Status ParseDisjointPartitionField(const llvm::json::Object& obj,
                                         llvm::StringRef field_name,
                                         int64_t total_size, int64_t group_size,
                                         std::string_view context,
                                         std::vector<Dimensions>& out) {
  TT_ASSIGN_OR_RETURN(const llvm::json::Array* groups_arr,
                      GetOptionalArray(obj, field_name));
  if (groups_arr == nullptr) {
    return absl::OkStatus();
  }
  const int64_t expected_num_groups = total_size / group_size;
  if (static_cast<int64_t>(groups_arr->size()) != expected_num_groups) {
    return InvalidManifest(absl::StrCat("expected ", context, " length ",
                                        expected_num_groups, ", got ",
                                        groups_arr->size()));
  }
  // Pre-validate every inner array length before reserving `seen` so a
  // malformed manifest with oversized total_size/group_size cannot trigger OOM.
  for (const llvm::json::Value& group_val : *groups_arr) {
    const llvm::json::Array* group_arr = group_val.getAsArray();
    if (group_arr == nullptr) {
      return InvalidManifest(
          absl::StrCat("elements in '", context, "' must be arrays"));
    }
    if (static_cast<int64_t>(group_arr->size()) != group_size) {
      return InvalidManifest(absl::StrCat("expected ", context,
                                          " entry length ", group_size,
                                          ", got ", group_arr->size()));
    }
  }
  absl::flat_hash_set<int64_t> seen;
  seen.reserve(static_cast<size_t>(total_size));
  out.reserve(groups_arr->size());
  for (const llvm::json::Value& group_val : *groups_arr) {
    TT_ASSIGN_OR_RETURN(Dimensions group,
                        ParseSingleDisjointGroup(*group_val.getAsArray(),
                                                 total_size, context, seen));
    out.push_back(std::move(group));
  }
  return absl::OkStatus();
}

absl::StatusOr<ProcessGroupSpec> ParseSingleSpmdProcessGroup(
    const llvm::json::Object& pg_obj, int64_t world_size,
    int64_t num_partitions) {
  ProcessGroupSpec pg;
  TT_ASSIGN_OR_RETURN(
      pg.group_name,
      GetStringField(pg_obj, "group_name", FieldRequirement::kRequired));
  if (pg.group_name.empty()) {
    return InvalidManifest("spmd.process_groups group_name must not be empty");
  }
  TT_ASSIGN_OR_RETURN(
      pg.group_size,
      GetInt64Field(pg_obj, "group_size", FieldRequirement::kRequired));
  if (pg.group_size <= 0 || pg.group_size > world_size ||
      world_size % pg.group_size != 0) {
    return InvalidManifest(absl::StrCat(
        "expected spmd.process_groups group_size to divide world_size ",
        world_size, ", got ", pg.group_size));
  }
  TT_RETURN_IF_ERROR(ParseDisjointPartitionField(
      pg_obj, "subgroups", world_size, pg.group_size,
      "spmd.process_groups.subgroups", pg.subgroups));
  const llvm::json::Value* prg_val = pg_obj.get("partition_replica_groups");
  if (prg_val != nullptr && !prg_val->getAsNull().has_value()) {
    if (num_partitions % pg.group_size != 0) {
      return InvalidManifest(absl::StrCat(
          "expected spmd.process_groups group_size to divide num_partitions ",
          num_partitions, ", got ", pg.group_size));
    }
    TT_RETURN_IF_ERROR(ParseDisjointPartitionField(
        pg_obj, "partition_replica_groups", num_partitions, pg.group_size,
        "spmd.process_groups.partition_replica_groups",
        pg.partition_replica_groups));
  }
  return pg;
}

absl::Status ParseSpmdProcessGroups(
    const llvm::json::Object& obj, int64_t world_size, int64_t num_partitions,
    bool is_subslice, std::vector<ProcessGroupSpec>& process_groups) {
  TT_ASSIGN_OR_RETURN(const llvm::json::Array* pgs_arr,
                      GetOptionalArray(obj, "process_groups"));
  if (pgs_arr == nullptr || pgs_arr->empty()) {
    if (is_subslice) {
      return InvalidManifest(
          "spmd.process_groups must be non-empty when spmd.is_subslice is "
          "true");
    }
    return absl::OkStatus();
  }
  process_groups.reserve(pgs_arr->size());
  for (const llvm::json::Value& pg_val : *pgs_arr) {
    const llvm::json::Object* pg_obj = pg_val.getAsObject();
    if (pg_obj == nullptr) {
      return InvalidManifest(
          "entries in 'spmd.process_groups' must be objects");
    }
    TT_ASSIGN_OR_RETURN(
        ProcessGroupSpec pg,
        ParseSingleSpmdProcessGroup(*pg_obj, world_size, num_partitions));
    process_groups.push_back(std::move(pg));
  }
  return absl::OkStatus();
}

absl::Status ParseSpmdDeviceAssignment(const llvm::json::Object& obj,
                                       int64_t num_partitions,
                                       std::vector<int64_t>& out  // INT_VEC_OK
) {
  TT_ASSIGN_OR_RETURN(const llvm::json::Array* da_arr,
                      GetOptionalArray(obj, "device_assignment"));
  if (da_arr == nullptr || da_arr->empty()) {
    return absl::OkStatus();
  }
  TT_ASSIGN_OR_RETURN(const Dimensions parsed_da,
                      ParseNonNegativeInt64Array(obj, "device_assignment"));
  if (static_cast<int64_t>(parsed_da.size()) != num_partitions) {
    return InvalidManifest(
        absl::StrCat("expected spmd.device_assignment length ", num_partitions,
                     ", got ", parsed_da.size()));
  }
  out.assign(parsed_da.begin(), parsed_da.end());
  return absl::OkStatus();
}

absl::Status ParseSpmdPartitionWorldRanks(
    const llvm::json::Object& obj, int64_t world_size, int64_t num_partitions,
    std::vector<int64_t>& out  // INT_VEC_OK
) {
  TT_ASSIGN_OR_RETURN(const llvm::json::Array* pwr_arr,
                      GetOptionalArray(obj, "partition_world_ranks"));
  if (pwr_arr == nullptr || pwr_arr->empty()) {
    return absl::OkStatus();
  }
  TT_ASSIGN_OR_RETURN(const Dimensions parsed_pwr,
                      ParseNonNegativeInt64Array(obj, "partition_world_ranks"));
  if (static_cast<int64_t>(parsed_pwr.size()) != num_partitions) {
    return InvalidManifest(
        absl::StrCat("expected spmd.partition_world_ranks length ",
                     num_partitions, ", got ", parsed_pwr.size()));
  }
  absl::flat_hash_set<int64_t> seen_pwr;
  seen_pwr.reserve(parsed_pwr.size());
  for (const int64_t r : parsed_pwr) {
    if (r < 0 || r >= world_size) {
      return InvalidManifest(
          absl::StrCat("expected spmd.partition_world_ranks element in [0, ",
                       world_size, "), got ", r));
    }
    if (!seen_pwr.insert(r).second) {
      return InvalidManifest(absl::StrCat("duplicate world rank ", r,
                                          " in spmd.partition_world_ranks"));
    }
  }
  out.assign(parsed_pwr.begin(), parsed_pwr.end());
  return absl::OkStatus();
}

absl::Status ParseSpmdComponentPartitionWorldRanks(
    const llvm::json::Object& obj, int64_t world_size, int64_t num_partitions,
    std::vector<Dimensions>& out) {
  const llvm::json::Value* comp_val =
      obj.get("component_partition_world_ranks");
  if (comp_val == nullptr || comp_val->getAsNull().has_value()) {
    return absl::OkStatus();
  }
  if (world_size % num_partitions != 0) {
    return InvalidManifest(absl::StrCat(
        "expected spmd.num_partitions to divide world_size ", world_size,
        " when component_partition_world_ranks is present, got ",
        num_partitions));
  }
  return ParseDisjointPartitionField(
      obj, "component_partition_world_ranks", world_size, num_partitions,
      "spmd.component_partition_world_ranks", out);
}

struct ParsedSpmdSpec {
  std::optional<SpmdSpec> spmd;
  bool has_explicit_deviceless = false;
};

absl::StatusOr<ParsedSpmdSpec> ParseSpmdSpec(const llvm::json::Object& root,
                                             std::string_view weights_blob_file,
                                             int64_t compat_num_devices) {
  const llvm::json::Value* val = root.get("spmd");
  if (val == nullptr || val->getAsNull().has_value()) {
    return ParsedSpmdSpec{};
  }
  const llvm::json::Object* obj = val->getAsObject();
  if (obj == nullptr) {
    return InvalidManifest("field 'spmd' must be an object");
  }

  SpmdSpec spmd;
  const llvm::json::Value* const deviceless_val = obj->get("deviceless");
  const bool has_explicit_deviceless =
      deviceless_val != nullptr && !deviceless_val->getAsNull().has_value();
  TT_ASSIGN_OR_RETURN(spmd.deviceless,
                      GetOptionalBool(*obj, "deviceless", false));
  TT_ASSIGN_OR_RETURN(
      spmd.world_size,
      GetInt64Field(*obj, "world_size", FieldRequirement::kRequired));
  if (spmd.world_size <= 0) {
    return InvalidManifest(
        absl::StrCat("expected spmd.world_size > 0, got ", spmd.world_size));
  }
  if (spmd.world_size != compat_num_devices) {
    return InvalidManifest(absl::StrCat(
        "expected spmd.world_size to match compatibility.num_devices ",
        compat_num_devices, ", got ", spmd.world_size));
  }
  TT_ASSIGN_OR_RETURN(
      spmd.num_partitions,
      GetInt64Field(*obj, "num_partitions", FieldRequirement::kRequired));
  if (spmd.num_partitions <= 0 || spmd.num_partitions > spmd.world_size) {
    return InvalidManifest(absl::StrCat("expected spmd.num_partitions in [1, ",
                                        spmd.world_size, "], got ",
                                        spmd.num_partitions));
  }

  TT_ASSIGN_OR_RETURN(spmd.is_subslice,
                      GetOptionalBool(*obj, "is_subslice", false));
  if (spmd.is_subslice &&
      (spmd.num_partitions < 2 || spmd.num_partitions >= spmd.world_size)) {
    return InvalidManifest(
        absl::StrCat("expected spmd.num_partitions in [2, ", spmd.world_size,
                     ") when is_subslice is true, got ", spmd.num_partitions));
  }

  TT_ASSIGN_OR_RETURN(
      spmd.subslice_bounds,
      ParseSubsliceBounds(*obj, spmd.is_subslice, spmd.num_partitions));
  TT_RETURN_IF_ERROR(ParseSpmdDeviceAssignment(*obj, spmd.num_partitions,
                                               spmd.device_assignment));
  TT_ASSIGN_OR_RETURN(
      spmd.device_assignment_permutation_invariant,
      GetOptionalBool(*obj, "device_assignment_permutation_invariant", false));
  TT_RETURN_IF_ERROR(ParseSpmdPartitionWorldRanks(
      *obj, spmd.world_size, spmd.num_partitions, spmd.partition_world_ranks));
  TT_RETURN_IF_ERROR(ParseSpmdComponentPartitionWorldRanks(
      *obj, spmd.world_size, spmd.num_partitions,
      spmd.component_partition_world_ranks));

  TT_ASSIGN_OR_RETURN(spmd.rank_weights_file_template,
                      GetStringField(*obj, "rank_weights_file_template",
                                     FieldRequirement::kOptional));
  if (!spmd.rank_weights_file_template.empty()) {
    TT_RETURN_IF_ERROR(ValidateRankWeightsTemplate(
        spmd.rank_weights_file_template, weights_blob_file));
  }

  TT_RETURN_IF_ERROR(
      ParseSpmdProcessGroups(*obj, spmd.world_size, spmd.num_partitions,
                             spmd.is_subslice, spmd.process_groups));

  return ParsedSpmdSpec{
      .spmd = std::move(spmd),
      .has_explicit_deviceless = has_explicit_deviceless,
  };
}

absl::Status ResolveDevicelessSetting(
    const llvm::json::Object& root,
    std::optional<bool> explicit_spmd_deviceless, TpuAotManifest& manifest) {
  const llvm::json::Value* const top_deviceless_val = root.get("deviceless");
  const bool has_explicit_top_deviceless =
      top_deviceless_val != nullptr &&
      !top_deviceless_val->getAsNull().has_value();
  TT_ASSIGN_OR_RETURN(const bool top_deviceless,
                      GetOptionalBool(root, "deviceless", false));
  if (explicit_spmd_deviceless.has_value()) {
    if (has_explicit_top_deviceless &&
        top_deviceless != *explicit_spmd_deviceless) {
      return InvalidManifest(
          "conflicting deviceless settings between top-level manifest and "
          "spmd");
    }
    manifest.deviceless = *explicit_spmd_deviceless;
  } else {
    manifest.deviceless = top_deviceless;
  }
  for (ShapeBucketSpec& bucket : manifest.buckets) {
    if (bucket.spmd.has_value()) {
      bucket.spmd->deviceless = manifest.deviceless;
    }
  }
  return absl::OkStatus();
}

absl::Status RecordExplicitSpmdDeviceless(
    const std::optional<SpmdSpec>& spmd, bool has_explicit_deviceless,
    std::optional<bool>& resolved_spmd_deviceless) {
  if (!spmd.has_value() || !has_explicit_deviceless) {
    return absl::OkStatus();
  }
  if (resolved_spmd_deviceless.has_value() &&
      *resolved_spmd_deviceless != spmd->deviceless) {
    return InvalidManifest(
        "conflicting deviceless settings between manifest buckets");
  }
  resolved_spmd_deviceless = spmd->deviceless;
  return absl::OkStatus();
}

absl::Status ParseWeightsBlobSpec(const llvm::json::Object& root,
                                  TpuAotManifest& manifest) {
  TT_ASSIGN_OR_RETURN(
      manifest.weights_blob_file,
      GetStringField(root, "weights_blob_file", FieldRequirement::kOptional));
  TT_ASSIGN_OR_RETURN(manifest.weights_blob_size,
                      GetUint64Field(root, "weights_blob_size",
                                     FieldRequirement::kOptional, 0));
  if (manifest.weights_blob_file.empty()) {
    return absl::OkStatus();
  }
  if (manifest.weights_blob_size == 0) {
    return InvalidManifest(
        "weights_blob_file must be empty when weights_blob_size is 0");
  }
  TT_RETURN_IF_ERROR(ValidateRelativeArtifactPath(manifest.weights_blob_file));
  if (tsl::io::Extension(manifest.weights_blob_file) != "blob") {
    return InvalidManifest(
        absl::StrCat("expected weights_blob_file to end with '.blob', got '",
                     manifest.weights_blob_file, "'"));
  }
  return absl::OkStatus();
}

absl::Status ParseBucketArtifacts(const llvm::json::Object& obj,
                                  const CompatPolicy compat_policy,
                                  ShapeBucketSpec& bucket) {
  TT_ASSIGN_OR_RETURN(
      bucket.executable_file,
      GetStringField(obj, "executable_file", FieldRequirement::kRequired));
  TT_RETURN_IF_ERROR(ValidateRelativeArtifactPath(bucket.executable_file));

  TT_ASSIGN_OR_RETURN(
      bucket.stablehlo_file,
      GetStringField(obj, "stablehlo_file", FieldRequirement::kOptional));
  if (!bucket.stablehlo_file.empty()) {
    TT_RETURN_IF_ERROR(ValidateRelativeArtifactPath(bucket.stablehlo_file));
  }
  if (compat_policy == CompatPolicy::kRecompileFromStableHlo &&
      bucket.stablehlo_file.empty()) {
    return InvalidManifest(
        "compat_policy 'recompile_from_stablehlo' requires non-empty "
        "stablehlo_file");
  }
  return absl::OkStatus();
}

struct ParsedShapeBucketSpec {
  ShapeBucketSpec bucket;
  bool has_explicit_spmd_deviceless = false;
};

absl::StatusOr<ParsedShapeBucketSpec> ParseShapeBucketSpec(
    const llvm::json::Object& obj, size_t num_constants,
    std::string_view weights_blob_file, int64_t world_size,
    CompatPolicy compat_policy) {
  ShapeBucketSpec bucket;
  TT_RETURN_IF_ERROR(ParseBucketArtifacts(obj, compat_policy, bucket));

  TT_ASSIGN_OR_RETURN(
      bucket.updates_default_generator_state,
      GetOptionalBool(obj, "updates_default_generator_state", false));
  TT_ASSIGN_OR_RETURN(bucket.mlir_output_count,
                      GetRequiredIndex(obj, "mlir_output_count"));

  TT_RETURN_IF_ERROR(ParseUserInputs(obj, bucket.user_inputs));
  TT_RETURN_IF_ERROR(ParsePjrtInputs(
      obj, num_constants, bucket.user_inputs.size(), bucket.pjrt_inputs));
  TT_RETURN_IF_ERROR(ParseBufferMutations(
      obj, bucket.mlir_output_count, num_constants, bucket.buffer_mutations));
  TT_RETURN_IF_ERROR(ParseUserInputMutations(obj, bucket.mlir_output_count,
                                             bucket.user_inputs.size(),
                                             bucket.user_input_mutations));
  TT_RETURN_IF_ERROR(ParseUserOutputs(obj, bucket.mlir_output_count,
                                      bucket.user_inputs, bucket.user_outputs));
  TT_ASSIGN_OR_RETURN(ParsedSpmdSpec parsed_spmd,
                      ParseSpmdSpec(obj, weights_blob_file, world_size));
  bucket.spmd = std::move(parsed_spmd.spmd);
  return ParsedShapeBucketSpec{
      .bucket = std::move(bucket),
      .has_explicit_spmd_deviceless = parsed_spmd.has_explicit_deviceless,
  };
}

absl::Status ValidateNoTopLevelBucketFields(const llvm::json::Object& root) {
  TT_ASSIGN_OR_RETURN(
      const std::string top_exec,
      GetStringField(root, "executable_file", FieldRequirement::kOptional));
  TT_ASSIGN_OR_RETURN(
      const std::string top_shlo,
      GetStringField(root, "stablehlo_file", FieldRequirement::kOptional));
  const auto is_non_null = [&root](const std::string_view key) {
    const llvm::json::Value* v =
        root.get(llvm::StringRef(key.data(), key.size()));
    return v != nullptr && !v->getAsNull().has_value();
  };
  constexpr std::string_view kForbiddenTopLevelBucketKeys[] = {
      "spmd",
      "user_inputs",
      "pjrt_inputs",
      "buffer_mutations",
      "user_input_mutations",
      "user_outputs",
      "updates_default_generator_state",
      "mlir_output_count",
  };
  if (!top_exec.empty() || !top_shlo.empty() ||
      absl::c_any_of(kForbiddenTopLevelBucketKeys, is_non_null)) {
    return InvalidManifest(
        "multi-bucket manifest must not specify top-level executable_file, "
        "stablehlo_file, spmd, or per-bucket I/O fields");
  }
  return absl::OkStatus();
}

template <typename SpecT>
absl::Status ValidateBucketSpecsDtypesMatch(
    const size_t bucket_idx, const std::string_view field_name,
    const absl::Span<const SpecT> first_specs,
    const absl::Span<const SpecT> bucket_specs) {
  if (bucket_specs.size() != first_specs.size()) {
    return InvalidManifest(absl::StrCat(
        "bucket ", bucket_idx, " ", field_name, " size ", bucket_specs.size(),
        " does not match bucket 0 size ", first_specs.size()));
  }
  for (size_t j = 0; j < bucket_specs.size(); ++j) {
    if (bucket_specs[j].dtype != first_specs[j].dtype) {
      return InvalidManifest(
          absl::StrCat("bucket ", bucket_idx, " ", field_name, "[", j,
                       "] dtype does not match bucket 0 dtype"));
    }
  }
  return absl::OkStatus();
}

absl::Status ValidateBucketMatchesFirst(const size_t bucket_idx,
                                        const ShapeBucketSpec& first,
                                        const ShapeBucketSpec& bucket) {
  TT_RETURN_IF_ERROR(ValidateBucketSpecsDtypesMatch(
      bucket_idx, "user_inputs", absl::MakeConstSpan(first.user_inputs),
      absl::MakeConstSpan(bucket.user_inputs)));
  TT_RETURN_IF_ERROR(ValidateBucketSpecsDtypesMatch(
      bucket_idx, "user_outputs", absl::MakeConstSpan(first.user_outputs),
      absl::MakeConstSpan(bucket.user_outputs)));
  const std::string_view first_shard_tpl =
      first.spmd.has_value()
          ? std::string_view(first.spmd->rank_weights_file_template)
          : std::string_view();
  const std::string_view bucket_shard_tpl =
      bucket.spmd.has_value()
          ? std::string_view(bucket.spmd->rank_weights_file_template)
          : std::string_view();
  if (bucket_shard_tpl != first_shard_tpl) {
    return InvalidManifest(absl::StrCat(
        "bucket ", bucket_idx,
        " spmd.rank_weights_file_template does not match bucket 0"));
  }
  return absl::OkStatus();
}

absl::Status ParseMultiBucketManifest(
    const llvm::json::Object& root, const llvm::json::Array& buckets_arr,
    TpuAotManifest& manifest, std::optional<bool>& explicit_spmd_deviceless) {
  if (buckets_arr.empty()) {
    return InvalidManifest(
        "field 'buckets' must be a non-empty array when present");
  }
  TT_RETURN_IF_ERROR(ValidateNoTopLevelBucketFields(root));

  manifest.has_shape_buckets = true;
  absl::flat_hash_set<Dimensions> seen_signatures;
  manifest.buckets.reserve(buckets_arr.size());
  for (size_t i = 0; i < buckets_arr.size(); ++i) {
    const llvm::json::Object* bucket_obj = buckets_arr[i].getAsObject();
    if (bucket_obj == nullptr) {
      return InvalidManifest("entries in 'buckets' must be objects");
    }
    TT_ASSIGN_OR_RETURN(
        ParsedShapeBucketSpec parsed_bucket,
        ParseShapeBucketSpec(
            *bucket_obj, manifest.constants.size(), manifest.weights_blob_file,
            manifest.compatibility.num_devices, manifest.compat_policy));
    TT_RETURN_IF_ERROR(RecordExplicitSpmdDeviceless(
        parsed_bucket.bucket.spmd, parsed_bucket.has_explicit_spmd_deviceless,
        explicit_spmd_deviceless));
    ShapeBucketSpec bucket = std::move(parsed_bucket.bucket);
    if (bucket.user_inputs.empty()) {
      return InvalidManifest(
          "multi-bucket manifest requires every bucket to have at least 1 "
          "user_input");
    }
    if (i > 0) {
      TT_RETURN_IF_ERROR(
          ValidateBucketMatchesFirst(i, manifest.buckets[0], bucket));
    }
    if (!seen_signatures.insert(EncodeInputShapeSignature(bucket.user_inputs))
             .second) {
      return InvalidManifest(
          "duplicate input shape signature in manifest 'buckets'");
    }
    manifest.buckets.push_back(std::move(bucket));
  }
  return absl::OkStatus();
}

}  // namespace

void AppendShapeToSignature(absl::Span<const int64_t> shape,
                            Dimensions& signature) {
  signature.push_back(static_cast<int64_t>(shape.size()));
  signature.insert(signature.end(), shape.begin(), shape.end());
}

Dimensions EncodeInputShapeSignature(
    absl::Span<const UserInputSpec> user_inputs) {
  Dimensions signature;
  for (const UserInputSpec& spec : user_inputs) {
    AppendShapeToSignature(spec.shape, signature);
  }
  return signature;
}

std::string FormatUnsupportedShapeBucketError(
    absl::Span<const absl::Span<const int64_t>> actual_shapes,
    absl::Span<const ShapeBucketSpec> buckets) {
  constexpr size_t kMaxBucketsInError = 8;
  const size_t limit = std::min<size_t>(buckets.size(), kMaxBucketsInError);
  auto format_shape = [](std::string* out, absl::Span<const int64_t> shape) {
    absl::StrAppend(out, "[", absl::StrJoin(shape, ", "), "]");
  };
  return absl::StrCat(
      "no compiled shape bucket matches input shapes [",
      absl::StrJoin(actual_shapes, ", ", format_shape),
      "]; supported buckets: ",
      absl::StrJoin(
          buckets.subspan(0, limit), ", ",
          [&format_shape](std::string* out, const ShapeBucketSpec& bucket) {
            absl::StrAppend(
                out, "[",
                absl::StrJoin(
                    bucket.user_inputs, ", ",
                    [&format_shape](std::string* s, const UserInputSpec& u) {
                      format_shape(s, u.shape);
                    }),
                "]");
          }),
      buckets.size() > limit
          ? absl::StrCat(" (showing ", limit, " of ", buckets.size(), ")")
          : "");
}

absl::Status ValidateRelativeArtifactPath(const std::string_view rel_path) {
  if (absl::StrContains(rel_path, '\0')) {
    return InvalidManifest("artifact path must not contain NUL bytes");
  }
  if (absl::StrContains(rel_path, '\\')) {
    return InvalidManifest("artifact path must not contain backslashes");
  }
  if (rel_path.empty() || tsl::io::IsAbsolutePath(rel_path)) {
    return InvalidManifest(
        absl::StrCat("expected relative artifact path, got '", rel_path, "'"));
  }
  const std::string norm = tsl::io::CleanPath(rel_path);
  if (norm.empty() || norm == "." || norm == ".." ||
      tsl::io::IsAbsolutePath(norm) || absl::StartsWith(norm, "../")) {
    return InvalidManifest(absl::StrCat(
        "artifact path escapes package directory: '", rel_path, "'"));
  }
  return absl::OkStatus();
}

absl::StatusOr<at::ScalarType> ParseScalarTypeName(std::string_view name) {
  static const absl::NoDestructor<
      absl::flat_hash_map<std::string_view, at::ScalarType>>
      kScalarTypeMap({
          {"bool", at::ScalarType::Bool},
          {"int8", at::ScalarType::Char},
          {"int16", at::ScalarType::Short},
          {"int32", at::ScalarType::Int},
          {"int64", at::ScalarType::Long},
          {"uint8", at::ScalarType::Byte},
          {"uint16", at::ScalarType::UInt16},
          {"uint32", at::ScalarType::UInt32},
          {"uint64", at::ScalarType::UInt64},
          {"float16", at::ScalarType::Half},
          {"bfloat16", at::ScalarType::BFloat16},
          {"float32", at::ScalarType::Float},
          {"float64", at::ScalarType::Double},
          {"complex64", at::ScalarType::ComplexFloat},
          {"complex128", at::ScalarType::ComplexDouble},
          {"float8_e4m3fn", at::ScalarType::Float8_e4m3fn},
          {"float8_e5m2", at::ScalarType::Float8_e5m2},
          {"float8_e4m3fnuz", at::ScalarType::Float8_e4m3fnuz},
          {"float8_e5m2fnuz", at::ScalarType::Float8_e5m2fnuz},
          {"float8_e8m0fnu", at::ScalarType::Float8_e8m0fnu},
          {"float4_e2m1fn_x2", at::ScalarType::Float4_e2m1fn_x2},
      });

  const auto it = kScalarTypeMap->find(name);
  if (it == kScalarTypeMap->end()) {
    return InvalidManifest("unsupported dtype in manifest");
  }
  return it->second;
}

absl::StatusOr<uint64_t> ComputeExpectedTensorBytes(
    const at::ScalarType dtype, const absl::Span<const int64_t> shape) {
  if (dtype == at::ScalarType::Float4_e2m1fn_x2) {
    if (shape.empty()) {
      return InvalidManifest(
          "expected float4_e2m1fn_x2 tensor to be >= 1D, got 0D");
    }
    if (shape.back() > std::numeric_limits<int64_t>::max() / 2) {
      return InvalidManifest(
          "float4_e2m1fn_x2 last dimension overflows unpacked physical shape");
    }
  }
  uint64_t numel = 1;
  bool has_zero = false;
  for (const int64_t dim : shape) {
    if (dim < 0) {
      return InvalidManifest(
          absl::StrCat("expected shape dimension to be >= 0, got ", dim));
    }
    if (dim == 0) {
      has_zero = true;
      continue;
    }
    const uint64_t udim = static_cast<uint64_t>(dim);
    if (numel > std::numeric_limits<uint64_t>::max() / udim) {
      return InvalidManifest("tensor shape overflows byte size computation");
    }
    numel *= udim;
  }
  if (has_zero) {
    return uint64_t{0};
  }
  const size_t elem_size = c10::elementSize(dtype);
  if (elem_size == 0) {
    return InvalidManifest("unsupported scalar type with zero element size");
  }
  const uint64_t uelem_size = static_cast<uint64_t>(elem_size);
  if (numel > std::numeric_limits<uint64_t>::max() / uelem_size) {
    return InvalidManifest("tensor byte size overflows uint64");
  }
  return numel * uelem_size;
}

absl::StatusOr<int64_t> ComputeMinimumRequiredStorageElements(
    const UserOutputSpec& spec) {
  for (const int64_t dim : spec.shape) {
    if (dim == 0) {
      return spec.storage_offset;
    }
  }
  int64_t max_index = spec.storage_offset;
  for (size_t i = 0; i < spec.shape.size(); ++i) {
    if (spec.shape[i] > 1) {
      TT_ASSIGN_OR_RETURN(const int64_t dim_extent,
                          SafeMultiply(spec.shape[i] - 1, spec.stride[i]),
                          _.SetPrepend()
                              << "user_outputs strided view extent: ");
      TT_ASSIGN_OR_RETURN(max_index, SafeAdd(max_index, dim_extent),
                          _.SetPrepend()
                              << "user_outputs strided view extent: ");
    }
  }
  TT_ASSIGN_OR_RETURN(const int64_t min_numel, SafeAdd(max_index, int64_t{1}),
                      _.SetPrepend() << "user_outputs strided view extent: ");
  return min_numel;
}

absl::StatusOr<TpuAotManifest> ParseTpuAotManifest(std::string_view json_text) {
  llvm::Expected<llvm::json::Value> parsed =
      llvm::json::parse(llvm::StringRef(json_text.data(), json_text.size()));
  if (!parsed) {
    const std::string parse_error = llvm::toString(parsed.takeError());
    ABSL_VLOG(1) << "JSON parse error in tpu_manifest.json: " << parse_error;
    return InvalidManifest("invalid JSON syntax in tpu_manifest.json");
  }

  const llvm::json::Object* root = parsed->getAsObject();
  if (root == nullptr) {
    return InvalidManifest("tpu_manifest.json root must be an object");
  }

  TpuAotManifest manifest;
  TT_ASSIGN_OR_RETURN(
      const int64_t schema_version,
      GetInt64Field(*root, "schema_version", FieldRequirement::kRequired));
  if (schema_version != kManifestSchemaVersion) {
    return InvalidManifest(
        absl::StrCat("expected tpu_manifest.json schema_version ",
                     kManifestSchemaVersion, ", got ", schema_version));
  }
  manifest.schema_version = static_cast<int>(schema_version);

  TT_ASSIGN_OR_RETURN(
      manifest.model_name,
      GetStringField(*root, "model_name", FieldRequirement::kRequired));
  TT_ASSIGN_OR_RETURN(
      const std::string policy_str,
      GetStringField(*root, "compat_policy", FieldRequirement::kOptional,
                     "fail_closed"));
  TT_ASSIGN_OR_RETURN(manifest.compat_policy, ParseCompatPolicy(policy_str));
  TT_RETURN_IF_ERROR(ParseWeightsBlobSpec(*root, manifest));

  TT_ASSIGN_OR_RETURN(const llvm::json::Object* compat_obj,
                      GetRequiredObject(*root, "compatibility"));
  TT_ASSIGN_OR_RETURN(manifest.compatibility, ParseCompatibility(*compat_obj));

  TT_ASSIGN_OR_RETURN(
      manifest.in_spec,
      GetStringField(*root, "in_spec", FieldRequirement::kRequired));
  TT_ASSIGN_OR_RETURN(
      manifest.out_spec,
      GetStringField(*root, "out_spec", FieldRequirement::kRequired));

  TT_RETURN_IF_ERROR(
      ParseConstants(*root, manifest.weights_blob_size, manifest.constants));
  std::optional<bool> explicit_spmd_deviceless;
  TT_ASSIGN_OR_RETURN(const llvm::json::Array* buckets_arr,
                      GetOptionalArray(*root, "buckets"));
  if (buckets_arr != nullptr) {
    TT_RETURN_IF_ERROR(ParseMultiBucketManifest(*root, *buckets_arr, manifest,
                                                explicit_spmd_deviceless));
  } else {
    TT_ASSIGN_OR_RETURN(ParsedShapeBucketSpec single_bucket,
                        ParseShapeBucketSpec(*root, manifest.constants.size(),
                                             manifest.weights_blob_file,
                                             manifest.compatibility.num_devices,
                                             manifest.compat_policy));
    TT_RETURN_IF_ERROR(RecordExplicitSpmdDeviceless(
        single_bucket.bucket.spmd, single_bucket.has_explicit_spmd_deviceless,
        explicit_spmd_deviceless));
    manifest.buckets.push_back(std::move(single_bucket.bucket));
  }

  TT_RETURN_IF_ERROR(
      ResolveDevicelessSetting(*root, explicit_spmd_deviceless, manifest));
  return manifest;
}

absl::StatusOr<TpuAotManifest> LoadTpuAotManifestFromFile(
    const std::string_view path) {
  std::string content;
  const absl::Status status =
      tsl::ReadFileToString(tsl::Env::Default(), std::string(path), &content);
  if (!status.ok()) {
    return TT_ERROR(error::kNotFound).SetIsUserMessage()
           << "failed to open tpu_manifest.json at '" << path << "'";
  }
  return ParseTpuAotManifest(content);
}

}  // namespace torch_tpu::aot
