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

#include "csrc/aot/runner.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/Generator.h"
#include "ATen/core/TensorBody.h"
#include "ATen/core/ivalue_inl.h"
#include "ATen/ops/clone.h"
#include "ATen/ops/empty.h"
#include "ATen/ops/neg.h"
#include "absl/algorithm/container.h"
#include "absl/base/no_destructor.h"
#include "absl/base/nullability.h"
#include "absl/base/thread_annotations.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_replace.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "c10/core/Device.h"
#include "c10/core/DeviceGuard.h"
#include "c10/core/GradMode.h"
#include "c10/core/ScalarType.h"
#include "c10/core/TensorOptions.h"
#include "c10/util/ArrayRef.h"
#include "c10/util/Exception.h"
#include "c10/util/intrusive_ptr.h"
#include "csrc/aot/compatibility.h"
#include "csrc/aot/manifest.h"
#include "csrc/aot/output_reconstructor.h"
#include "csrc/common/compilation.h"
#include "csrc/common/compilation_spec.h"
#include "csrc/common/device_type.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/env_vars.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/macro_utils.h"
#include "csrc/common/status_builder.h"
#include "csrc/common/to_string.h"
#include "csrc/common/tpu_subslice_utils.h"
#include "csrc/common/utils.h"
#include "csrc/distributed/process_group_tpu.h"
#include "csrc/distributed/types.h"
#include "csrc/eager/device_assignment.h"
#include "csrc/eager/device_assignment_pipeline.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/device_gen_impl.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/internal/compile/compiled_mode.h"
#include "csrc/ops/op_names.h"
#include "csrc/pjrt/pjrt_state.h"
#include "csrc/pjrt/pjrt_transfer.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "torch/csrc/distributed/c10d/Backend.hpp"
#include "torch/csrc/distributed/c10d/GroupRegistry.hpp"
#include "torch/csrc/distributed/c10d/ProcessGroup.hpp"
#include "torch/csrc/inductor/aoti_runner/model_container_runner.h"
#include "torch/csrc/inductor/aoti_runtime/interface.h"
#include "torch/csrc/inductor/aoti_runtime/utils.h"
#include "torch/csrc/inductor/aoti_torch/c/macros.h"
#include "torch/csrc/inductor/aoti_torch/tensor_converter.h"
#include "torch/headeronly/core/MemoryFormat.h"
#include "torch/headeronly/core/ScalarType.h"
#include "tsl/platform/path.h"
#include "xla/pjrt/pjrt_abi_version.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_device_dimensions.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/shape.h"
#include "xla/tsl/platform/env.h"
#include "xla/xla_data.pb.h"

namespace torch_tpu::aot {
#if TT_TORCH_VERSION_GE(2, 12)
namespace {

std::string& LastAotiError() {
  thread_local  // CPP_THREAD_LOCAL_OK=per-C++-thread AOTI C callback error
                // slot.
      std::string last_error;
  return last_error;
}

AOTIRuntimeError ReturnAotiError(const absl::Status& status) {
  if (status.ok()) {
    return AOTI_RUNTIME_SUCCESS;
  }
  if (!internal::IsUserMessage(status)) {
    MaybeCheckErrorMessageFormatOrDie(status.message(), __FILE__, __LINE__,
                                      __func__);
  }
  LastAotiError() = internal::GetMessageWithCppErrorTrace(status);
  return AOTI_RUNTIME_FAILURE;
}

AOTIRuntimeError CallbackArgError(const std::string_view message) {
  return ReturnAotiError(
      TT_ERROR(  // ERROR_COV_INFEASIBLE=Defensive C-ABI callback guard.
          error::kInvalidArgument)
      << message);
}

absl::StatusOr<std::string> ReadBinaryFile(const std::string_view path) {
  std::string contents;
  const absl::Status status =
      tsl::ReadFileToString(tsl::Env::Default(), std::string(path), &contents);
  if (!status.ok()) {
    return TT_ERROR(error::kNotFound).SetIsUserMessage()
           << "failed to open artifact file '" << path << "'";
  }
  return contents;
}

void CollectBlobFilesRecursive(const std::string_view dir,
                               std::vector<std::string>& out_blobs) {
  tsl::Env* const env = tsl::Env::Default();
  std::vector<std::string> children;
  if (!env->GetChildren(std::string(dir), &children).ok()) {
    return;
  }
  for (const std::string& child : children) {
    const std::string full_path =
        tsl::io::CleanPath(tsl::io::JoinPath(dir, child));
    if (env->IsDirectory(full_path).ok()) {
      CollectBlobFilesRecursive(full_path, out_blobs);
    } else if (tsl::io::Extension(full_path) == "blob") {
      out_blobs.push_back(full_path);
    }
  }
}

absl::Status ValidateWeightsBlobFiles(const std::string_view base_dir,
                                      const TpuAotManifest& manifest) {
  const std::string clean_base = tsl::io::CleanPath(base_dir);
  std::vector<std::string> found_blobs;
  CollectBlobFilesRecursive(clean_base, found_blobs);

  // PyTorch's AOTIModelPackageLoader also scans `<pkg>/data/constants` when
  // loading an unpacked directory under `<pkg>/data/aotinductor/<model_name>`.
  const std::string_view parent_dir = tsl::io::Dirname(clean_base);
  if (tsl::io::Basename(parent_dir) == "aotinductor") {
    const std::string sibling_constants_dir = tsl::io::CleanPath(
        tsl::io::JoinPath(tsl::io::Dirname(parent_dir), "constants"));
    if (tsl::Env::Default()->IsDirectory(sibling_constants_dir).ok()) {
      CollectBlobFilesRecursive(sibling_constants_dir, found_blobs);
    }
  }

  if (manifest.weights_blob_file.empty()) {
    if (!found_blobs.empty()) {
      return TT_ERROR(error::kFailedPrecondition)
             << "unexpected weights blob file in package when manifest "
                "weights_blob_file is empty";
    }
    return absl::OkStatus();
  }

  if (found_blobs.size() > 1) {
    return TT_ERROR(error::kFailedPrecondition)
           << "expected at most 1 weights blob file in package, got "
           << found_blobs.size();
  }

  const std::string expected_blob_path = tsl::io::CleanPath(
      tsl::io::JoinPath(clean_base, manifest.weights_blob_file));
  uint64_t actual_size = 0;
  if (!tsl::Env::Default()
           ->GetFileSize(expected_blob_path, &actual_size)
           .ok()) {
    return TT_ERROR(error::kNotFound).SetIsUserMessage()
           << "weights blob file '" << expected_blob_path
           << "' not found or unreadable";
  }
  if (actual_size < manifest.weights_blob_size) {
    return TT_ERROR(error::kFailedPrecondition).SetIsUserMessage()
           << "expected weights blob file '" << manifest.weights_blob_file
           << "' to have at least " << manifest.weights_blob_size
           << " bytes, got " << actual_size;
  }
  return absl::OkStatus();
}

std::string_view DescribeXlaPrimitiveType(const xla::PrimitiveType xla_type) {
  const absl::StatusOr<mlir::ElementType> elem_type =
      ConvertTo<mlir::ElementType>(xla_type);
  if (!elem_type.ok()) {
    return "unknown";
  }
  return ToString(ConvertTo<at::ScalarType>(*elem_type));
}

absl::Status ValidateXlaShapeMatchesSpec(
    const xla::Shape& actual, const at::ScalarType expected_dtype,
    const absl::Span<const int64_t> expected_shape,
    const std::string_view label) {
  TT_ASSIGN_OR_RETURN(const mlir::ElementType elem_type,
                      ConvertTo<mlir::ElementType>(expected_dtype));
  const xla::PrimitiveType expected_xla_type =
      ConvertTo<xla::PrimitiveType>(elem_type);
  if (actual.element_type() != expected_xla_type) {
    return TT_ERROR(error::kInvalidArgument).SetIsUserMessage()
           << "expected executable dtype " << ToString(expected_dtype)
           << " for " << label << ", got "
           << DescribeXlaPrimitiveType(actual.element_type());
  }
  Dimensions expected_dims = CopyIntVector(expected_shape);
  if (elem_type == mlir::ElementType::F4E2M1FN) {
    expected_dims.back() *= 2;
  }
  const Dimensions actual_dims = CopyIntVector(actual.dimensions());
  if (actual_dims != expected_dims) {
    return TT_ERROR(error::kInvalidArgument).SetIsUserMessage()
           << "expected executable shape " << ToString(expected_dims) << " for "
           << label << ", got " << ToString(actual_dims);
  }
  return absl::OkStatus();
}

absl::Status ValidateExecutableInputs(
    const LoadedExecutableWithMetadata& executable,
    const ShapeBucketSpec& bucket, absl::Span<const ConstantSpec> constants) {
  if (!executable.has_parameter_device_shapes()) {
    return absl::OkStatus();
  }
  const absl::Span<const xla::Shape> param_shapes =
      executable.parameter_device_shapes();
  const size_t expected_param_count =
      bucket.pjrt_inputs.size() +
      (bucket.updates_default_generator_state ? 1 : 0);
  if (param_shapes.size() != expected_param_count) {
    return TT_ERROR(error::kInvalidArgument)
           << "expected " << expected_param_count << " executable inputs, got "
           << param_shapes.size();
  }
  for (size_t i = 0; i < bucket.pjrt_inputs.size(); ++i) {
    const PjrtInputBinding& binding = bucket.pjrt_inputs[i];
    if (binding.kind == PjrtInputKind::kConstant) {
      const ConstantSpec& spec = constants[binding.index];
      TT_RETURN_IF_ERROR(ValidateXlaShapeMatchesSpec(
          param_shapes[i], spec.dtype, spec.shape,
          absl::StrCat("constant '", spec.original_fqn, "'")));
    } else {
      const UserInputSpec& spec = bucket.user_inputs[binding.index];
      TT_RETURN_IF_ERROR(
          ValidateXlaShapeMatchesSpec(param_shapes[i], spec.dtype, spec.shape,
                                      absl::StrCat("input ", binding.index)));
    }
  }
  if (bucket.updates_default_generator_state) {
    constexpr int64_t kRngShape[1] = {2};
    TT_RETURN_IF_ERROR(
        ValidateXlaShapeMatchesSpec(param_shapes.back(), at::ScalarType::UInt64,
                                    kRngShape, "rng state input"));
  }
  return absl::OkStatus();
}

absl::Status ValidateMlirOutputViewSpec(const xla::Shape& base_shape,
                                        const UserOutputSpec& spec) {
  TT_ASSIGN_OR_RETURN(const mlir::ElementType elem_type,
                      ConvertTo<mlir::ElementType>(spec.dtype));
  const xla::PrimitiveType expected_xla_type =
      ConvertTo<xla::PrimitiveType>(elem_type);
  if (base_shape.element_type() != expected_xla_type) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Validated against compiled
                      // executable.
               error::kInvalidArgument)
               .SetIsUserMessage()
           << "expected executable dtype " << ToString(spec.dtype)
           << " for output view " << spec.mlir_output_idx << ", got "
           << DescribeXlaPrimitiveType(base_shape.element_type());
  }
  Dimensions logical_dims = CopyIntVector(base_shape.dimensions());
  if (elem_type == mlir::ElementType::F4E2M1FN && !logical_dims.empty()) {
    logical_dims.back() /= 2;
  }
  TT_ASSIGN_OR_RETURN(const uint64_t base_bytes,
                      ComputeExpectedTensorBytes(spec.dtype, logical_dims));
  const uint64_t base_numel =
      base_bytes / static_cast<uint64_t>(c10::elementSize(spec.dtype));
  TT_ASSIGN_OR_RETURN(const int64_t required_elems,
                      ComputeMinimumRequiredStorageElements(spec));
  if (static_cast<uint64_t>(required_elems) > base_numel) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Validated against compiled
                      // executable.
               error::kInvalidArgument)
           << "output view on mlir_output_idx " << spec.mlir_output_idx
           << " requires " << required_elems
           << " elements, exceeding executable output size " << base_numel;
  }
  return absl::OkStatus();
}

absl::Status ValidateOutputSpecsAgainstShapes(
    absl::Span<const xla::Shape> output_shapes, const ShapeBucketSpec& bucket,
    absl::Span<const ConstantSpec> constants) {
  for (const UserOutputSpec& spec : bucket.user_outputs) {
    if (spec.source == UserOutputSource::kUserInputView) {
      continue;
    }
    if (spec.source == UserOutputSource::kMlirOutputView) {
      TT_RETURN_IF_ERROR(ValidateMlirOutputViewSpec(
          output_shapes[spec.mlir_output_idx], spec));
      continue;
    }
    TT_RETURN_IF_ERROR(ValidateXlaShapeMatchesSpec(
        output_shapes[spec.mlir_output_idx], spec.dtype, spec.shape,
        absl::StrCat("output ", spec.mlir_output_idx)));
  }
  for (const BufferMutationSpec& mut : bucket.buffer_mutations) {
    const ConstantSpec& spec = constants[mut.constant_idx];
    TT_RETURN_IF_ERROR(ValidateXlaShapeMatchesSpec(
        output_shapes[mut.mlir_output_idx], spec.dtype, spec.shape,
        absl::StrCat("buffer mutation '", spec.original_fqn, "'")));
  }
  for (const UserInputMutationSpec& mut : bucket.user_input_mutations) {
    const UserInputSpec& spec = bucket.user_inputs[mut.user_input_idx];
    TT_RETURN_IF_ERROR(ValidateXlaShapeMatchesSpec(
        output_shapes[mut.mlir_output_idx], spec.dtype, spec.shape,
        absl::StrCat("user input mutation ", mut.user_input_idx)));
  }
  return absl::OkStatus();
}

absl::Status ValidateExecutableOutputs(
    const LoadedExecutableWithMetadata& executable,
    const ShapeBucketSpec& bucket, absl::Span<const ConstantSpec> constants) {
  const absl::Span<const xla::Shape> output_shapes = executable.output_shapes();
  const size_t expected_output_count =
      bucket.mlir_output_count +
      (bucket.updates_default_generator_state ? 1 : 0);
  if (output_shapes.size() != expected_output_count) {
    return TT_ERROR(error::kInvalidArgument)
           << "expected " << expected_output_count
           << " executable outputs, got " << output_shapes.size();
  }
  TT_RETURN_IF_ERROR(
      ValidateOutputSpecsAgainstShapes(output_shapes, bucket, constants));
  if (bucket.updates_default_generator_state) {
    constexpr int64_t kRngShape[1] = {2};
    TT_RETURN_IF_ERROR(ValidateXlaShapeMatchesSpec(
        output_shapes.back(), at::ScalarType::UInt64, kRngShape,
        "rng state output"));
  }
  return absl::OkStatus();
}

absl::Status ValidateTensorDtype(const at::Tensor& tensor,
                                 const at::ScalarType expected_dtype,
                                 const std::string_view label) {
  if (!tensor.defined()) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Python always supplies defined
                      // tensors.
               error::kInvalidArgument)
               .SetIsUserMessage()
           << "tensor for " << label << " must be defined";
  }
  if (tensor.scalar_type() != expected_dtype) {
    return TT_ERROR(error::kInvalidArgument).SetIsUserMessage()
           << "expected dtype " << ToString(expected_dtype) << " for " << label
           << ", got " << ToString(tensor.scalar_type());
  }
  return absl::OkStatus();
}

absl::Status ValidateTensorMatchesSpec(const at::Tensor& tensor,
                                       at::ScalarType expected_dtype,
                                       const Dimensions& expected_shape,
                                       std::string_view label) {
  TT_RETURN_IF_ERROR(ValidateTensorDtype(tensor, expected_dtype, label));
  const at::IntArrayRef expected_sizes(expected_shape.data(),
                                       expected_shape.size());
  if (tensor.sizes() != expected_sizes) {
    return TT_ERROR(error::kInvalidArgument).SetIsUserMessage()
           << "expected shape " << ToString(expected_shape) << " for " << label
           << ", got " << ToString(tensor.sizes());
  }
  return absl::OkStatus();
}

struct PendingH2dUpload {
  at::Tensor tensor;  // UNINITIALIZED_TENSOR_OK
  std::optional<DeviceBufferRef> pending_buffer;
};

absl::StatusOr<PendingH2dUpload> StartUploadCpuBytesToTpu(
    const uint8_t* data_ptr, const uint64_t nbytes, const at::ScalarType dtype,
    const Dimensions& shape, const c10::DeviceIndex device_index) {
  TT_ASSIGN_OR_RETURN(const uint64_t expected_bytes,
                      ComputeExpectedTensorBytes(dtype, shape));
  if (nbytes != expected_bytes) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Validated on manifest parse and
                      // constant upload.
               error::kInvalidArgument)
           << "expected " << expected_bytes << " bytes for constant of dtype "
           << ToString(dtype) << " and shape " << ToString(shape) << ", got "
           << nbytes;
  }
  if (nbytes > 0 && data_ptr == nullptr) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Callers ensure non-null data_ptr
                      // for non-empty buffers.
               error::kInvalidArgument)
           << "data_ptr must not be null for non-empty constant buffer";
  }

  c10::DeviceGuard guard(c10::Device(GetPrivateUse1DeviceType(), device_index));
  if (nbytes == 0) {
    return PendingH2dUpload{
        .tensor = at::empty(at::IntArrayRef(shape.data(), shape.size()),
                            at::TensorOptions().dtype(dtype).device(c10::Device(
                                GetPrivateUse1DeviceType(), device_index))),
        .pending_buffer = std::nullopt,
    };
  }

  TT_ASSIGN_OR_RETURN(const mlir::ElementType elem_type,
                      ConvertTo<mlir::ElementType>(dtype));
  Dimensions physical_dims = shape;
  if (elem_type == mlir::ElementType::F4E2M1FN) {
    physical_dims.back() *= 2;
  }
  HostToDeviceTransfer transfer = HostToDeviceTransfer::FromTensorWithLayout(
      data_ptr, data_ptr, elem_type, physical_dims, std::nullopt);

  TT_ASSIGN_OR_RETURN(DeviceBufferRef buffer_ref, transfer.Run());
  DeviceBufferRef sync_ref = buffer_ref;
  return PendingH2dUpload{
      .tensor = MakeTensor(std::move(buffer_ref), device_index),
      .pending_buffer = std::move(sync_ref),
  };
}

absl::StatusOr<at::Tensor> UploadCpuTensorToTpu(
    const at::Tensor& cpu_tensor, const c10::DeviceIndex device_index) {
  at::Tensor contiguous = cpu_tensor.resolve_conj().resolve_neg();
  if (!contiguous.is_contiguous() || contiguous.storage_offset() != 0) {
    contiguous = at::clone(contiguous, at::MemoryFormat::Contiguous);
  }
  const Dimensions shape = CopyIntVector(contiguous.sizes());
  const auto* bytes_ptr = static_cast<const uint8_t*>(contiguous.data_ptr());
  TT_ASSIGN_OR_RETURN(PendingH2dUpload upload,
                      StartUploadCpuBytesToTpu(
                          bytes_ptr, static_cast<uint64_t>(contiguous.nbytes()),
                          contiguous.scalar_type(), shape, device_index));
  if (upload.pending_buffer.has_value()) {
    TT_RETURN_IF_ERROR(upload.pending_buffer->Synchronize());
  }
  return std::move(upload.tensor);
}

at::Tensor ResolveLazyConjAndNegOnTpu(const at::Tensor& tensor) {
  const bool needs_neg = tensor.is_neg();
  at::Tensor resolved = tensor;
  if (needs_neg) {
    // TorchTPU's `copy_()` / `GetBuffer()` does not materialize PyTorch's lazy
    // `is_neg()` bit (so `resolve_neg()` / `clone()` would silently copy the
    // un-negated storage). Clear the neg bit on a shallow alias without
    // mutating the caller's handle, resolve any conjugation, and materialize
    // negation via `at::neg`.
    resolved = resolved.alias();
    resolved._set_neg(false);
  }
  if (resolved.is_conj()) {
    resolved = resolved.resolve_conj();
  }
  if (needs_neg) {
    resolved = at::neg(resolved);
  }
  return resolved;
}

at::Tensor MakeEmptyConstantTensor(const ConstantSpec& spec,
                                   const c10::DeviceIndex device_index) {
  c10::DeviceGuard guard(c10::Device(GetPrivateUse1DeviceType(), device_index));
  return at::empty(
      at::IntArrayRef(spec.shape.data(), spec.shape.size()),
      at::TensorOptions()
          .dtype(spec.dtype)
          .device(c10::Device(GetPrivateUse1DeviceType(), device_index)));
}

bool AreAllConstantsDefined(absl::Span<const at::Tensor> constants) {
  return absl::c_all_of(constants,
                        [](const at::Tensor& t) { return t.defined(); });
}

bool IsZeroElementConstant(const ConstantSpec& spec) {
  return absl::c_any_of(spec.shape, [](int64_t dim) { return dim == 0; });
}

bool IsOptionalInFullUpdate(const ConstantSpec& spec) {
  return spec.kind == ConstantKind::kBuffer ||
         spec.kind == ConstantKind::kConstantTensor ||
         (spec.kind == ConstantKind::kParameter && IsZeroElementConstant(spec));
}

struct ResolvedSpmdContext {
  std::vector<int64_t> live_device_assignment;  // INT_VEC_OK
  // Inverse mapping from live world rank -> compiled shard rank when
  // recompiling a sub-mesh package on a different live world size.
  absl::flat_hash_map<int64_t, int64_t> local_to_compiled_rank;
};

bool MatchesSubgroupPartition(const DeviceGroupList& live_subgroups,
                              absl::Span<const Dimensions> expected_subgroups) {
  if (live_subgroups.size() != expected_subgroups.size()) {
    return false;
  }
  for (const Dimensions& expected : expected_subgroups) {
    const bool found = absl::c_any_of(
        live_subgroups, [&expected](const DeviceGroup& live_group) {
          return absl::c_equal(live_group, expected);
        });
    if (!found) {
      return false;
    }
  }
  return true;
}

bool MatchesComponentPartitionReplicaGroups(
    const DeviceGroupList& live_subgroups,
    absl::Span<const Dimensions> expected_replica_groups,
    const absl::flat_hash_map<int64_t, int64_t>& rank_to_partition) {
  std::vector<Dimensions> live_part_groups;
  for (const DeviceGroup& live_group : live_subgroups) {
    if (live_group.empty()) {
      continue;
    }
    if (!rank_to_partition.contains(live_group[0])) {
      continue;
    }
    Dimensions part_group;
    part_group.reserve(live_group.size());
    for (const int64_t r : live_group) {
      const auto it = rank_to_partition.find(r);
      if (it == rank_to_partition.end()) {
        return false;
      }
      part_group.push_back(it->second);
    }
    live_part_groups.push_back(std::move(part_group));
  }
  if (live_part_groups.size() != expected_replica_groups.size()) {
    return false;
  }
  for (const Dimensions& expected : expected_replica_groups) {
    const bool found = absl::c_any_of(
        live_part_groups, [&expected](const Dimensions& live_part_group) {
          return absl::c_equal(live_part_group, expected);
        });
    if (!found) {
      return false;
    }
  }
  return true;
}

absl::flat_hash_map<int64_t, int64_t> BuildCompiledToLocalRankMap(
    const Dimensions& ref_component) {
  Dimensions sorted_ref = ref_component;
  absl::c_sort(sorted_ref);
  absl::flat_hash_map<int64_t, int64_t> compiled_to_local;
  compiled_to_local.reserve(sorted_ref.size());
  for (size_t i = 0; i < sorted_ref.size(); ++i) {
    compiled_to_local.emplace(sorted_ref[i], static_cast<int64_t>(i));
  }
  return compiled_to_local;
}

std::vector<Dimensions> RestrictAndNormalizeSubgroups(
    absl::Span<const Dimensions> compiled_subgroups,
    const absl::flat_hash_map<int64_t, int64_t>& compiled_to_local) {
  std::vector<Dimensions> normalized;
  for (const Dimensions& subgroup : compiled_subgroups) {
    if (subgroup.empty() || !compiled_to_local.contains(subgroup[0])) {
      continue;
    }
    Dimensions local_group;
    local_group.reserve(subgroup.size());
    bool all_in_component = true;
    for (const int64_t r : subgroup) {
      const auto it = compiled_to_local.find(r);
      if (it == compiled_to_local.end()) {
        all_in_component = false;
        break;
      }
      local_group.push_back(it->second);
    }
    if (all_in_component) {
      normalized.push_back(std::move(local_group));
    }
  }
  return normalized;
}

absl::StatusOr<const ProcessGroupTpu::LiveProcessGroupSnapshot* absl_nullable>
MatchCrossSliceSnapshot(
    const ProcessGroupSpec& spec,
    absl::Span<const ProcessGroupTpu::LiveProcessGroupSnapshot> snapshots,
    const absl::flat_hash_map<int64_t, int64_t>& compiled_to_local,
    absl::flat_hash_set<const ProcessGroupTpu::LiveProcessGroupSnapshot*>&
        used_snapshots) {
  if (!compiled_to_local.empty()) {
    const std::vector<Dimensions> expected_local_subgroups =
        RestrictAndNormalizeSubgroups(spec.subgroups, compiled_to_local);
    for (const ProcessGroupTpu::LiveProcessGroupSnapshot& snap : snapshots) {
      if (!used_snapshots.contains(&snap) &&
          MatchesSubgroupPartition(snap.subgroup_member_world_ranks,
                                   expected_local_subgroups)) {
        used_snapshots.insert(&snap);
        return &snap;
      }
    }
    return nullptr;
  }

  if (spec.partition_replica_groups.empty()) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Covered by runner_spmd_tpu_test.
               error::kFailedPrecondition)
               .SetIsUserMessage()
           << "cannot relax cross-slice sub-mesh matching for group '"
           << spec.group_name
           << "' without explicit component_partition_world_ranks or "
              "partition_replica_groups";
  }

  std::vector<const ProcessGroupTpu::LiveProcessGroupSnapshot*> candidates;
  for (const ProcessGroupTpu::LiveProcessGroupSnapshot& snap : snapshots) {
    if (!used_snapshots.contains(&snap) &&
        static_cast<int64_t>(snap.member_world_ranks.size()) ==
            spec.group_size) {
      candidates.push_back(&snap);
    }
  }
  if (candidates.empty()) {
    return nullptr;
  }
  if (candidates.size() > 1) {
    return TT_ERROR(error::kFailedPrecondition).SetIsUserMessage()
           << "ambiguous cross-slice sub-mesh match for group '"
           << spec.group_name << "' (size " << spec.group_size << "): found "
           << candidates.size() << " live TPU process groups of matching size";
  }
  used_snapshots.insert(candidates[0]);
  return candidates[0];
}

absl::StatusOr<const ProcessGroupTpu::LiveProcessGroupSnapshot* absl_nullable>
MatchSameSliceSnapshot(
    const SpmdSpec& spmd, const ProcessGroupSpec& spec,
    absl::Span<const ProcessGroupTpu::LiveProcessGroupSnapshot> snapshots,
    bool& used_size_fallback) {
  for (const ProcessGroupTpu::LiveProcessGroupSnapshot& snap : snapshots) {
    if (MatchesSubgroupPartition(snap.subgroup_member_world_ranks,
                                 spec.subgroups)) {
      return &snap;
    }
  }
  // Offline deviceless compilation uses virtual canonical rank numbering
  // [0..N) when recording `subgroups`, whereas live hardware PCIe
  // enumeration may permute world ranks. For single-group deviceless
  // subslice packages only, allow unique size-only matching ONLY when the
  // compiler proved permutation invariance or the manifest carries explicit
  // `partition_replica_groups` proof; ordered collectives without proof fail
  // closed instead of matching purely by size.
  const bool allow_deviceless_size_fallback =
      spmd.deviceless && spmd.is_subslice && spmd.process_groups.size() == 1 &&
      (spmd.device_assignment_permutation_invariant ||
       !spec.partition_replica_groups.empty());
  if (!allow_deviceless_size_fallback) {
    return nullptr;
  }
  std::vector<const ProcessGroupTpu::LiveProcessGroupSnapshot*> size_matches;
  for (const ProcessGroupTpu::LiveProcessGroupSnapshot& snap : snapshots) {
    if (static_cast<int64_t>(snap.member_world_ranks.size()) ==
        spec.group_size) {
      size_matches.push_back(&snap);
    }
  }
  if (size_matches.empty()) {
    return nullptr;
  }
  if (size_matches.size() > 1) {
    return TT_ERROR(error::kFailedPrecondition).SetIsUserMessage()
           << "ambiguous live TPU process group for SPMD group '"
           << spec.group_name << "' of size " << spec.group_size << ": found "
           << size_matches.size() << " matching live groups";
  }
  used_size_fallback = true;
  return size_matches[0];
}

absl::StatusOr<const ProcessGroupTpu::LiveProcessGroupSnapshot*>
MatchLiveProcessGroupBySubgroups(
    const SpmdSpec& spmd, const ProcessGroupSpec& spec,
    bool cross_slice_submesh_recompile,
    absl::Span<const ProcessGroupTpu::LiveProcessGroupSnapshot> snapshots,
    const absl::flat_hash_map<int64_t, int64_t>& compiled_to_local,
    absl::flat_hash_set<const ProcessGroupTpu::LiveProcessGroupSnapshot*>&
        used_snapshots,
    bool& used_same_slice_size_fallback) {
  const ProcessGroupTpu::LiveProcessGroupSnapshot* matched = nullptr;
  if (cross_slice_submesh_recompile) {
    TT_ASSIGN_OR_RETURN(
        matched, MatchCrossSliceSnapshot(spec, snapshots, compiled_to_local,
                                         used_snapshots));
  } else {
    TT_ASSIGN_OR_RETURN(matched,
                        MatchSameSliceSnapshot(spmd, spec, snapshots,
                                               used_same_slice_size_fallback));
  }
  if (matched == nullptr) {
    return TT_ERROR(error::kFailedPrecondition).SetIsUserMessage()
           << "no live TPU process group matches compiled subgroup partition "
              "for group '"
           << spec.group_name << "' (size " << spec.group_size << ")";
  }
  return matched;
}

absl::Status ResolveRegisteredSpmdProcessGroup(
    const ProcessGroupSpec& spec,
    absl::Span<const ProcessGroupTpu::LiveProcessGroupSnapshot> snapshots,
    std::vector<c10::intrusive_ptr<ProcessGroupTpu>>& live_pg_tpus,
    std::vector<OpDeviceAssignment>& op_das,
    std::vector<DeviceGroupList>& matched_pg_subgroups) {
  // Use `c10d::resolve_process_group` rather than
  // `c10d::is_process_group_registered` because pinned OSS PyTorch builds lack
  // the latter in `c10d/GroupRegistry.hpp`.
  c10::intrusive_ptr<c10d::ProcessGroup> pg;
  try {
    pg = c10d::resolve_process_group(spec.group_name);
  } catch (const c10::Error&) {
    pg.reset();
  }
  if (pg == nullptr) {
    return TT_ERROR(error::kFailedPrecondition).SetIsUserMessage()
           << "required SPMD process group '" << spec.group_name
           << "' is not registered in c10d; initialize distributed process "
              "groups before loading this AOT package";
  }
  if (pg->getSize() != spec.group_size) {
    return TT_ERROR(error::kFailedPrecondition).SetIsUserMessage()
           << "expected process group '" << spec.group_name << "' to have size "
           << spec.group_size << ", got " << pg->getSize();
  }
#if TT_TORCH_VERSION_GE(2, 13)
  c10::intrusive_ptr<c10d::Backend> backend =
      pg->hasBackendForDeviceType(GetPrivateUse1DeviceType())
          ? pg->getBackend(GetPrivateUse1DeviceType())
          : nullptr;
#else
  c10::intrusive_ptr<c10d::Backend> backend;
  try {
    backend = pg->getBackend(GetPrivateUse1DeviceType());
  } catch (const c10::Error&) {
    backend.reset();
  }
#endif
  if (backend == nullptr) {
    return TT_ERROR(error::kFailedPrecondition).SetIsUserMessage()
           << "process group '" << spec.group_name
           << "' does not have a TPU backend registered";
  }
  auto pg_tpu =
      c10::dynamic_intrusive_pointer_cast<ProcessGroupTpu>(std::move(backend));
  if (pg_tpu == nullptr) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Only reachable when
                      // ProcessGroupTpu is wrapped (e.g.
                      // TORCH_DISTRIBUTED_DEBUG=DETAIL).
               error::kFailedPrecondition)
               .SetIsUserMessage()
           << "expected TPU backend for process group '" << spec.group_name
           << "' to be ProcessGroupTpu, got non-TPU or wrapped backend";
  }
  live_pg_tpus.push_back(std::move(pg_tpu));
  const DeviceAssignment& pg_da = live_pg_tpus.back()->device_assignment();
  op_das.push_back(OpDeviceAssignment{
      .op_name = OpName::kDistributedAllReduce,
      .device_assignment = pg_da.local,
      .global_device_assignment = pg_da.global,
  });
  DeviceGroupList fallback_subgroups;
  for (const ProcessGroupTpu::LiveProcessGroupSnapshot& snap : snapshots) {
    if (snap.device_assignment.local == pg_da.local &&
        snap.device_assignment.global == pg_da.global) {
      fallback_subgroups = snap.subgroup_member_world_ranks;
      break;
    }
  }
  matched_pg_subgroups.push_back(std::move(fallback_subgroups));
  return absl::OkStatus();
}

std::vector<int64_t>  // INT_VEC_OK
MapWorldRanksToDevices(absl::Span<const int64_t> world_ranks,
                       absl::Span<const int64_t> live_rank_to_dev) {
  std::vector<int64_t> live_da;  // INT_VEC_OK
  live_da.reserve(world_ranks.size());
  for (const int64_t world_rank : world_ranks) {
    live_da.push_back(live_rank_to_dev[world_rank]);
  }
  return live_da;
}

const Dimensions* absl_nullable FindSubsliceComponentForRank(
    absl::Span<const Dimensions> components, const int64_t world_rank) {
  for (const Dimensions& comp : components) {
    if (absl::c_linear_search(comp, world_rank)) {
      return &comp;
    }
  }
  return nullptr;
}

absl::StatusOr<std::vector<int64_t>>  // INT_VEC_OK
ResolveSpmdDeviceAssignmentFromMetadata(
    const SpmdSpec& spmd, bool cross_slice_submesh_recompile,
    absl::Span<const int64_t> live_rank_to_dev,
    const absl::flat_hash_map<int64_t, int64_t>& compiled_to_local) {
  if (!spmd.is_subslice && !spmd.partition_world_ranks.empty()) {
    if (static_cast<int64_t>(live_rank_to_dev.size()) != spmd.world_size) {
      return TT_ERROR(error::kFailedPrecondition)
             << "expected live world rank-to-device mapping of size "
             << spmd.world_size << ", got " << live_rank_to_dev.size();
    }
    return MapWorldRanksToDevices(spmd.partition_world_ranks, live_rank_to_dev);
  }
  if (spmd.is_subslice && !spmd.component_partition_world_ranks.empty() &&
      !spmd.deviceless && !cross_slice_submesh_recompile &&
      !live_rank_to_dev.empty() &&
      static_cast<int64_t>(live_rank_to_dev.size()) == spmd.world_size) {
    const Dimensions* comp = FindSubsliceComponentForRank(
        spmd.component_partition_world_ranks, GetGlobalWorldRank());
    return comp == nullptr ? std::vector<int64_t>{}  // INT_VEC_OK
                           : MapWorldRanksToDevices(*comp, live_rank_to_dev);
  }
  std::vector<int64_t> live_da;  // INT_VEC_OK
  if (!compiled_to_local.empty() &&
      static_cast<int64_t>(live_rank_to_dev.size()) == spmd.num_partitions) {
    const Dimensions& ref_comp = spmd.component_partition_world_ranks[0];
    live_da.reserve(ref_comp.size());
    for (const int64_t compiled_rank : ref_comp) {
      live_da.push_back(live_rank_to_dev[compiled_to_local.at(compiled_rank)]);
    }
  }
  return live_da;
}

absl::StatusOr<absl::flat_hash_map<int64_t, int64_t>> BuildRankToPartitionMap(
    absl::Span<const int64_t> live_device_assignment,
    absl::Span<const int64_t> live_rank_to_dev) {
  absl::flat_hash_map<int64_t, int64_t> dev_to_rank;
  dev_to_rank.reserve(live_rank_to_dev.size());
  for (size_t r = 0; r < live_rank_to_dev.size(); ++r) {
    dev_to_rank.emplace(live_rank_to_dev[r], static_cast<int64_t>(r));
  }
  absl::flat_hash_map<int64_t, int64_t> rank_to_partition;
  rank_to_partition.reserve(live_device_assignment.size());
  for (size_t p = 0; p < live_device_assignment.size(); ++p) {
    const auto it = dev_to_rank.find(live_device_assignment[p]);
    if (it == dev_to_rank.end()) {
      return TT_ERROR(  // ERROR_COV_INFEASIBLE=Defensive bijection check.
                 error::kFailedPrecondition)
                 .SetIsUserMessage()
             << "live device assignment contains unmapped device id "
             << live_device_assignment[p];
    }
    if (!rank_to_partition.emplace(it->second, static_cast<int64_t>(p))
             .second) {
      return TT_ERROR(  // ERROR_COV_INFEASIBLE=Defensive bijection check.
                 error::kFailedPrecondition)
                 .SetIsUserMessage()
             << "live device assignment maps rank " << it->second
             << " to multiple partitions";
    }
  }
  return rank_to_partition;
}

absl::Status ValidateProcessGroupReplicaMapping(
    const ProcessGroupSpec& spec, const DeviceGroupList& live_subgroups,
    const absl::flat_hash_map<int64_t, int64_t>& rank_to_partition,
    const bool require_explicit_proof) {
  if (spec.partition_replica_groups.empty()) {
    if (require_explicit_proof) {
      return TT_ERROR(  // ERROR_COV_INFEASIBLE=Covered by
                        // runner_spmd_tpu_test.
                 error::kFailedPrecondition)
                 .SetIsUserMessage()
             << "missing partition_replica_groups proof for SPMD group '"
             << spec.group_name << "' during relaxed topology fallback";
    }
    return absl::OkStatus();
  }
  if (live_subgroups.empty()) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Defensive live snapshot check.
               error::kFailedPrecondition)
               .SetIsUserMessage()
           << "missing live subgroup topology for SPMD group '"
           << spec.group_name << "' to verify partition_replica_groups";
  }
  if (!MatchesComponentPartitionReplicaGroups(
          live_subgroups, spec.partition_replica_groups, rank_to_partition)) {
    return TT_ERROR(error::kFailedPrecondition).SetIsUserMessage()
           << "compiled partition replica groups for SPMD group '"
           << spec.group_name << "' do not match live process group topology";
  }
  return absl::OkStatus();
}

absl::Status ValidateMatchedPartitionReplicaGroups(
    const SpmdSpec& spmd,
    absl::Span<const DeviceGroupList> matched_pg_subgroups,
    absl::Span<const bool> matched_via_cross_slice_subgroups,
    absl::Span<const int64_t> live_device_assignment,
    absl::Span<const int64_t> live_rank_to_dev,
    const bool cross_slice_submesh_recompile,
    const bool used_same_slice_size_fallback) {
  if (spmd.process_groups.empty()) {
    return absl::OkStatus();
  }
  const bool require_same_slice_fallback_proof =
      used_same_slice_size_fallback &&
      !spmd.device_assignment_permutation_invariant;
  const bool any_requires_explicit_proof =
      (cross_slice_submesh_recompile &&
       absl::c_linear_search(matched_via_cross_slice_subgroups, false)) ||
      require_same_slice_fallback_proof;
  const bool any_has_partition_replica_groups =
      absl::c_any_of(spmd.process_groups, [](const ProcessGroupSpec& spec) {
        return !spec.partition_replica_groups.empty();
      });
  if (live_device_assignment.empty() || live_rank_to_dev.empty()) {
    if (any_requires_explicit_proof || any_has_partition_replica_groups) {
      return TT_ERROR(  // ERROR_COV_INFEASIBLE=Covered by runner_spmd_tpu_test.
                 error::kFailedPrecondition)
                 .SetIsUserMessage()
             << "cannot verify SPMD partition replica groups without live "
                "device assignment and rank-to-device mapping";
    }
    return absl::OkStatus();
  }
  TT_ASSIGN_OR_RETURN(
      const auto rank_to_partition,
      BuildRankToPartitionMap(live_device_assignment, live_rank_to_dev));
  for (size_t idx = 0; idx < spmd.process_groups.size(); ++idx) {
    const bool require_explicit_proof =
        (cross_slice_submesh_recompile &&
         !matched_via_cross_slice_subgroups[idx]) ||
        require_same_slice_fallback_proof;
    TT_RETURN_IF_ERROR(ValidateProcessGroupReplicaMapping(
        spmd.process_groups[idx], matched_pg_subgroups[idx], rank_to_partition,
        require_explicit_proof));
  }
  return absl::OkStatus();
}

absl::Status ValidateOpDevicesInAssignment(
    absl::Span<const OpDeviceAssignment> op_das,
    absl::Span<const int64_t> live_device_assignment) {
  const absl::flat_hash_set<int64_t> allowed_devs(
      live_device_assignment.begin(), live_device_assignment.end());
  for (const OpDeviceAssignment& op_da : op_das) {
    for (const int64_t dev_id : op_da.device_assignment) {
      if (!allowed_devs.contains(dev_id)) {
        return TT_ERROR(  // ERROR_COV_INFEASIBLE=Covered by
                          // runner_spmd_tpu_test.
                   error::kFailedPrecondition)
                   .SetIsUserMessage()
               << "live SPMD process group device " << dev_id
               << " is outside resolved SPMD device assignment "
               << ToString(live_device_assignment);
      }
    }
  }
  return absl::OkStatus();
}

absl::Status FinalizeSpmdDeviceAssignment(
    absl::Span<const OpDeviceAssignment> op_das, int64_t expected_partitions,
    ResolvedSpmdContext& resolved) {
  if (op_das.empty()) {
    return absl::OkStatus();
  }
  if (!resolved.live_device_assignment.empty()) {
    return ValidateOpDevicesInAssignment(op_das,
                                         resolved.live_device_assignment);
  }
  TT_ASSIGN_OR_RETURN(resolved.live_device_assignment,
                      ResolveDeviceAssignment(op_das, {}));
  if (static_cast<int64_t>(resolved.live_device_assignment.size()) !=
      expected_partitions) {
    return TT_ERROR(error::kFailedPrecondition)
           << "expected resolved process group device assignment to have "
           << expected_partitions << " partitions, got "
           << resolved.live_device_assignment.size();
  }
  return absl::OkStatus();
}

absl::StatusOr<ResolvedSpmdContext> ResolveLiveSpmdGroups(
    const SpmdSpec& spmd, CompatPolicy compat_policy,
    int64_t live_num_devices) {
  ResolvedSpmdContext resolved;
  // Keep ProcessGroupTpu references and snapshots alive while `op_das` spans
  // point into their `DeviceAssignment` vectors.
  // `GetLiveProcessGroupSnapshots()` already returns snapshots sorted by
  // `pg_id`.
  const std::vector<ProcessGroupTpu::LiveProcessGroupSnapshot> snapshots =
      ProcessGroupTpu::GetLiveProcessGroupSnapshots();
  std::vector<c10::intrusive_ptr<ProcessGroupTpu>> live_pg_tpus;
  live_pg_tpus.reserve(spmd.process_groups.size());
  std::vector<OpDeviceAssignment> op_das;
  op_das.reserve(spmd.process_groups.size());
  std::vector<DeviceGroupList> matched_pg_subgroups;
  matched_pg_subgroups.reserve(spmd.process_groups.size());
  absl::InlinedVector<bool, 4> matched_via_cross_slice_subgroups;
  matched_via_cross_slice_subgroups.reserve(spmd.process_groups.size());

  const bool cross_slice_submesh_recompile =
      compat_policy == CompatPolicy::kRecompileFromStableHlo &&
      spmd.is_subslice && live_num_devices != spmd.world_size &&
      live_num_devices >= spmd.num_partitions;
  absl::flat_hash_map<int64_t, int64_t> compiled_to_local;
  if (cross_slice_submesh_recompile &&
      live_num_devices == spmd.num_partitions &&
      !spmd.component_partition_world_ranks.empty()) {
    compiled_to_local =
        BuildCompiledToLocalRankMap(spmd.component_partition_world_ranks[0]);
    resolved.local_to_compiled_rank.reserve(compiled_to_local.size());
    for (const auto& [compiled_rank, local_rank] : compiled_to_local) {
      resolved.local_to_compiled_rank.emplace(local_rank, compiled_rank);
    }
  }
  absl::flat_hash_set<const ProcessGroupTpu::LiveProcessGroupSnapshot*>
      used_snapshots;
  bool used_same_slice_size_fallback = false;

  for (const ProcessGroupSpec& spec : spmd.process_groups) {
    if (!spec.subgroups.empty()) {
      TT_ASSIGN_OR_RETURN(
          const ProcessGroupTpu::LiveProcessGroupSnapshot* matched,
          MatchLiveProcessGroupBySubgroups(
              spmd, spec, cross_slice_submesh_recompile, snapshots,
              compiled_to_local, used_snapshots,
              used_same_slice_size_fallback));
      op_das.push_back(OpDeviceAssignment{
          .op_name = OpName::kDistributedAllReduce,
          .device_assignment = matched->device_assignment.local,
          .global_device_assignment = matched->device_assignment.global,
      });
      matched_pg_subgroups.push_back(matched->subgroup_member_world_ranks);
      matched_via_cross_slice_subgroups.push_back(
          cross_slice_submesh_recompile && !compiled_to_local.empty());
      continue;
    }
    TT_RETURN_IF_ERROR(ResolveRegisteredSpmdProcessGroup(
        spec, snapshots, live_pg_tpus, op_das, matched_pg_subgroups));
    matched_via_cross_slice_subgroups.push_back(false);
  }

  const absl::Span<const int64_t> live_rank_to_dev =
      snapshots.empty() ? absl::Span<const int64_t>{}
                        : absl::MakeConstSpan(GetGlobalRankToDeviceId());
  TT_ASSIGN_OR_RETURN(resolved.live_device_assignment,
                      ResolveSpmdDeviceAssignmentFromMetadata(
                          spmd, cross_slice_submesh_recompile, live_rank_to_dev,
                          compiled_to_local));

  TT_RETURN_IF_ERROR(
      FinalizeSpmdDeviceAssignment(op_das, spmd.num_partitions, resolved));

  if (live_num_devices < spmd.num_partitions) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Covered by runner_spmd_tpu_test.
               error::kFailedPrecondition)
               .SetIsUserMessage()
           << "cannot load SPMD AOT package: compiled model requires "
           << spmd.num_partitions << " partitions, but runtime only has "
           << live_num_devices << " TPU devices";
  }

  TT_RETURN_IF_ERROR(ValidateMatchedPartitionReplicaGroups(
      spmd, matched_pg_subgroups, matched_via_cross_slice_subgroups,
      resolved.live_device_assignment, live_rank_to_dev,
      cross_slice_submesh_recompile, used_same_slice_size_fallback));
  return resolved;
}

absl::Status ValidateSpmdDeviceAssignmentCompatible(
    const SpmdSpec& spmd, absl::Span<const int64_t> runtime_da,
    std::string_view kind_label) {
  if (spmd.device_assignment.empty()) {
    return absl::OkStatus();
  }
  const bool compatible =
      absl::c_equal(runtime_da, spmd.device_assignment) ||
      (spmd.device_assignment_permutation_invariant &&
       absl::c_is_permutation(runtime_da, spmd.device_assignment));
  if (!compatible) {
    return TT_ERROR(error::kFailedPrecondition)
           << "cannot load " << kind_label
           << " AOT package due to device_assignment mismatch: compiled="
           << ToString(spmd.device_assignment)
           << " runtime=" << ToString(runtime_da);
  }
  return absl::OkStatus();
}

absl::Status ValidateSubsliceLoadPlacement(
    const xla::PjRtClient& client, const SpmdSpec& spmd,
    absl::Span<const int64_t> live_device_assignment,
    std::optional<xla::PjRtDeviceDimensions>& load_subslice_origin,
    std::optional<xla::PjRtDeviceDimensions>& load_subslice_bounds) {
  xla::CompileOptions subslice_opts;
  TT_RETURN_IF_ERROR(SetDeviceAssignmentOnCompileOptions(live_device_assignment,
                                                         subslice_opts));
  TT_ASSIGN_OR_RETURN(const std::optional<SubslicePlacement> placement,
                      GetSubslicePlacement(client, subslice_opts));
  if (!placement.has_value()) {
    return TT_ERROR(error::kFailedPrecondition)
           << "cannot load sub-mesh AOT package: live process group device "
              "assignment does not form a valid contiguous TPU subslice";
  }
  const std::array<int32_t, 3> live_bounds{
      placement->bounds[0], placement->bounds[1], placement->bounds[2]};
  if (spmd.subslice_bounds.has_value() &&
      live_bounds != *spmd.subslice_bounds) {
    return TT_ERROR(error::kFailedPrecondition)
           << "cannot load sub-mesh AOT package due to subslice_bounds "
              "mismatch: compiled=["
           << (*spmd.subslice_bounds)[0] << ", " << (*spmd.subslice_bounds)[1]
           << ", " << (*spmd.subslice_bounds)[2] << "] runtime=["
           << live_bounds[0] << ", " << live_bounds[1] << ", " << live_bounds[2]
           << "]";
  }
  TT_RETURN_IF_ERROR(ValidateSpmdDeviceAssignmentCompatible(
      spmd, placement->subslice_device_assignment, "sub-mesh"));
  load_subslice_origin = placement->origin;
  load_subslice_bounds = placement->bounds;
  return absl::OkStatus();
}

struct PjRtAbiBoundaryOverrides {
  absl::Mutex mutex;
  ScopedPjRtAbiBoundaryOverrideForTesting::RuntimeAbiFn runtime_abi_fn
      ABSL_GUARDED_BY(mutex);
  ScopedPjRtAbiBoundaryOverrideForTesting::ExecutableAbiFn executable_abi_fn
      ABSL_GUARDED_BY(mutex);
};

PjRtAbiBoundaryOverrides& GetPjRtAbiBoundaryOverrides() {
  static absl::NoDestructor<PjRtAbiBoundaryOverrides> overrides;
  return *overrides;
}

// Verifies the serialized executable's embedded ABI version directly against
// the live PJRT runtime. When `require_abi_verification` is true (deviceless
// packages whose compile-time target ABI fingerprint may be "unavailable"),
// missing or unimplemented ABI metadata must fail closed.
absl::StatusOr<std::unique_ptr<xla::PjRtExecutableAbiVersion> absl_nullable>
QueryExecutableAbiVersion(
    const xla::PjRtLoadedExecutable& pjrt_exec,
    const ScopedPjRtAbiBoundaryOverrideForTesting::ExecutableAbiFn&
        exec_override,
    const bool require_abi_verification) {
  absl::StatusOr<std::unique_ptr<xla::PjRtExecutableAbiVersion>> exec_abi;
  if (exec_override) {
    exec_abi = exec_override(pjrt_exec);
  } else if (pjrt_exec.GetExecutable() != nullptr) {
    exec_abi = pjrt_exec.GetExecutable()->GetAbiVersion();
  } else if (!require_abi_verification) {
    return nullptr;
  } else {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Loaded TPU PJRT executables
                      // always expose a PjRtExecutable via GetExecutable().
               error::kFailedPrecondition)
           << "serialized PJRT executable is missing ABI metadata";
  }
  if (!exec_abi.ok()) {
    if (!require_abi_verification && absl::IsUnimplemented(exec_abi.status())) {
      return nullptr;
    }
    return WrapXlaError(exec_abi.status(),
                        "failed to query serialized executable ABI version");
  }
  return *std::move(exec_abi);
}

absl::Status VerifyLoadedExecutableAbi(
    const xla::PjRtClient& client, const xla::PjRtLoadedExecutable& pjrt_exec,
    const bool require_abi_verification) {
  ScopedPjRtAbiBoundaryOverrideForTesting::RuntimeAbiFn runtime_override;
  ScopedPjRtAbiBoundaryOverrideForTesting::ExecutableAbiFn exec_override;
  {
    auto& overrides = GetPjRtAbiBoundaryOverrides();
    absl::MutexLock lock(overrides.mutex);
    runtime_override = overrides.runtime_abi_fn;
    exec_override = overrides.executable_abi_fn;
  }

  const absl::StatusOr<std::unique_ptr<xla::PjRtRuntimeAbiVersion>>
      runtime_abi = runtime_override ? runtime_override(client)
                                     : client.RuntimeAbiVersion();
  if (!runtime_abi.ok()) {
    if (!require_abi_verification &&
        absl::IsUnimplemented(runtime_abi.status())) {
      return absl::OkStatus();
    }
    return WrapXlaError(runtime_abi.status(),
                        "failed to query TPU runtime ABI version");
  }
  TT_ASSIGN_OR_RETURN(
      const std::unique_ptr<xla::PjRtExecutableAbiVersion> exec_abi,
      QueryExecutableAbiVersion(pjrt_exec, exec_override,
                                require_abi_verification));
  if (exec_abi == nullptr) {
    return absl::OkStatus();
  }
  return WrapXlaError(
      (*runtime_abi)->IsCompatibleWith(*exec_abi),
      "serialized PJRT executable is ABI-incompatible with TPU runtime");
}

absl::StatusOr<SharedLoadedExecutableWithMetadata>
LoadVerifiedSerializedExecutable(
    xla::PjRtClient& client, std::string_view base_dir,
    std::string_view executable_file, bool require_abi_verification,
    const std::optional<xla::PjRtDeviceDimensions>& load_subslice_origin,
    const std::optional<xla::PjRtDeviceDimensions>& load_subslice_bounds) {
  TT_ASSIGN_OR_RETURN(
      const std::string serialized,
      ReadBinaryFile(tsl::io::JoinPath(base_dir, executable_file)));
  TT_ASSIGN_OR_RETURN(xla::PjRtDevice* const active_device,
                      PjrtBackend::GetInstance().GetDevice());
  TT_ASSIGN_OR_RETURN(
      std::unique_ptr<xla::PjRtLoadedExecutable> pjrt_exec,
      WrapXlaError(LoadSerializedExecutableAtOrigin(client, serialized,
                                                    load_subslice_origin),
                   "failed to load serialized PJRT executable"));
  TT_RETURN_IF_ERROR(
      VerifyLoadedExecutableAbi(client, *pjrt_exec, require_abi_verification));
  const absl::Span<xla::PjRtDevice* const> exec_devices =
      pjrt_exec->addressable_devices();
  if (!exec_devices.empty() &&
      !absl::c_linear_search(exec_devices, active_device)) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Single-chip process binds its own
                      // TPU device; multi-chip mismatch caught by
                      // compatibility.
               error::kFailedPrecondition)
           << "serialized PJRT executable is not assigned to the active TPU "
              "device";
  }
  return LoadedExecutableWithMetadata::MakeShared(
      std::move(pjrt_exec), /*argument_indices=*/{},
      /*unbounded_dynamic_execution_metadata=*/std::nullopt,
      load_subslice_origin, load_subslice_bounds);
}

// Recompiles from the embedded StableHLO artifact using the live runtime's
// current effective flags and custom compiler options (intentionally adopting
// the serving environment's options rather than replaying compile-time flags).
SharedLoadedExecutableWithMetadata RecompileFromEmbeddedStableHlo(
    const xla::PjRtClient& client, std::string_view base_dir,
    std::string_view stablehlo_file, const std::optional<SpmdSpec>& spmd,
    const RuntimeCompatibilityInfo& live_compat, c10::DeviceIndex device_index,
    const std::optional<ResolvedSpmdContext>& spmd_ctx) {
  TT_ASSIGN_OR_THROW(
      const std::string stablehlo_bytecode,
      ReadBinaryFile(tsl::io::JoinPath(base_dir, stablehlo_file)));
  c10::DeviceGuard guard(c10::Device(GetPrivateUse1DeviceType(), device_index));
  CompilationSpec spec = GetCompilationSpec(CompilationMode::kFastRuntime);
  if (spmd_ctx.has_value() && !spmd_ctx->live_device_assignment.empty()) {
    TT_THROW_IF_ERROR(SetDeviceAssignmentOnCompileOptions(
        spmd_ctx->live_device_assignment, *spec.xla_compile_options));
  }
  bool runtime_is_subslice = false;
  if (spmd.has_value() && spmd->is_subslice && spmd->num_partitions > 1 &&
      client.platform_id() == xla::TpuId()) {
    TT_ASSIGN_OR_THROW(const xla::PjRtTopologyDescription* const topology,
                       client.GetTopologyDescription());
    TT_ASSIGN_OR_THROW(const int slice_num_devices,
                       topology->LogicalDeviceCountOfDefaultType());
    runtime_is_subslice = live_compat.num_devices == slice_num_devices &&
                          spmd->num_partitions < slice_num_devices;
  }
  if (runtime_is_subslice) {
    TT_ASSIGN_OR_THROW(const std::optional<SubslicePlacement> placement,
                       GetSubslicePlacement(client, *spec.xla_compile_options));
    if (!placement.has_value()) {
      TT_THROW_IF_ERROR(
          TT_ERROR(error::kFailedPrecondition)
          << "cannot recompile sub-mesh AOT package: live process group device "
             "assignment does not form a valid contiguous TPU subslice");
    }
  }
  TT_ASSIGN_OR_THROW(
      SharedLoadedExecutableWithMetadata result,
      CompileMlirExecutable(stablehlo_bytecode,
                            std::move(spec.xla_compile_options)));
  return result;
}

SharedLoadedExecutableWithMetadata LoadOrRecompileExecutable(
    const std::string_view base_dir, const std::string_view executable_file,
    const std::string_view stablehlo_file, const CompatPolicy compat_policy,
    const bool require_abi_verification,
    const RuntimeCompatibilityInfo& live_compat,
    const absl::Status& base_compat_status, const std::optional<SpmdSpec>& spmd,
    const c10::DeviceIndex device_index,
    const std::optional<ResolvedSpmdContext>& spmd_ctx) {
  absl::Status compat_status = base_compat_status;

  TT_ASSIGN_OR_THROW(xla::PjRtClient* const client,
                     PjrtBackend::GetInstance().GetClient());
  std::optional<xla::PjRtDeviceDimensions> load_subslice_origin;
  std::optional<xla::PjRtDeviceDimensions> load_subslice_bounds;
  if (compat_status.ok() && spmd.has_value()) {
    if (spmd->is_subslice) {
      // ParseSpmdSpec guarantees process_groups is non-empty when is_subslice
      // is true, so ResolveLiveSpmdGroups populates live_device_assignment.
      compat_status = ValidateSubsliceLoadPlacement(
          *client, *spmd, spmd_ctx->live_device_assignment,
          load_subslice_origin, load_subslice_bounds);
    } else if (spmd_ctx.has_value() &&
               !spmd_ctx->live_device_assignment.empty()) {
      compat_status = ValidateSpmdDeviceAssignmentCompatible(
          *spmd, spmd_ctx->live_device_assignment, "SPMD");
    }
  }

  if (compat_status.ok()) {
    absl::StatusOr<SharedLoadedExecutableWithMetadata> loaded =
        LoadVerifiedSerializedExecutable(
            *client, base_dir, executable_file, require_abi_verification,
            load_subslice_origin, load_subslice_bounds);
    if (loaded.ok()) {
      return std::move(*loaded);
    }
    compat_status = std::move(loaded).status();
  }

  if (compat_policy != CompatPolicy::kRecompileFromStableHlo) {
    TT_THROW_IF_ERROR(compat_status);
  }

  ABSL_LOG(WARNING) << compat_status.message()
                    << "; recompiling from embedded StableHLO artifact '"
                    << stablehlo_file << "'";
  return RecompileFromEmbeddedStableHlo(*client, base_dir, stablehlo_file, spmd,
                                        live_compat, device_index, spmd_ctx);
}

std::vector<bool> CollectDefinedFlags(
    const absl::Span<const at::Tensor> tensors) {
  std::vector<bool> defined(tensors.size(), false);
  for (size_t i = 0; i < tensors.size(); ++i) {
    defined[i] = tensors[i].defined();
  }
  return defined;
}

}  // namespace

struct AOTIModelContainerRunnerTpu::LoadedBucket {
  AotOutputReconstructor output_reconstructor;
  SharedLoadedExecutableWithMetadata executable;
};
AOTIModelContainerRunnerTpu::AOTIModelContainerRunnerTpu(
    const std::string& /*model_so_path*/, size_t num_models,
    const std::string& device_str, const std::string& bin_dir,
    bool run_single_threaded) {
  TranslateTtErrorToC10Error(
      [this, num_models, &device_str, &bin_dir, run_single_threaded]() {
        Init(num_models, device_str, bin_dir, run_single_threaded);
      });
}

AOTIModelContainerRunnerTpu::~AOTIModelContainerRunnerTpu() {
  if (snapshot_registry_ != nullptr) {
    absl::MutexLock lock(snapshot_registry_->mutex);
    snapshot_registry_->snapshots.clear();
  }
}

SharedLoadedExecutableWithMetadata
AOTIModelContainerRunnerTpu::InitSingleExecutable(
    const std::string_view base_dir, const ShapeBucketSpec& spec,
    const RuntimeCompatibilityInfo& live_compat,
    const absl::Status& base_compat_status,
    absl::flat_hash_map<int64_t, int64_t>& local_to_compiled_rank_out) {
  std::optional<ResolvedSpmdContext> spmd_ctx;
  if (spec.spmd.has_value()) {
    TT_ASSIGN_OR_THROW(
        spmd_ctx, ResolveLiveSpmdGroups(*spec.spmd, manifest_.compat_policy,
                                        live_compat.num_devices));
  }
  SharedLoadedExecutableWithMetadata executable = LoadOrRecompileExecutable(
      base_dir, spec.executable_file, spec.stablehlo_file,
      manifest_.compat_policy, manifest_.deviceless, live_compat,
      base_compat_status, spec.spmd, device_index_, spmd_ctx);
  TT_THROW_IF_ERROR(
      ValidateExecutableInputs(*executable, spec, manifest_.constants));
  TT_THROW_IF_ERROR(
      ValidateExecutableOutputs(*executable, spec, manifest_.constants));
  if (spmd_ctx.has_value()) {
    local_to_compiled_rank_out = std::move(spmd_ctx->local_to_compiled_rank);
  } else {
    local_to_compiled_rank_out.clear();
  }
  return executable;
}

AOTIModelContainerRunnerTpu::LoadedBucket
AOTIModelContainerRunnerTpu::InitBucket(
    const ShapeBucketSpec& spec, const std::string_view base_dir,
    const RuntimeCompatibilityInfo& live_compat,
    const absl::Status& base_compat_status,
    absl::flat_hash_map<int64_t, int64_t>& local_to_compiled_rank_out) {
  return LoadedBucket{
      .output_reconstructor =
          AotOutputReconstructor(spec.user_outputs, spec.buffer_mutations),
      .executable =
          InitSingleExecutable(base_dir, spec, live_compat, base_compat_status,
                               local_to_compiled_rank_out),
  };
}

void AOTIModelContainerRunnerTpu::InitializeConstantBuffers() {
  {
    absl::MutexLock lock(constants_mutex_);
    active_constants_.resize(manifest_.constants.size());
    user_managed_flags_.assign(manifest_.constants.size(), false);
    inactive_constants_.resize(manifest_.constants.size());
    inactive_user_managed_flags_.assign(manifest_.constants.size(), false);
    inactive_staged_flags_.assign(manifest_.constants.size(), false);
    // Initialize every zero-element constant slot individually (even when mixed
    // with non-empty weights) so external full loads that omit zero-element
    // constants remain immediately runnable.
    for (size_t i = 0; i < manifest_.constants.size(); ++i) {
      if (IsZeroElementConstant(manifest_.constants[i])) {
        active_constants_[i] =
            MakeEmptyConstantTensor(manifest_.constants[i], device_index_);
      }
    }
    did_load_constants_ = !manifest_.constants.empty() &&
                          AreAllConstantsDefined(active_constants_);
  }
  for (size_t i = 0; i < manifest_.constants.size(); ++i) {
    name_to_constant_idx_.emplace(manifest_.constants[i].name, i);
  }
}

void AOTIModelContainerRunnerTpu::Init(const size_t num_models,
                                       const std::string& device_str,
                                       const std::string& bin_dir,
                                       const bool run_single_threaded) {
  if (run_single_threaded) {
    TT_CHECK_THROW(  // ERROR_COV_INFEASIBLE=Checked by AOTIModelPackageLoader.
        num_models == 1, error::kInvalidArgument)
        << "num_models must be 1 when run_single_threaded is true";
  } else {
    TT_CHECK_THROW(  // ERROR_COV_INFEASIBLE=Checked by AOTIModelPackageLoader.
        num_models >= 1, error::kInvalidArgument)
        << "num_models must be >= 1 when run_single_threaded is false";
  }

  const c10::Device device(device_str);
  TT_CHECK_THROW(  // ERROR_COV_INFEASIBLE=Checked by AOTIModelPackageLoader.
      device.type() == GetPrivateUse1DeviceType(), error::kInvalidArgument)
      << "expected TPU device string, got '" << device_str << "'";
  device_index_ = device.has_index() ? device.index() : 0;
  TT_CHECK_THROW(device_index_ == 0, error::kInvalidArgument)
      << "expected TPU device index 0, got " << static_cast<int>(device_index_);

  const std::string base_dir = tsl::io::CleanPath(bin_dir);
  TT_ASSIGN_OR_THROW(manifest_, LoadTpuAotManifestFromFile(tsl::io::JoinPath(
                                    base_dir, "tpu_manifest.json")));
  TT_THROW_IF_ERROR(ValidateWeightsBlobFiles(base_dir, manifest_));
  TT_ASSIGN_OR_THROW(const RuntimeCompatibilityInfo live_compat,
                     CollectRuntimeCompatibilityInfo());
  const absl::Status base_compat_status = ValidateCompatibility(
      manifest_.compatibility, live_compat, /*rank=*/std::nullopt,
      manifest_.deviceless ? AbiVersionPolicy::kAllowUnavailableExpected
                           : AbiVersionPolicy::kRequireExactMatch);

  buckets_.reserve(manifest_.buckets.size());
  std::optional<absl::flat_hash_map<int64_t, int64_t>> common_rank_map;
  for (size_t i = 0; i < manifest_.buckets.size(); ++i) {
    const ShapeBucketSpec& spec = manifest_.buckets[i];
    if (manifest_.has_shape_buckets) {
      shape_bucket_index_.emplace(EncodeInputShapeSignature(spec.user_inputs),
                                  i);
    }
    absl::flat_hash_map<int64_t, int64_t> bucket_rank_map;
    buckets_.push_back(InitBucket(spec, base_dir, live_compat,
                                  base_compat_status, bucket_rank_map));
    if (spec.spmd.has_value() &&
        !spec.spmd->rank_weights_file_template.empty() &&
        live_compat.num_devices != spec.spmd->world_size) {
      if (!common_rank_map.has_value()) {
        common_rank_map = std::move(bucket_rank_map);
      } else {
        TT_CHECK_THROW(  // ERROR_COV_INFEASIBLE=Covered by
                         // runner_spmd_tpu_test.
            *common_rank_map == bucket_rank_map, error::kFailedPrecondition)
            << "multi-bucket SPMD package bucket " << i
            << " disagrees with bucket 0 on compiled-to-live rank mapping for"
               " sharded weights";
      }
    }
  }
  InitializeConstantBuffers();
  RegisterCallbacks();
  const absl::flat_hash_map<int64_t, int64_t> empty_rank_map;
  LoadRankWeightShardIfConfigured(
      base_dir, live_compat.num_devices,
      common_rank_map.has_value() ? *common_rank_map : empty_rank_map);
}

void AOTIModelContainerRunnerTpu::LoadRankWeightShardIfConfigured(
    std::string_view base_dir, int64_t live_num_devices,
    const absl::flat_hash_map<int64_t, int64_t>& local_to_compiled_rank) {
  const std::optional<SpmdSpec>& first_spmd = manifest_.buckets[0].spmd;
  if (!first_spmd.has_value() ||
      first_spmd->rank_weights_file_template.empty()) {
    return;
  }
  int64_t world_rank = -1;
  if (!ProcessGroupTpu::GetLiveProcessGroupSnapshots().empty()) {
    world_rank = GetGlobalWorldRank();
  }
  if (world_rank < 0) {
    if (const std::optional<int> env_rank = GetIntegerEnvOnce<kRankEnvVar>();
        env_rank.has_value()) {
      world_rank = *env_rank;
    }
  }
  int64_t shard_rank = world_rank;
  if (live_num_devices != first_spmd->world_size) {
    const auto it = local_to_compiled_rank.find(world_rank);
    TT_CHECK_THROW(  // ERROR_COV_INFEASIBLE=Covered by runner_spmd_tpu_test.
        !local_to_compiled_rank.empty() && it != local_to_compiled_rank.end(),
        error::kFailedPrecondition)
        << "cannot load sharded weights when live world size ("
        << live_num_devices << ") differs from compiled world size ("
        << first_spmd->world_size
        << ") without a unique compiled-to-live rank mapping";
    shard_rank = it->second;
  }
  TT_CHECK_THROW(shard_rank >= 0 && shard_rank < first_spmd->world_size,
                 error::kFailedPrecondition)
      << "expected world rank in [0, " << first_spmd->world_size
      << ") for sharded weights, got " << shard_rank;
  const std::string resolved_rel =
      absl::StrReplaceAll(first_spmd->rank_weights_file_template,
                          {{"{rank}", absl::StrCat(shard_rank)}});
  TT_THROW_IF_ERROR(ValidateRelativeArtifactPath(resolved_rel));
  const std::string shard_path = tsl::io::JoinPath(base_dir, resolved_rel);
  uint64_t actual_size = 0;
  const absl::Status stat_status =
      tsl::Env::Default()->GetFileSize(shard_path, &actual_size);
  if (!stat_status.ok()) {
    TT_THROW_IF_ERROR(TT_ERROR(error::kNotFound).SetIsUserMessage()
                      << "cannot read rank weight shard file '" << shard_path
                      << "'");
  }
  TT_CHECK_THROW(actual_size == manifest_.weights_blob_size,
                 error::kInvalidArgument)
          .SetIsUserMessage()
      << "expected rank weight shard size " << manifest_.weights_blob_size
      << ", got " << actual_size;
  if (manifest_.weights_blob_size > 0) {
    update_constant_buffer_from_blob(shard_path);
  }
}

void AOTIModelContainerRunnerTpu::RegisterCallbacks() {
  container_handle_ = reinterpret_cast<AOTInductorModelContainerHandle>(this);
  get_num_outputs_func_ = &GetNumOutputsCallback;
  get_num_constants_func_ = &GetNumConstantsCallback;
  get_constant_name_func_ = &GetConstantNameCallback;
  get_constant_original_fqn_func_ = &GetConstantOriginalFqnCallback;
  get_constant_dtype_func_ = &GetConstantDtypeCallback;
  extract_constants_map_func_ = &ExtractConstantsMapCallback;
  update_user_managed_constant_buffer_func_ =
      &UpdateUserManagedConstantBufferCallback;
  update_constant_buffer_func_ = &UpdateConstantBufferCallback;
#if TT_TORCH_VERSION_GE(2, 13)
  update_constant_buffer_from_cpu_func_ = &UpdateConstantBufferFromCpuCallback;
  get_last_error_func_ = &GetLastErrorCallback;
#endif
  update_inactive_constant_buffer_func_ = &UpdateInactiveConstantBufferCallback;
  run_const_fold_func_ = &RunConstFoldCallback;
  swap_constant_buffer_func_ = &SwapConstantBufferCallback;
  free_inactive_constant_buffer_func_ = &FreeInactiveConstantBufferCallback;
  get_call_spec_func_ = &GetCallSpecCallback;
  get_constants_blob_size_func_ = &GetConstantsBlobSizeCallback;
  update_constants_from_blob_func_ = &UpdateConstantsFromBlobCallback;
#if TT_TORCH_VERSION_GE(2, 14)
  did_call_load_constants_func_ = &DidCallLoadConstantsCallback;
#endif
}

std::vector<at::Tensor> AOTIModelContainerRunnerTpu::run_impl(
    std::vector<AtenTensorHandle>& input_handles, void* /*stream_handle*/) {
  return TranslateTtErrorToC10Error(
      [this, &input_handles]() { return RunImpl(input_handles); });
}

void AOTIModelContainerRunnerTpu::ValidateSingleBucketInputs(
    absl::Span<const at::Tensor> user_inputs) const {
  const ShapeBucketSpec& default_spec = manifest_.buckets[0];
  for (size_t i = 0; i < user_inputs.size(); ++i) {
    const UserInputSpec& spec = default_spec.user_inputs[i];
    TT_THROW_IF_ERROR(ValidateTensorMatchesSpec(
        user_inputs[i], spec.dtype, spec.shape,
        spec.name.empty() ? absl::StrCat("input[", i, "]") : spec.name));
  }
}

size_t AOTIModelContainerRunnerTpu::ResolveShapeBucketIndex(
    absl::Span<const at::Tensor> user_inputs) const {
  const ShapeBucketSpec& default_spec = manifest_.buckets[0];
  Dimensions lookup_key;
  for (size_t i = 0; i < user_inputs.size(); ++i) {
    const UserInputSpec& spec = default_spec.user_inputs[i];
    TT_THROW_IF_ERROR(ValidateTensorDtype(
        user_inputs[i], spec.dtype,
        spec.name.empty() ? absl::StrCat("input[", i, "]") : spec.name));
    const c10::IntArrayRef sizes = user_inputs[i].sizes();
    AppendShapeToSignature(absl::MakeConstSpan(sizes.data(), sizes.size()),
                           lookup_key);
  }
  const auto it = shape_bucket_index_.find(lookup_key);
  if (it == shape_bucket_index_.end()) {
    absl::InlinedVector<absl::Span<const int64_t>, 8> actual_shapes;
    actual_shapes.reserve(user_inputs.size());
    for (const at::Tensor& t : user_inputs) {
      const c10::IntArrayRef sizes = t.sizes();
      actual_shapes.emplace_back(sizes.data(), sizes.size());
    }
    TT_THROW_IF_ERROR(
        TT_ERROR(error::kInvalidArgument)
        << FormatUnsupportedShapeBucketError(actual_shapes, manifest_.buckets));
  }
  return it->second;
}

std::vector<at::Tensor> AOTIModelContainerRunnerTpu::PrepareUserInputs(
    absl::Span<const at::Tensor> user_inputs) const {
  std::vector<at::Tensor> prepared_inputs;
  prepared_inputs.reserve(user_inputs.size());
  for (size_t i = 0; i < user_inputs.size(); ++i) {
    const at::Tensor& input = user_inputs[i];
    TT_CHECK_THROW(input.device().type() == GetPrivateUse1DeviceType() &&
                       input.device().index() == device_index_,
                   error::kInvalidArgument)
        << "expected user input " << i
        << " on TPU device tpu:" << static_cast<int>(device_index_) << ", got "
        << input.device().str();
    // Resolve lazy negation/conjugation bits before the contiguity fast path
    // because `GetBuffer()` does not materialize `is_neg()`. `user_inputs`
    // retains the original handle for post-execution mutation write-back.
    at::Tensor resolved = ResolveLazyConjAndNegOnTpu(input);
    if (!resolved.is_contiguous() || resolved.storage_offset() != 0) {
      prepared_inputs.push_back(
          at::clone(resolved, at::MemoryFormat::Contiguous));
    } else {
      prepared_inputs.push_back(std::move(resolved));
    }
  }
  return prepared_inputs;
}

std::vector<at::Tensor> AOTIModelContainerRunnerTpu::SnapshotActiveConstants() {
  std::vector<at::Tensor> constants_snapshot;
  {
    absl::MutexLock lock(constants_mutex_);
    constants_snapshot = active_constants_;
  }
  for (size_t i = 0; i < constants_snapshot.size(); ++i) {
    TT_CHECK_THROW(constants_snapshot[i].defined(), error::kFailedPrecondition)
            .SetIsUserMessage()
        << "constant '" << manifest_.constants[i].original_fqn
        << "' is not loaded";
    // Resolve lazy negation/conjugation on user-managed constant views per run
    // without discarding the caller's underlying handle in `active_constants_`.
    if (constants_snapshot[i].is_neg() || constants_snapshot[i].is_conj()) {
      constants_snapshot[i] = ResolveLazyConjAndNegOnTpu(constants_snapshot[i]);
    }
  }
  return constants_snapshot;
}

std::vector<at::Tensor>
AOTIModelContainerRunnerTpu::ExecuteWithOptionalRngState(
    const ShapeBucketSpec& bucket_spec,
    const SharedLoadedExecutableWithMetadata& executable,
    absl::Span<const at::Tensor> constants_snapshot,
    absl::Span<const at::Tensor> prepared_inputs) {
  absl::InlinedVector<const at::Tensor*, 128> arg_ptrs;
  arg_ptrs.reserve(bucket_spec.pjrt_inputs.size() +
                   (bucket_spec.updates_default_generator_state ? 1 : 0));
  for (const PjrtInputBinding& binding : bucket_spec.pjrt_inputs) {
    if (binding.kind == PjrtInputKind::kConstant) {
      arg_ptrs.push_back(&constants_snapshot[binding.index]);
    } else {
      arg_ptrs.push_back(&prepared_inputs[binding.index]);
    }
  }

  if (!bucket_spec.updates_default_generator_state) {
    std::vector<at::Tensor> outputs =
        ExecuteCompiledModel(executable, arg_ptrs);
    TT_CHECK_THROW(  // ERROR_COV_INFEASIBLE=Validated against compiled
                     // executable in Init.
        outputs.size() == bucket_spec.mlir_output_count, error::kInternal)
        << "expected " << bucket_spec.mlir_output_count << " PJRT outputs, got "
        << outputs.size();
    return outputs;
  }

  TT_ASSIGN_OR_THROW(at::Generator* const default_gen,
                     GetDefaultDeviceGenerator(device_index_));
  auto* const device_gen =
      at::check_generator<DeviceGeneratorImplBase>(*default_gen);
  const ScopedGeneratorLock gen_lock(*device_gen);
  at::Tensor rng_state = device_gen->DeviceStateTensor();
  arg_ptrs.push_back(&rng_state);
  std::vector<at::Tensor> outputs = ExecuteCompiledModel(executable, arg_ptrs);
  TT_CHECK_THROW(  // ERROR_COV_INFEASIBLE=Validated against compiled
                   // executable in Init.
      outputs.size() == bucket_spec.mlir_output_count + 1, error::kInternal)
      << "expected " << bucket_spec.mlir_output_count + 1
      << " PJRT outputs (including RNG state), got " << outputs.size();
  TT_THROW_IF_ERROR(
      SetDeviceGeneratorStateTensor(*default_gen, std::move(outputs.back())));
  outputs.pop_back();
  return outputs;
}

void AOTIModelContainerRunnerTpu::ApplyOutputMutations(
    const ShapeBucketSpec& bucket_spec, absl::Span<const at::Tensor> outputs,
    absl::Span<at::Tensor> user_inputs) {
  if (!bucket_spec.buffer_mutations.empty()) {
    absl::MutexLock lock(constants_mutex_);
    for (const BufferMutationSpec& mut : bucket_spec.buffer_mutations) {
      if (user_managed_flags_[mut.constant_idx]) {
        active_constants_[mut.constant_idx].copy_(outputs[mut.mlir_output_idx]);
      } else {
        active_constants_[mut.constant_idx] = outputs[mut.mlir_output_idx];
      }
    }
  }

  for (const UserInputMutationSpec& mut : bucket_spec.user_input_mutations) {
    user_inputs[mut.user_input_idx].copy_(outputs[mut.mlir_output_idx]);
  }
}

std::vector<at::Tensor> AOTIModelContainerRunnerTpu::RunImpl(
    std::vector<AtenTensorHandle>& input_handles) {
  c10::NoGradGuard no_grad;

  // Immediately steal all input handles so nothing leaks on early validation
  // errors.
  std::vector<at::Tensor> user_inputs =
      torch::aot_inductor::alloc_tensors_by_stealing_from_handles(
          input_handles.data(), input_handles.size());

  const ShapeBucketSpec& default_spec = manifest_.buckets[0];
  TT_CHECK_THROW(user_inputs.size() == default_spec.user_inputs.size(),
                 error::kInvalidArgument)
      << "expected " << default_spec.user_inputs.size()
      << " user input tensors, got " << user_inputs.size();

  size_t bucket_idx = 0;
  if (!manifest_.has_shape_buckets) {
    ValidateSingleBucketInputs(user_inputs);
  } else {
    bucket_idx = ResolveShapeBucketIndex(user_inputs);
  }

  c10::DeviceGuard device_guard(
      c10::Device(GetPrivateUse1DeviceType(), device_index_));

  const std::vector<at::Tensor> prepared_inputs =
      PrepareUserInputs(user_inputs);
  const ShapeBucketSpec& bucket_spec = manifest_.buckets[bucket_idx];
  const LoadedBucket& loaded_bucket = buckets_[bucket_idx];

  std::optional<absl::MutexLock> exclusive_exec_lock;
  std::optional<absl::ReaderMutexLock> shared_exec_lock;
  if (!bucket_spec.buffer_mutations.empty()) {
    exclusive_exec_lock.emplace(exec_mutex_);
  } else {
    shared_exec_lock.emplace(exec_mutex_);
  }

  const std::vector<at::Tensor> constants_snapshot = SnapshotActiveConstants();
  std::vector<at::Tensor> outputs =
      ExecuteWithOptionalRngState(bucket_spec, loaded_bucket.executable,
                                  constants_snapshot, prepared_inputs);
  ApplyOutputMutations(bucket_spec, outputs, absl::MakeSpan(user_inputs));

  TT_ASSIGN_OR_THROW(
      std::vector<at::Tensor> user_outputs,
      loaded_bucket.output_reconstructor.Reconstruct(
          absl::MakeSpan(outputs), absl::MakeConstSpan(user_inputs)));
  return user_outputs;
}

AOTIModelContainerRunnerTpu* AOTIModelContainerRunnerTpu::FromHandle(
    AOTInductorModelContainerHandle handle) {
  return reinterpret_cast<AOTIModelContainerRunnerTpu*>(handle);
}

AOTIRuntimeError AOTIModelContainerRunnerTpu::GetNumOutputsCallback(
    AOTInductorModelContainerHandle handle, size_t* ret_num_outputs) {
  auto* self = FromHandle(handle);
  if (self == nullptr || ret_num_outputs == nullptr) {
    return CallbackArgError("null handle in get_num_outputs");
  }
  *ret_num_outputs = self->manifest_.buckets[0].user_outputs.size();
  return AOTI_RUNTIME_SUCCESS;
}

AOTIRuntimeError AOTIModelContainerRunnerTpu::GetNumConstantsCallback(
    AOTInductorModelContainerHandle handle, size_t* num_constants) {
  auto* self = FromHandle(handle);
  if (self == nullptr || num_constants == nullptr) {
    return CallbackArgError("null handle in get_num_constants");
  }
  *num_constants = self->manifest_.constants.size();
  return AOTI_RUNTIME_SUCCESS;
}

AOTIRuntimeError AOTIModelContainerRunnerTpu::GetConstantNameCallback(
    AOTInductorModelContainerHandle handle, size_t idx, const char** name) {
  auto* self = FromHandle(handle);
  if (self == nullptr || name == nullptr ||
      idx >= self->manifest_.constants.size()) {
    return CallbackArgError("constant index out of bounds");
  }
  *name = self->manifest_.constants[idx].name.c_str();
  return AOTI_RUNTIME_SUCCESS;
}

AOTIRuntimeError AOTIModelContainerRunnerTpu::GetConstantOriginalFqnCallback(
    AOTInductorModelContainerHandle handle, size_t idx,
    const char** original_fqn) {
  auto* self = FromHandle(handle);
  if (self == nullptr || original_fqn == nullptr ||
      idx >= self->manifest_.constants.size()) {
    return CallbackArgError("constant index out of bounds");
  }
  *original_fqn = self->manifest_.constants[idx].original_fqn.c_str();
  return AOTI_RUNTIME_SUCCESS;
}

AOTIRuntimeError AOTIModelContainerRunnerTpu::GetConstantDtypeCallback(
    AOTInductorModelContainerHandle handle, size_t idx, int32_t* dtype) {
  auto* self = FromHandle(handle);
  if (self == nullptr || dtype == nullptr ||
      idx >= self->manifest_.constants.size()) {
    return CallbackArgError("constant index out of bounds");
  }
  *dtype = static_cast<int32_t>(self->manifest_.constants[idx].dtype);
  return AOTI_RUNTIME_SUCCESS;
}

AOTIRuntimeError AOTIModelContainerRunnerTpu::ExtractConstantsMapCallback(
    AOTInductorModelContainerHandle handle,
    AOTInductorConstantMapHandle constant_map_handle, bool use_inactive) {
  auto* self = FromHandle(handle);
  auto* out_map = reinterpret_cast<torch::inductor::TensorConstantMap*>(
      constant_map_handle);
  if (self == nullptr || out_map == nullptr) {
    return CallbackArgError("null pointer in extract_constants_map");
  }
  return ReturnAotiError(self->ExtractConstantsMapImpl(
      out_map, use_inactive ? ConstantBufferTarget::kInactive
                            : ConstantBufferTarget::kActive));
}

AOTIRuntimeError
AOTIModelContainerRunnerTpu::UpdateUserManagedConstantBufferCallback(
    AOTInductorModelContainerHandle handle,
    AOTInductorConstantMapHandle constant_map_handle, bool use_inactive,
    bool validate_full_update) {
  auto* self = FromHandle(handle);
  const auto* const_map =
      reinterpret_cast<const torch::inductor::TensorConstantMap*>(
          constant_map_handle);
  if (self == nullptr || const_map == nullptr) {
    return CallbackArgError(
        "null pointer in update_user_managed_constant_buffer");
  }
  return ReturnAotiError(self->UpdateConstantsImpl(
      *const_map,
      use_inactive ? ConstantBufferTarget::kInactive
                   : ConstantBufferTarget::kActive,
      validate_full_update ? FullUpdateValidation::kRequired
                           : FullUpdateValidation::kSkip,
      ConstantOwnership::kUserManaged, HostTransferPolicy::kTpuOnly));
}

AOTIRuntimeError AOTIModelContainerRunnerTpu::UpdateConstantBufferCallback(
    AOTInductorModelContainerHandle handle,
    AOTInductorConstantMapHandle constant_map_handle, bool use_inactive,
    bool validate_full_update) {
  auto* self = FromHandle(handle);
  const auto* const_map =
      reinterpret_cast<const torch::inductor::TensorConstantMap*>(
          constant_map_handle);
  if (self == nullptr || const_map == nullptr) {
    return CallbackArgError("null pointer in update_constant_buffer");
  }
  return ReturnAotiError(self->UpdateConstantsImpl(
      *const_map,
      use_inactive ? ConstantBufferTarget::kInactive
                   : ConstantBufferTarget::kActive,
      validate_full_update ? FullUpdateValidation::kRequired
                           : FullUpdateValidation::kSkip,
      ConstantOwnership::kRunnerOwned, HostTransferPolicy::kTpuOnly));
}

AOTIRuntimeError
AOTIModelContainerRunnerTpu::UpdateConstantBufferFromCpuCallback(
    AOTInductorModelContainerHandle handle,
    AOTInductorConstantMapHandle constant_map_handle, bool use_inactive,
    bool validate_full_update) {
  auto* self = FromHandle(handle);
  const auto* const_map =
      reinterpret_cast<const torch::inductor::TensorConstantMap*>(
          constant_map_handle);
  if (self == nullptr || const_map == nullptr) {
    return CallbackArgError("null pointer in update_constant_buffer_from_cpu");
  }
  return ReturnAotiError(self->UpdateConstantsImpl(
      *const_map,
      use_inactive ? ConstantBufferTarget::kInactive
                   : ConstantBufferTarget::kActive,
      validate_full_update ? FullUpdateValidation::kRequired
                           : FullUpdateValidation::kSkip,
      ConstantOwnership::kRunnerOwned, HostTransferPolicy::kAllowH2dCopy));
}

AOTIRuntimeError
AOTIModelContainerRunnerTpu::UpdateInactiveConstantBufferCallback(
    AOTInductorModelContainerHandle handle,
    AOTInductorConstantMapHandle constant_map_handle) {
  auto* self = FromHandle(handle);
  const auto* const_map =
      reinterpret_cast<const torch::inductor::TensorConstantMap*>(
          constant_map_handle);
  if (self == nullptr || const_map == nullptr) {
    return CallbackArgError("null pointer in update_inactive_constant_buffer");
  }
  return ReturnAotiError(self->UpdateConstantsImpl(
      *const_map, ConstantBufferTarget::kInactive, FullUpdateValidation::kSkip,
      ConstantOwnership::kRunnerOwned, HostTransferPolicy::kTpuOnly));
}

AOTIRuntimeError AOTIModelContainerRunnerTpu::RunConstFoldCallback(
    AOTInductorModelContainerHandle /*handle*/, bool /*use_inactive*/,
    AOTInductorStreamHandle /*stream_handle*/,
    AOTIProxyExecutorHandle /*proxy_executor_handle*/) {
  return AOTI_RUNTIME_SUCCESS;
}

AOTIRuntimeError AOTIModelContainerRunnerTpu::SwapConstantBufferCallback(
    AOTInductorModelContainerHandle handle) {
  auto* self = FromHandle(handle);
  if (self == nullptr) {
    return CallbackArgError("null handle in swap_constant_buffer");
  }
  return ReturnAotiError(self->SwapConstantBufferImpl());
}

AOTIRuntimeError
AOTIModelContainerRunnerTpu::FreeInactiveConstantBufferCallback(
    AOTInductorModelContainerHandle handle) {
  auto* self = FromHandle(handle);
  if (self == nullptr) {
    return CallbackArgError("null handle in free_inactive_constant_buffer");
  }
  return ReturnAotiError(self->FreeInactiveConstantBufferImpl());
}

AOTIRuntimeError AOTIModelContainerRunnerTpu::GetCallSpecCallback(
    AOTInductorModelContainerHandle handle, const char** in_spec,
    const char** out_spec) {
  auto* self = FromHandle(handle);
  if (self == nullptr || in_spec == nullptr || out_spec == nullptr) {
    return CallbackArgError("null pointer in get_call_spec");
  }
  *in_spec = self->manifest_.in_spec.c_str();
  *out_spec = self->manifest_.out_spec.c_str();
  return AOTI_RUNTIME_SUCCESS;
}

AOTIRuntimeError AOTIModelContainerRunnerTpu::GetConstantsBlobSizeCallback(
    AOTInductorModelContainerHandle handle, uint64_t* ret_size) {
  auto* self = FromHandle(handle);
  if (self == nullptr || ret_size == nullptr) {
    return CallbackArgError("null pointer in get_constants_blob_size");
  }
  *ret_size = self->manifest_.weights_blob_size;
  return AOTI_RUNTIME_SUCCESS;
}

AOTIRuntimeError AOTIModelContainerRunnerTpu::DidCallLoadConstantsCallback(
    AOTInductorModelContainerHandle handle, bool* did_call_load_constants) {
  auto* self = FromHandle(handle);
  if (self == nullptr || did_call_load_constants == nullptr) {
    return CallbackArgError("null pointer in did_call_load_constants");
  }
  absl::MutexLock lock(self->constants_mutex_);
  *did_call_load_constants = self->did_load_constants_;
  return AOTI_RUNTIME_SUCCESS;
}

AOTIRuntimeError AOTIModelContainerRunnerTpu::UpdateConstantsFromBlobCallback(
    AOTInductorModelContainerHandle handle, const uint8_t* weight_blob_ptr) {
  auto* self = FromHandle(handle);
  if (self == nullptr) {
    return CallbackArgError("null handle in update_constants_from_blob");
  }
  return ReturnAotiError(self->UpdateConstantsFromBlobImpl(weight_blob_ptr));
}

AOTIRuntimeError AOTIModelContainerRunnerTpu::GetLastErrorCallback(
    const char** error_msg) {
  if (error_msg == nullptr) {
    return AOTI_RUNTIME_FAILURE;
  }
  *error_msg = LastAotiError().c_str();
  return AOTI_RUNTIME_SUCCESS;
}

absl::Status AOTIModelContainerRunnerTpu::UpdateConstantsFromBlobImpl(
    const uint8_t* weight_blob_ptr) {
  if (manifest_.weights_blob_size > 0 && weight_blob_ptr == nullptr) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Caller reads non-empty blob file.
               error::kInvalidArgument)
           << "weight_blob_ptr must not be null for non-empty weights blob";
  }

  std::vector<at::Tensor> uploaded;
  uploaded.reserve(manifest_.constants.size());
  std::vector<DeviceBufferRef> pending_buffers;
  pending_buffers.reserve(manifest_.constants.size());
  size_t synced_count = 0;
  // Drain every enqueued async H2D transfer on all exit paths (including
  // partial-upload or sync errors) before returning to the caller's mmap guard,
  // because PJRT reads directly from `weight_blob_ptr` with
  // kImmutableUntilTransferCompletes semantics.
  absl::Cleanup drain_pending = [&pending_buffers, &synced_count]() {
    for (size_t i = synced_count; i < pending_buffers.size(); ++i) {
      pending_buffers[i]
          .Synchronize()
          .IgnoreError();  // IGNORE_ERROR_OK=best-effort drain before returning
                           // primary status
    }
  };
  for (const ConstantSpec& spec : manifest_.constants) {
    const uint8_t* src_ptr =
        spec.blob_nbytes > 0 ? weight_blob_ptr + spec.blob_offset : nullptr;
    TT_ASSIGN_OR_RETURN(
        PendingH2dUpload upload,
        StartUploadCpuBytesToTpu(src_ptr, spec.blob_nbytes, spec.dtype,
                                 spec.shape, device_index_));
    uploaded.push_back(std::move(upload.tensor));
    if (upload.pending_buffer.has_value()) {
      pending_buffers.push_back(std::move(*upload.pending_buffer));
    }
  }
  for (; synced_count < pending_buffers.size(); ++synced_count) {
    const absl::Status sync_status =
        pending_buffers[synced_count].Synchronize();
    if (!sync_status.ok()) {
      ++synced_count;
      return sync_status;
    }
  }

  absl::MutexLock exec_lock(exec_mutex_);
  absl::MutexLock lock(constants_mutex_);
  for (size_t i = 0; i < uploaded.size(); ++i) {
    active_constants_[i] = std::move(uploaded[i]);
    user_managed_flags_[i] = false;
  }
  did_load_constants_ = AreAllConstantsDefined(active_constants_);
  return absl::OkStatus();
}

absl::StatusOr<at::Tensor> AOTIModelContainerRunnerTpu::PrepareConstantTensor(
    const ConstantSpec& spec, const at::Tensor& src,
    const ConstantOwnership ownership,
    const HostTransferPolicy transfer_policy) const {
  if (src.is_cpu()) {
    if (transfer_policy != HostTransferPolicy::kAllowH2dCopy) {
      return TT_ERROR(error::kInvalidArgument).SetIsUserMessage()
             << "expected TPU tensor for constant '" << spec.original_fqn
             << "' when allow_h2d_copy is false, got cpu";
    }
    return UploadCpuTensorToTpu(src, device_index_);
  }
  if (src.device().type() != GetPrivateUse1DeviceType() ||
      src.device().index() != device_index_) {
    return TT_ERROR(error::kInvalidArgument).SetIsUserMessage()
           << "expected constant '" << spec.original_fqn
           << "' on tpu:" << static_cast<int>(device_index_) << ", got "
           << src.device().str();
  }
  if (ownership == ConstantOwnership::kRunnerOwned) {
    at::Tensor resolved = ResolveLazyConjAndNegOnTpu(src);
    return at::clone(resolved, at::MemoryFormat::Contiguous);
  }
  if (!src.is_contiguous() || src.storage_offset() != 0) {
    return TT_ERROR(error::kInvalidArgument).SetIsUserMessage()
           << "user_managed constant '" << spec.original_fqn
           << "' must be contiguous with storage_offset 0";
  }
  return src;
}

absl::Status AOTIModelContainerRunnerTpu::StageConstantsFromMap(
    const torch::inductor::TensorConstantMap& const_map,
    const ConstantOwnership ownership, const HostTransferPolicy transfer_policy,
    std::vector<StagedConstant>& staged, std::vector<bool>& seen) const {
  staged.reserve(const_map.size());
  for (const auto& [key, tensor_ptr] : const_map) {
    const auto it = name_to_constant_idx_.find(key);
    if (it == name_to_constant_idx_.end()) {
      return TT_ERROR(error::kInvalidArgument).SetIsUserMessage()
             << "constant not found in model manifest: '" << key << "'";
    }
    const size_t idx = it->second;
    if (tensor_ptr == nullptr) {
      return TT_ERROR(  // ERROR_COV_INFEASIBLE=Python pybind map passes
                        // non-null pointers.
                 error::kInvalidArgument)
                 .SetIsUserMessage()
             << "null tensor pointer for constant '" << key << "'";
    }
    seen[idx] = true;

    const ConstantSpec& spec = manifest_.constants[idx];
    const at::Tensor& src = *tensor_ptr;
    TT_RETURN_IF_ERROR(ValidateTensorMatchesSpec(src, spec.dtype, spec.shape,
                                                 spec.original_fqn));
    TT_ASSIGN_OR_RETURN(
        at::Tensor prepared,
        PrepareConstantTensor(spec, src, ownership, transfer_policy));
    staged.push_back(
        StagedConstant{.index = idx, .tensor = std::move(prepared)});
  }
  return absl::OkStatus();
}

absl::Status AOTIModelContainerRunnerTpu::ValidateResultingBankLocked(
    const ConstantBufferTarget target, const std::vector<bool>& seen) const {
  const bool use_inactive = target == ConstantBufferTarget::kInactive;
  for (size_t i = 0; i < manifest_.constants.size(); ++i) {
    if (seen[i]) {
      continue;
    }
    const ConstantSpec& spec = manifest_.constants[i];
    if (IsZeroElementConstant(spec)) {
      continue;
    }
    if (IsOptionalInFullUpdate(spec)) {
      const bool already_available =
          use_inactive ? ((inactive_staged_flags_[i] &&
                           inactive_constants_[i].defined()) ||
                          active_constants_[i].defined())
                       : active_constants_[i].defined();
      if (already_available) {
        continue;
      }
    }
    return TT_ERROR(error::kInvalidArgument).SetIsUserMessage()
           << "missing required constant in full update: '" << spec.original_fqn
           << "'";
  }
  return absl::OkStatus();
}

void AOTIModelContainerRunnerTpu::CollectInactiveCarryOverAndEmptyUnderExecLock(
    const ConstantBufferTarget target, const std::vector<bool>& seen,
    std::vector<CarriedOverConstant>& carried_over,
    std::vector<StagedConstant>& synthesized_empty) {
  const bool use_inactive = target == ConstantBufferTarget::kInactive;
  std::vector<at::Tensor> active_snapshot;
  std::vector<bool> active_user_managed;
  std::vector<bool> inactive_staged;
  std::vector<bool> target_defined;
  {
    absl::MutexLock lock(constants_mutex_);
    target_defined = CollectDefinedFlags(use_inactive ? inactive_constants_
                                                      : active_constants_);
    if (use_inactive) {
      active_snapshot = active_constants_;
      active_user_managed = user_managed_flags_;
      inactive_staged = inactive_staged_flags_;
    }
  }
  for (size_t i = 0; i < manifest_.constants.size(); ++i) {
    if (seen[i]) {
      continue;
    }
    const ConstantSpec& spec = manifest_.constants[i];
    const bool carry_over = use_inactive && !inactive_staged[i] &&
                            IsOptionalInFullUpdate(spec) &&
                            active_snapshot[i].defined();
    if (carry_over) {
      // User-managed buffers are carried over by handle without reading their
      // StorageImpl slot, preserving caller ownership.
      if (active_user_managed[i]) {
        carried_over.push_back(CarriedOverConstant{
            .index = i,
            .tensor = active_snapshot[i],
            .ownership = ConstantOwnership::kUserManaged,
        });
      } else {
        carried_over.push_back(CarriedOverConstant{
            .index = i,
            .tensor =
                at::clone(active_snapshot[i], at::MemoryFormat::Contiguous),
            .ownership = ConstantOwnership::kRunnerOwned,
        });
      }
      continue;
    }
    if (IsZeroElementConstant(spec) && !target_defined[i]) {
      synthesized_empty.push_back(StagedConstant{
          .index = i,
          .tensor = MakeEmptyConstantTensor(spec, device_index_),
      });
    }
  }
}

void AOTIModelContainerRunnerTpu::CommitStagedConstantsUnderExecLock(
    const ConstantBufferTarget target, const ConstantOwnership ownership,
    std::vector<CarriedOverConstant>& carried_over,
    std::vector<StagedConstant>& synthesized_empty,
    std::vector<StagedConstant>& staged) {
  const bool use_inactive = target == ConstantBufferTarget::kInactive;
  const bool user_managed = ownership == ConstantOwnership::kUserManaged;
  absl::MutexLock lock(constants_mutex_);
  std::vector<at::Tensor>& dst_constants =
      use_inactive ? inactive_constants_ : active_constants_;
  std::vector<bool>& dst_user_managed =
      use_inactive ? inactive_user_managed_flags_ : user_managed_flags_;
  for (CarriedOverConstant& entry : carried_over) {
    if (!inactive_staged_flags_[entry.index]) {
      dst_constants[entry.index] = std::move(entry.tensor);
      dst_user_managed[entry.index] =
          entry.ownership == ConstantOwnership::kUserManaged;
    }
  }
  for (StagedConstant& entry : synthesized_empty) {
    if (!dst_constants[entry.index].defined()) {
      dst_constants[entry.index] = std::move(entry.tensor);
      dst_user_managed[entry.index] = false;
    }
  }
  for (StagedConstant& entry : staged) {
    dst_constants[entry.index] = std::move(entry.tensor);
    dst_user_managed[entry.index] = user_managed;
    if (use_inactive) {
      inactive_staged_flags_[entry.index] = true;
    }
  }
  if (!use_inactive) {
    did_load_constants_ = AreAllConstantsDefined(active_constants_);
  }
}

absl::Status AOTIModelContainerRunnerTpu::UpdateConstantsImpl(
    const torch::inductor::TensorConstantMap& const_map,
    const ConstantBufferTarget target, const FullUpdateValidation validation,
    const ConstantOwnership ownership,
    const HostTransferPolicy transfer_policy) {
  c10::NoGradGuard no_grad;

  // Stage independent incoming uploads/clones before taking `exec_mutex_` so
  // non-mutating executions are not blocked during H2D transfers.
  std::vector<StagedConstant> staged;
  std::vector<bool> seen(manifest_.constants.size(), false);
  TT_RETURN_IF_ERROR(StageConstantsFromMap(const_map, ownership,
                                           transfer_policy, staged, seen));

  // Serialize bank validation, carry-over cloning, and commit atomically with
  // `SwapConstantBufferImpl`, `FreeInactiveConstantBufferImpl`, other writers,
  // and executions (preserving `exec_mutex_` before `constants_mutex_`).
  absl::MutexLock exec_lock(exec_mutex_);
  if (validation == FullUpdateValidation::kRequired) {
    absl::MutexLock lock(constants_mutex_);
    TT_RETURN_IF_ERROR(ValidateResultingBankLocked(target, seen));
  }

  std::vector<CarriedOverConstant> carried_over;
  std::vector<StagedConstant> synthesized_empty;
  CollectInactiveCarryOverAndEmptyUnderExecLock(target, seen, carried_over,
                                                synthesized_empty);
  CommitStagedConstantsUnderExecLock(target, ownership, carried_over,
                                     synthesized_empty, staged);
  return absl::OkStatus();
}

absl::Status AOTIModelContainerRunnerTpu::SwapConstantBufferImpl() {
  absl::MutexLock exec_lock(exec_mutex_);
  absl::MutexLock lock(constants_mutex_);
  if (manifest_.constants.empty()) {
    return absl::OkStatus();
  }
  for (size_t i = 0; i < inactive_constants_.size(); ++i) {
    if (!inactive_constants_[i].defined()) {
      return TT_ERROR(  // ERROR_COV_INFEASIBLE=Covered by runner_tpu_test;
                        // C++-only API.
                 error::kFailedPrecondition)
                 .SetIsUserMessage()
             << "inactive constant '" << manifest_.constants[i].original_fqn
             << "' is not populated before swap";
    }
  }
  for (size_t i = 0; i < active_constants_.size(); ++i) {
    std::swap(active_constants_[i], inactive_constants_[i]);
    const bool prev_user_managed = user_managed_flags_[i];
    user_managed_flags_[i] = inactive_user_managed_flags_[i];
    inactive_user_managed_flags_[i] = prev_user_managed;
  }
  std::fill(inactive_staged_flags_.begin(), inactive_staged_flags_.end(),
            false);
  did_load_constants_ = AreAllConstantsDefined(active_constants_);
  return absl::OkStatus();
}

absl::Status AOTIModelContainerRunnerTpu::FreeInactiveConstantBufferImpl() {
  absl::MutexLock exec_lock(exec_mutex_);
  absl::MutexLock lock(constants_mutex_);
  std::fill(inactive_constants_.begin(), inactive_constants_.end(),
            at::Tensor());  // UNINITIALIZED_TENSOR_OK
  std::fill(inactive_user_managed_flags_.begin(),
            inactive_user_managed_flags_.end(), false);
  std::fill(inactive_staged_flags_.begin(), inactive_staged_flags_.end(),
            false);
  return absl::OkStatus();
}

absl::Status AOTIModelContainerRunnerTpu::ExtractConstantsMapImpl(
    torch::inductor::TensorConstantMap* out_map,
    const ConstantBufferTarget target) {
  auto snapshot = std::make_unique<std::vector<at::Tensor>>();
  std::vector<size_t> indices;
  {
    absl::ReaderMutexLock exec_lock(exec_mutex_);
    absl::MutexLock lock(constants_mutex_);
    const std::vector<at::Tensor>& constants =
        target == ConstantBufferTarget::kInactive ? inactive_constants_
                                                  : active_constants_;
    snapshot->reserve(constants.size());
    indices.reserve(constants.size());
    for (size_t i = 0; i < constants.size(); ++i) {
      if (constants[i].defined()) {
        snapshot->push_back(constants[i]);
        indices.push_back(i);
      }
    }
  }

  std::vector<at::Tensor>* owned_snapshot = nullptr;
  {
    const std::thread::id tid = std::this_thread::get_id();
    struct ThreadSnapshotCleanup {
      std::thread::id thread_id = std::this_thread::get_id();
      std::vector<std::weak_ptr<SnapshotRegistry>> registries;

      void Register(const std::shared_ptr<SnapshotRegistry>& registry) {
        registries.erase(
            std::remove_if(
                registries.begin(), registries.end(),
                [&registry](const std::weak_ptr<SnapshotRegistry>& weak) {
                  const std::shared_ptr<SnapshotRegistry> locked = weak.lock();
                  return locked == nullptr || locked == registry;
                }),
            registries.end());
        registries.push_back(registry);
      }

      ~ThreadSnapshotCleanup() {
        for (const std::weak_ptr<SnapshotRegistry>& weak : registries) {
          if (const std::shared_ptr<SnapshotRegistry> reg = weak.lock()) {
            absl::MutexLock lock(reg->mutex);
            reg->snapshots.erase(thread_id);
          }
        }
      }
    };
    thread_local  // CPP_THREAD_LOCAL_OK=per-C++-thread cleanup guard keyed
                  // by std::thread::id.
        ThreadSnapshotCleanup thread_cleanup;
    thread_cleanup.Register(snapshot_registry_);

    absl::MutexLock lock(snapshot_registry_->mutex);
    auto& slot = snapshot_registry_->snapshots[tid];
    slot = std::move(snapshot);
    owned_snapshot = slot.get();
  }

  out_map->clear();
  for (size_t k = 0; k < indices.size(); ++k) {
    out_map->emplace(manifest_.constants[indices[k]].original_fqn,
                     &(*owned_snapshot)[k]);
  }
  return absl::OkStatus();
}

std::unique_ptr<torch::inductor::AOTIModelContainerRunner>
CreateAOTIModelContainerRunnerTpu(const std::string& model_so_path,
                                  size_t num_models,
                                  const std::string& device_str,
                                  const std::string& bin_dir,
                                  bool run_single_threaded) {
  return std::make_unique<AOTIModelContainerRunnerTpu>(
      model_so_path, num_models, device_str, bin_dir, run_single_threaded);
}

#else  // !TT_TORCH_VERSION_GE(2, 12)

std::unique_ptr<torch::inductor::AOTIModelContainerRunner>
CreateAOTIModelContainerRunnerTpu(const std::string& /*model_so_path*/,
                                  size_t /*num_models*/,
                                  const std::string& /*device_str*/,
                                  const std::string& /*bin_dir*/,
                                  bool /*run_single_threaded*/) {
  TranslateTtErrorToC10Error([]() {
    TT_THROW_IF_ERROR(
        TT_ERROR(  // ERROR_COV_INFEASIBLE=Only reachable on PyTorch < 2.12
                   // builds lacking default AOTIModelContainerRunner().
            error::kPythonNotImplementedError)
            .SetIsUserMessage()
        << "tpu aotinductor runner requires PyTorch 2.12 or later");
  });
  return nullptr;
}

#endif  // TT_TORCH_VERSION_GE(2, 12)

ScopedPjRtAbiBoundaryOverrideForTesting::
    ScopedPjRtAbiBoundaryOverrideForTesting(RuntimeAbiFn runtime_abi_fn,
                                            ExecutableAbiFn executable_abi_fn) {
#if TT_TORCH_VERSION_GE(2, 12)
  auto& overrides = GetPjRtAbiBoundaryOverrides();
  absl::MutexLock lock(overrides.mutex);
  prev_runtime_abi_fn_ = std::move(overrides.runtime_abi_fn);
  prev_executable_abi_fn_ = std::move(overrides.executable_abi_fn);
  overrides.runtime_abi_fn = std::move(runtime_abi_fn);
  overrides.executable_abi_fn = std::move(executable_abi_fn);
#else
  (void)runtime_abi_fn;     // VOID_CAST_OK=unused on PyTorch < 2.12.
  (void)executable_abi_fn;  // VOID_CAST_OK=unused on PyTorch < 2.12.
#endif
}

ScopedPjRtAbiBoundaryOverrideForTesting::
    ~ScopedPjRtAbiBoundaryOverrideForTesting() {
#if TT_TORCH_VERSION_GE(2, 12)
  auto& overrides = GetPjRtAbiBoundaryOverrides();
  absl::MutexLock lock(overrides.mutex);
  overrides.runtime_abi_fn = std::move(prev_runtime_abi_fn_);
  overrides.executable_abi_fn = std::move(prev_executable_abi_fn_);
#endif
}

namespace {

torch::inductor::RegisterAOTIModelRunner register_tpu_aoti_runner(
    "tpu", &CreateAOTIModelContainerRunnerTpu);

}  // namespace

}  // namespace torch_tpu::aot
