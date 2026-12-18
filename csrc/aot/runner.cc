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
#include "absl/algorithm/container.h"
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
#include "c10/core/TensorOptions.h"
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
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_device_dimensions.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/shape.h"
#include "xla/tsl/platform/env.h"
#include "xla/xla_data.pb.h"

namespace torch_tpu::aot {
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

AOTIRuntimeError CallbackArgError(std::string_view message) {
  return ReturnAotiError(
      TT_ERROR(  // ERROR_COV_INFEASIBLE=Defensive C-ABI callback guard.
          error::kInvalidArgument)
      << message);
}

absl::StatusOr<std::string> ReadBinaryFile(std::string_view path) {
  std::string contents;
  const absl::Status status =
      tsl::ReadFileToString(tsl::Env::Default(), std::string(path), &contents);
  if (!status.ok()) {
    return TT_ERROR(error::kNotFound).SetIsUserMessage()
           << "failed to open artifact file '" << path << "'";
  }
  return contents;
}

void CollectBlobFilesRecursive(std::string_view dir,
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

absl::Status ValidateWeightsBlobFiles(std::string_view base_dir,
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

std::string_view DescribeXlaPrimitiveType(xla::PrimitiveType xla_type) {
  const absl::StatusOr<mlir::ElementType> elem_type =
      ConvertTo<mlir::ElementType>(xla_type);
  if (!elem_type.ok()) {
    return "unknown";
  }
  return ToString(ConvertTo<at::ScalarType>(*elem_type));
}

absl::Status ValidateXlaShapeMatchesSpec(
    const xla::Shape& actual, at::ScalarType expected_dtype,
    absl::Span<const int64_t> expected_shape, std::string_view label) {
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
    const TpuAotManifest& manifest) {
  if (!executable.has_parameter_device_shapes()) {
    return absl::OkStatus();
  }
  const absl::Span<const xla::Shape> param_shapes =
      executable.parameter_device_shapes();
  const size_t expected_param_count =
      manifest.pjrt_inputs.size() +
      (manifest.updates_default_generator_state ? 1 : 0);
  if (param_shapes.size() != expected_param_count) {
    return TT_ERROR(error::kInvalidArgument)
           << "expected " << expected_param_count << " executable inputs, got "
           << param_shapes.size();
  }
  for (size_t i = 0; i < manifest.pjrt_inputs.size(); ++i) {
    const PjrtInputBinding& binding = manifest.pjrt_inputs[i];
    if (binding.kind == PjrtInputKind::kConstant) {
      const ConstantSpec& spec = manifest.constants[binding.index];
      TT_RETURN_IF_ERROR(ValidateXlaShapeMatchesSpec(
          param_shapes[i], spec.dtype, spec.shape,
          absl::StrCat("constant '", spec.original_fqn, "'")));
    } else {
      const UserInputSpec& spec = manifest.user_inputs[binding.index];
      TT_RETURN_IF_ERROR(
          ValidateXlaShapeMatchesSpec(param_shapes[i], spec.dtype, spec.shape,
                                      absl::StrCat("input ", binding.index)));
    }
  }
  if (manifest.updates_default_generator_state) {
    constexpr int64_t kRngShape[1] = {2};
    TT_RETURN_IF_ERROR(
        ValidateXlaShapeMatchesSpec(param_shapes.back(), at::ScalarType::UInt64,
                                    kRngShape, "rng state input"));
  }
  return absl::OkStatus();
}

absl::Status ValidateExecutableOutputs(
    const LoadedExecutableWithMetadata& executable,
    const TpuAotManifest& manifest) {
  const absl::Span<const xla::Shape> output_shapes = executable.output_shapes();
  const size_t expected_output_count =
      manifest.mlir_output_count +
      (manifest.updates_default_generator_state ? 1 : 0);
  if (output_shapes.size() != expected_output_count) {
    return TT_ERROR(error::kInvalidArgument)
           << "expected " << expected_output_count
           << " executable outputs, got " << output_shapes.size();
  }
  for (const UserOutputSpec& spec : manifest.user_outputs) {
    TT_RETURN_IF_ERROR(ValidateXlaShapeMatchesSpec(
        output_shapes[spec.mlir_output_idx], spec.dtype, spec.shape,
        absl::StrCat("output ", spec.mlir_output_idx)));
  }
  for (const BufferMutationSpec& mut : manifest.buffer_mutations) {
    const ConstantSpec& spec = manifest.constants[mut.constant_idx];
    TT_RETURN_IF_ERROR(ValidateXlaShapeMatchesSpec(
        output_shapes[mut.mlir_output_idx], spec.dtype, spec.shape,
        absl::StrCat("buffer mutation '", spec.original_fqn, "'")));
  }
  for (const UserInputMutationSpec& mut : manifest.user_input_mutations) {
    const UserInputSpec& spec = manifest.user_inputs[mut.user_input_idx];
    TT_RETURN_IF_ERROR(ValidateXlaShapeMatchesSpec(
        output_shapes[mut.mlir_output_idx], spec.dtype, spec.shape,
        absl::StrCat("user input mutation ", mut.user_input_idx)));
  }
  if (manifest.updates_default_generator_state) {
    constexpr int64_t kRngShape[1] = {2};
    TT_RETURN_IF_ERROR(ValidateXlaShapeMatchesSpec(
        output_shapes.back(), at::ScalarType::UInt64, kRngShape,
        "rng state output"));
  }
  return absl::OkStatus();
}

absl::Status ValidateTensorMatchesSpec(const at::Tensor& tensor,
                                       at::ScalarType expected_dtype,
                                       const Dimensions& expected_shape,
                                       std::string_view label) {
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
    const uint8_t* data_ptr, uint64_t nbytes, at::ScalarType dtype,
    const Dimensions& shape, c10::DeviceIndex device_index) {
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

absl::StatusOr<at::Tensor> UploadCpuTensorToTpu(const at::Tensor& cpu_tensor,
                                                c10::DeviceIndex device_index) {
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

bool IsOptionalInFullUpdate(const ConstantSpec& spec) {
  return spec.kind == ConstantKind::kBuffer ||
         spec.kind == ConstantKind::kConstantTensor ||
         (spec.kind == ConstantKind::kParameter && spec.blob_nbytes == 0);
}

struct ResolvedSpmdContext {
  std::vector<int64_t> live_device_assignment;  // INT_VEC_OK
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

absl::StatusOr<const ProcessGroupTpu::LiveProcessGroupSnapshot*>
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
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Covered by Python SPMD AOT
                      // tests in 4B.
               error::kFailedPrecondition)
               .SetIsUserMessage()
           << "ambiguous cross-slice sub-mesh match for group '"
           << spec.group_name << "' (size " << spec.group_size << "): found "
           << candidates.size() << " live TPU process groups of matching size";
  }
  used_snapshots.insert(candidates[0]);
  return candidates[0];
}

absl::StatusOr<const ProcessGroupTpu::LiveProcessGroupSnapshot*>
MatchLiveProcessGroupBySubgroups(
    const ProcessGroupSpec& spec, bool cross_slice_submesh_recompile,
    absl::Span<const ProcessGroupTpu::LiveProcessGroupSnapshot> snapshots,
    const absl::flat_hash_map<int64_t, int64_t>& compiled_to_local,
    absl::flat_hash_set<const ProcessGroupTpu::LiveProcessGroupSnapshot*>&
        used_snapshots) {
  const ProcessGroupTpu::LiveProcessGroupSnapshot* matched = nullptr;
  if (cross_slice_submesh_recompile) {
    TT_ASSIGN_OR_RETURN(
        matched, MatchCrossSliceSnapshot(spec, snapshots, compiled_to_local,
                                         used_snapshots));
  } else {
    for (const ProcessGroupTpu::LiveProcessGroupSnapshot& snap : snapshots) {
      if (MatchesSubgroupPartition(snap.subgroup_member_world_ranks,
                                   spec.subgroups)) {
        matched = &snap;
        break;
      }
    }
  }
  if (matched == nullptr) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Covered by Python SPMD AOT
                      // tests in 4B.
               error::kFailedPrecondition)
               .SetIsUserMessage()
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
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Covered by Python SPMD AOT
                      // tests in 4B.
               error::kFailedPrecondition)
               .SetIsUserMessage()
           << "required SPMD process group '" << spec.group_name
           << "' is not registered in c10d; initialize distributed process "
              "groups before loading this AOT package";
  }
  if (pg->getSize() != spec.group_size) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Covered by Python SPMD AOT
                      // tests in 4B.
               error::kFailedPrecondition)
               .SetIsUserMessage()
           << "expected process group '" << spec.group_name << "' to have size "
           << spec.group_size << ", got " << pg->getSize();
  }
  if (!pg->hasBackendForDeviceType(GetPrivateUse1DeviceType())) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Covered by Python SPMD AOT
                      // tests in 4B.
               error::kFailedPrecondition)
               .SetIsUserMessage()
           << "process group '" << spec.group_name
           << "' does not have a TPU backend registered";
  }
  c10::intrusive_ptr<c10d::Backend> backend =
      pg->getBackend(GetPrivateUse1DeviceType());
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

const Dimensions* FindSubsliceComponentForRank(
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
      return TT_ERROR(  // ERROR_COV_INFEASIBLE=Covered by Python SPMD AOT
                        // tests in 4B.
                 error::kFailedPrecondition)
             << "expected live world rank-to-device mapping of size "
             << spmd.world_size << ", got " << live_rank_to_dev.size();
    }
    return MapWorldRanksToDevices(spmd.partition_world_ranks, live_rank_to_dev);
  }
  if (spmd.is_subslice && !spmd.component_partition_world_ranks.empty() &&
      !cross_slice_submesh_recompile && !live_rank_to_dev.empty() &&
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

absl::Status ValidateMatchedPartitionReplicaGroups(
    const SpmdSpec& spmd,
    absl::Span<const DeviceGroupList> matched_pg_subgroups,
    absl::Span<const int64_t> live_device_assignment,
    absl::Span<const int64_t> live_rank_to_dev) {
  if (live_device_assignment.empty() || live_rank_to_dev.empty()) {
    return absl::OkStatus();
  }
  absl::flat_hash_map<int64_t, int64_t> dev_to_rank;
  dev_to_rank.reserve(live_rank_to_dev.size());
  for (size_t r = 0; r < live_rank_to_dev.size(); ++r) {
    dev_to_rank.emplace(live_rank_to_dev[r], static_cast<int64_t>(r));
  }
  absl::flat_hash_map<int64_t, int64_t> rank_to_partition;
  rank_to_partition.reserve(live_device_assignment.size());
  for (size_t p = 0; p < live_device_assignment.size(); ++p) {
    const auto it = dev_to_rank.find(live_device_assignment[p]);
    if (it != dev_to_rank.end()) {
      rank_to_partition.emplace(it->second, static_cast<int64_t>(p));
    }
  }
  for (size_t idx = 0; idx < spmd.process_groups.size(); ++idx) {
    const ProcessGroupSpec& spec = spmd.process_groups[idx];
    if (spec.partition_replica_groups.empty() ||
        matched_pg_subgroups[idx].empty()) {
      continue;
    }
    if (!MatchesComponentPartitionReplicaGroups(matched_pg_subgroups[idx],
                                                spec.partition_replica_groups,
                                                rank_to_partition)) {
      return TT_ERROR(  // ERROR_COV_INFEASIBLE=Covered by Python SPMD AOT
                        // tests in 4B.
                 error::kFailedPrecondition)
                 .SetIsUserMessage()
             << "compiled partition replica groups for SPMD group '"
             << spec.group_name << "' do not match live process group topology";
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<ResolvedSpmdContext> ResolveLiveSpmdGroups(
    const SpmdSpec& spmd, CompatPolicy compat_policy,
    int64_t live_num_devices) {
  ResolvedSpmdContext resolved;
  // Keep ProcessGroupTpu references and snapshots alive while `op_das` spans
  // point into their `DeviceAssignment` vectors.
  const std::vector<ProcessGroupTpu::LiveProcessGroupSnapshot> snapshots =
      ProcessGroupTpu::GetLiveProcessGroupSnapshots();
  std::vector<c10::intrusive_ptr<ProcessGroupTpu>> live_pg_tpus;
  live_pg_tpus.reserve(spmd.process_groups.size());
  std::vector<OpDeviceAssignment> op_das;
  op_das.reserve(spmd.process_groups.size());
  std::vector<DeviceGroupList> matched_pg_subgroups;
  matched_pg_subgroups.reserve(spmd.process_groups.size());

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
  }
  absl::flat_hash_set<const ProcessGroupTpu::LiveProcessGroupSnapshot*>
      used_snapshots;

  for (const ProcessGroupSpec& spec : spmd.process_groups) {
    if (!spec.subgroups.empty()) {
      TT_ASSIGN_OR_RETURN(
          const ProcessGroupTpu::LiveProcessGroupSnapshot* matched,
          MatchLiveProcessGroupBySubgroups(spec, cross_slice_submesh_recompile,
                                           snapshots, compiled_to_local,
                                           used_snapshots));
      op_das.push_back(OpDeviceAssignment{
          .op_name = OpName::kDistributedAllReduce,
          .device_assignment = matched->device_assignment.local,
          .global_device_assignment = matched->device_assignment.global,
      });
      matched_pg_subgroups.push_back(matched->subgroup_member_world_ranks);
      continue;
    }
    TT_RETURN_IF_ERROR(ResolveRegisteredSpmdProcessGroup(
        spec, snapshots, live_pg_tpus, op_das, matched_pg_subgroups));
  }

  const absl::Span<const int64_t> live_rank_to_dev =
      snapshots.empty() ? absl::Span<const int64_t>{}
                        : absl::MakeConstSpan(GetGlobalRankToDeviceId());
  TT_ASSIGN_OR_RETURN(resolved.live_device_assignment,
                      ResolveSpmdDeviceAssignmentFromMetadata(
                          spmd, cross_slice_submesh_recompile, live_rank_to_dev,
                          compiled_to_local));

  if (resolved.live_device_assignment.empty() && !op_das.empty()) {
    TT_ASSIGN_OR_RETURN(resolved.live_device_assignment,
                        ResolveDeviceAssignment(op_das, {}));
    if (static_cast<int64_t>(resolved.live_device_assignment.size()) !=
        spmd.num_partitions) {
      return TT_ERROR(  // ERROR_COV_INFEASIBLE=Covered by Python SPMD AOT
                        // tests in 4B.
                 error::kFailedPrecondition)
             << "expected resolved process group device assignment to have "
             << spmd.num_partitions << " partitions, got "
             << resolved.live_device_assignment.size();
    }
  }

  TT_RETURN_IF_ERROR(ValidateMatchedPartitionReplicaGroups(
      spmd, matched_pg_subgroups, resolved.live_device_assignment,
      live_rank_to_dev));
  return resolved;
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
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Covered by Python SPMD AOT
                      // tests in 4B.
               error::kFailedPrecondition)
           << "cannot load sub-mesh AOT package: live process group device "
              "assignment does not form a valid contiguous TPU subslice";
  }
  const std::array<int32_t, 3> live_bounds{
      placement->bounds[0], placement->bounds[1], placement->bounds[2]};
  if (spmd.subslice_bounds.has_value() &&
      live_bounds != *spmd.subslice_bounds) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Covered by Python SPMD AOT
                      // tests in 4B.
               error::kFailedPrecondition)
           << "cannot load sub-mesh AOT package due to subslice_bounds "
              "mismatch: compiled=["
           << (*spmd.subslice_bounds)[0] << ", " << (*spmd.subslice_bounds)[1]
           << ", " << (*spmd.subslice_bounds)[2] << "] runtime=["
           << live_bounds[0] << ", " << live_bounds[1] << ", " << live_bounds[2]
           << "]";
  }
  if (!spmd.device_assignment.empty() &&
      placement->subslice_device_assignment != spmd.device_assignment) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Covered by Python SPMD AOT
                      // tests in 4B.
               error::kFailedPrecondition)
           << "cannot load sub-mesh AOT package due to device_assignment "
              "mismatch: compiled="
           << ToString(spmd.device_assignment)
           << " runtime=" << ToString(placement->subslice_device_assignment);
  }
  load_subslice_origin = placement->origin;
  load_subslice_bounds = placement->bounds;
  return absl::OkStatus();
}

SharedLoadedExecutableWithMetadata LoadVerifiedSerializedExecutable(
    xla::PjRtClient& client, std::string_view base_dir,
    const TpuAotManifest& manifest,
    const std::optional<xla::PjRtDeviceDimensions>& load_subslice_origin,
    const std::optional<xla::PjRtDeviceDimensions>& load_subslice_bounds) {
  TT_ASSIGN_OR_THROW(
      const std::string serialized,
      ReadBinaryFile(tsl::io::JoinPath(base_dir, manifest.executable_file)));
  TT_ASSIGN_OR_THROW(xla::PjRtDevice* const active_device,
                     PjrtBackend::GetInstance().GetDevice());
  TT_ASSIGN_OR_THROW(std::unique_ptr<xla::PjRtLoadedExecutable> pjrt_exec,
                     WrapXlaError(LoadSerializedExecutableAtOrigin(
                                      client, serialized, load_subslice_origin),
                                  "failed to load serialized PJRT executable"));
  const absl::Span<xla::PjRtDevice* const> exec_devices =
      pjrt_exec->addressable_devices();
  if (!exec_devices.empty() &&
      !absl::c_linear_search(exec_devices, active_device)) {
    TT_THROW_IF_ERROR(
        TT_ERROR(  // ERROR_COV_INFEASIBLE=Single-chip process binds its own TPU
                   // device; multi-chip mismatch caught by compatibility.
            error::kFailedPrecondition)
        << "serialized PJRT executable is not assigned to the active TPU "
           "device");
  }
  TT_ASSIGN_OR_THROW(SharedLoadedExecutableWithMetadata result,
                     LoadedExecutableWithMetadata::MakeShared(
                         std::move(pjrt_exec), /*argument_indices=*/{},
                         /*unbounded_dynamic_execution_metadata=*/std::nullopt,
                         load_subslice_origin, load_subslice_bounds));
  return result;
}

SharedLoadedExecutableWithMetadata RecompileFromEmbeddedStableHlo(
    const xla::PjRtClient& client, std::string_view base_dir,
    const TpuAotManifest& manifest, const RuntimeCompatibilityInfo& live_compat,
    c10::DeviceIndex device_index,
    const std::optional<ResolvedSpmdContext>& spmd_ctx) {
  TT_ASSIGN_OR_THROW(
      const std::string stablehlo_bytecode,
      ReadBinaryFile(tsl::io::JoinPath(base_dir, manifest.stablehlo_file)));
  c10::DeviceGuard guard(c10::Device(GetPrivateUse1DeviceType(), device_index));
  CompilationSpec spec = GetCompilationSpec(CompilationMode::kFastRuntime);
  if (spmd_ctx.has_value() && !spmd_ctx->live_device_assignment.empty()) {
    TT_THROW_IF_ERROR(SetDeviceAssignmentOnCompileOptions(
        spmd_ctx->live_device_assignment, *spec.xla_compile_options));
  }
  const bool runtime_is_subslice =
      manifest.spmd.has_value() && manifest.spmd->num_partitions > 1 &&
      manifest.spmd->num_partitions < live_compat.num_devices;
  if (runtime_is_subslice) {
    TT_ASSIGN_OR_THROW(const std::optional<SubslicePlacement> placement,
                       GetSubslicePlacement(client, *spec.xla_compile_options));
    if (!placement.has_value()) {
      TT_THROW_IF_ERROR(
          TT_ERROR(  // ERROR_COV_INFEASIBLE=Covered by Python SPMD AOT
                     // tests in 4B.
              error::kFailedPrecondition)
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
    std::string_view base_dir, const TpuAotManifest& manifest,
    const RuntimeCompatibilityInfo& live_compat, c10::DeviceIndex device_index,
    const std::optional<ResolvedSpmdContext>& spmd_ctx) {
  absl::Status compat_status =
      ValidateCompatibility(manifest.compatibility, live_compat);

  TT_ASSIGN_OR_THROW(xla::PjRtClient* const client,
                     PjrtBackend::GetInstance().GetClient());
  std::optional<xla::PjRtDeviceDimensions> load_subslice_origin;
  std::optional<xla::PjRtDeviceDimensions> load_subslice_bounds;
  if (compat_status.ok() && manifest.spmd.has_value()) {
    if (manifest.spmd->is_subslice) {
      // ParseSpmdSpec guarantees process_groups is non-empty when is_subslice
      // is true, so ResolveLiveSpmdGroups populates live_device_assignment.
      compat_status = ValidateSubsliceLoadPlacement(
          *client, *manifest.spmd, spmd_ctx->live_device_assignment,
          load_subslice_origin, load_subslice_bounds);
    } else if (!manifest.spmd->device_assignment.empty() &&
               spmd_ctx.has_value() &&
               !spmd_ctx->live_device_assignment.empty() &&
               spmd_ctx->live_device_assignment !=
                   manifest.spmd->device_assignment) {
      compat_status =
          TT_ERROR(  // ERROR_COV_INFEASIBLE=Covered by Python SPMD AOT tests
                     // in 4B.
              error::kFailedPrecondition)
          << "cannot load SPMD AOT package due to "
             "device_assignment mismatch: compiled="
          << ToString(manifest.spmd->device_assignment)
          << " runtime=" << ToString(spmd_ctx->live_device_assignment);
    }
  }

  if (compat_status.ok()) {
    return LoadVerifiedSerializedExecutable(*client, base_dir, manifest,
                                            load_subslice_origin,
                                            load_subslice_bounds);
  }

  if (manifest.compat_policy != CompatPolicy::kRecompileFromStableHlo) {
    TT_THROW_IF_ERROR(compat_status);
  }

  ABSL_LOG(WARNING) << compat_status.message()
                    << "; recompiling from embedded StableHLO artifact '"
                    << manifest.stablehlo_file << "'";
  return RecompileFromEmbeddedStableHlo(*client, base_dir, manifest,
                                        live_compat, device_index, spmd_ctx);
}

}  // namespace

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

void AOTIModelContainerRunnerTpu::Init(size_t num_models,
                                       const std::string& device_str,
                                       const std::string& bin_dir,
                                       bool run_single_threaded) {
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
  std::optional<ResolvedSpmdContext> spmd_ctx;
  if (manifest_.spmd.has_value()) {
    TT_ASSIGN_OR_THROW(spmd_ctx, ResolveLiveSpmdGroups(
                                     *manifest_.spmd, manifest_.compat_policy,
                                     live_compat.num_devices));
  }
  executable_.emplace(LoadOrRecompileExecutable(
      base_dir, manifest_, live_compat, device_index_, spmd_ctx));
  TT_THROW_IF_ERROR(ValidateExecutableInputs(**executable_, manifest_));
  TT_THROW_IF_ERROR(ValidateExecutableOutputs(**executable_, manifest_));
  output_reconstructor_.emplace(manifest_.user_outputs,
                                manifest_.buffer_mutations);

  {
    absl::MutexLock lock(constants_mutex_);
    active_constants_.resize(manifest_.constants.size());
    user_managed_flags_.assign(manifest_.constants.size(), false);
    inactive_constants_.resize(manifest_.constants.size());
    inactive_user_managed_flags_.assign(manifest_.constants.size(), false);
    inactive_staged_flags_.assign(manifest_.constants.size(), false);
  }
  if (manifest_.weights_blob_size == 0 && !manifest_.constants.empty()) {
    TT_THROW_IF_ERROR(UpdateConstantsFromBlobImpl(/*weight_blob_ptr=*/nullptr));
  }
  for (size_t i = 0; i < manifest_.constants.size(); ++i) {
    name_to_constant_idx_.emplace(manifest_.constants[i].name, i);
  }

  RegisterCallbacks();
  LoadRankWeightShardIfConfigured(base_dir);
}

void AOTIModelContainerRunnerTpu::LoadRankWeightShardIfConfigured(
    std::string_view base_dir) {
  if (!manifest_.spmd.has_value() ||
      manifest_.spmd->rank_weights_file_template.empty()) {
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
  TT_CHECK_THROW(  // ERROR_COV_INFEASIBLE=Covered by Python SPMD AOT tests
                   // in 4B.
      world_rank >= 0 && world_rank < manifest_.spmd->world_size,
      error::kFailedPrecondition)
      << "expected world rank in [0, " << manifest_.spmd->world_size
      << ") for sharded weights, got " << world_rank;
  const std::string resolved_rel =
      absl::StrReplaceAll(manifest_.spmd->rank_weights_file_template,
                          {{"{rank}", absl::StrCat(world_rank)}});
  TT_THROW_IF_ERROR(ValidateRelativeArtifactPath(resolved_rel));
  const std::string shard_path = tsl::io::JoinPath(base_dir, resolved_rel);
  uint64_t actual_size = 0;
  const absl::Status stat_status =
      tsl::Env::Default()->GetFileSize(shard_path, &actual_size);
  if (!stat_status.ok()) {
    TT_THROW_IF_ERROR(TT_ERROR(  // ERROR_COV_INFEASIBLE=Covered by Python SPMD
                                 // AOT tests in 4B.
                          error::kNotFound)
                          .SetIsUserMessage()
                      << "cannot read rank weight shard file '" << shard_path
                      << "'");
  }
  TT_CHECK_THROW(  // ERROR_COV_INFEASIBLE=Covered by Python SPMD AOT tests
                   // in 4B.
      actual_size == manifest_.weights_blob_size, error::kInvalidArgument)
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
#if TT_TORCH_VERSION_GE(2, 12)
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
#if TT_TORCH_VERSION_GE(2, 13)
  did_call_load_constants_func_ = &DidCallLoadConstantsCallback;
#endif
}

std::vector<at::Tensor> AOTIModelContainerRunnerTpu::run_impl(
    std::vector<AtenTensorHandle>& input_handles, void* /*stream_handle*/) {
  return TranslateTtErrorToC10Error(
      [this, &input_handles]() { return RunImpl(input_handles); });
}

std::vector<at::Tensor> AOTIModelContainerRunnerTpu::PrepareUserInputs(
    absl::Span<const at::Tensor> user_inputs) const {
  std::vector<at::Tensor> prepared_inputs;
  prepared_inputs.reserve(user_inputs.size());
  for (size_t i = 0; i < user_inputs.size(); ++i) {
    const at::Tensor& input = user_inputs[i];
    const UserInputSpec& spec = manifest_.user_inputs[i];
    TT_THROW_IF_ERROR(ValidateTensorMatchesSpec(
        input, spec.dtype, spec.shape,
        spec.name.empty() ? absl::StrCat("input[", i, "]") : spec.name));
    TT_CHECK_THROW(input.device().type() == GetPrivateUse1DeviceType() &&
                       input.device().index() == device_index_,
                   error::kInvalidArgument)
        << "expected user input " << i
        << " on TPU device tpu:" << static_cast<int>(device_index_) << ", got "
        << input.device().str();
    if (!input.is_contiguous() || input.storage_offset() != 0) {
      prepared_inputs.push_back(at::clone(input, at::MemoryFormat::Contiguous));
    } else {
      prepared_inputs.push_back(input);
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
  }
  return constants_snapshot;
}

std::vector<at::Tensor>
AOTIModelContainerRunnerTpu::ExecuteWithOptionalRngState(
    absl::Span<const at::Tensor> constants_snapshot,
    absl::Span<const at::Tensor> prepared_inputs) {
  absl::InlinedVector<const at::Tensor*, 128> arg_ptrs;
  arg_ptrs.reserve(manifest_.pjrt_inputs.size() +
                   (manifest_.updates_default_generator_state ? 1 : 0));
  for (const PjrtInputBinding& binding : manifest_.pjrt_inputs) {
    if (binding.kind == PjrtInputKind::kConstant) {
      arg_ptrs.push_back(&constants_snapshot[binding.index]);
    } else {
      arg_ptrs.push_back(&prepared_inputs[binding.index]);
    }
  }

  if (!manifest_.updates_default_generator_state) {
    std::vector<at::Tensor> outputs =
        ExecuteCompiledModel(*executable_, arg_ptrs);
    TT_CHECK_THROW(  // ERROR_COV_INFEASIBLE=Validated against compiled
                     // executable in Init.
        outputs.size() == manifest_.mlir_output_count, error::kInternal)
        << "expected " << manifest_.mlir_output_count << " PJRT outputs, got "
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
  std::vector<at::Tensor> outputs =
      ExecuteCompiledModel(*executable_, arg_ptrs);
  TT_CHECK_THROW(  // ERROR_COV_INFEASIBLE=Validated against compiled
                   // executable in Init.
      outputs.size() == manifest_.mlir_output_count + 1, error::kInternal)
      << "expected " << manifest_.mlir_output_count + 1
      << " PJRT outputs (including RNG state), got " << outputs.size();
  TT_THROW_IF_ERROR(
      SetDeviceGeneratorStateTensor(*default_gen, std::move(outputs.back())));
  outputs.pop_back();
  return outputs;
}

void AOTIModelContainerRunnerTpu::ApplyOutputMutations(
    absl::Span<const at::Tensor> outputs, absl::Span<at::Tensor> user_inputs) {
  if (!manifest_.buffer_mutations.empty()) {
    absl::MutexLock lock(constants_mutex_);
    for (const BufferMutationSpec& mut : manifest_.buffer_mutations) {
      if (user_managed_flags_[mut.constant_idx]) {
        active_constants_[mut.constant_idx].copy_(outputs[mut.mlir_output_idx]);
      } else {
        active_constants_[mut.constant_idx] = outputs[mut.mlir_output_idx];
      }
    }
  }

  for (const UserInputMutationSpec& mut : manifest_.user_input_mutations) {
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

  TT_CHECK_THROW(user_inputs.size() == manifest_.user_inputs.size(),
                 error::kInvalidArgument)
      << "expected " << manifest_.user_inputs.size()
      << " user input tensors, got " << user_inputs.size();

  c10::DeviceGuard device_guard(
      c10::Device(GetPrivateUse1DeviceType(), device_index_));

  const std::vector<at::Tensor> prepared_inputs =
      PrepareUserInputs(user_inputs);

  std::optional<absl::MutexLock> exclusive_exec_lock;
  std::optional<absl::ReaderMutexLock> shared_exec_lock;
  if (!manifest_.buffer_mutations.empty()) {
    exclusive_exec_lock.emplace(exec_mutex_);
  } else {
    shared_exec_lock.emplace(exec_mutex_);
  }

  const std::vector<at::Tensor> constants_snapshot = SnapshotActiveConstants();
  std::vector<at::Tensor> outputs =
      ExecuteWithOptionalRngState(constants_snapshot, prepared_inputs);
  ApplyOutputMutations(outputs, absl::MakeSpan(user_inputs));

  TT_ASSIGN_OR_THROW(
      std::vector<at::Tensor> user_outputs,
      output_reconstructor_->Reconstruct(absl::MakeSpan(outputs)));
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
  *ret_num_outputs = self->manifest_.user_outputs.size();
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
  did_load_constants_ = true;
  return absl::OkStatus();
}

absl::StatusOr<at::Tensor> AOTIModelContainerRunnerTpu::PrepareConstantTensor(
    const ConstantSpec& spec, const at::Tensor& src, const bool user_managed,
    const bool allow_h2d_copy) const {
  if (src.is_cpu()) {
    if (!allow_h2d_copy) {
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
  if (!user_managed) {
    return at::clone(src, at::MemoryFormat::Contiguous);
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
    const bool user_managed, const bool allow_h2d_copy,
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
        PrepareConstantTensor(spec, src, user_managed, allow_h2d_copy));
    staged.push_back(
        StagedConstant{.index = idx, .tensor = std::move(prepared)});
  }
  return absl::OkStatus();
}

absl::Status AOTIModelContainerRunnerTpu::ValidateRequiredConstants(
    const std::vector<bool>& seen) const {
  for (size_t i = 0; i < manifest_.constants.size(); ++i) {
    if (!seen[i] && !IsOptionalInFullUpdate(manifest_.constants[i])) {
      return TT_ERROR(error::kInvalidArgument).SetIsUserMessage()
             << "missing required constant in full update: '"
             << manifest_.constants[i].original_fqn << "'";
    }
  }
  return absl::OkStatus();
}

std::vector<AOTIModelContainerRunnerTpu::CarriedOverConstant>
AOTIModelContainerRunnerTpu::CollectCarriedOverConstants(
    const std::vector<bool>& seen) {
  // Hold exec_mutex_ in shared mode across both the active_constants_ snapshot
  // and at::clone so mutating RunImpl (exclusive lock) and
  // SwapConstantBufferImpl cannot donate or swap runner-owned storage
  // concurrently, without blocking non-mutating RunImpl calls.
  absl::ReaderMutexLock exec_lock(exec_mutex_);
  std::vector<at::Tensor> active_snapshot;
  std::vector<bool> active_user_managed;
  std::vector<bool> inactive_staged;
  {
    absl::MutexLock lock(constants_mutex_);
    active_snapshot = active_constants_;
    active_user_managed = user_managed_flags_;
    inactive_staged = inactive_staged_flags_;
  }
  std::vector<CarriedOverConstant> carried_over;
  for (size_t i = 0; i < manifest_.constants.size(); ++i) {
    if (seen[i] || inactive_staged[i] ||
        !IsOptionalInFullUpdate(manifest_.constants[i]) ||
        !active_snapshot[i].defined()) {
      continue;
    }
    const bool slot_user_managed = active_user_managed[i];
    // User-managed buffers are carried over by handle without reading their
    // StorageImpl slot, avoiding any race with concurrent RunImpl `.copy_()`.
    at::Tensor copied =
        slot_user_managed
            ? active_snapshot[i]
            : at::clone(active_snapshot[i], at::MemoryFormat::Contiguous);
    carried_over.push_back(CarriedOverConstant{
        .index = i,
        .tensor = std::move(copied),
        .user_managed = slot_user_managed,
    });
  }
  return carried_over;
}

void AOTIModelContainerRunnerTpu::CommitStagedConstants(
    const bool use_inactive, const bool user_managed,
    std::vector<CarriedOverConstant>& carried_over,
    std::vector<StagedConstant>& staged) {
  std::optional<absl::MutexLock> exec_lock;
  if (!use_inactive) {
    exec_lock.emplace(exec_mutex_);
  }
  absl::MutexLock lock(constants_mutex_);
  std::vector<at::Tensor>& dst_constants =
      use_inactive ? inactive_constants_ : active_constants_;
  std::vector<bool>& dst_user_managed =
      use_inactive ? inactive_user_managed_flags_ : user_managed_flags_;
  for (CarriedOverConstant& entry : carried_over) {
    if (!inactive_staged_flags_[entry.index]) {
      dst_constants[entry.index] = std::move(entry.tensor);
      dst_user_managed[entry.index] = entry.user_managed;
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
    did_load_constants_ = true;
  }
}

absl::Status AOTIModelContainerRunnerTpu::UpdateConstantsImpl(
    const torch::inductor::TensorConstantMap& const_map,
    const ConstantBufferTarget target, const FullUpdateValidation validation,
    const ConstantOwnership ownership,
    const HostTransferPolicy transfer_policy) {
  c10::NoGradGuard no_grad;
  const bool user_managed = ownership == ConstantOwnership::kUserManaged;
  const bool allow_h2d_copy =
      transfer_policy == HostTransferPolicy::kAllowH2dCopy;
  const bool use_inactive = target == ConstantBufferTarget::kInactive;

  std::vector<StagedConstant> staged;
  std::vector<bool> seen(manifest_.constants.size(), false);
  TT_RETURN_IF_ERROR(StageConstantsFromMap(const_map, user_managed,
                                           allow_h2d_copy, staged, seen));

  if (validation == FullUpdateValidation::kRequired) {
    TT_RETURN_IF_ERROR(ValidateRequiredConstants(seen));
  }

  // Match upstream AOTInductorModelContainer: when staging into the inactive
  // buffer, carry over omitted buffers / tensor constants / 0-byte parameters
  // from active constants (for slots not already populated in inactive) while
  // preserving each carried-over slot's ownership flag so a subsequent
  // swap_constant_buffer() succeeds without clobbering incremental updates or
  // aliasing runner-owned mutable buffers.
  std::vector<CarriedOverConstant> carried_over;
  if (use_inactive) {
    carried_over = CollectCarriedOverConstants(seen);
  }

  CommitStagedConstants(use_inactive, user_managed, carried_over, staged);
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
  did_load_constants_ = true;
  return absl::OkStatus();
}

absl::Status AOTIModelContainerRunnerTpu::FreeInactiveConstantBufferImpl() {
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

namespace {

torch::inductor::RegisterAOTIModelRunner register_tpu_aoti_runner(
    "tpu", &CreateAOTIModelContainerRunnerTpu);

}  // namespace
}  // namespace torch_tpu::aot
