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
#include "ATen/ops/clone.h"
#include "ATen/ops/empty.h"
#include "ATen/ops/neg.h"
#include "absl/algorithm/container.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "c10/core/Device.h"
#include "c10/core/DeviceGuard.h"
#include "c10/core/GradMode.h"
#include "c10/core/ScalarType.h"
#include "c10/core/TensorOptions.h"
#include "csrc/aot/compatibility.h"
#include "csrc/aot/manifest.h"
#include "csrc/aot/output_reconstructor.h"
#include "csrc/common/compilation.h"
#include "csrc/common/compilation_spec.h"
#include "csrc/common/device_type.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/macro_utils.h"
#include "csrc/common/status_builder.h"
#include "csrc/common/to_string.h"
#include "csrc/common/tpu_subslice_utils.h"
#include "csrc/common/utils.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/device_gen_impl.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/internal/compile/compiled_mode.h"
#include "csrc/pjrt/pjrt_state.h"
#include "csrc/pjrt/pjrt_transfer.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "torch/csrc/inductor/aoti_runner/model_container_runner.h"
#include "torch/csrc/inductor/aoti_runtime/interface.h"
#include "torch/csrc/inductor/aoti_runtime/utils.h"
#include "torch/csrc/inductor/aoti_torch/c/macros.h"
#include "torch/csrc/inductor/aoti_torch/tensor_converter.h"
#include "torch/headeronly/core/MemoryFormat.h"
#include "torch/headeronly/core/ScalarType.h"
#include "tsl/platform/path.h"
#include "xla/pjrt/pjrt_client.h"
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
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Covered by Python AOT tests in 3C.
               error::kNotFound)
               .SetIsUserMessage()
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
      return TT_ERROR(  // ERROR_COV_INFEASIBLE=Covered by Python AOT tests in
                        // 3C.
                 error::kFailedPrecondition)
             << "unexpected weights blob file in package when manifest "
                "weights_blob_file is empty";
    }
    return absl::OkStatus();
  }

  if (found_blobs.size() > 1) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Covered by Python AOT tests in 3C.
               error::kFailedPrecondition)
           << "expected at most 1 weights blob file in package, got "
           << found_blobs.size();
  }

  const std::string expected_blob_path = tsl::io::CleanPath(
      tsl::io::JoinPath(clean_base, manifest.weights_blob_file));
  uint64_t actual_size = 0;
  if (!tsl::Env::Default()
           ->GetFileSize(expected_blob_path, &actual_size)
           .ok()) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Covered by Python AOT tests in 3C.
               error::kNotFound)
               .SetIsUserMessage()
           << "weights blob file '" << expected_blob_path
           << "' not found or unreadable";
  }
  if (actual_size < manifest.weights_blob_size) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Covered by Python AOT tests in 3C.
               error::kFailedPrecondition)
               .SetIsUserMessage()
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
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Covered by Python AOT tests in 3C.
               error::kInvalidArgument)
               .SetIsUserMessage()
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
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Covered by Python AOT tests in 3C.
               error::kInvalidArgument)
               .SetIsUserMessage()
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
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Covered by Python AOT tests in 3C.
               error::kInvalidArgument)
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

absl::Status ValidateExecutableOutputs(
    const LoadedExecutableWithMetadata& executable,
    const TpuAotManifest& manifest) {
  const absl::Span<const xla::Shape> output_shapes = executable.output_shapes();
  const size_t expected_output_count =
      manifest.mlir_output_count +
      (manifest.updates_default_generator_state ? 1 : 0);
  if (output_shapes.size() != expected_output_count) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Covered by Python AOT tests in 3C.
               error::kInvalidArgument)
           << "expected " << expected_output_count
           << " executable outputs, got " << output_shapes.size();
  }
  for (const UserOutputSpec& spec : manifest.user_outputs) {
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
                                       const at::ScalarType expected_dtype,
                                       const Dimensions& expected_shape,
                                       const std::string_view label) {
  if (!tensor.defined()) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Python always supplies defined
                      // tensors.
               error::kInvalidArgument)
               .SetIsUserMessage()
           << "tensor for " << label << " must be defined";
  }
  if (tensor.scalar_type() != expected_dtype) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Covered by Python AOT tests in 3C.
               error::kInvalidArgument)
               .SetIsUserMessage()
           << "expected dtype " << ToString(expected_dtype) << " for " << label
           << ", got " << ToString(tensor.scalar_type());
  }
  const at::IntArrayRef expected_sizes(expected_shape.data(),
                                       expected_shape.size());
  if (tensor.sizes() != expected_sizes) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Covered by Python AOT tests in 3C.
               error::kInvalidArgument)
               .SetIsUserMessage()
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

SharedLoadedExecutableWithMetadata LoadOrRecompileExecutable(
    const std::string_view base_dir, const TpuAotManifest& manifest,
    const c10::DeviceIndex device_index) {
  TT_ASSIGN_OR_THROW(const RuntimeCompatibilityInfo live_compat,
                     CollectRuntimeCompatibilityInfo());
  const absl::Status compat_status =
      ValidateCompatibility(manifest.compatibility, live_compat);

  if (compat_status.ok()) {
    TT_ASSIGN_OR_THROW(
        const std::string serialized,
        ReadBinaryFile(tsl::io::JoinPath(base_dir, manifest.executable_file)));
    TT_ASSIGN_OR_THROW(xla::PjRtClient* const client,
                       PjrtBackend::GetInstance().GetClient());
    TT_ASSIGN_OR_THROW(xla::PjRtDevice* const active_device,
                       PjrtBackend::GetInstance().GetDevice());
    TT_ASSIGN_OR_THROW(
        std::unique_ptr<xla::PjRtLoadedExecutable> pjrt_exec,
        WrapXlaError(
            LoadSerializedExecutableAtOrigin(*client, serialized, std::nullopt),
            "failed to load serialized PJRT executable"));
    const absl::Span<xla::PjRtDevice* const> exec_devices =
        pjrt_exec->addressable_devices();
    if (!exec_devices.empty() &&
        !absl::c_linear_search(exec_devices, active_device)) {
      TT_THROW_IF_ERROR(
          TT_ERROR(  // ERROR_COV_INFEASIBLE=Single-chip process binds its own
                     // TPU device; multi-chip mismatch caught by compatibility.
              error::kFailedPrecondition)
          << "serialized PJRT executable is not assigned to the active TPU "
             "device");
    }
    TT_ASSIGN_OR_THROW(
        SharedLoadedExecutableWithMetadata result,
        LoadedExecutableWithMetadata::MakeShared(std::move(pjrt_exec)));
    return result;
  }

  if (manifest.compat_policy != CompatPolicy::kRecompileFromStableHlo) {
    TT_THROW_IF_ERROR(compat_status);
  }

  ABSL_LOG(WARNING) << compat_status.message()
                    << "; recompiling from embedded StableHLO artifact '"
                    << manifest.stablehlo_file << "'";
  TT_ASSIGN_OR_THROW(
      const std::string stablehlo_bytecode,
      ReadBinaryFile(tsl::io::JoinPath(base_dir, manifest.stablehlo_file)));
  c10::DeviceGuard guard(c10::Device(GetPrivateUse1DeviceType(), device_index));
  CompilationSpec spec = GetCompilationSpec(CompilationMode::kFastRuntime);
  TT_ASSIGN_OR_THROW(
      SharedLoadedExecutableWithMetadata result,
      CompileMlirExecutable(stablehlo_bytecode,
                            std::move(spec.xla_compile_options)));
  return result;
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
  TT_CHECK_THROW(  // ERROR_COV_INFEASIBLE=Covered by Python AOT tests in 3C.
      device_index_ == 0, error::kInvalidArgument)
      << "expected TPU device index 0, got " << static_cast<int>(device_index_);

  const std::string base_dir = tsl::io::CleanPath(bin_dir);
  TT_ASSIGN_OR_THROW(manifest_, LoadTpuAotManifestFromFile(tsl::io::JoinPath(
                                    base_dir, "tpu_manifest.json")));
  TT_THROW_IF_ERROR(ValidateWeightsBlobFiles(base_dir, manifest_));
  executable_.emplace(
      LoadOrRecompileExecutable(base_dir, manifest_, device_index_));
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

  RegisterCallbacks();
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
    TT_CHECK_THROW(  // ERROR_COV_INFEASIBLE=Covered by Python AOT tests in 3C.
        input.device().type() == GetPrivateUse1DeviceType() &&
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
    TT_CHECK_THROW(  // ERROR_COV_INFEASIBLE=Covered by Python AOT tests in 3C.
        constants_snapshot[i].defined(), error::kFailedPrecondition)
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

  TT_CHECK_THROW(  // ERROR_COV_INFEASIBLE=Covered by Python AOT tests in 3C.
      user_inputs.size() == manifest_.user_inputs.size(),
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
      output_reconstructor_->Reconstruct(absl::MakeSpan(outputs),
                                         absl::MakeConstSpan(user_inputs)));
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
  did_load_constants_ = AreAllConstantsDefined(active_constants_);
  return absl::OkStatus();
}

absl::StatusOr<at::Tensor> AOTIModelContainerRunnerTpu::PrepareConstantTensor(
    const ConstantSpec& spec, const at::Tensor& src,
    const ConstantOwnership ownership,
    const HostTransferPolicy transfer_policy) const {
  if (src.is_cpu()) {
    if (transfer_policy != HostTransferPolicy::kAllowH2dCopy) {
      return TT_ERROR(  // ERROR_COV_INFEASIBLE=Covered by Python AOT tests in
                        // 3C.
                 error::kInvalidArgument)
                 .SetIsUserMessage()
             << "expected TPU tensor for constant '" << spec.original_fqn
             << "' when allow_h2d_copy is false, got cpu";
    }
    return UploadCpuTensorToTpu(src, device_index_);
  }
  if (src.device().type() != GetPrivateUse1DeviceType() ||
      src.device().index() != device_index_) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Covered by Python AOT tests in 3C.
               error::kInvalidArgument)
               .SetIsUserMessage()
           << "expected constant '" << spec.original_fqn
           << "' on tpu:" << static_cast<int>(device_index_) << ", got "
           << src.device().str();
  }
  if (ownership == ConstantOwnership::kRunnerOwned) {
    at::Tensor resolved = ResolveLazyConjAndNegOnTpu(src);
    return at::clone(resolved, at::MemoryFormat::Contiguous);
  }
  if (!src.is_contiguous() || src.storage_offset() != 0) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Covered by Python AOT tests in 3C.
               error::kInvalidArgument)
               .SetIsUserMessage()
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
      return TT_ERROR(  // ERROR_COV_INFEASIBLE=Covered by Python AOT tests in
                        // 3C.
                 error::kInvalidArgument)
                 .SetIsUserMessage()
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
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Covered by Python AOT tests in 3C.
               error::kInvalidArgument)
               .SetIsUserMessage()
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

namespace {

torch::inductor::RegisterAOTIModelRunner register_tpu_aoti_runner(
    "tpu", &CreateAOTIModelContainerRunnerTpu);

}  // namespace

}  // namespace torch_tpu::aot
