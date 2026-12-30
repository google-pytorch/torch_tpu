/* Copyright 2026 Google LLC

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/TensorBody.h"
#include "ATen/ops/from_blob.h"
#include "absl/algorithm/container.h"
#include "absl/base/thread_annotations.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/strip.h"
#include "absl/synchronization/mutex.h"
#include "c10/core/ScalarType.h"
#include "csrc/aot/manifest.h"
#include "csrc/common/compilation.h"
#include "csrc/common/device_type.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/macro_utils.h"
#include "csrc/common/to_string.h"
#include "csrc/common/tpu_subslice_utils.h"
#include "csrc/common/utils.h"
#include "csrc/internal/compile/compiled_mode.h"
#include "csrc/pjrt/pjrt_state.h"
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
#include "xla/tsl/platform/env.h"

// PyTorch 2.12 is the first release that lets a runner defined outside PyTorch
// derive from `AOTIModelContainerRunner`.
#if TT_TORCH_VERSION_GE(2, 12)

namespace torch_tpu {
namespace {

// Fails an AOTInductor model callback that the TPU runner does not implement
// yet.
template <typename... Args>
AOTIRuntimeError Unsupported(Args...) {
  return AOTI_RUNTIME_FAILURE;
}

[[nodiscard]] std::string ReadPackageFile(const std::string& path) {
  std::string contents;
  TT_CHECK_THROW(
      tsl::ReadFileToString(tsl::Env::Default(), path, &contents).ok(),
      error::kNotFound)
          .SetIsUserMessage()
      << "failed to read package file '" << path << "'";
  return contents;
}

// What the runner uses from a package.
struct Package {
  TpuAotManifest manifest;
  SharedLoadedExecutableWithMetadata executable;
};

// Loads the package of the model that the empty `<model>.wrapper.so` at
// `model_so_path` marks for PyTorch's package loader: `tpu_manifest.json` and
// the serialized executable `<model>.pjrt`, in the same directory.
[[nodiscard]] Package LoadPackage(const std::string& model_so_path) {
  const std::string_view directory = tsl::io::Dirname(model_so_path);
  TpuAotManifest manifest = LoadAndValidateManifest(
      ReadPackageFile(tsl::io::JoinPath(directory, "tpu_manifest.json")));
  // PyTorch's package loader finds the files of a model by its name, so the
  // manifest must name the same files.
  const std::string_view model =
      absl::StripSuffix(tsl::io::Basename(model_so_path), ".wrapper.so");
  const std::string executable_file = absl::StrCat(model, ".pjrt");
  // A package whose constants have no data has no weights file.
  const std::string weights_file = manifest.weights_blob_size == 0
                                       ? ""
                                       : absl::StrCat(model, "_weights.blob");
  TT_CHECK_THROW(manifest.model_name == model &&
                     manifest.executable_file == executable_file &&
                     manifest.weights_blob_file == weights_file,
                 error::kInvalidArgument)
          .SetIsUserMessage()
      << "expected the manifest of model '" << model << "' to name executable '"
      << executable_file << "' and weights '" << weights_file
      << "', got model '" << manifest.model_name << "', executable '"
      << manifest.executable_file << "' and weights '"
      << manifest.weights_blob_file << "'";
  if (manifest.weights_blob_size > 0) {
    // PyTorch maps `weights_blob_size` bytes of the weights file without
    // checking that the file has them.
    const std::string path = tsl::io::JoinPath(directory, weights_file);
    uint64_t size = 0;
    const bool found = tsl::Env::Default()->GetFileSize(path, &size).ok();
    TT_CHECK_THROW(
        found && size >= static_cast<uint64_t>(manifest.weights_blob_size),
        error::kInvalidArgument)
            .SetIsUserMessage()
        << "expected package file '" << path << "' to have at least "
        << manifest.weights_blob_size << " bytes, got "
        << (found ? absl::StrCat(size, " bytes") : "no such file");
  }
  const std::string serialized =
      ReadPackageFile(tsl::io::JoinPath(directory, executable_file));
  TT_ASSIGN_OR_THROW(xla::PjRtClient* const client,
                     PjrtBackend::GetInstance().GetClient());
  TT_ASSIGN_OR_THROW(
      std::unique_ptr<xla::PjRtLoadedExecutable> executable,
      WrapXlaError(LoadSerializedExecutableAtOrigin(
                       *client, serialized, /*subslice_origin=*/std::nullopt),
                   /*context=*/"failed to load serialized executable"));
  TT_ASSIGN_OR_THROW(
      SharedLoadedExecutableWithMetadata result,
      LoadedExecutableWithMetadata::MakeShared(std::move(executable)));
  return {.manifest = std::move(manifest), .executable = std::move(result)};
}

// Runs a packaged TPU executable for PyTorch's `AOTIModelPackageLoader`, which
// creates this runner for a package whose `AOTI_DEVICE_KEY` metadata is "tpu".
class AOTIModelContainerRunnerTpu final
    : public torch::inductor::AOTIModelContainerRunner {
 public:
  explicit AOTIModelContainerRunnerTpu(const std::string& model_so_path)
      : package_(TranslateTtErrorToC10Error(LoadPackage, model_so_path)) {
    container_handle_ = reinterpret_cast<AOTInductorModelContainerHandle>(this);
    get_call_spec_func_ = &GetCallSpec;
    get_num_constants_func_ = [](const AOTInductorModelContainerHandle handle,
                                 size_t* const num_constants) {
      *num_constants = GetManifest(handle).constants.size();
      return AOTI_RUNTIME_SUCCESS;
    };
    get_constant_name_func_ = [](const AOTInductorModelContainerHandle handle,
                                 const size_t index, const char** const name) {
      *name = GetManifest(handle).constants[index].name.c_str();
      return AOTI_RUNTIME_SUCCESS;
    };
    get_constant_original_fqn_func_ =
        [](const AOTInductorModelContainerHandle handle, const size_t index,
           const char** const name) {
          *name = GetManifest(handle).constants[index].original_fqn.c_str();
          return AOTI_RUNTIME_SUCCESS;
        };
    get_constant_dtype_func_ = [](const AOTInductorModelContainerHandle handle,
                                  const size_t index, int32_t* const dtype) {
      *dtype = static_cast<int32_t>(GetManifest(handle).constants[index].dtype);
      return AOTI_RUNTIME_SUCCESS;
    };
    get_constants_blob_size_func_ =
        [](const AOTInductorModelContainerHandle handle, uint64_t* const size) {
          *size = GetManifest(handle).weights_blob_size;
          return AOTI_RUNTIME_SUCCESS;
        };
    update_constants_from_blob_func_ =
        [](const AOTInductorModelContainerHandle handle,
           const uint8_t* const weights) {
          auto* const runner =
              reinterpret_cast<AOTIModelContainerRunnerTpu*>(handle);
          // The runner keeps all the constants or none, if a copy fails.
          std::vector<at::Tensor> constants;
          for (const ConstantSpec& constant : GetManifest(handle).constants) {
            // `from_blob()` takes a mutable pointer, but the copy to TPU only
            // reads the data, and blocks until it has: PyTorch unmaps the
            // weights as soon as this returns.
            constants.push_back(
                at::from_blob(
                    const_cast<uint8_t*>(weights) + constant.blob_offset,
                    constant.shape, at::TensorOptions().dtype(constant.dtype))
                    .to(at::TensorOptions().device(
                        GetPrivateUse1DeviceType())));
          }
          absl::MutexLock lock(runner->constants_mutex_);
          runner->constants_ = std::move(constants);
          return AOTI_RUNTIME_SUCCESS;
        };
    // The base class calls these callbacks without checking them for null.
    extract_constants_map_func_ = &Unsupported;
    update_user_managed_constant_buffer_func_ = &Unsupported;
    update_constant_buffer_func_ = &Unsupported;
    update_inactive_constant_buffer_func_ = &Unsupported;
    run_const_fold_func_ = &Unsupported;
    swap_constant_buffer_func_ = &Unsupported;
    // PyTorch only loads the weights of a package that has a weights file.
    if (package_.manifest.weights_blob_size == 0) {
      update_constants_from_blob_func_(container_handle_, /*weights=*/nullptr);
    }
  }

 protected:
  std::vector<at::Tensor> run_impl(std::vector<AtenTensorHandle>& input_handles,
                                   void* /*stream_handle*/) override {
    // Take ownership of every input first, so that none leaks if the execution
    // throws.
    const std::vector<at::Tensor> inputs =
        torch::aot_inductor::alloc_tensors_by_stealing_from_handles(
            input_handles.data(), input_handles.size());
    return TranslateTtErrorToC10Error(&AOTIModelContainerRunnerTpu::Run, this,
                                      inputs);
  }

 private:
  [[nodiscard]] static const TpuAotManifest& GetManifest(
      const AOTInductorModelContainerHandle handle) {
    return reinterpret_cast<const AOTIModelContainerRunnerTpu*>(handle)
        ->package_.manifest;
  }

  [[nodiscard]] std::vector<at::Tensor> Run(
      const std::vector<at::Tensor>& inputs) const {
    std::vector<at::Tensor> arguments = GetConstants();
    TT_CHECK_THROW(  // ERROR_COV_INFEASIBLE=PyTorch's AOTIModelPackageLoader
                     // loads weights before exposing the runner to Python.
        arguments.size() == package_.manifest.constants.size(),
        error::kFailedPrecondition)
        << "expected " << package_.manifest.constants.size()
        << " loaded constants before running the package, got "
        << arguments.size();
    for (const at::Tensor& input : inputs) {
      // The executable takes whole tensors of stored values, but for a view,
      // executing it passes the buffer that the view is a part of, and a lazy
      // conjugate or negative view stores other values than it stands for.
      const at::Tensor resolved = input.resolve_conj().resolve_neg();
      arguments.push_back(TensorHasTrivialLayout(resolved)
                              ? resolved
                              : resolved.clone(at::MemoryFormat::Contiguous));
    }
    return ExecuteCompiledModel(package_.executable, arguments);
  }

  static AOTIRuntimeError GetCallSpec(
      const AOTInductorModelContainerHandle handle, const char** const in_spec,
      const char** const out_spec) {
    *in_spec = GetManifest(handle).in_spec.c_str();
    *out_spec = GetManifest(handle).out_spec.c_str();
    return AOTI_RUNTIME_SUCCESS;
  }

  // Returns the constants at the time of the call: loading weights replaces
  // them.
  [[nodiscard]] std::vector<at::Tensor> GetConstants() const {
    absl::MutexLock lock(constants_mutex_);
    return constants_;
  }

  const Package package_;
  mutable absl::Mutex constants_mutex_;
  // The parameters, buffers and constants of the model, once loaded.
  std::vector<at::Tensor> constants_ ABSL_GUARDED_BY(constants_mutex_);
};

std::unique_ptr<torch::inductor::AOTIModelContainerRunner> CreateRunner(
    const std::string& model_so_path, size_t /*num_models*/,
    const std::string& /*device_str*/, const std::string& /*bin_dir*/,
    bool /*run_single_threaded*/) {
  return std::make_unique<AOTIModelContainerRunnerTpu>(model_so_path);
}

const torch::inductor::RegisterAOTIModelRunner kRegisterRunner("tpu",
                                                               &CreateRunner);

}  // namespace
}  // namespace torch_tpu

#endif  // TT_TORCH_VERSION_GE(2, 12)
