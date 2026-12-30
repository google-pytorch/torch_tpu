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
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "ATen/core/TensorBody.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/strip.h"
#include "csrc/aot/manifest.h"
#include "csrc/common/compilation.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/macro_utils.h"
#include "csrc/common/tpu_subslice_utils.h"
#include "csrc/internal/compile/compiled_mode.h"
#include "csrc/pjrt/pjrt_state.h"
#include "torch/csrc/inductor/aoti_runner/model_container_runner.h"
#include "torch/csrc/inductor/aoti_runtime/utils.h"
#include "torch/csrc/inductor/aoti_torch/c/macros.h"
#include "torch/csrc/inductor/aoti_torch/tensor_converter.h"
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

// Loads the serialized executable of a package: `<model>.pjrt`, beside the
// empty `<model>.wrapper.so` at `model_so_path` that marks the model for
// PyTorch's package loader. Fails if the manifest in the same directory says
// that the package was compiled for another runtime.
[[nodiscard]] SharedLoadedExecutableWithMetadata LoadExecutable(
    const std::string& model_so_path) {
  ValidateManifest(ReadPackageFile(
      tsl::io::JoinPath(tsl::io::Dirname(model_so_path), "tpu_manifest.json")));
  const std::string serialized = ReadPackageFile(
      absl::StrCat(absl::StripSuffix(model_so_path, ".wrapper.so"), ".pjrt"));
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
  return result;
}

// Runs a packaged TPU executable for PyTorch's `AOTIModelPackageLoader`, which
// creates this runner for a package whose `AOTI_DEVICE_KEY` metadata is "tpu".
class AOTIModelContainerRunnerTpu final
    : public torch::inductor::AOTIModelContainerRunner {
 public:
  explicit AOTIModelContainerRunnerTpu(const std::string& model_so_path)
      : executable_(TranslateTtErrorToC10Error(LoadExecutable, model_so_path)) {
    // The base class calls these callbacks without checking them for null.
    get_num_constants_func_ = &Unsupported;
    extract_constants_map_func_ = &Unsupported;
    update_user_managed_constant_buffer_func_ = &Unsupported;
    update_constant_buffer_func_ = &Unsupported;
    update_inactive_constant_buffer_func_ = &Unsupported;
    run_const_fold_func_ = &Unsupported;
    swap_constant_buffer_func_ = &Unsupported;
    get_call_spec_func_ = &Unsupported;
    get_constants_blob_size_func_ = &Unsupported;
  }

 protected:
  std::vector<at::Tensor> run_impl(std::vector<AtenTensorHandle>& input_handles,
                                   void* /*stream_handle*/) override {
    // Take ownership of every input first, so that none leaks if the execution
    // throws.
    const std::vector<at::Tensor> inputs =
        torch::aot_inductor::alloc_tensors_by_stealing_from_handles(
            input_handles.data(), input_handles.size());
    return TranslateTtErrorToC10Error(
        [this, &inputs] { return ExecuteCompiledModel(executable_, inputs); });
  }

 private:
  const SharedLoadedExecutableWithMetadata executable_;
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
