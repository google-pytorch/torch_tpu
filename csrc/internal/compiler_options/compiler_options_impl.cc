/*
 * Copyright 2025 Google LLC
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
#include <string>
#include <utility>

#include "absl/strings/str_cat.h"
#include "csrc/common/compilation.h"
#include "csrc/common/compilation_cache_utils.h"
#include "csrc/common/compilation_spec.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/pybind_error_utils.h"
#include "csrc/pjrt/pjrt_state.h"
#include "pybind11/pybind11.h"
#include "pybind11/stl.h"

namespace torch_tpu {

namespace py = pybind11;

namespace {

void PushCompilerOptions(CompilerOptionOverrides options) {
  TT_THROW_IF_ERROR(PushCompilerOptionOverrides(std::move(options)));
}

[[nodiscard]] std::string FormatCompileOptionsKey(
    const CompilationContext& context) {
  return absl::StrCat(context.compilation_specs()
                          .at(CompilationMode::kFastRuntime)
                          .compile_options_key);
}

[[nodiscard]] std::string GetCompileOptionsKey() {
  return FormatCompileOptionsKey(*GetCompilationContext());
}

[[nodiscard]] std::string GetDefaultCompileOptionsKey() {
  return FormatCompileOptionsKey(*GetDefaultCompilationContext());
}

[[nodiscard]] std::string GetTorchTpuBinaryKey() {
  TT_THROW_IF_ERROR(PjrtBackend::GetInstance().EnsureInitialized());
  return absl::StrCat(
      absl::Hex(GetTorchTpuBinaryFingerprint(), absl::kZeroPad16));
}

}  // namespace

TT_PYBIND11_MODULE(compiler_options_impl, m) {
  // Pushes the XLA options onto the per-thread custom compiler options stack.
  m.def("push_compiler_options", &PushCompilerOptions, py::arg("options"));

  // Pops the XLA options from the per-thread custom compiler options stack.
  m.def("pop_compiler_options", []() { PopCompilerOptionOverrides(); });

  // Returns the hex fingerprint of effective torch.compile XLA options.
  m.def("get_compile_options_key", &GetCompileOptionsKey);

  // Returns the hex fingerprint of default process-wide torch.compile options.
  m.def("get_default_compile_options_key", &GetDefaultCompileOptionsKey);

  // Returns the hex fingerprint of the TorchTPU binary and PJRT platform.
  m.def("get_torch_tpu_binary_key", &GetTorchTpuBinaryKey);
}

}  // namespace torch_tpu
