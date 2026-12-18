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

#ifndef TORCH_TPU_CSRC_COMMON_COMPILATION_SPEC_H_
#define TORCH_TPU_CSRC_COMMON_COMPILATION_SPEC_H_

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "absl/base/nullability.h"
#include "absl/base/thread_annotations.h"
#include "absl/functional/any_invocable.h"
#include "absl/synchronization/mutex.h"
#include "csrc/common/compile_options_key.h"
#include "xla/pjrt/pjrt_executable.h"

namespace torch_tpu {

// Mode for compiling a computation graph.
// LINT.IfChange
enum class CompilationMode {
  kFastCompile,  // Reduces compile time, but may result in slower execution.
  kFastRuntime,  // Produces more optimized executables, but with longer
                 // compile.
};
// LINT.ThenChange(:compilation_mode_values)

// LINT.IfChange(compilation_mode_values)
inline constexpr CompilationMode kCompilationModeValues[] = {
    CompilationMode::kFastCompile,
    CompilationMode::kFastRuntime,
};
// LINT.ThenChange()

// `xla::CompileOptions` is a complex object with many fields. Even moving it
// is expensive. We wrap it in a unique_ptr to allow for cheap moving.
using UniqueCompileOptions = absl_nonnull std::unique_ptr<xla::CompileOptions>;

// Specifications to compile a computation graph, including
//   1. a fully resolved `xla::CompileOptions` to generate compiled kernels, and
//   2. its fingerprint used as part of compilation cache key.
struct CompilationSpec {
  CompilationSpec(UniqueCompileOptions options, CompileOptionsKey key)
      : xla_compile_options(std::move(options)),
        compile_options_key(std::move(key)) {}

  // Movable but not copyable.
  CompilationSpec(const CompilationSpec&) = delete;
  CompilationSpec& operator=(const CompilationSpec&) = delete;
  CompilationSpec(CompilationSpec&&) = default;
  CompilationSpec& operator=(CompilationSpec&&) = default;

  // Returns a deep copy of this `CompilationSpec`.
  //
  // Use it sparsely when the same specification needs to be fanned out to
  // multiple compilation threads.
  [[nodiscard]] CompilationSpec Copy() const {
    return CompilationSpec(
        std::make_unique<xla::CompileOptions>(*xla_compile_options),
        compile_options_key);
  }

  UniqueCompileOptions xla_compile_options;
  CompileOptionsKey compile_options_key;
};

using CompilationSpecsByMode = std::map<CompilationMode, CompilationSpec>;

// Maps an XLA compiler option name to its string value. We pick this
// representation for easy interop with Python.
using CompilerOptionOverrides = std::map<std::string, std::string>;

// Python thread-local context to manage currently effective XLA compile options
// along with its fingerprint.
//
// All op compilation tasks initiated by the same thread will reuse the cached
// `xla::CompileOptions`.
class CompilationContext {
 public:
  CompilationContext(CompilationSpecsByMode specs,
                     CompilerOptionOverrides overrides)
      : compilation_specs_(std::move(specs)),
        compiler_option_overrides_(std::move(overrides)) {}

  // Creates a context whose live `CompilationSpecsByMode` is built lazily on
  // first call to `compilation_specs()`, allowing offline/deviceless callers
  // to push and read `compiler_option_overrides()` without initializing PJRT.
  CompilationContext(
      CompilerOptionOverrides overrides,
      absl::AnyInvocable<CompilationSpecsByMode(const CompilerOptionOverrides&)>
          specs_builder)
      : specs_builder_(std::move(specs_builder)),
        compiler_option_overrides_(std::move(overrides)) {}

  // Neither copyable nor movable (owns an internal mutex for lazy spec init).
  CompilationContext(const CompilationContext&) = delete;
  CompilationContext& operator=(const CompilationContext&) = delete;
  CompilationContext(CompilationContext&&) = delete;
  CompilationContext& operator=(CompilationContext&&) = delete;

  const CompilationSpecsByMode& compilation_specs() const {
    absl::MutexLock lock(specs_mutex_);
    if (!compilation_specs_.has_value()) {
      compilation_specs_.emplace(specs_builder_(compiler_option_overrides_));
      specs_builder_ = nullptr;
    }
    return *compilation_specs_;
  }
  const CompilerOptionOverrides& compiler_option_overrides() const {
    return compiler_option_overrides_;
  }

 private:
  mutable absl::Mutex specs_mutex_;
  mutable std::optional<CompilationSpecsByMode> compilation_specs_
      ABSL_GUARDED_BY(specs_mutex_);
  mutable absl::AnyInvocable<
      CompilationSpecsByMode(const CompilerOptionOverrides&)>
      specs_builder_ ABSL_GUARDED_BY(specs_mutex_);
  CompilerOptionOverrides compiler_option_overrides_;
};

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_COMMON_COMPILATION_SPEC_H_
