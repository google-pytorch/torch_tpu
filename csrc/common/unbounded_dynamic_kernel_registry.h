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

#ifndef TORCH_TPU_CSRC_COMMON_UNBOUNDED_DYNAMIC_KERNEL_REGISTRY_H_
#define TORCH_TPU_CSRC_COMMON_UNBOUNDED_DYNAMIC_KERNEL_REGISTRY_H_

#include <memory>
#include <vector>

#include "absl/base/no_destructor.h"
#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/compilation.h"
#include "csrc/common/compilation_spec.h"
#include "csrc/common/shape.h"
#include "csrc/ops/op_names.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_executable.h"

namespace torch_tpu {

// Describes a single-op computation that may be served by an unbounded dynamic
// kernel from `UnboundedDynamicKernelRegistry`. Non-owning views; only read
// synchronously during `CompilationCache::GetOrCompile`.
struct UnboundedDynamicOpInfo {
  OpName op_name;
  // Encoded op attributes from the single DeferredOp. Null is treated as empty.
  const OpParamCacheKeys* absl_nullable op_param_cache_keys = nullptr;
};

// An unbounded-dynamic kernel that the compilation cache can load instead of
// compiling a traced computation.
struct LegacyUnboundedDynamicKernel {
  using BuildFn =
      absl::StatusOr<std::unique_ptr<xla::PjRtLoadedExecutable>> (*)(
          xla::PjRtClient& client, UniqueCompileOptions compile_options);

  BuildFn absl_nonnull build;
  UnboundedDynamicExecutionMetadata metadata;
  // Identifies the kernel, and its executable in the compilation cache.
  CompilationCacheKey key;
  // Whether a cache miss may load the kernel when
  // TORCH_TPU_INTERNAL_USE_UNBOUNDED_DYNAMIC_KERNELS is "default" (or unset).
  // Opt-in kernels (false) are only loaded when it is "all".
  bool enabled_by_default = false;
};

// A kernel to register. Graphs with the extentless key of `kernel.key` can find
// it, as can graphs with any of the extentless keys in
// `additional_search_keys`.
struct LegacyUnboundedDynamicKernelRegistration {
  LegacyUnboundedDynamicKernel kernel;
  std::vector<ExtentlessKey> additional_search_keys;
};

// Process-wide registry of unbounded dynamic kernels, grouped by extentless
// key. Several kernels may share an extentless key, e.g. with different
// compatibility predicates; a lookup returns the first compatible one in
// registration order.
class LegacyUnboundedDynamicKernelRegistry {
 public:
  static LegacyUnboundedDynamicKernelRegistry& GetInstance();

  LegacyUnboundedDynamicKernelRegistry(
      const LegacyUnboundedDynamicKernelRegistry&) = delete;
  LegacyUnboundedDynamicKernelRegistry& operator=(
      const LegacyUnboundedDynamicKernelRegistry&) = delete;

  // Registers `registration.kernel` under its `key`, that key's extentless key
  // and each of `registration.additional_search_keys`, so that graphs with any
  // of them can find it and share its executable. Must only be called during
  // static initialization; it is not synchronized with lookups. Returns
  // kAlreadyExists if a kernel is already registered under
  // `registration.kernel.key`.
  absl::Status RegisterKernel(
      LegacyUnboundedDynamicKernelRegistration registration);

  // Returns the first kernel registered under `key`, in registration order,
  // whose compatibility predicate accepts the given logical input and output
  // shapes, or null if there is none.
  [[nodiscard]] const LegacyUnboundedDynamicKernel* absl_nullable
  FindUnboundedDynamicKernel(const ExtentlessKey& key,
                             absl::Span<const Shape> input_shapes,
                             absl::Span<const Shape> output_shapes) const;

 private:
  // Owns the kernels, indexed by their exact cache key.
  using KernelMap =
      absl::flat_hash_map<CompilationCacheKey,
                          std::unique_ptr<LegacyUnboundedDynamicKernel>,
                          CompilationCacheKey::Hash>;
  // Non-owning index from extentless key to the kernels registered under it, in
  // registration order. Pointers point into `KernelMap`'s heap-allocated
  // values, which are never freed or moved (the registry is append-only).
  using KeysMap =
      absl::flat_hash_map<ExtentlessKey,
                          std::vector<const LegacyUnboundedDynamicKernel*>,
                          ExtentlessKey::Hash>;

  friend class absl::NoDestructor<LegacyUnboundedDynamicKernelRegistry>;
  LegacyUnboundedDynamicKernelRegistry() = default;

  KernelMap kernels_;
  KeysMap extentless_map_;
};

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_COMMON_UNBOUNDED_DYNAMIC_KERNEL_REGISTRY_H_
