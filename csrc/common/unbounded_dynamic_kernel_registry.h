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
#include <optional>
#include <vector>

#include "absl/base/no_destructor.h"
#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/functional/any_invocable.h"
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

// Full lookup request passed to a registered op kernel builder to decide
// whether an unbounded dynamic kernel can serve the call and to compute its
// storage key. Non-owning views: the data behind `input_shapes`,
// `output_shapes`, and `op_param_cache_keys` must outlive the synchronous
// `FindUnboundedDynamicKernel` call.
struct UnboundedDynamicKernelRequest {
  OpName op_name;
  absl::Span<const Shape> input_shapes;
  absl::Span<const Shape> output_shapes;
  // Encoded op attributes from the single DeferredOp. Null is treated as empty.
  const OpParamCacheKeys* absl_nullable op_param_cache_keys = nullptr;
};

// Result of looking up an `UnboundedDynamicKernelRequest` in the registry.
// Carries the canonical storage key for tier-1/2/3 cache lookup, the
// executable-compilation callback for tier-2/3 misses, and a deferred factory
// that constructs execution metadata only on a tier-1 miss.
struct UnboundedDynamicKernel {
  // Deferred factory that constructs the execution metadata on a tier-1 cache
  // miss. Runs synchronously under `CompilationCache`'s mutex, so it must be
  // lightweight, non-blocking, capture specialization parameters by value, and
  // never call back into `CompilationCache`.
  using MetadataFn =
      absl::AnyInvocable<UnboundedDynamicExecutionMetadata() const>;

  // Canonical key under which the executable is stored in tier-1
  // (`unbounded_dynamic_cache_`), tier-2, and tier-3 caches. Must have
  // `id_key() >= 0` (e.g. built via `MakeUnboundedDynamicKernelCacheKey` in
  // `precompiled_kernels/kernel_utils.h`) and be stable across processes and
  // builds (for example, `FingerprintCat` of stable values; not `absl::Hash` or
  // raw enum integers), because tier-2/3 caches persist this key and their salt
  // covers only `kTorchTpuBinaryVersion` and the PJRT version.
  CompilationCacheKey key;
  // Compiles and loads the PJRT executable on a tier-2/3 miss (runs later on
  // the compilation thread pool outside `CompilationCache`'s mutex, after the
  // request's spans and `op_param_cache_keys` may have expired). Must be
  // non-null and capture everything it needs by value.
  LoadedExecutableBuilder build;
  // Deferred factory for execution metadata, invoked only on a tier-1 miss.
  // Must be non-null.
  MetadataFn make_metadata;
  // Whether a tier-1 cache miss may load this kernel when
  // TORCH_TPU_INTERNAL_USE_UNBOUNDED_DYNAMIC_KERNELS is "default" (or unset).
  // Opt-in kernels (false) are only loaded when it is "all".
  bool enabled_by_default = false;
};

// Compatibility predicate registered for a single `OpName`. Validates the
// request's ranks, dtypes, attributes, bounds, layouts, and runtime
// prerequisites; returns true iff this op's unbounded dynamic kernel can serve
// `request`. `CompilationCache` does not query with bounded-dynamic shapes
// (`on_device_shape_is_dynamic()` or non-empty `dynamic_dimensions()`).
//
// Runs synchronously under `CompilationCache`'s mutex; must be thread-safe,
// lightweight, non-blocking, and must never call back into `CompilationCache`.
using UnboundedDynamicCompatibilityFn =
    absl::AnyInvocable<bool(const UnboundedDynamicKernelRequest&) const>;

// Kernel builder registered for a single `OpName`. Builds the canonical
// storage key and `UnboundedDynamicKernel` for a request that already passed
// `is_compatible`. Returns `std::nullopt` only defensively if building cannot
// complete (e.g. a transient layout lookup error).
//
// Runs synchronously under `CompilationCache`'s mutex; must be thread-safe,
// lightweight, non-blocking, and must never call back into `CompilationCache`.
using UnboundedDynamicKernelBuilder =
    absl::AnyInvocable<std::optional<UnboundedDynamicKernel>(
        const UnboundedDynamicKernelRequest&) const>;

// Registers `is_compatible` and `builder` to serve unbounded dynamic kernels
// for `op_name`.
struct KernelBuilderRegistration {
  OpName op_name;
  UnboundedDynamicCompatibilityFn is_compatible;
  UnboundedDynamicKernelBuilder builder;
};

// Registry of unbounded dynamic kernel builders, keyed by `OpName`.
class UnboundedDynamicKernelRegistry {
 public:
  // Returns the process-wide singleton registry used by default.
  static UnboundedDynamicKernelRegistry& GetInstance();

  UnboundedDynamicKernelRegistry() = default;
  UnboundedDynamicKernelRegistry(const UnboundedDynamicKernelRegistry&) =
      delete;
  UnboundedDynamicKernelRegistry& operator=(
      const UnboundedDynamicKernelRegistry&) = delete;

  // Registers `registration` under `registration.op_name`. Not synchronized
  // with lookups; on `GetInstance()`, must only be called during static
  // initialization. Returns `kAlreadyExists` if a kernel builder is already
  // registered for `registration.op_name`, or `kInvalidArgument` if either
  // `is_compatible` or `builder` is null.
  absl::Status RegisterKernel(KernelBuilderRegistration registration);

  // Checks compatibility and builds a kernel for `request` using the kernel
  // builder registered for `request.op_name`. Returns `std::nullopt` without
  // invoking the kernel builder if none is registered for `request.op_name`.
  // Also returns `std::nullopt` if `is_compatible(request)` returns false or
  // `builder(request)` declines defensively.
  [[nodiscard]] std::optional<UnboundedDynamicKernel>
  FindUnboundedDynamicKernel(
      const UnboundedDynamicKernelRequest& request) const;

 private:
  absl::flat_hash_map<OpName, KernelBuilderRegistration> kernel_builders_;
};

// TODO(suzukiryo): Delete once all precompiled kernels migrate to
// `UnboundedDynamicKernelRegistry`.
// Legacy extentless-key unbounded dynamic kernel representation retained while
// precompiled kernels migrate to op-name-keyed
// `UnboundedDynamicKernelRegistry`.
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

// A legacy kernel to register. Graphs with the extentless key of `kernel.key`
// can find it, as can graphs with any of the extentless keys in
// `additional_search_keys`.
struct LegacyUnboundedDynamicKernelRegistration {
  LegacyUnboundedDynamicKernel kernel;
  std::vector<ExtentlessKey> additional_search_keys;
};

// TODO(suzukiryo): Delete once all precompiled kernels migrate to
// `UnboundedDynamicKernelRegistry`.
// Legacy process-wide registry of unbounded dynamic kernels, grouped by
// extentless key. Retained while precompiled kernels migrate to
// `UnboundedDynamicKernelRegistry`.
class LegacyUnboundedDynamicKernelRegistry {
 public:
  static LegacyUnboundedDynamicKernelRegistry& GetInstance();

  LegacyUnboundedDynamicKernelRegistry(
      const LegacyUnboundedDynamicKernelRegistry&) = delete;
  LegacyUnboundedDynamicKernelRegistry& operator=(
      const LegacyUnboundedDynamicKernelRegistry&) = delete;

  // Registers `registration.kernel` under its `key`, that key's extentless key
  // and each of `registration.additional_search_keys`. Must only be called
  // during static initialization; it is not synchronized with lookups. Returns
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
