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

#include "csrc/common/unbounded_dynamic_kernel_registry.h"

#include <memory>
#include <optional>
#include <utility>

#include "absl/base/no_destructor.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/types/span.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/compilation.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/shape.h"
#include "csrc/ops/op_names.h"

namespace torch_tpu {

UnboundedDynamicKernelRegistry& UnboundedDynamicKernelRegistry::GetInstance() {
  static absl::NoDestructor<UnboundedDynamicKernelRegistry> instance;
  return *instance;
}

absl::Status UnboundedDynamicKernelRegistry::RegisterKernel(
    KernelBuilderRegistration registration) {
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=unreachable from Python.
      registration.is_compatible != nullptr && registration.builder != nullptr,
      error::kInvalidArgument)
      << "unbounded dynamic kernel compatibility and builder callbacks for op "
      << registration.op_name << " must not be null";
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=unreachable from Python.
      !kernel_builders_.contains(registration.op_name), error::kAlreadyExists)
      << "an unbounded dynamic kernel builder is already registered for op "
      << registration.op_name;
  const OpName op_name = registration.op_name;
  kernel_builders_.emplace(op_name, std::move(registration));
  return absl::OkStatus();
}

std::optional<UnboundedDynamicKernel>
UnboundedDynamicKernelRegistry::FindUnboundedDynamicKernel(
    const UnboundedDynamicKernelRequest& request) const {
  const auto it = kernel_builders_.find(request.op_name);
  if (it == kernel_builders_.end()) {
    return std::nullopt;
  }
  if (!it->second.is_compatible(request)) {
    return std::nullopt;
  }
  return it->second.builder(request);
}

LegacyUnboundedDynamicKernelRegistry&
LegacyUnboundedDynamicKernelRegistry::GetInstance() {
  static absl::NoDestructor<LegacyUnboundedDynamicKernelRegistry> instance;
  return *instance;
}

absl::Status LegacyUnboundedDynamicKernelRegistry::RegisterKernel(
    LegacyUnboundedDynamicKernelRegistration registration) {
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=unreachable from Python.
      !kernels_.contains(registration.kernel.key), error::kAlreadyExists)
      << "an unbounded dynamic kernel is already registered for key "
      << registration.kernel.key;
  auto owned = std::make_unique<LegacyUnboundedDynamicKernel>(
      std::move(registration.kernel));
  extentless_map_[owned->key.graph_key().extentless_key()].push_back(
      owned.get());
  for (const ExtentlessKey& extentless_key :
       registration.additional_search_keys) {
    extentless_map_[extentless_key].push_back(owned.get());
  }
  const CompilationCacheKey key = owned->key;
  kernels_.emplace(key, std::move(owned));
  return absl::OkStatus();
}

const LegacyUnboundedDynamicKernel* absl_nullable
LegacyUnboundedDynamicKernelRegistry::FindUnboundedDynamicKernel(
    const ExtentlessKey& key, absl::Span<const Shape> input_shapes,
    absl::Span<const Shape> output_shapes) const {
  const auto it = extentless_map_.find(key);
  if (it == extentless_map_.end()) {
    return nullptr;
  }
  for (const LegacyUnboundedDynamicKernel* kernel : it->second) {
    const UnboundedDynamicExecutionMetadata::CompatibilityFunc& is_compatible =
        kernel->metadata.is_compatible;
    if (!is_compatible || is_compatible(input_shapes, output_shapes)) {
      return kernel;
    }
  }
  return nullptr;
}

}  // namespace torch_tpu
