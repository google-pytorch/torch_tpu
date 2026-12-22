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

#include <optional>
#include <utility>

#include "absl/base/no_destructor.h"
#include "absl/status/status.h"
#include "csrc/common/error_utils.h"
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

}  // namespace torch_tpu
