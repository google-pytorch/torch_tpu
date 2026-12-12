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

#ifndef TORCH_TPU_CSRC_INTERNAL_COMPILE_DISPATCH_WHILE_LOOP_H_
#define TORCH_TPU_CSRC_INTERNAL_COMPILE_DISPATCH_WHILE_LOOP_H_

#include <memory>
#include <vector>

#include "ATen/core/TensorBody.h"
#include "absl/status/statusor.h"
#include "csrc/common/compilation.h"

namespace torch_tpu {

// Returns whether `tensor` has a dynamic shape, without materializing it,
// creating view ops, or recording graph-capture reads. Checks `tensor`'s base
// buffer and every buffer in its deferred graph for dynamic dimensions or a
// dynamic on-device or known device shape, and for deferred
// `_dynamic_arange`, `_dynamic_broadcast`, `_dynamic_reshape`,
// `_pad_real_to_static`, and `_set_dimension_logical_size` ops, whose static
// `Shape` lowers to a bounded dynamic tensor.
absl::StatusOr<bool> HasDynamicShapeWithoutMaterializing(
    const at::Tensor& tensor);

// Creates a deferred while_loop operation on TPU that lowers `carries` and
// `additional_inputs` to an inline `stablehlo.while` with regions cloned from
// `cond_module`'s and `body_module`'s `@main` functions.
//
// Preconditions (v1):
// - `carries` is non-empty, and all inputs (`carries` and `additional_inputs`)
//   live on the same TPU device (`device_index`) without `is_pinned_host()`.
// - Packed sub-byte inputs (e.g., `float4_e2m1fn_x2`) have their underlying
//   buffer packed along the last dimension matching `TorchPackingFactor`.
// - Both `cond_module` and `body_module` have an empty `DeviceAssignment`, no
//   module or `@main` attributes, no `@main` result attributes, only optional
//   `jax.buffer_donor` on `@main` arguments, no references to `@main`, and only
//   defined `func.func` helpers alongside `@main`.
// - Both `@main` functions have a single block ending in `func.return` and
//   take statically shaped `(*carries, *additional_inputs)`. `cond_module`'s
//   `@main` must return a single 0D `i1` tensor (`tensor<i1>`), and
//   `body_module`'s `@main` must return `carries.size()` tensors matching the
//   carry argument types.
// - Loop-invariant `additional_inputs` are captured from the enclosing scope
//   rather than threaded through the `stablehlo.while` operands.
//
// Returns the final carry tensors matching the count, shapes, and dtypes of
// `carries`.
[[nodiscard]] std::vector<at::Tensor> PyCreateWhileLoopOp(
    const std::vector<at::Tensor>& carries,
    const std::vector<at::Tensor>& additional_inputs,
    const std::shared_ptr<ContextedModule>& cond_module,
    const std::shared_ptr<ContextedModule>& body_module);

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_INTERNAL_COMPILE_DISPATCH_WHILE_LOOP_H_
