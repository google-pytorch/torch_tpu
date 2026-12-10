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
#include "csrc/common/compilation.h"

namespace torch_tpu {

// Creates a deferred while_loop operation on TPU that lowers `carries` and
// `additional_inputs` to an inline `stablehlo.while` with regions cloned from
// `cond_module`'s and `body_module`'s `@main` functions.
//
// Preconditions:
// - `carries` is non-empty, and all inputs (`carries` and `additional_inputs`)
//   live on the same TPU device without `is_pinned_host()`.
// - `cond_module` and `body_module` have compatible `DeviceAssignment`s, no
//   module or `@main` attributes, no `@main` result attributes, only optional
//   `jax.buffer_donor` on `@main` arguments, no references to `@main`, and only
//   defined `func.func` helpers alongside `@main`.
// - Both `@main` functions have a single block ending in `func.return` and
//   take statically shaped `(*carries, *additional_inputs)`. `cond_module`'s
//   `@main` must return a single 0D `i1` tensor (`tensor<i1>`), and
//   `body_module`'s `@main` must return `carries.size()` tensors matching the
//   carry argument types.
//
// Device assignment: resolves `cond_module` and `body_module`
// `DeviceAssignment`s via `ResolveCombinedDeviceAssignment` (with any Pallas
// `DeviceAssignment` acting as the authoritative anchor), rewrites or tiles
// subgroup collectives in each region to match before lowering, and forwards
// the resolved assignment onto the returned deferred op so enclosing programs
// incorporate it. Incompatible assignments throw naming both regions.
//
// Loop-invariant `additional_inputs` are captured from the enclosing scope
// rather than threaded through `stablehlo.while` operands, and are never
// donated.
//
// Buffer donation: carry arguments marked `{jax.buffer_donor = true}` on
// `body_module`'s `@main` are forwarded for buffer donation when the carry
// tensor has an owning, contiguous, zero-offset, non-empty, full-storage layout
// (`storage.nbytes() == tensor.nbytes()`) and does not alias any other input
// (by `DeviceBufferRef` or `StorageImpl`). When forwarded, the caller's carry
// tensor buffer is consumed -- even if the loop executes zero iterations. Eager
// modes elide donation only if another live storage (such as a shallow
// `clone()`) or copy-on-write clone shares the buffer; caller-held views
// sharing the carry's `StorageImpl` are consumed with it (direct
// `pallas.jax_op` skips even the live-storage check and consumes buffers
// shared with `clone()`). Under `torch.compile`, `jax.buffer_donor = true` is
// emitted on the outer program input and consumes the passed buffer
// unconditionally (including buffers shared with `clone()`).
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
