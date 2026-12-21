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

#include <cstdint>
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
// Preconditions:
// - `carries` is non-empty, and all inputs (`carries` and `additional_inputs`)
//   live on the same TPU device (`device_index`) without `is_pinned_host()`.
// - Packed sub-byte inputs (e.g., `float4_e2m1fn_x2`) have their underlying
//   buffer packed along the last dimension matching `TorchPackingFactor`.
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
// Buffer donation (the canonical contract; `while_loop.py` only summarizes it):
// a carry whose argument on `body_module`'s `@main` is marked
// `{jax.buffer_donor = true}` is donated when the carry maps directly onto its
// whole device buffer and does not alias any other input (by `DeviceBufferRef`
// or `StorageImpl`). Contiguous packed sub-byte carries (e.g.
// `float4_e2m1fn_x2`) qualify; negated carries and views that need a view op
// (slices, offsets, reshapes, full-storage `view()`s, and conjugate or
// dtype-reinterpreting views) do not.
// A donated carry's buffer is consumed, together with caller-held views sharing
// its `StorageImpl`, even if the loop executes zero iterations.
//
// Eager modes do not donate a carry that another live storage (such as a
// shallow `clone()`) or a copy-on-write clone shares, a carry that is still
// deferred (it is fused into the loop's program instead), or any carry during
// graph capture. Under `torch.compile`, `jax.buffer_donor = true` is emitted on
// the outer program input, and each execution skips donating the passed buffer
// if another live storage, a copy-on-write clone, or another program input
// shares it.
//
// Returns the final carry tensors matching the count, shapes, and dtypes of
// `carries`.
[[nodiscard]] std::vector<at::Tensor> PyCreateWhileLoopOp(
    const std::vector<at::Tensor>& carries,
    const std::vector<at::Tensor>& additional_inputs,
    const std::shared_ptr<ContextedModule>& cond_module,
    const std::shared_ptr<ContextedModule>& body_module);

// Like `PyCreateWhileLoopOp`, but executes at most `max_steps` iterations
// (`1 <= max_steps <= INT32_MAX`), never donates carry buffers, and records
// each step's body output for the first `num_stacked_carries` carries
// (`1 <= num_stacked_carries <= carries.size()`).
//
// Returns `[executed_steps, has_more, *final_carries, *stacked_chunks]` where
// `executed_steps` is 0D `int32`, `has_more` is 0D `bool` (`cond_module` on
// `final_carries` iff `executed_steps == max_steps`), and each stacked chunk
// has shape `(max_steps, *carries[k].shape)` with valid entries
// `[0, executed_steps)`.
[[nodiscard]] std::vector<at::Tensor> PyCreateWhileLoopStackChunkOp(
    const std::vector<at::Tensor>& carries,
    const std::vector<at::Tensor>& additional_inputs,
    const std::shared_ptr<ContextedModule>& cond_module,
    const std::shared_ptr<ContextedModule>& body_module, int64_t max_steps,
    int64_t num_stacked_carries);

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_INTERNAL_COMPILE_DISPATCH_WHILE_LOOP_H_
