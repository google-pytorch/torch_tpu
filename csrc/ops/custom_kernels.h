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

#ifndef TORCH_TPU_CSRC_OPS_CUSTOM_KERNELS_H_
#define TORCH_TPU_CSRC_OPS_CUSTOM_KERNELS_H_

#include <string_view>

#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "mlir/IR/BuiltinOps.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"

namespace torch_tpu {

// Registers a custom kernel. This can be any kernel that has been
// serialized into an MLIR module string. The most common patterns will be
// either importing from a pre-exported kernel library, or importing from a
// user-generated kernel authoring framework (e.g. Pallas) in the same
// process as torch_tpu.
//
// Args:
//  - name: The name of the custom kernel (user-provided).
//  - kwargs: a string representation of the keyword arguments to the custom
//    kernel. This is used to differentiate between otherwise-identical
//    custom kernels; for example, if the same kernel is imported with
//    different tiling behavior on the same input/output shapes.
//  - mlir_module_string: The serialized representation of the MLIR
//    for an mlir::ModuleOp. This must be a single MLIR module, with a @main
//    function, which may have dynamic shapes (e.g. tensor<?xf32>).
//
// Returns true if the kernel was newly inserted, or false if it already
// existed. Optional `explicit_effects` carries out-of-band effect metadata
// not represented in the serialized MLIR text (e.g. multi-device SparseCore
// ops) and is merged monotonically with MLIR inspection.
bool RegisterCustomKernel(
    std::string_view name, std::string_view kwargs,
    std::string_view mlir_module_string,
    OpSideEffects explicit_effects = OpSideEffects::kNone);

// Looks up a registered custom kernel with the given name and kwargs.
// Returns true if a kernel was found, false otherwise.
// This can be used to avoid re-tracing kernels if the argument shapes and
// keyword arguments are the same.
bool LookupCustomKernel(std::string_view name, std::string_view kwargs);

// Returns the side-effect classification of the registered custom kernel's MLIR
// module, merged monotonically with any explicit registration metadata and
// upgraded to `OpSideEffects::kCollective` when SPMD sharding annotations are
// present (since partitioning may introduce cross-partition collectives). Fails
// closed (`OpSideEffects::kLocal`) if the kernel is not registered or could not
// be parsed, so real lowering still runs and surfaces diagnostics.
[[nodiscard]] OpSideEffects CustomKernelSideEffects(std::string_view name,
                                                    std::string_view kwargs);

// Calls a registered custom kernel with the given inputs.
// If this is the first call to this kernel in this builder, it will be loaded
// and specialized. Otherwise, it will reuse the previously-loaded function.
// Returns a NotFound error if a kernel has not been registered with this name
// and kwargs.
absl::StatusOr<DynamicMlirOpResults> CallCustomKernel(
    mlir::MlirBuilder& builder, absl::Span<const mlir::MlirOp> inputs,
    std::string_view name, std::string_view kwargs);

namespace internal {

// Returns true if `module` carries any Shardy (`sdy` dialect / `sdy.sharding`
// / `sdy.sharding_rule`) or MHLO (`mhlo.spmd_*`, `mhlo.sharding`, `@Sharding`)
// sharding annotations on the module, functions, or operations.
//
// Exposed for testing and side-effect classification; not part of the public
// API.
bool HasShardingAnnotations(mlir::ModuleOp module);

// Strips residual sharding attributes from `module`: the module-level
// `mhlo.spmd_parameters_shardings` and `mhlo.spmd_output_sharding` attributes,
// and the MHLO and Shardy `mhlo.sharding` and `sdy.sharding` attributes on all
// operations, function arguments, and function results, as well as Shardy
// `sdy.sharding_rule` attributes on operations.
//
// Exposed for unit testing only; not part of the public API.
void RemoveShardingAnnotations(mlir::ModuleOp module);

}  // namespace internal

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_OPS_CUSTOM_KERNELS_H_
