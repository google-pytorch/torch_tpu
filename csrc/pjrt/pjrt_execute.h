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

#ifndef TORCH_TPU_CSRC_PJRT_PJRT_EXECUTE_H_
#define TORCH_TPU_CSRC_PJRT_PJRT_EXECUTE_H_

#include <memory>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/common/compilation.h"
#include "csrc/common/shape.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/shape.h"
#include "xla/xla_data.pb.h"

namespace torch_tpu {

// The result of executing a PjRtExecutable, which may produce multiple non-null
// PjRtBuffers.
using PjRtBufferPointers =
    std::vector<absl_nonnull std::unique_ptr<xla::PjRtBuffer>>;

// Controls whether Execute() validates that each runtime argument buffer's
// on-device layout matches the layout the executable was compiled for.
enum class ArgumentLayoutValidation {
  // Validate runtime argument layouts against compiled parameter layouts.
  kValidate,
  // Skip runtime argument layout validation. Safe when the executable was just
  // compiled or looked up in the compilation cache using the exact layouts of
  // the provided argument buffers.
  kSkip,
};

// Controls whether PJRT may donate input buffers matching `jax.buffer_donor`
// annotations during execution.
enum class BufferDonationPolicy {
  // PJRT may donate arguments the executable marks `jax.buffer_donor`.
  kAllow,
  // Marks every logical argument non-donatable
  // (`xla::ExecuteOptions::non_donatable_input_indices`); internal adapter
  // buffers (e.g. pre-allocated dynamic outputs) remain donatable.
  kSuppress,
};

// Returns an error if any static argument's on-device `minor_to_major` or
// `tiles` layout differs from the layout `executable` was compiled for.
//
// Scope and caller obligations (this helper is not a substitute for full
// PJRT runtime validation):
// - Checks only the common prefix of `executable.parameter_device_shapes()`
//   and `argument_buffers`; callers own arity validation (for example, PJRT or
//   `Execute`'s dynamic parameter routing).
// - Checks only `minor_to_major` and `tiles` for static equal-dimension array
//   parameters and arguments; skips null buffers, missing layouts, dynamic or
//   non-array shapes, differing dimensions (size reinterpretation), and
//   identical shape pointers (`known_argument_shapes[i] == &expected`).
// - Trusts any non-null `known_argument_shapes[i]` without querying
//   `argument_buffers[i]`; callers that remap arguments must clear or remap
//   `known_argument_shapes` (as `Execute` does for unbounded-dynamic inputs).
// - `argument_buffers` are indexed per physical PJRT parameter;
//   `known_argument_shapes` may be empty or shorter than `argument_buffers`.
absl::Status ValidateArgumentLayouts(
    const LoadedExecutableWithMetadata& executable,
    absl::Span<xla::PjRtBuffer* absl_nullable const> argument_buffers,
    absl::Span<const xla::Shape* absl_nullable const> known_argument_shapes);

// Launches the executable. This is a synchronous call, and will block
// until the execution is fully enqueued (but not completed). Calls for D2H
// on the returned buffers will block until the execution and transfer from
// TPU to CPU are complete.
// If `executable->unbounded_dynamic_execution_metadata()` is present, routes
// logical `argument_buffers`, pre-allocated donated dynamic output buffers, and
// disjoint S32[rank] runtime shape metadata buffers to their physical PjRt
// parameter positions.
// When `layout_validation` is `ArgumentLayoutValidation::kValidate`, checks
// that each static argument buffer's on-device layout matches the layout the
// executable was compiled for. Each non-null `known_argument_shapes[i]` must
// equal `argument_buffers[i]->on_device_shape()` and avoids querying the buffer
// directly; `known_argument_shapes` is ignored when
// `executable->unbounded_dynamic_execution_metadata()` is present.
// `donation_policy` controls whether PJRT may donate logical inputs marked
// `jax.buffer_donor` (for example, graph replays pass `kSuppress`). When
// `donation_policy` is `kAllow`, the logical parameter indices in
// `non_donatable_parameters` are still excluded from donation (mapped through
// `logical_input_to_pjrt_param` when `unbounded_dynamic_execution_metadata()`
// is present; see `xla::ExecuteOptions::non_donatable_input_indices`).
absl::StatusOr<PjRtBufferPointers> Execute(
    const SharedLoadedExecutableWithMetadata& executable,
    std::vector<xla::PjRtBuffer* absl_nullable> argument_buffers,
    absl::Span<const Shape> logical_output_shapes,
    ArgumentLayoutValidation layout_validation =
        ArgumentLayoutValidation::kValidate,
    absl::Span<const xla::Shape* absl_nullable const> known_argument_shapes =
        {},
    BufferDonationPolicy donation_policy = BufferDonationPolicy::kAllow,
    absl::flat_hash_set<int> non_donatable_parameters = {});

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_PJRT_PJRT_EXECUTE_H_
