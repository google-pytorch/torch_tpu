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

#ifndef TORCH_TPU_CSRC_EAGER_PREPARE_TRAVERSAL_H_
#define TORCH_TPU_CSRC_EAGER_PREPARE_TRAVERSAL_H_

#include <cstdint>
#include <memory>
#include <vector>

#include "ATen/core/TensorBody.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/common/dimension_types.h"
#include "csrc/eager/traversal.h"

namespace torch_tpu {

// Result of validating result/argument tensors, deduplicating shared base
// buffers, constructing and sorting a `Traversal`, and remapping donated input
// indices onto the deduplicated argument list.
struct PreparedTraversal {
  std::unique_ptr<Traversal> traversal;
  Indices argument_indices;
  Indices unique_donated_inputs;
  bool has_duplicates = false;
};

// Validates `result_tensors` and `argument_tensors`, deduplicates shared base
// argument buffers, constructs and sorts a `Traversal`, reorders its arguments
// to match, and remaps `donated_inputs` to deduplicated base indices.
absl::StatusOr<PreparedTraversal> PrepareTraversalFromTensors(
    const std::vector<at::Tensor>& result_tensors,
    const std::vector<at::Tensor>& argument_tensors,
    absl::Span<const int64_t> donated_inputs);

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_EAGER_PREPARE_TRAVERSAL_H_
