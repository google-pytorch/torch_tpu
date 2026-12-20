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

#ifndef TORCH_TPU_CSRC_AOT_OUTPUT_RECONSTRUCTOR_H_
#define TORCH_TPU_CSRC_AOT_OUTPUT_RECONSTRUCTOR_H_

#include <cstddef>
#include <optional>
#include <vector>

#include "ATen/core/TensorBody.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/aot/manifest.h"

namespace torch_tpu::aot {

// Reconstructs flat AOTI user outputs from deduplicated PJRT executable outputs
// without Python or pybind11 dependencies, preserving upstream AOTI aliasing
// for duplicate non-mutated outputs, cloning buffer-mutated outputs, and
// restoring custom non-contiguous layouts.
class AotOutputReconstructor {
 public:
  AotOutputReconstructor(absl::Span<const UserOutputSpec> user_outputs,
                         absl::Span<const BufferMutationSpec> buffer_mutations);

  // Constructs user outputs corresponding to the manifest's `user_outputs`
  // order. `mlir_outputs` holds fresh contiguous TPU tensors returned by
  // `ExecuteCompiledModel`; `user_inputs` holds the caller's post-write-back
  // input tensors for `UserOutputSource::kUserInputView` entries.
  absl::StatusOr<std::vector<at::Tensor>> Reconstruct(
      absl::Span<at::Tensor> mlir_outputs,
      absl::Span<const at::Tensor> user_inputs = {}) const;

 private:
  struct Entry {
    UserOutputSpec spec;
    // If set, this output has the exact same `(source, mlir_output_idx,
    // user_input_idx, dtype, shape, stride, storage_offset)` as an earlier
    // user output and aliases its reconstructed tensor.
    std::optional<size_t> alias_of_entry;
    bool is_buffer_mutated = false;
    bool can_move = false;
    bool is_standard_contiguous = false;
  };

  std::vector<Entry> entries_;
  size_t required_mlir_outputs_ = 0;
  size_t required_user_inputs_ = 0;
};

}  // namespace torch_tpu::aot

#endif  // TORCH_TPU_CSRC_AOT_OUTPUT_RECONSTRUCTOR_H_
