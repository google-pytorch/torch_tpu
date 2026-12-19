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

#include "csrc/aot/output_reconstructor.h"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/TensorBody.h"
#include "ATen/ops/clone.h"  // IWYU pragma: keep
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/aot/manifest.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/to_string.h"
#include "csrc/common/utils.h"
#include "csrc/ops/view_decomposition/force_strides.h"

namespace torch_tpu::aot {
namespace {

enum class LayoutContiguity {
  kGeneral,
  kStandardContiguous,
};

bool MatchesExpectedLayout(const at::Tensor& tensor, const UserOutputSpec& spec,
                           const LayoutContiguity contiguity) {
  const at::IntArrayRef shape_ref(spec.shape.data(), spec.shape.size());
  if (contiguity == LayoutContiguity::kStandardContiguous &&
      tensor.is_contiguous() && tensor.storage_offset() == 0) {
    return tensor.scalar_type() == spec.dtype && tensor.sizes() == shape_ref;
  }
  return tensor.scalar_type() == spec.dtype &&
         tensor.storage_offset() == spec.storage_offset &&
         tensor.sizes() == shape_ref &&
         tensor.strides() ==
             at::IntArrayRef(spec.stride.data(), spec.stride.size());
}

bool SameOutputSpec(const UserOutputSpec& a, const UserOutputSpec& b) {
  return a.mlir_output_idx == b.mlir_output_idx && a.dtype == b.dtype &&
         a.shape == b.shape && a.stride == b.stride &&
         a.storage_offset == b.storage_offset;
}

absl::Status ValidateTensorMatchesOutputSpec(const at::Tensor& tensor,
                                             const UserOutputSpec& spec) {
  if (tensor.scalar_type() != spec.dtype) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Validated against compiled
                      // executable in AOTIModelContainerRunnerTpu::Init;
                      // covered by runner_tpu_test.
               error::kInvalidArgument)
           << "expected output dtype " << ToString(spec.dtype) << " for output "
           << spec.mlir_output_idx << ", got "
           << ToString(tensor.scalar_type());
  }
  const at::IntArrayRef expected_shape(spec.shape.data(), spec.shape.size());
  if (tensor.sizes() != expected_shape) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Validated against compiled
                      // executable in AOTIModelContainerRunnerTpu::Init;
                      // covered by runner_tpu_test.
               error::kInvalidArgument)
           << "expected output shape " << ToString(spec.shape) << " for output "
           << spec.mlir_output_idx << ", got " << ToString(tensor.sizes());
  }
  return absl::OkStatus();
}

at::Tensor SelectOutputTensor(at::Tensor& src, bool is_buffer_mutated,
                              bool can_move) {
  if (is_buffer_mutated) {
    return src.clone();
  }
  if (can_move) {
    return std::move(src);
  }
  return src;
}

absl::StatusOr<at::Tensor> ApplyExpectedOutputLayout(
    at::Tensor tensor, const UserOutputSpec& spec,
    const bool is_standard_contiguous) {
  const LayoutContiguity contiguity =
      is_standard_contiguous ? LayoutContiguity::kStandardContiguous
                             : LayoutContiguity::kGeneral;
  if (MatchesExpectedLayout(tensor, spec, contiguity)) {
    return tensor;
  }
  return ForceStrides(tensor, spec.stride, spec.storage_offset);
}

}  // namespace

AotOutputReconstructor::AotOutputReconstructor(
    absl::Span<const UserOutputSpec> user_outputs,
    absl::Span<const BufferMutationSpec> buffer_mutations) {
  absl::flat_hash_map<size_t, size_t> ref_counts;
  absl::flat_hash_set<size_t> mutated_outputs;
  // Any executable output also written back into active_constants_ (buffer
  // mutation) must be cloned so caller mutations never corrupt model state.
  for (const BufferMutationSpec& mut : buffer_mutations) {
    ref_counts[mut.mlir_output_idx]++;
    mutated_outputs.insert(mut.mlir_output_idx);
    required_mlir_outputs_ =
        std::max(required_mlir_outputs_, mut.mlir_output_idx + 1);
  }
  for (const UserOutputSpec& spec : user_outputs) {
    ref_counts[spec.mlir_output_idx]++;
    required_mlir_outputs_ =
        std::max(required_mlir_outputs_, spec.mlir_output_idx + 1);
  }

  entries_.reserve(user_outputs.size());
  for (size_t i = 0; i < user_outputs.size(); ++i) {
    const UserOutputSpec& spec = user_outputs[i];
    Entry entry;
    entry.spec = spec;
    entry.is_buffer_mutated = mutated_outputs.contains(spec.mlir_output_idx);
    for (size_t prev = 0; prev < i; ++prev) {
      if (SameOutputSpec(entries_[prev].spec, spec)) {
        entry.alias_of_entry = prev;
        break;
      }
    }
    entry.can_move =
        !entry.is_buffer_mutated && ref_counts[spec.mlir_output_idx] == 1;
    entry.is_standard_contiguous = IsStandardContiguousLayout(
        spec.shape, spec.stride, spec.storage_offset);
    entries_.push_back(std::move(entry));
  }
}

absl::StatusOr<std::vector<at::Tensor>> AotOutputReconstructor::Reconstruct(
    absl::Span<at::Tensor> mlir_outputs) const {
  if (mlir_outputs.size() < required_mlir_outputs_) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Validated against compiled
                      // executable in AOTIModelContainerRunnerTpu::Init;
                      // covered by runner_tpu_test.
               error::kInvalidArgument)
           << "expected at least " << required_mlir_outputs_
           << " output tensors, got " << mlir_outputs.size();
  }

  std::vector<at::Tensor> result;
  result.reserve(entries_.size());
  for (const Entry& entry : entries_) {
    if (entry.alias_of_entry.has_value()) {
      // Upstream AOTInductor returns aliased handles sharing storage for
      // duplicate user output slots.
      result.push_back(result[*entry.alias_of_entry].alias());
      continue;
    }

    at::Tensor& src = mlir_outputs[entry.spec.mlir_output_idx];
    TT_RETURN_IF_ERROR(ValidateTensorMatchesOutputSpec(src, entry.spec));

    at::Tensor tensor =
        SelectOutputTensor(src, entry.is_buffer_mutated, entry.can_move);
    TT_ASSIGN_OR_RETURN(
        tensor, ApplyExpectedOutputLayout(std::move(tensor), entry.spec,
                                          entry.is_standard_contiguous));
    result.push_back(std::move(tensor));
  }
  return result;
}

}  // namespace torch_tpu::aot
